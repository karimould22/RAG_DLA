"""Modèle RAG (§2 du papier), piloté directement :

  q(x) = BERT_q(x)                       DPRQuestionEncoder  (entraîné)
  d(z) = BERT_d(z)                       DPRContextEncoder   (figé, comme l'index)
  p_eta(z|x) ∝ exp(d(z)ᵀ q(x))           softmax sur les top-K documents
  p_theta(y_i | x, z, y_<i)              BART-large          (entraîné)

Le gradient vers BERT_q passe par les scores d(z)ᵀq(x) : les K passages
récupérés par FAISS sont ré-encodés à la volée par BERT_d (sans gradient), ce
qui donne des d(z) exacts (l'index SQ8 est quantifié).
"""
import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import BART_BOS, BART_EOS, BART_PAD, get_logger

log = get_logger()


@dataclass
class Retrieved:
    doc_ids: np.ndarray        # [B, K] ids FAISS (= lignes Parquet)
    titles: list               # B listes de K titres
    texts: list                # B listes de K textes
    doc_scores: torch.Tensor   # [B, K] scores (différentiables si retriever entraîné)


class RagModel(nn.Module):
    def __init__(self, q_encoder, ctx_encoder, generator, q_tok, ctx_tok, gen_tok,
                 index=None, store=None, bm25=None,
                 max_source_len=300, max_question_len=128, max_ctx_len=256):
        super().__init__()
        self.q_encoder = q_encoder
        self.ctx_encoder = ctx_encoder
        self.generator = generator
        self.q_tok, self.ctx_tok, self.gen_tok = q_tok, ctx_tok, gen_tok
        self.index, self.store, self.bm25 = index, store, bm25
        self.max_source_len = max_source_len
        self.max_question_len = max_question_len
        self.max_ctx_len = max_ctx_len
        self.cls_head = None  # tête de classification FEVER (annexe E), créée par init_cls_head

        for name, mod in (("question_encoder", q_encoder), ("ctx_encoder", ctx_encoder), ("generator", generator)):
            if mod is None:
                continue
            dts = {p.dtype for p in mod.parameters()}
            if dts != {torch.float32}:
                log.warning(f"{name} chargé en {dts} : conversion en float32")
                mod.float()

        if ctx_encoder is not None:
            self.ctx_encoder.eval()
            for p in self.ctx_encoder.parameters():
                p.requires_grad_(False)

        # Vérification des ids spéciaux (piège identifié : bos/eos/forced_bos).
        assert (gen_tok.bos_token_id, gen_tok.pad_token_id, gen_tok.eos_token_id) == \
            (BART_BOS, BART_PAD, BART_EOS), "Ids spéciaux BART inattendus"
        cfg = generator.config
        if getattr(cfg, "decoder_start_token_id", BART_EOS) != BART_EOS:
            log.warning(f"decoder_start_token_id={cfg.decoder_start_token_id} (attendu 2)")

    # ------------------------------------------------------------------ I/O
    @classmethod
    def from_pretrained(cls, question_encoder, ctx_encoder, generator, index=None, store=None,
                        bm25=None, **kw):
        from transformers import (AutoTokenizer, BartForConditionalGeneration,
                                  DPRContextEncoder, DPRQuestionEncoder)

        # dtype explicite : avec transformers 5, from_pretrained charge par défaut dans le dtype du
        # checkpoint, et facebook/bart-large est stocké en float16. Entraîner des poids fp16 avec
        # AdamW fait diverger le modèle ou produit des NaN. Les poids restent en fp32 (le bf16
        # passe uniquement par autocast).
        q_enc = DPRQuestionEncoder.from_pretrained(question_encoder, dtype=torch.float32)
        c_enc = DPRContextEncoder.from_pretrained(ctx_encoder, dtype=torch.float32)
        gen = BartForConditionalGeneration.from_pretrained(generator, dtype=torch.float32)
        q_tok = AutoTokenizer.from_pretrained(question_encoder)
        c_tok = AutoTokenizer.from_pretrained(ctx_encoder)
        g_tok = AutoTokenizer.from_pretrained(generator)
        return cls(q_enc, c_enc, gen, q_tok, c_tok, g_tok, index=index, store=store, bm25=bm25, **kw)

    # ------------------------------------------------------- classification (annexe E)
    def init_cls_head(self, n_classes):
        """Tête de BartForSequenceClassification : dropout -> dense -> tanh -> dropout -> out_proj."""
        d = self.generator.config.d_model
        p = getattr(self.generator.config, "classifier_dropout", 0.0) or 0.0
        self.cls_head = nn.Sequential(nn.Dropout(p), nn.Linear(d, d), nn.Tanh(), nn.Dropout(p),
                                      nn.Linear(d, n_classes)).to(self.device)
        return self.cls_head

    def load_cls_head(self, path):
        st = torch.load(path, map_location="cpu", weights_only=False)
        self.init_cls_head(st["n_classes"])
        self.cls_head.load_state_dict(st["state_dict"])
        log.info(f"Tête de classification chargée : {path} ({st['n_classes']} classes)")

    def cls_logprobs(self, questions, ret):
        """Annexe E : BART relit la claim (entrée du décodeur = la claim, sortie de l'encodeur =
        « titre / passage // claim »), la représentation finale (position de </s>) passe dans la tête.
        Renvoie log p(y | x, z_k) de forme [B, K, C]."""
        B, K = len(questions), len(ret.titles[0])
        input_ids, attn = self.build_generator_inputs(questions, ret.titles, ret.texts)
        claim = self.tokenize_targets(questions, self.max_question_len)        # <s> claim </s>
        dec_in = shift_right(claim).repeat_interleave(K, dim=0)
        h = self.generator.model(input_ids=input_ids, attention_mask=attn, decoder_input_ids=dec_in,
                                 use_cache=False).last_hidden_state                # [B*K, T, d]
        # position du </s> de la claim (même convention que BartForSequenceClassification)
        eos_pos = ((claim == BART_EOS).long() * torch.arange(claim.size(1), device=claim.device)).argmax(1)
        eos_pos = eos_pos.repeat_interleave(K)
        rep = h[torch.arange(h.size(0), device=h.device), eos_pos]
        logits = self.cls_head(rep.to(self.cls_head[1].weight.dtype)).float()
        return F.log_softmax(logits, dim=-1).view(B, K, -1)

    def loss_cls(self, questions, label_ids, k, train_retriever=True):
        """-log Σ_k p(z_k|x) p(y|x,z_k) (marginalisation sur les documents, annexe E)."""
        ret = self.retrieve(questions, k, train_retriever=train_retriever)
        doc_lp = F.log_softmax(ret.doc_scores.float(), dim=-1)
        lp = torch.logsumexp(self.cls_logprobs(questions, ret) + doc_lp[:, :, None], dim=1)  # [B, C]
        y = torch.tensor(label_ids, device=lp.device)
        nll = -lp.gather(1, y[:, None]).squeeze(1).mean()
        return nll, nll, ret

    def save(self, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        if self.cls_head is not None:
            torch.save({"n_classes": self.cls_head[-1].out_features,
                        "state_dict": self.cls_head.state_dict()}, os.path.join(out_dir, "cls_head.pt"))
        self.q_encoder.save_pretrained(os.path.join(out_dir, "question_encoder"))
        self.q_tok.save_pretrained(os.path.join(out_dir, "question_encoder"))
        self.generator.save_pretrained(os.path.join(out_dir, "generator"))
        self.gen_tok.save_pretrained(os.path.join(out_dir, "generator"))

    @property
    def device(self):
        return next(self.generator.parameters()).device

    # ------------------------------------------------------------ retrieval
    # Les encodeurs DPR et le produit scalaire tournent TOUJOURS en fp32, même sous autocast bf16 :
    # les scores valent ~80 et bf16 (8 bits de mantisse) les arrondirait au 0.5 près, ce qui
    # fausse p(z|x) (un écart de 0.5 = facteur 1.6 sur la probabilité du document).
    def _fp32(self):
        return torch.autocast(device_type=self.device.type, enabled=False)

    def encode_questions(self, questions):
        enc = self.q_tok(questions, padding=True, truncation=True, max_length=self.max_question_len,
                         return_tensors="pt").to(self.device)
        with self._fp32():
            return self.q_encoder(**enc).pooler_output.float()  # [B, 768]

    @torch.no_grad()
    def encode_passages(self, titles, texts):
        """Même format que l'index DPR : [CLS] titre [SEP] texte [SEP]."""
        enc = self.ctx_tok(titles, texts, padding=True, truncation="only_second",
                           max_length=self.max_ctx_len, return_tensors="pt").to(self.device)
        with self._fp32():
            return self.ctx_encoder(**enc).pooler_output.float()

    def retrieve(self, questions, k, train_retriever=False):
        """Top-k documents + scores. Si train_retriever, doc_scores porte un gradient vers BERT_q."""
        if self.index is None and self.bm25 is None:
            # Baseline BART sans retrieval (Tables 2, 4, 5) : un seul « document » vide, p(z|x)=1.
            B = len(questions)
            return Retrieved(np.full((B, 1), -1), [[""]] * B, [[""]] * B,
                             torch.zeros(B, 1, device=self.device))
        if self.bm25 is not None:
            scores, ids = self.bm25.search_text(questions, k)
            titles, texts = self._fetch(ids)
            # Ablation BM25 : les scores BM25 servent directement de logits pour p(z|x).
            return Retrieved(ids, titles, texts, torch.tensor(scores, device=self.device))

        with torch.set_grad_enabled(train_retriever):
            q_emb = self.encode_questions(questions)
        _, ids = self.index.search(q_emb.detach().float().cpu().numpy(), k)
        titles, texts = self._fetch(ids)
        flat_t = [t for row in titles for t in row]
        flat_x = [x for row in texts for x in row]
        d_emb = self.encode_passages(flat_t, flat_x).view(len(questions), k, -1)
        with torch.set_grad_enabled(train_retriever), self._fp32():
            doc_scores = torch.bmm(d_emb.float(), q_emb.float().unsqueeze(-1)).squeeze(-1)
        return Retrieved(ids, titles, texts, doc_scores)

    def _fetch(self, ids):
        B, K = ids.shape
        t, x = self.store.get(ids.reshape(-1).tolist())
        return [t[i * K:(i + 1) * K] for i in range(B)], [x[i * K:(i + 1) * K] for i in range(B)]

    # ------------------------------------------------------ generator input
    def build_generator_inputs(self, questions, titles, texts):
        """Entrée BART pour chaque (x, z) : « titre / texte // question ».

        Même chaîne que l'implémentation HF de RAG, mais la troncature se fait sur
        le passage et jamais sur la question (placée à la fin).
        Renvoie input_ids, attention_mask de forme [B*K, S].
        """
        K = len(titles[0])
        doc_strs, q_strs = [], []
        for q, ts, xs in zip(questions, titles, texts):
            for t, x in zip(ts, xs):
                if not t and not x:  # baseline BART : la question seule
                    doc_strs.append("")
                    q_strs.append(q)
                    continue
                t = t.strip()
                if t.startswith('"') and t.endswith('"') and len(t) > 1:
                    t = t[1:-1]
                doc_strs.append(f"{t} / {x}".replace("  ", " "))
                q_strs.append(f" // {q}".replace("  ", " "))
        tok = self.gen_tok
        d_ids = tok(doc_strs, add_special_tokens=False)["input_ids"]
        q_ids = tok(q_strs, add_special_tokens=False)["input_ids"]
        seqs = []
        for d, q in zip(d_ids, q_ids):
            q = q[: self.max_question_len]
            room = self.max_source_len - 2 - len(q)
            seqs.append([BART_BOS] + d[: max(room, 0)] + q + [BART_EOS])
        S = max(len(s) for s in seqs)
        input_ids = torch.full((len(seqs), S), BART_PAD, dtype=torch.long)
        attn = torch.zeros((len(seqs), S), dtype=torch.long)
        for i, s in enumerate(seqs):
            input_ids[i, : len(s)] = torch.tensor(s)
            attn[i, : len(s)] = 1
        assert input_ids.size(0) == len(questions) * K
        return input_ids.to(self.device), attn.to(self.device)

    def tokenize_targets(self, targets, max_len):
        """Cibles BART : <s> y </s> (bos=0 ... eos=2), complétées par pad=1."""
        ids = self.gen_tok(targets, truncation=True, max_length=max_len)["input_ids"]
        T = max(len(s) for s in ids)
        out = torch.full((len(ids), T), BART_PAD, dtype=torch.long)
        for i, s in enumerate(ids):
            out[i, : len(s)] = torch.tensor(s)
        return out.to(self.device)

    # ----------------------------------------------------------------- loss
    def loss(self, questions, targets, k, mode, train_retriever=True, max_target_len=32,
             label_smoothing=0.0):
        """Log-vraisemblance marginale négative (§2.1, §2.4). mode ∈ {"sequence", "token"}."""
        ret = self.retrieve(questions, k, train_retriever=train_retriever)
        doc_logprobs = F.log_softmax(ret.doc_scores.float(), dim=-1)  # [B, K]
        input_ids, attn = self.build_generator_inputs(questions, ret.titles, ret.texts)
        labels = self.tokenize_targets(targets, max_target_len)
        nll, loss = rag_nll(self.generator, input_ids, attn, labels, doc_logprobs, mode, label_smoothing)
        return loss, nll, ret


def shift_right(labels):
    dec = labels.new_full(labels.shape, BART_PAD)
    dec[:, 0] = BART_EOS  # decoder_start_token_id de BART
    dec[:, 1:] = labels[:, :-1]
    return dec


def rag_nll(generator, input_ids, attn, labels, doc_logprobs, mode, label_smoothing=0.0):
    """
    RAG-Sequence : -log Σ_k p(z_k|x) Π_t p(y_t|x,z_k,y_<t)
    RAG-Token    : -Σ_t log Σ_k p(z_k|x) p(y_t|x,z_k,y_<t)
    labels : [B, T] (pad=1). input_ids : [B*K, S]. doc_logprobs : [B, K].
    Renvoie (nll moyenne, loss moyenne avec lissage éventuel, formule HF).
    """
    B, K = doc_logprobs.shape
    T = labels.size(1)
    dec_in = shift_right(labels).repeat_interleave(K, dim=0)
    logits = generator(input_ids=input_ids, attention_mask=attn, decoder_input_ids=dec_in,
                       use_cache=False).logits
    lprobs = F.log_softmax(logits.float(), dim=-1).view(B, K, T, -1)  # [B, K, T, V]
    mask = (labels != BART_PAD).float()                                # [B, T]
    tgt = labels[:, None, :, None].expand(B, K, T, 1)
    tok_lp = lprobs.gather(-1, tgt).squeeze(-1)                        # [B, K, T]

    if mode == "sequence":
        seq_lp = (tok_lp * mask[:, None, :]).sum(-1) + doc_logprobs    # [B, K]
        nll = -torch.logsumexp(seq_lp, dim=1)                          # [B]
    elif mode == "token":
        marg = torch.logsumexp(tok_lp + doc_logprobs[:, :, None], dim=1)  # [B, T]
        nll = -(marg * mask).sum(-1)
    else:
        raise ValueError(mode)

    if label_smoothing > 0:
        V = lprobs.size(-1)
        if mode == "sequence":
            sm = (lprobs.sum(-1) * mask[:, None, :]).sum(-1) + V * doc_logprobs
            smooth = -torch.logsumexp(sm, dim=1)
        else:
            marg_all = torch.logsumexp(lprobs + doc_logprobs[:, :, None, None], dim=1)  # [B,T,V]
            smooth = -(marg_all.sum(-1) * mask).sum(-1)
        loss = (1 - label_smoothing) * nll + (label_smoothing / V) * smooth
    else:
        loss = nll
    return nll.mean(), loss.mean()
