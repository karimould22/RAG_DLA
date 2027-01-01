"""Décodage (§2.5 et annexe A), sans `generate()` de HuggingFace.

- RAG-Token : beam search standard sur p'(y_i|x,y_<i) = Σ_k p(z_k|x) p(y_i|x,z_k,y_<i).
- RAG-Sequence :
    * une recherche (greedy ou beam) par document -> ensemble de candidats Y ;
    * "thorough" : p(y|x) = Σ_k p(z_k|x) p(y|x,z_k) calculé exactement pour tous les
      couples (y, z_k) par une passe forward supplémentaire ;
    * "fast" : p(y|x,z_k) ≈ 0 si y n'est pas sorti du faisceau du document z_k.

Réglages du papier (annexe A) :
  QA ouverte   : greedy ; K=15 au test pour RAG-Token, K=50 + thorough pour RAG-Sequence.
  MS-MARCO / Jeopardy : beam 4, K=10, fast pour RAG-Sequence.

Les décodeurs n'utilisent pas de cache KV (API instable entre versions de
transformers) : le décodeur est relancé sur tout le préfixe à chaque pas, mais
seule la dernière position passe par lm_head. Les sorties étant courtes, le
surcoût reste modéré.
"""
import os

import torch
import torch.nn.functional as F

from .common import BART_BOS, BART_EOS, BART_PAD

NEG_INF = float("-inf")


# --------------------------------------------------------------------------- briques BART
def encode(generator, input_ids, attn):
    return generator.get_encoder()(input_ids=input_ids, attention_mask=attn).last_hidden_state


def _logits_from_hidden(generator, h):
    logits = generator.lm_head(h)
    if hasattr(generator, "final_logits_bias"):
        logits = logits + generator.final_logits_bias.to(logits.dtype)
    return logits


def last_logprobs(generator, enc, enc_mask, dec_ids, chunk=512):
    """log p(· | x, z, dec_ids) pour la dernière position. enc : [N,S,H], dec_ids : [N,t] -> [N,V]."""
    outs = []
    for i in range(0, dec_ids.size(0), chunk):
        h = generator.model.decoder(input_ids=dec_ids[i:i + chunk],
                                    encoder_hidden_states=enc[i:i + chunk],
                                    encoder_attention_mask=enc_mask[i:i + chunk],
                                    use_cache=False).last_hidden_state[:, -1]
        outs.append(F.log_softmax(_logits_from_hidden(generator, h).float(), dim=-1))
    return torch.cat(outs, 0)


class IncrementalDecoder:
    """Pas de décodage BART avec cache KV : seul le dernier token passe dans le décodeur.
    Si l'API de cache de la version de transformers ne convient pas, repli sur le calcul complet
    (last_logprobs), plus lent mais équivalent."""

    def __init__(self, generator, enc, enc_mask, use_cache=True, chunk=512):
        self.g, self.enc, self.mask = generator, enc, enc_mask
        self.cache = None
        self.use_cache = use_cache
        self.chunk = chunk
        # Nom de l'argument du cache selon la version de transformers (« cache » ou « past_key_values »).
        import inspect

        params = inspect.signature(generator.model.decoder.forward).parameters
        self.cache_kw = "cache" if "cache" in params else "past_key_values"

    def __call__(self, dec, sel):
        if self.use_cache:
            try:
                if self.cache is not None and sel is not None:
                    self.cache.reorder_cache(sel)
                inp = dec if self.cache is None else dec[:, -1:]
                out = self.g.model.decoder(input_ids=inp, encoder_hidden_states=self.enc,
                                           encoder_attention_mask=self.mask,
                                           use_cache=True, **{self.cache_kw: self.cache})
                self.cache = getattr(out, "past_key_values", None) or getattr(out, "cache", None)
                if self.cache is None:
                    raise AttributeError("la sortie du décodeur ne contient pas de cache")
                h = out.last_hidden_state[:, -1]
                return F.log_softmax(_logits_from_hidden(self.g, h).float(), dim=-1)
            except (TypeError, AttributeError, ValueError) as e:  # API de cache différente
                import warnings

                warnings.warn(f"cache KV indisponible ({e}) : décodage sans cache")
                self.use_cache, self.cache = False, None
        return last_logprobs(self.g, self.enc, self.mask, dec, self.chunk)


def sequence_logprobs(generator, enc, enc_mask, labels, chunk=256, exclude_bos=True):
    """Σ_t log p(y_t | x, z, y_<t) pour des couples alignés. enc : [N,S,H], labels : [N,T] -> [N]."""
    outs = []
    for i in range(0, labels.size(0), chunk):
        lab = labels[i:i + chunk]
        dec = lab.new_full(lab.shape, BART_PAD)
        dec[:, 0] = BART_EOS
        dec[:, 1:] = lab[:, :-1]
        h = generator.model.decoder(input_ids=dec, encoder_hidden_states=enc[i:i + chunk],
                                    encoder_attention_mask=enc_mask[i:i + chunk],
                                    use_cache=False).last_hidden_state
        lp = F.log_softmax(_logits_from_hidden(generator, h).float(), dim=-1)
        tok = lp.gather(-1, lab.unsqueeze(-1)).squeeze(-1)
        mask = (lab != BART_PAD).float()
        if exclude_bos:
            mask[:, 0] = 0.0  # le <s> forcé n'est pas scoré (cohérent avec le faisceau)
        outs.append((tok * mask).sum(-1))
    return torch.cat(outs, 0)


# --------------------------------------------------------------------------- beam search générique
def beam_search(step_fn, num_groups, num_beams, max_new_tokens, min_new_tokens=2,
                length_penalty=1.0, device="cpu"):
    """Beam search (num_beams=1 -> greedy) avec la logique de fin de HF (early_stopping=False).

    step_fn(dec_ids [G*nb, t], sel) -> log-probas [G*nb, V] du prochain token ; sel = indices des
    lignes du pas précédent dont descend chaque ligne de dec_ids (None au 1er pas), pour le cache KV.
    Le 1er token généré est forcé à <s> (forced_bos_token_id=0) ; </s> est interdit tant que
    moins de `min_new_tokens` tokens ont été produits (évite la séquence vide [2, 0, 2]).
    Renvoie, par groupe, une liste triée de (score_normalisé, score_brut, tokens) où
    tokens = [0, ..., 2] (sans le decoder_start 2).
    """
    G, nb = num_groups, num_beams
    dec = torch.full((G * nb, 1), BART_EOS, dtype=torch.long, device=device)
    scores = torch.zeros(G, nb, device=device)
    scores[:, 1:] = NEG_INF
    finished = [[] for _ in range(G)]
    done = [False] * G

    sel = None  # lignes gardées au pas précédent (pour réordonner le cache KV)
    for step in range(max_new_tokens):
        lp = step_fn(dec, sel).float()
        V = lp.size(-1)
        if step == 0:
            if os.environ.get("RAG_FORCE_BOS", "1") == "1":   # 0 : le modèle choisit son 1er token
                lp = torch.full_like(lp, NEG_INF)
                lp[:, BART_BOS] = 0.0
        else:
            lp[:, BART_BOS] = NEG_INF
            lp[:, BART_PAD] = NEG_INF
            if step < min_new_tokens:
                lp[:, BART_EOS] = NEG_INF
        cand = (scores.view(-1, 1) + lp).view(G, nb * V)
        top_s, top_i = cand.topk(2 * nb, dim=1)
        top_s, top_i = top_s.tolist(), top_i.tolist()

        rows, toks, new_scores = [], [], []
        cur_len = step + 1  # nb de tokens générés après ce pas (y compris <s> et </s>)
        for g in range(G):
            if done[g]:
                rows += [g * nb] * nb
                toks += [BART_PAD] * nb
                new_scores += [NEG_INF] * nb
                continue
            alive = []
            for rank, (s, i) in enumerate(zip(top_s[g], top_i[g])):
                if s == NEG_INF:
                    break
                b, t = divmod(i, V)
                row = g * nb + b
                if t == BART_EOS:
                    if rank < nb:
                        seq = dec[row, 1:].tolist() + [BART_EOS]
                        finished[g].append((s / (cur_len ** length_penalty), s, seq))
                else:
                    alive.append((row, t, s))
                if len(alive) == nb:
                    break
            while len(alive) < nb:
                alive.append((g * nb, BART_PAD, NEG_INF))
            for row, t, s in alive:
                rows.append(row)
                toks.append(t)
                new_scores.append(s)
            if len(finished[g]) >= nb:
                finished[g] = sorted(finished[g], key=lambda x: -x[0])[:nb]
                best_alive = alive[0][2]
                if best_alive == NEG_INF or finished[g][-1][0] >= best_alive / (cur_len ** length_penalty):
                    done[g] = True

        rows_t = torch.tensor(rows, device=device)
        dec = torch.cat([dec[rows_t], torch.tensor(toks, device=device).unsqueeze(1)], dim=1)
        sel = rows_t
        scores = torch.tensor(new_scores, device=device).view(G, nb)
        if all(done):
            break

    # Hypothèses non terminées à max_new_tokens.
    L = dec.size(1) - 1
    for g in range(G):
        if done[g]:
            continue
        for b in range(nb):
            s = scores[g, b].item()
            if s > NEG_INF:
                finished[g].append((s / (L ** length_penalty), s, dec[g * nb + b, 1:].tolist()))
        finished[g] = sorted(finished[g], key=lambda x: -x[0])[:nb]
    return finished


# --------------------------------------------------------------------------- RAG-Token
@torch.no_grad()
def rag_token_decode(generator, input_ids, attn, doc_logprobs, num_beams=1, max_new_tokens=32,
                     min_new_tokens=2, length_penalty=1.0, chunk=512, use_cache=True):
    """input_ids : [B*K, S] ; doc_logprobs : [B, K]. Renvoie B listes de tokens (meilleure hypothèse)."""
    B, K = doc_logprobs.shape
    nb = num_beams
    enc = encode(generator, input_ids, attn)                       # [B*K, S, H]
    S, H = enc.shape[1], enc.shape[2]
    enc_x = enc.view(B, 1, K, S, H).expand(B, nb, K, S, H).reshape(B * nb * K, S, H)
    mask_x = attn.view(B, 1, K, S).expand(B, nb, K, S).reshape(B * nb * K, S)
    dlp = doc_logprobs.float().view(B, 1, K).expand(B, nb, K).reshape(B * nb, K)

    inc = IncrementalDecoder(generator, enc_x, mask_x, use_cache=use_cache, chunk=chunk)
    offs = torch.arange(K, device=input_ids.device)

    def step(dec, sel):
        sel_k = None if sel is None else (sel[:, None] * K + offs[None, :]).reshape(-1)
        lp = inc(dec.repeat_interleave(K, dim=0), sel_k)
        lp = lp.view(B * nb, K, -1) + dlp[:, :, None]
        return torch.logsumexp(lp, dim=1)

    hyps = beam_search(step, B, nb, max_new_tokens, min_new_tokens, length_penalty, input_ids.device)
    return [h[0][2] if h else [BART_BOS, BART_EOS] for h in hyps]


# --------------------------------------------------------------------------- RAG-Sequence
def _pad(seqs, device):
    T = max(len(s) for s in seqs)
    out = torch.full((len(seqs), T), BART_PAD, dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s, device=device)
    return out


@torch.no_grad()
def score_candidates(generator, enc_b, mask_b, doc_lp_b, cands, chunk=256):
    """log p_RAG-Seq(y|x) = logsumexp_k [log p(z_k|x) + log p(y|x,z_k)] pour chaque candidat.
    enc_b : [K,S,H] d'une seule question ; cands : liste de M séquences -> tenseur [M]."""
    K = enc_b.size(0)
    M = len(cands)
    labels = _pad(cands, enc_b.device)                                 # [M, T]
    lab_x = labels.repeat_interleave(K, dim=0)                         # [M*K, T]
    enc_x = enc_b.repeat(M, 1, 1)                                      # [M*K, S, H]
    mask_x = mask_b.repeat(M, 1)
    ll = sequence_logprobs(generator, enc_x, mask_x, lab_x, chunk).view(M, K)
    return torch.logsumexp(ll + doc_lp_b.float()[None, :], dim=1)


@torch.no_grad()
def rag_sequence_decode(generator, input_ids, attn, doc_logprobs, num_beams=1, max_new_tokens=32,
                        min_new_tokens=2, length_penalty=1.0, thorough=True, chunk=256, use_cache=True):
    B, K = doc_logprobs.shape
    nb = num_beams
    enc = encode(generator, input_ids, attn)                           # [B*K, S, H]
    enc_x = enc.repeat_interleave(nb, dim=0)
    mask_x = attn.repeat_interleave(nb, dim=0)

    inc = IncrementalDecoder(generator, enc_x, mask_x, use_cache=use_cache, chunk=4 * chunk)

    def step(dec, sel):
        return inc(dec, sel)

    hyps = beam_search(step, B * K, nb, max_new_tokens, min_new_tokens, length_penalty, input_ids.device)

    S, H = enc.shape[1], enc.shape[2]
    enc = enc.view(B, K, S, H)
    attn_v = attn.view(B, K, S)
    results = []
    for b in range(B):
        per_doc = [hyps[b * K + k] for k in range(K)]
        cands = {}
        for k, hs in enumerate(per_doc):
            for _, raw, toks in hs:
                cands.setdefault(tuple(toks), {})[k] = raw
        keys = list(cands.keys())
        if thorough:
            sc = score_candidates(generator, enc[b], attn_v[b], doc_logprobs[b], [list(c) for c in keys], chunk)
            best = keys[int(sc.argmax())]
        else:
            dlp = doc_logprobs[b].float().tolist()
            best_s, best = NEG_INF, keys[0]
            for c in keys:
                s = torch.logsumexp(torch.tensor([dlp[k] + raw for k, raw in cands[c].items()]), 0).item()
                if s > best_s:
                    best_s, best = s, c
        results.append(list(best))
    return results


# --------------------------------------------------------------------------- classification (FEVER)
@torch.no_grad()
def classify(generator, input_ids, attn, doc_logprobs, label_token_seqs, chunk=256):
    """Choisit la classe de plus grande vraisemblance marginale (RAG-Seq = RAG-Token si 1 token)."""
    B, K = doc_logprobs.shape
    enc = encode(generator, input_ids, attn)
    S, H = enc.shape[1], enc.shape[2]
    enc = enc.view(B, K, S, H)
    attn_v = attn.view(B, K, S)
    preds = []
    for b in range(B):
        sc = score_candidates(generator, enc[b], attn_v[b], doc_logprobs[b], label_token_seqs, chunk)
        preds.append(int(sc.argmax()))
    return preds


def decode_tokens(tok, seqs):
    return [tok.decode(s, skip_special_tokens=True).strip() for s in seqs]

