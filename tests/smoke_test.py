"""Test de bout en bout sur CPU avec de mini-modèles aléatoires (aucun téléchargement).

Vérifie : alignement index/passages, pertes RAG-Seq/RAG-Token (contre un calcul naïf),
gradient vers BERT_q, beam search (greedy == argmax naïf), cohérence Thorough/Fast,
RAG-Token == RAG-Seq quand K=1, puis lance train.py et evaluate.py pour de vrai.

  python tests/smoke_test.py            # depuis la racine du projet
"""
import json
import os
import random
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from rag.common import BART_EOS  # noqa: E402
from rag.data import write_jsonl  # noqa: E402

torch.manual_seed(0)
random.seed(0)

SYL = ["ka", "lo", "mi", "ru", "ze", "ta", "po", "ni", "va", "su", "de", "bo"]


def word(rng, n=3):
    return "".join(rng.choice(SYL) for _ in range(n))


def make_assets(d):
    from tokenizers import ByteLevelBPETokenizer
    from transformers import (BartConfig, BartForConditionalGeneration, BartTokenizer, DPRConfig,
                              DPRContextEncoder, DPRContextEncoderTokenizer, DPRQuestionEncoder,
                              DPRQuestionEncoderTokenizer)
    import faiss
    import pyarrow as pa
    import pyarrow.parquet as pq

    rng = random.Random(0)
    countries = list(dict.fromkeys(word(rng, 3) for _ in range(80)))[:40]
    # Capitale = 2 dernières syllabes du pays : tâche apprenable par un mini-BART (copie),
    # pour vérifier que la boucle d'entraînement apprend vraiment.
    capitals = [c[2:] for c in countries]
    titles, texts = [], []
    for c, cap in zip(countries, capitals):
        titles.append(c.capitalize())
        texts.append(f"{c} is a country . the capital of {c} is {cap} . it is a nice place .")
    for _ in range(60):
        w = word(rng, 3)
        titles.append(w.capitalize())
        texts.append(f"{w} is a river near {word(rng, 2)} and {word(rng, 3)} .")
    perm = list(range(len(texts)))
    rng.shuffle(perm)
    titles = [titles[i] for i in perm]
    texts = [texts[i] for i in perm]

    os.makedirs(f"{d}/wiki", exist_ok=True)
    half = len(texts) // 2
    for j, (a, b) in enumerate([(0, half), (half, len(texts))]):
        pq.write_table(pa.table({"id": [str(i + 1) for i in range(a, b)], "text": texts[a:b],
                                 "title": titles[a:b]}), f"{d}/wiki/train-{j:05d}-of-00002.parquet")

    questions = [(f"what is the capital of {c} ?", cap) for c, cap in zip(countries, capitals)]
    corpus = texts + [q for q, _ in questions] + titles

    # Tokenizer BART (BPE byte-level) avec <s>=0 <pad>=1 </s>=2
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(corpus, vocab_size=600, min_frequency=1,
                            special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"])
    os.makedirs(f"{d}/gen", exist_ok=True)
    bpe.save_model(f"{d}/gen")
    gtok = BartTokenizer(vocab=f"{d}/gen/vocab.json", merges=f"{d}/gen/merges.txt")
    assert (gtok.bos_token_id, gtok.pad_token_id, gtok.eos_token_id) == (0, 1, 2)
    gtok.save_pretrained(f"{d}/gen")
    gcfg = BartConfig(vocab_size=len(gtok), d_model=64, encoder_layers=2, decoder_layers=2,
                      encoder_attention_heads=4, decoder_attention_heads=4, encoder_ffn_dim=128,
                      decoder_ffn_dim=128, max_position_embeddings=512, bos_token_id=0, pad_token_id=1,
                      eos_token_id=2, decoder_start_token_id=2, forced_bos_token_id=0,
                      init_std=0.1)  # sorties sensibles à l'entrée dès l'init
    BartForConditionalGeneration(gcfg).save_pretrained(f"{d}/gen")

    # Tokenizers + encodeurs DPR
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + sorted(set(" ".join(corpus).lower().split()))
    with open(f"{d}/vocab.txt", "w") as f:
        f.write("\n".join(vocab))
    dcfg = DPRConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                     intermediate_size=64, max_position_embeddings=512,
                     initializer_range=0.2)
    qtok = DPRQuestionEncoderTokenizer(vocab_file=f"{d}/vocab.txt")
    ctok = DPRContextEncoderTokenizer(vocab_file=f"{d}/vocab.txt")
    q = DPRQuestionEncoder(dcfg)
    c = DPRContextEncoder(dcfg)
    q.save_pretrained(f"{d}/qenc"); qtok.save_pretrained(f"{d}/qenc")  # noqa: E702
    c.save_pretrained(f"{d}/cenc"); ctok.save_pretrained(f"{d}/cenc")  # noqa: E702

    # Index FAISS de même type que wiki_dpr (HNSW + SQ8, produit scalaire), aligné sur les lignes
    with torch.no_grad():
        enc = ctok(titles, texts, padding=True, truncation="only_second", max_length=256, return_tensors="pt")
        emb = c.eval()(**enc).pooler_output.numpy().astype("float32")
    index = faiss.IndexHNSWSQ(emb.shape[1], faiss.ScalarQuantizer.QT_8bit, 16, faiss.METRIC_INNER_PRODUCT)
    index.train(emb)
    index.add(emb)
    faiss.write_index(index, f"{d}/index.faiss")

    rows = [{"id": f"q{i}", "input": qq, "targets": [a], "answers": [a]} for i, (qq, a) in enumerate(questions)]
    write_jsonl(rows, f"{d}/data/nq/train.jsonl")
    write_jsonl(rows[:16], f"{d}/data/nq/dev.jsonl")
    write_jsonl(rows[:16], f"{d}/data/nq/test.jsonl")
    return titles, texts, emb


def model_args(d):
    return ["--question_encoder", f"{d}/qenc", "--ctx_encoder", f"{d}/cenc", "--generator", f"{d}/gen",
            "--index", f"{d}/index.faiss", "--passages", f"{d}/wiki/train-*.parquet", "--device", "cpu"]


def unit_tests(d, titles, texts, emb):
    import argparse

    from rag.build import add_model_args, build_model
    from rag.decoding import (beam_search, encode, last_logprobs, rag_sequence_decode, rag_token_decode,
                              score_candidates)
    from rag.model import rag_nll, shift_right

    p = argparse.ArgumentParser()
    add_model_args(p)
    args = p.parse_args(model_args(d))
    m = build_model(args)

    # 0) régression : un générateur stocké en fp16 (comme facebook/bart-large) est chargé en fp32
    from transformers import BartForConditionalGeneration
    from rag.model import RagModel
    BartForConditionalGeneration.from_pretrained(f"{d}/gen").half().save_pretrained(f"{d}/gen16")
    m.gen_tok.save_pretrained(f"{d}/gen16")
    m16 = RagModel.from_pretrained(f"{d}/qenc", f"{d}/cenc", f"{d}/gen16", index=m.index, store=m.store)
    assert {p_.dtype for p_ in m16.parameters()} == {torch.float32}
    del m16
    print("OK checkpoint fp16 chargé en fp32")

    # 1) index : top-1 FAISS (HNSW SQ8) == top-1 exact en produit scalaire numpy
    rng = np.random.default_rng(0)
    qv = rng.standard_normal((50, emb.shape[1])).astype("float32")
    _, found = m.index.search(qv, 1)
    sims = qv @ emb.T
    got = sims[np.arange(50), found[:, 0]]
    tol = 0.02 * (sims.max(1) - sims.min(1))  # quantification SQ8 : quasi-égalités possibles
    assert (got >= sims.max(1) - tol).mean() > 0.9, "index FAISS incohérent"
    t, x = m.store.get([5, 3])
    assert (t, x) == ([titles[5], titles[3]], [texts[5], texts[3]])
    print("OK alignement index/passages")

    qs = ["what is the capital of kalomi ?", "what is the capital of ruze ?"]
    ys = ["zeta", "poni"]
    K = 4
    m.eval()  # pas de dropout : comparaison exacte avec le calcul naïf (le gradient reste actif)
    ret = m.retrieve(qs, K, train_retriever=True)
    assert ret.doc_scores.requires_grad
    inp, attn = m.build_generator_inputs(qs, ret.titles, ret.texts)
    # la question est toujours en fin d'entrée, même si le passage est tronqué
    m.max_source_len = 24
    inp_short, _ = m.build_generator_inputs(qs, ret.titles, ret.texts)
    dec_txt = m.gen_tok.decode(inp_short[0], skip_special_tokens=True)
    assert dec_txt.endswith("// what is the capital of kalomi ?"), dec_txt
    m.max_source_len = 300
    labels = m.tokenize_targets(ys, 16)
    dlp = F.log_softmax(ret.doc_scores, -1)

    # 2) pertes contre un calcul naïf exemple par exemple
    losses_by_mode = {}
    for mode in ("sequence", "token"):
        nll, _ = rag_nll(m.generator, inp, attn, labels, dlp, mode)
        naive = 0.0
        for b in range(2):
            lab = labels[b:b + 1]
            T = int((lab != 1).sum())
            lab = lab[:, :T]
            per_doc = []
            for k in range(K):
                out = m.generator(input_ids=inp[b * K + k:b * K + k + 1], attention_mask=attn[b * K + k:b * K + k + 1],
                                  decoder_input_ids=shift_right(lab)).logits.log_softmax(-1)[0]
                per_doc.append(out[torch.arange(T), lab[0]])
            per_doc = torch.stack(per_doc)  # [K, T]
            if mode == "sequence":
                naive += -torch.logsumexp(per_doc.sum(1) + dlp[b], 0)
            else:
                naive += -torch.logsumexp(per_doc + dlp[b][:, None], 0).sum()
        assert torch.allclose(nll, naive / 2, atol=1e-4), (mode, nll.item(), naive.item() / 2)
        print(f"OK perte RAG-{mode} == calcul naïf ({nll.item():.4f})")
        losses_by_mode[mode] = nll.item()
    # Les deux marginalisations doivent donner des valeurs différentes dès que K>1 et T>1.
    assert abs(losses_by_mode["sequence"] - losses_by_mode["token"]) > 1e-4, losses_by_mode
    print("OK RAG-Seq et RAG-Token diffèrent")

    # 3) gradient vers BERT_q
    m.zero_grad()
    nll, _ = rag_nll(m.generator, inp, attn, labels, dlp, "sequence")
    nll.backward()
    g = sum(p_.grad.abs().sum().item() for p_ in m.q_encoder.parameters() if p_.grad is not None)
    assert g > 0, "pas de gradient vers le question encoder"
    print(f"OK gradient vers BERT_q (|g|={g:.3e})")

    # 3b) sous autocast bf16, les scores de retrieval restent en fp32 (pas d'arrondi au 0.5)
    with torch.no_grad():
        ref = m.retrieve(qs, K).doc_scores
        with torch.autocast("cpu", dtype=torch.bfloat16):
            ret_bf = m.retrieve(qs, K)
    assert ret_bf.doc_scores.dtype == torch.float32
    assert torch.allclose(ret_bf.doc_scores, ref, atol=1e-5), (ret_bf.doc_scores, ref)
    print("OK scores de retrieval en fp32 sous autocast bf16")

    # 4) décodages
    m.eval()
    with torch.no_grad():
        ret = m.retrieve(qs, K, train_retriever=False)
        dlp = F.log_softmax(ret.doc_scores, -1)
        inp, attn = m.build_generator_inputs(qs, ret.titles, ret.texts)
        enc = encode(m.generator, inp, attn)

        # greedy générique == argmax naïf (doc 0 de la question 0)
        e0, a0 = enc[:1], attn[:1]
        hyp = beam_search(lambda dd, _sel: last_logprobs(m.generator, e0.expand(dd.size(0), -1, -1),
                                                    a0.expand(dd.size(0), -1), dd), 1, 1, 12)[0][0][2]
        seq = [BART_EOS, 0]
        for step in range(1, 12):
            lp = last_logprobs(m.generator, e0, a0, torch.tensor([seq]))[0]
            lp[0] = lp[1] = float("-inf")
            if step < 2:
                lp[2] = float("-inf")
            nxt = int(lp.argmax())
            seq.append(nxt)
            if nxt == 2:
                break
        assert hyp == seq[1:], (hyp, seq[1:])
        print("OK beam_search(nb=1) == greedy naïf")

        # beam 4 : le meilleur score normalisé >= celui du greedy
        hyps4 = beam_search(lambda dd, _sel: last_logprobs(m.generator, e0.expand(dd.size(0), -1, -1),
                                                     a0.expand(dd.size(0), -1), dd), 1, 4, 12)[0]
        assert len(hyps4) == 4 and hyps4[0][0] >= hyps4[-1][0]
        print("OK beam_search(nb=4)")

        # K=1 : RAG-Token == RAG-Sequence ; Thorough == Fast
        i1, a1 = inp[::K], attn[::K]
        d1 = torch.zeros(2, 1)
        tok = rag_token_decode(m.generator, i1, a1, d1, max_new_tokens=12)
        sq_t = rag_sequence_decode(m.generator, i1, a1, d1, max_new_tokens=12, thorough=True)
        sq_f = rag_sequence_decode(m.generator, i1, a1, d1, max_new_tokens=12, thorough=False)
        assert tok == sq_t == sq_f, (tok, sq_t, sq_f)
        print("OK K=1 : RAG-Token == RAG-Seq thorough == fast")

        # score_candidates == logsumexp manuel
        cands = [[0, 5, 6, 2], [0, 7, 2]]
        sc = score_candidates(m.generator, enc.view(2, K, *enc.shape[1:])[0], attn.view(2, K, -1)[0], dlp[0], cands)
        man = []
        for c in cands:
            lab = torch.tensor([c])
            lls = []
            for k in range(K):
                lp = m.generator(input_ids=inp[k:k + 1], attention_mask=attn[k:k + 1],
                                 decoder_input_ids=shift_right(lab)).logits.log_softmax(-1)[0]
                lls.append(lp[torch.arange(1, len(c)), lab[0, 1:]].sum())
            man.append(torch.logsumexp(torch.stack(lls) + dlp[0], 0))
        assert torch.allclose(sc, torch.stack(man), atol=1e-4), (sc, man)
        print("OK score_candidates (Thorough) == calcul manuel")

        # K>1 : les deux décodeurs tournent, avec beam ; cache KV == calcul complet
        import warnings
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="cache KV indisponible")  # le repli ferait échouer le test
            for nb in (1, 3):
                a = rag_token_decode(m.generator, inp, attn, dlp, num_beams=nb, max_new_tokens=10, use_cache=True)
                b = rag_token_decode(m.generator, inp, attn, dlp, num_beams=nb, max_new_tokens=10, use_cache=False)
                assert a == b, (nb, a, b)
                for th in (True, False):
                    a = rag_sequence_decode(m.generator, inp, attn, dlp, num_beams=nb, max_new_tokens=10,
                                            thorough=th, use_cache=True)
                    b = rag_sequence_decode(m.generator, inp, attn, dlp, num_beams=nb, max_new_tokens=10,
                                            thorough=th, use_cache=False)
                    assert a == b, (nb, th, a, b)
        print("OK décodages K>1 avec beam ; cache KV identique au calcul complet")

    # 5) tête de classification FEVER (annexe E) : perte == marginalisation manuelle, save/load
    import tempfile as _tf
    m.eval()
    m.init_cls_head(3)
    with torch.no_grad():
        ret = m.retrieve(qs, K)
        lp = m.cls_logprobs(qs, ret)
        assert lp.shape == (2, K, 3)
        dlp = F.log_softmax(ret.doc_scores, -1)
        manual = -torch.stack([torch.logsumexp(lp[i, :, y] + dlp[i], 0) for i, y in enumerate([0, 2])]).mean()
        nll, _, _ = m.loss_cls(qs, [0, 2], K, train_retriever=False)
        assert torch.allclose(nll, manual, atol=1e-5), (nll, manual)
        d2 = _tf.mkdtemp()
        m.save(d2)
        before = lp.clone()
        m.cls_head = None
        m.load_cls_head(f"{d2}/cls_head.pt")
        m.eval()
        assert torch.allclose(m.cls_logprobs(qs, ret), before, atol=1e-6)
    m.cls_head = None
    print("OK tête de classification (annexe E) : perte marginale et sauvegarde/rechargement")


def run(cmd):
    print("\n$", " ".join(cmd))
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    print(r.stdout[-3000:])
    if r.returncode:
        print(r.stderr[-5000:])
        raise SystemExit(f"échec : {' '.join(cmd)}")
    return r.stdout


def end_to_end(d):
    for mode in ("sequence", "token"):
        out = f"{d}/runs/nq_{mode}"
        run([sys.executable, "scripts/train.py", "--task", "nq", "--mode", mode, "--data_dir", f"{d}/data",
             "--out_dir", out, "--n_docs", "3", "--batch_size", "8", "--grad_accum", "1", "--lr", "1e-3",
             "--warmup_steps", "20", "--max_grad_norm", "1.0", "--epochs", "40", "--eval_every", "100",
             "--log_every", "50", "--eval_batch_size", "8"] + model_args(d))
        hist = json.load(open(f"{out}/dev_history.json"))
        losses = [float(l.split("| nll ")[1].split()[0]) for l in open(f"{out}/train.log") if "| nll " in l]
        print(f"{mode} : nll {losses[0]:.2f} -> {losses[-1]:.2f} ; EM dev {hist[0]['em']:.1f} -> "
              f"{max(h['em'] for h in hist):.1f}")
        # Un mini-BART aléatoire apprend lentement (cf. README) : on vérifie la descente de la loss,
        # la justesse des calculs étant vérifiée exactement par les tests unitaires.
        assert losses[-1] < 0.5 * losses[0], "la loss ne descend pas"
        assert os.path.isdir(f"{out}/best/generator") and os.path.isdir(f"{out}/best/question_encoder")
        run([sys.executable, "scripts/evaluate.py", "--task", "nq", "--mode", mode, "--data_dir", f"{d}/data",
             "--init", f"{out}/best", "--n_docs", "5"] + model_args(d))
    run([sys.executable, "scripts/evaluate.py", "--task", "nq", "--data_dir", f"{d}/data", "--recall_at", "1,5,10",
         "--init", f"{d}/runs/nq_sequence/best"] + model_args(d))

    # Chemins génération (beam + fast) et classification (FEVER), sans entraînement.
    rows = [json.loads(l) for l in open(f"{d}/data/nq/test.jsonl")][:6]
    for split in ("train", "dev", "test"):
        write_jsonl([dict(r, answers=[r["input"]]) for r in rows], f"{d}/data/msmarco/{split}.jsonl")
    labs = ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"]
    write_jsonl([dict(r, answers=[labs[i % 3]]) for i, r in enumerate(rows)], f"{d}/data/fever3/test.jsonl")
    for mode in ("sequence", "token"):
        run([sys.executable, "scripts/evaluate.py", "--task", "msmarco", "--mode", mode, "--data_dir", f"{d}/data",
             "--n_docs", "3", "--num_beams", "2", "--max_new_tokens", "12", "--out", f"{d}/eval_msm"] + model_args(d))
    base = [a for a in model_args(d)]
    run([sys.executable, "scripts/train.py", "--task", "msmarco", "--mode", "sequence", "--retriever", "none",
         "--data_dir", f"{d}/data", "--out_dir", f"{d}/runs/bart", "--train_limit", "16", "--epochs", "2",
         "--grad_accum", "1", "--warmup_steps", "1", "--eval_max", "4"] + base)
    run([sys.executable, "scripts/evaluate.py", "--task", "fever3", "--data_dir", f"{d}/data", "--n_docs", "3",
         "--out", f"{d}/eval_fever"] + model_args(d))

    # FEVER avec la tête de classification (annexe E) : entraînement puis évaluation depuis --init
    allrows = [json.loads(l) for l in open(f"{d}/data/nq/train.jsonl")]
    fv = []
    for i, r in enumerate(allrows):
        lab = labs[i % 3]
        fv.append({"id": f"f{i}", "input": r["input"], "targets": [lab.lower()], "answers": [lab]})
    for split in ("train", "dev"):
        write_jsonl(fv, f"{d}/data/fever3/{split}.jsonl")
    import rag.data as _rd
    for r in fv:
        r["targets"] = [_rd.FEVER_VERBALIZER[r["answers"][0]]]
    write_jsonl(fv, f"{d}/data/fever3/train.jsonl")
    write_jsonl(fv[:12], f"{d}/data/fever3/dev.jsonl")
    out = f"{d}/runs/fever_head"
    run([sys.executable, "scripts/train.py", "--task", "fever3", "--mode", "sequence", "--data_dir", f"{d}/data",
         "--out_dir", out, "--n_docs", "3", "--batch_size", "8", "--grad_accum", "1", "--lr", "1e-3",
         "--warmup_steps", "5", "--max_grad_norm", "1.0", "--epochs", "15", "--eval_every", "25",
         "--log_every", "25"] + model_args(d))
    assert os.path.exists(f"{out}/best/cls_head.pt"), "tête non sauvegardée"
    losses = [float(l.split("| nll ")[1].split()[0]) for l in open(f"{out}/train.log") if "| nll " in l]
    hist = json.load(open(f"{out}/dev_history.json"))
    print(f"FEVER tête : nll {losses[0]:.2f} -> {losses[-1]:.2f} ; acc dev {hist[0]['acc']:.0f} -> {max(h['acc'] for h in hist):.0f}")
    assert losses[-1] < losses[0], "la perte de classification ne descend pas"
    run([sys.executable, "scripts/evaluate.py", "--task", "fever3", "--data_dir", f"{d}/data", "--n_docs", "3",
         "--init", f"{out}/best", "--out", f"{d}/eval_fever_head"] + model_args(d))


def bm25_test(d):
    """Retriever BM25 précalculé (Table 6) : correspondance id DPR -> ligne, lecture d'un run TREC
    (format Anserini), fichiers .bm25.npz, puis entraînement + évaluation avec --retriever bm25."""
    import argparse
    import math
    from collections import Counter

    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import bm25_precompute as bp

    id2row = bp.dpr_id_to_row(f"{d}/wiki/train-*.parquet")
    import pyarrow.parquet as pq
    ids = []
    for f in sorted(__import__("glob").glob(f"{d}/wiki/train-*.parquet")):
        ids += [int(x) for x in pq.read_table(f, columns=["id"]).column("id").to_pylist()]
    assert all(id2row[i] == r for r, i in enumerate(ids))
    titles, texts = [], []
    for f in sorted(__import__("glob").glob(f"{d}/wiki/train-*.parquet")):
        t = pq.read_table(f, columns=["title", "text"])
        titles += t.column("title").to_pylist(); texts += t.column("text").to_pylist()  # noqa: E702
    docs = [Counter((ti + " " + tx).lower().split()) for ti, tx in zip(titles, texts)]
    df = Counter(w for c in docs for w in c)
    N = len(docs)

    def bm25(q, c):
        return sum(math.log(1 + (N - df[w] + .5) / (df[w] + .5)) * c[w] * 1.9 / (c[w] + .9)
                   for w in set(q.lower().split()) if w in c)

    K = 6
    for split in ("train", "dev", "test"):
        exs = [json.loads(l) for l in open(f"{d}/data/nq/{split}.jsonl")]
        uniq = list(dict.fromkeys(e["input"] for e in exs))
        run_path = f"{d}/run_{split}.txt"
        with open(run_path, "w") as f:
            for qi, q in enumerate(uniq):
                sc = sorted(((bm25(q, c), r) for r, c in enumerate(docs)), reverse=True)[:K + 2]
                # 1er résultat : passage absent du Parquet (cas des 20 passages en plus dans Lucene) -> ignoré
                f.write(f"{qi} Q0 999999 1 99.0 Anserini\n")
                for rank, (s, r) in enumerate(sc):
                    f.write(f"{qi} Q0 {ids[r]} {rank + 2} {s:.4f} Anserini\n")
        rows, scores, missing, short = bp.parse_run(run_path, len(uniq), K, id2row)
        assert missing == len(uniq) and short == 0 and (rows >= 0).all()
        np.savez_compressed(f"{d}/data/nq/{split}.bm25.npz", inputs=np.array(uniq, dtype=object),
                            rows=rows, scores=scores)
    # parse_run : complétion des listes trop courtes
    with open(f"{d}/short.txt", "w") as f:
        f.write(f"0 Q0 {ids[3]} 1 7.5 Anserini\n")
    rows, scores, _, short = bp.parse_run(f"{d}/short.txt", 2, 3, id2row)
    assert short == 2 and list(rows[0]) == [3, 3, 3] and list(rows[1]) == [0, 0, 0] and scores[0, 1] < 7.5

    from rag.retriever import PrecomputedBM25
    r = PrecomputedBM25(f"{d}/data", "nq")
    q0 = json.loads(open(f"{d}/data/nq/test.jsonl").readline())
    s, rr = r.search_text([q0["input"]], 4)
    cap = q0["answers"][0]
    assert s.shape == (1, 4) and (np.diff(s[0]) <= 0).all()
    assert any(f" is {cap} ." in texts[i] for i in rr[0]), "BM25 ne trouve pas le bon passage"
    print("OK BM25 précalculé : id DPR -> ligne, run TREC, .bm25.npz, recherche")

    base = [a for a in model_args(d)]
    out = f"{d}/runs/nq_bm25"
    run([sys.executable, "scripts/train.py", "--task", "nq", "--mode", "sequence", "--retriever", "bm25",
         "--data_dir", f"{d}/data", "--out_dir", out, "--n_docs", "3",
         "--grad_accum", "1", "--warmup_steps", "5", "--epochs", "3", "--eval_max", "8",
         "--log_every", "5"] + base)
    for mode in ("sequence", "token"):
        run([sys.executable, "scripts/evaluate.py", "--task", "nq", "--mode", mode, "--retriever", "bm25",
             "--data_dir", f"{d}/data", "--init", f"{out}/best",
             "--n_docs", "5"] + base)
    run([sys.executable, "scripts/evaluate.py", "--task", "nq", "--retriever", "bm25", "--data_dir", f"{d}/data",
         "--init", f"{out}/best", "--recall_at", "1,5"] + base)


if __name__ == "__main__":
    d = tempfile.mkdtemp(prefix="rag_smoke_")
    titles, texts, emb = make_assets(d)
    unit_tests(d, titles, texts, emb)
    end_to_end(d)
    bm25_test(d)
    print("\nTOUS LES TESTS SONT PASSÉS")
