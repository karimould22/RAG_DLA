"""À lancer en premier sur le cluster : vérifie l'environnement réel et mesure les temps.

  python check_setup.py --bf16                  # tout
  python check_setup.py --bf16 --skip_timing    # seulement retrieval

1. Charge passages + index + modèles, affiche les passages trouvés pour 3 questions.
2. Recall@20 / @100 du retriever DPR de départ sur 500 questions test NQ. Repère : l'article DPR
   donne ~78 % @20 et ~85 % @100 sur NQ test (index exact). Bien en dessous -> problème
   d'alignement, de format d'encodage ou d'efSearch.
3. Mesure le temps d'un pas d'entraînement (batch 8, K=5) et la mémoire GPU, pour RAG-Seq et
   RAG-Token, puis extrapole la durée d'une époque NQ.
"""
import os as _os, sys as _sys  # racine du dépôt dans le path (import du paquet rag)
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import argparse
import time

import rag.common  # noqa: F401
import torch

from rag.build import add_model_args, autocast, build_model
from rag.data import load_split
from rag.metrics import has_answer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--n_recall", type=int, default=500)
    p.add_argument("--skip_timing", action="store_true")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--n_docs", type=int, default=5)
    add_model_args(p)
    args = p.parse_args()

    t0 = time.time()
    m = build_model(args)
    print(f"Chargement total : {time.time() - t0:.0f}s")
    m.eval()

    qs = ["who got the first nobel prize in physics", "when was the eiffel tower built",
          "who wrote the divine comedy"]
    with torch.no_grad(), autocast(args):
        r = m.retrieve(qs, 3)
    for q, ts, xs, sc in zip(qs, r.titles, r.texts, r.doc_scores.tolist()):
        print(f"\nQ: {q}")
        for t, x, s in zip(ts, xs, sc):
            print(f"  [{s:.1f}] {t} :: {x[:120]}")

    try:
        test = load_split(args.data_dir, "nq", "test", args.n_recall)
    except FileNotFoundError:
        test = None
        print("\n(data/nq/test.jsonl absent : lancer prepare_data.py --tasks nq pour le recall)")
    if test:
        hits20 = hits100 = 0
        t0 = time.time()
        for i in range(0, len(test), 32):
            b = test[i:i + 32]
            with torch.no_grad(), autocast(args):
                q_emb = m.encode_questions([e["input"] for e in b]).float().cpu().numpy()
            _, ids = m.index.search(q_emb, min(100, m.index.index.ntotal // 2))
            for e, row in zip(b, ids):
                _, texts = m.store.get(row.tolist())
                h = [has_answer(x, e["answers"]) for x in texts]
                hits20 += any(h[:20])
                hits100 += any(h)
        n = len(test)
        print(f"\nRecall NQ test (n={n}) : @20 = {100 * hits20 / n:.1f} %, @100 = {100 * hits100 / n:.1f} % "
              f"({(time.time() - t0) / n * 1000:.0f} ms/question)")

    if args.skip_timing:
        return
    if "cuda" not in args.device:
        print("\nPas de GPU : mesure du temps par pas ignorée.")
        return
    print("\nMesure du temps par pas d'entraînement (1-2 min)...", flush=True)
    qs = ["who got the first nobel prize in physics"] * args.batch_size
    ys = ["Wilhelm Conrad Röntgen"] * args.batch_size
    params = [p_ for p_ in list(m.generator.parameters()) + list(m.q_encoder.parameters()) if p_.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-6, fused=True)
    torch.manual_seed(0)
    m.generator.train()
    m.q_encoder.train()
    for mode in ("sequence", "token"):
        torch.cuda.reset_peak_memory_stats()
        times = []
        for step in range(12):
            torch.cuda.synchronize()
            t = time.time()
            with autocast(args):
                loss, _, ret = m.loss(qs, ys, k=args.n_docs, mode=mode)
            loss.backward()
            g_gen = torch.nn.utils.clip_grad_norm_(list(m.generator.parameters()), 1e9)
            g_q = torch.nn.utils.clip_grad_norm_(list(m.q_encoder.parameters()), 1e9)
            print(f"  {mode} pas {step:2d} : loss {loss.item():9.4f} | |grad| BART {g_gen.item():.3e} "
                  f"| |grad| BERT_q {g_q.item():.3e} | scores docs {ret.doc_scores[0].tolist()}", flush=True)
            if not (torch.isfinite(loss) and torch.isfinite(g_gen) and torch.isfinite(g_q)):
                print("  -> valeur non finie : arrêt (envoyer ces lignes).")
                return
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            if step >= 2:
                times.append(time.time() - t)
        per = sum(times) / len(times)
        nq_pairs = 79168 * 1.0  # ~1 paire par question (plus si plusieurs réponses)
        print(f"\nRAG-{mode} : {per:.2f}s / micro-batch de {args.batch_size} (K={args.n_docs}), "
              f"mémoire max {torch.cuda.max_memory_allocated() / 2**30:.1f} Go "
              f"-> ~{nq_pairs / args.batch_size * per / 3600:.1f} h / époque NQ")


if __name__ == "__main__":
    main()
