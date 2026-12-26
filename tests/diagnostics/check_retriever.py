"""Vérifie qu'un trio (encodeur de questions, encodeur de passages, index FAISS) est cohérent
avant de lancer un long entraînement avec lui. Lève une erreur (qui arrête la cellule du notebook
et annule les cellules suivantes) si ce n'est pas le cas.

1. Recall@20 sur NQ test (questions encodées + index) : doit dépasser --min_recall.
   Repères (article DPR, NQ test) : single-nq ~78 %, multiset ~79 %.
2. Scores FAISS (index) contre scores recalculés avec l'encodeur de passages : l'écart moyen doit
   rester petit (quantification SQ8). Un grand écart = l'encodeur de passages ne correspond pas à l'index.

  python check_retriever.py --question_encoder facebook/dpr-question_encoder-multiset-base \
      --ctx_encoder facebook/dpr-ctx_encoder-multiset-base --index <multiset.faiss> --bf16
"""
import os as _os, sys as _sys  # racine du dépôt dans le path (import du paquet rag)
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import argparse

import rag.common  # noqa: F401
import numpy as np
import torch

from rag.build import add_model_args, build_model
from rag.data import load_split
from rag.metrics import has_answer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--min_recall", type=float, default=70.0)
    p.add_argument("--max_score_gap", type=float, default=2.0)
    add_model_args(p)
    args = p.parse_args()
    m = build_model(args)
    m.eval()
    test = load_split(args.data_dir, "nq", "test", args.n)

    hits = 0
    gaps = []
    for i in range(0, len(test), 32):
        b = test[i:i + 32]
        qs = [e["input"] for e in b]
        with torch.no_grad():
            q = m.encode_questions(qs).float().cpu().numpy()
        faiss_scores, ids = m.index.search(q, 20)
        for e, row in zip(b, ids):
            _, texts = m.store.get(row.tolist())
            hits += any(has_answer(x, e["answers"]) for x in texts)
        if i == 0:
            titles, texts = m._fetch(ids[:, :5])
            flat_t = [t for r in titles for t in r]
            flat_x = [x for r in texts for x in r]
            with torch.no_grad():
                d = m.encode_passages(flat_t, flat_x).view(len(b), 5, -1).float().cpu().numpy()
            exact = np.einsum("bkd,bd->bk", d, q)
            gaps = np.abs(exact - faiss_scores[:, :5])
    recall = 100 * hits / len(test)
    gap = float(np.mean(gaps))
    print(f"\nRecall@20 NQ test (n={len(test)}) : {recall:.1f} %")
    print(f"Écart moyen score FAISS / score recalculé (encodeur de passages) : {gap:.3f}")
    if recall < args.min_recall:
        raise RuntimeError(f"Recall {recall:.1f} % < {args.min_recall} % : encodeur de questions et index incohérents")
    if gap > args.max_score_gap:
        raise RuntimeError(f"Écart {gap:.2f} > {args.max_score_gap} : l'encodeur de passages ne correspond pas à l'index")
    print("OK : retriever cohérent")


if __name__ == "__main__":
    main()
