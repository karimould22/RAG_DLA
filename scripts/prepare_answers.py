"""Prétraitement des cibles qui demande le retriever (annexe D) :

- TriviaQA : on retire les réponses candidates (alias) absentes des top-1000 passages de la question.
- CuratedTrec : la cible est la chaîne qui matche le plus souvent la regex dans les top-1000 passages ;
  à défaut, on garde les chaînes énumérées depuis la regex (déjà écrites par prepare_data.py).

  python prepare_answers.py --task tqa --splits train dev
  python prepare_answers.py --task ct  --splits train dev

Utilise le retriever DPR de départ (non fine-tuné), comme le papier. Long (~1000 passages/question).
"""
import os as _os, sys as _sys  # racine du dépôt dans le path (import du paquet rag)
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import argparse
import collections
import os
import re
import time

import rag.common  # noqa: F401
import torch

from rag.common import INDEX_COMPRESSED, INDEX_EXACT, PASSAGES_GLOB, QUESTION_ENCODER, chunks, get_logger
from rag.data import load_split, write_jsonl
import string
import unicodedata

# Même normalisation que rag.metrics.normalize_answer (vérifié identique), ~4x plus rapide :
# ici on normalise 1000 passages par question.
_PUNCT = str.maketrans("", "", string.punctuation)
_ART = re.compile(r"\b(a|an|the)\b")


def normalize_answer(s):
    s = unicodedata.normalize("NFD", s).lower().translate(_PUNCT)
    return " ".join(_ART.sub(" ", s).split())
from rag.retriever import DenseIndex, PassageStore

log = get_logger()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["tqa", "ct"], required=True)
    p.add_argument("--splits", nargs="+", default=["train", "dev"])
    p.add_argument("--data_dir", default="data")
    p.add_argument("--k", type=int, default=1000)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--index", default="exact",
                   help="'exact' (HNSW, lent pour k=1000), 'compressed' (IVF-PQ, ~10x plus rapide) ou un chemin")
    p.add_argument("--nprobe", type=int, default=64)
    p.add_argument("--passages", default=PASSAGES_GLOB)
    p.add_argument("--question_encoder", default=QUESTION_ENCODER)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    from transformers import AutoTokenizer, DPRQuestionEncoder

    # Log dans son propre fichier (sinon, dans un notebook, il s'ajoute au log du run précédent).
    get_logger(log_file=os.path.join(args.data_dir, args.task, "prepare_answers.log"))

    tok = AutoTokenizer.from_pretrained(args.question_encoder)
    qenc = DPRQuestionEncoder.from_pretrained(args.question_encoder, dtype=torch.float32).to(args.device).eval()
    # Même cache que train/evaluate : dans un notebook, l'index déjà chargé est réutilisé (pas de 2e copie en RAM).
    from rag.build import _cached

    store = _cached(("passages", args.passages), lambda: PassageStore.from_parquet(args.passages))
    path = {"exact": INDEX_EXACT, "compressed": INDEX_COMPRESSED}.get(args.index, args.index)
    index = _cached(("index", path, 128, args.nprobe), lambda: DenseIndex.load(path, nprobe=args.nprobe))

    for split in args.splits:
        rows = load_split(args.data_dir, args.task, split)
        changed = empty = 0
        t0 = time.time()
        for bi, batch in enumerate(chunks(rows, args.batch_size)):
            with torch.no_grad():
                enc = tok([r["input"] for r in batch], padding=True, truncation=True, max_length=128,
                          return_tensors="pt").to(args.device)
                q = qenc(**enc).pooler_output.float().cpu().numpy()
            _, ids = index.search(q, args.k)
            for r, row_ids in zip(batch, ids):
                _, texts = store.get(row_ids.tolist())
                if args.task == "tqa":
                    norm = " " + " ".join(normalize_answer(t) for t in texts) + " "
                    # value puis alias, dédoublonnés après normalisation : on garde la forme avec
                    # majuscules plutôt que l'alias « normalized » tout en minuscules.
                    cands, seen = [], set()
                    for a in r["answers"]:
                        na = normalize_answer(a)
                        if na and na not in seen:
                            seen.add(na)
                            cands.append(a)
                    kept = [a for a in cands if normalize_answer(a) and f" {normalize_answer(a)} " in norm]
                    r["targets"] = kept or r["targets"][:1]
                    changed += int(bool(kept))
                    empty += int(not kept)
                else:
                    counts = collections.Counter()
                    for pat in r["answers"]:
                        try:
                            rx = re.compile(pat, flags=re.IGNORECASE | re.UNICODE)
                        except re.error:
                            continue
                        for t in texts:
                            for m in rx.finditer(t):
                                s = m.group(0).strip()
                                if s:
                                    counts[s] += 1
                    if counts:
                        r["targets"] = [counts.most_common(1)[0][0]]
                        changed += 1
                    else:
                        empty += 1
            if (bi + 1) % 50 == 0:
                done = min((bi + 1) * args.batch_size, len(rows))
                el = time.time() - t0
                log.info(f"{split}: {done}/{len(rows)} (reste ~{(len(rows) - done) * el / done / 60:.0f} min)")
        write_jsonl(rows, os.path.join(args.data_dir, args.task, f"{split}.jsonl"))
        log.info(f"{args.task}/{split} : {changed} cibles issues des passages, {empty} en repli")


if __name__ == "__main__":
    main()
