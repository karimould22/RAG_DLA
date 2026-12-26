"""Précalcul BM25 (ablation « BM25 » de la Table 6) pour toutes les questions des tâches.

BM25 est fixe (pas d'entraînement) : on calcule une fois pour toutes les top-K passages de chaque
question avec Anserini (Java, index Lucene `wikipedia-dpr-100w`), dans un processus séparé du
notebook. L'entraînement lit ensuite ces résultats (--retriever bm25), sans Java.

Sortie : data/<task>/<split>.bm25.npz avec
  inputs : les questions (pour vérifier l'alignement)
  rows   : [N, K] lignes des passages dans nos fichiers Parquet (= ids FAISS)
  scores : [N, K] scores BM25 (servent de logits pour p(z|x), §4.5 du papier)

  export JAVA_HOME=...  (Java 21)
  python bm25_precompute.py --tasks nq tqa wq ct msmarco jeopardy fever3 fever2 --threads 8
"""
import os as _os, sys as _sys  # racine du dépôt dans le path (import du paquet rag)
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import argparse
import glob
import os
import subprocess
import tempfile
import time

import numpy as np

from rag.common import PASSAGES_GLOB
from rag.data import read_jsonl

ANSERINI = os.path.expanduser("~/bm25/anserini-0.36.1-fatjar.jar")
INDEX = os.path.expanduser("~/bm25/indexes/lucene-index.wikipedia-dpr-100w-slim.20210120.d1b9e6")


def dpr_id_to_row(pattern=PASSAGES_GLOB):
    """Tableau : identifiant DPR -> ligne dans la concaténation (triée) des fichiers Parquet, -1 si absent."""
    import pyarrow.parquet as pq

    ids = []
    for f in sorted(glob.glob(pattern)):
        ids.append(np.asarray(pq.read_table(f, columns=["id"]).column("id").to_pylist(), dtype=np.int64))
    ids = np.concatenate(ids)
    m = np.full(int(ids.max()) + 1, -1, dtype=np.int64)
    m[ids] = np.arange(len(ids), dtype=np.int64)
    print(f"Correspondance id DPR -> ligne : {len(ids):,} passages (id max {ids.max():,})", flush=True)
    return m


def clean(q):
    return " ".join(q.replace("\t", " ").replace("\n", " ").split()) or "empty"


def parse_run(path, n, k, id2row):
    """Fichier TREC (qid Q0 docid rang score tag) -> rows/scores [n, k] (passages absents ignorés)."""
    rows = np.full((n, k), -1, dtype=np.int64)
    scores = np.full((n, k), -1e4, dtype=np.float32)
    fill = np.zeros(n, dtype=np.int64)
    missing = 0
    with open(path) as f:
        for line in f:
            qid, _, docid, _, score, _ = line.split()
            q = int(qid)
            if fill[q] >= k:
                continue
            d = int(docid)
            r = id2row[d] if d < len(id2row) else -1
            if r < 0:
                missing += 1
                continue
            rows[q, fill[q]] = r
            scores[q, fill[q]] = float(score)
            fill[q] += 1
    short = int((fill < k).sum())
    if short:
        # questions avec moins de k résultats (requête très courte) : on complète avec le 1er passage
        for q in np.nonzero(fill < k)[0]:
            if fill[q] == 0:
                rows[q, :] = 0
                continue
            rows[q, fill[q]:] = rows[q, 0]
            scores[q, fill[q]:] = scores[q, :fill[q]].min() - 10.0
    return rows, scores, missing, short


def run_task_split(task, split, args, id2row):
    src = os.path.join(args.data_dir, task, f"{split}.jsonl")
    out = os.path.join(args.data_dir, task, f"{split}.bm25.npz")
    if not os.path.exists(src):
        return
    if os.path.exists(out) and not args.overwrite:
        print(f"{task}/{split} : déjà fait", flush=True)
        return
    exs = read_jsonl(src)
    inputs = [e["input"] for e in exs]
    # dédoublonnage des questions (FEVER-2 ⊂ FEVER-3, paires répétées...) : une requête par question unique
    uniq = list(dict.fromkeys(inputs))
    print(f"{task}/{split} : {len(uniq):,} requêtes BM25...", flush=True)
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        topics = os.path.join(tmp, "topics.tsv")
        run = os.path.join(tmp, "run.txt")
        with open(topics, "w") as f:
            for i, q in enumerate(uniq):
                f.write(f"{i}\t{clean(q)}\n")
        cmd = ["java", f"-Xmx{args.xmx}", "-cp", args.anserini, "io.anserini.search.SearchCollection",
               "-index", args.index, "-topics", topics, "-topicReader", "TsvInt", "-output", run,
               "-bm25", "-hits", str(args.k + 10), "-threads", str(args.threads)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not os.path.exists(run):
            raise RuntimeError(f"Anserini a échoué pour {task}/{split} :\n{res.stderr[-2000:]}")
        rows_u, scores_u, missing, short = parse_run(run, len(uniq), args.k, id2row)
    np.savez_compressed(out, inputs=np.array(uniq, dtype=object), rows=rows_u, scores=scores_u)
    print(f"{task}/{split} : {len(inputs):,} questions ({len(uniq):,} uniques) en {time.time() - t0:.0f}s"
          f" ; passages hors Parquet ignorés : {missing} ; questions < {args.k} résultats : {short}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--splits", nargs="+", default=["train", "dev", "test"])
    p.add_argument("--data_dir", default="data")
    p.add_argument("--k", type=int, default=50)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--xmx", default="16g")
    p.add_argument("--anserini", default=ANSERINI)
    p.add_argument("--index", default=INDEX)
    p.add_argument("--passages", default=PASSAGES_GLOB)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    for path, what in ((args.anserini, "fatjar Anserini"), (args.index, "index Lucene")):
        if not os.path.exists(path):
            raise SystemExit(f"{what} introuvable : {path} (voir --anserini / --index)")
    if subprocess.run(["java", "-version"], capture_output=True).returncode != 0:
        raise SystemExit("java introuvable : faire d'abord export JAVA_HOME=... et PATH=$JAVA_HOME/bin:$PATH")
    t0 = time.time()
    id2row = dpr_id_to_row(args.passages)
    for task in args.tasks:
        for split in args.splits:
            run_task_split(task, split, args, id2row)
    print(f"TERMINÉ en {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
