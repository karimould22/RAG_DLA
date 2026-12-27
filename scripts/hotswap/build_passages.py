"""Hot-swap (§4.5) — étape 1 : découper le Wikipédia de décembre 2016 (dump DrQA, docs.db) en passages
disjoints de 100 mots, comme DPR l'a fait pour l'index de 2018. Sortie au même format que wiki_dpr :
fichiers Parquet avec les colonnes id / text / title.

  python scripts/hotswap/build_passages.py --db ~/hotswap/data/wikipedia/docs.db --out_dir ~/hotswap/psgs_w100_2016
"""
import argparse
import json
import os
import sqlite3
import time

import pyarrow as pa
import pyarrow.parquet as pq


def split_article(title, text, n_words=100):
    """Retire la première ligne si c'est le titre (format DrQA), puis découpe en blocs disjoints de n mots."""
    lines = text.split("\n")
    if lines and lines[0].strip() == title.strip():
        lines = lines[1:]
    words = " ".join(lines).split()
    return [" ".join(words[i:i + n_words]) for i in range(0, len(words), n_words)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--db", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--words", type=int, default=100)
    p.add_argument("--shard_rows", type=int, default=int(os.environ.get("HS_SHARD_ROWS", 1_000_000)))
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    done = os.path.join(a.out_dir, "_DONE.json")
    if os.path.exists(done):
        print(f"déjà fait : {open(done).read()}", flush=True)
        return
    con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    n_art = con.execute("select count(*) from documents").fetchone()[0]
    print(f"{n_art:,} articles dans {a.db}", flush=True)
    t0, shard, next_id, n_seen, n_empty = time.time(), 0, 1, 0, 0
    buf = {"id": [], "text": [], "title": []}

    def flush():
        nonlocal shard
        if not buf["id"]:
            return
        tmp = os.path.join(a.out_dir, f".train-{shard:05d}.parquet.tmp")
        pq.write_table(pa.table(buf), tmp)
        os.replace(tmp, os.path.join(a.out_dir, f"train-{shard:05d}.parquet"))
        shard += 1
        for v in buf.values():
            v.clear()

    for title, text in con.execute("select id, text from documents order by rowid"):
        n_seen += 1
        chunks = split_article(title, text or "", a.words)
        if not chunks:
            n_empty += 1
        for c in chunks:
            buf["id"].append(str(next_id))
            buf["text"].append(c)
            buf["title"].append(title)
            next_id += 1
        if len(buf["id"]) >= a.shard_rows:
            flush()
            el = time.time() - t0
            print(f"  {n_seen:,}/{n_art:,} articles -> {next_id - 1:,} passages ({el / 60:.0f} min, "
                  f"reste ~{el / n_seen * (n_art - n_seen) / 60:.0f} min)", flush=True)
    flush()
    info = {"articles": n_seen, "articles_vides": n_empty, "passages": next_id - 1, "fichiers": shard,
            "minutes": round((time.time() - t0) / 60, 1)}
    json.dump(info, open(done, "w"))
    print(f"TERMINÉ : {info}", flush=True)


if __name__ == "__main__":
    main()
