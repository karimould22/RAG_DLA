"""Mémoire non paramétrique : passages Wikipédia + index MIPS (FAISS) ou BM25.

L'index FAISS de wiki_dpr est aligné ligne à ligne avec la concaténation
(triée) des 28 fichiers Parquet : l'id FAISS `i` correspond à la ligne `i`
(et à l'id DPR `i + 1`).
"""
import glob
import time

import numpy as np

from .common import PASSAGES_GLOB, get_logger

log = get_logger()


class PassageStore:
    """Titres et textes des 21 015 300 passages, en mémoire (pyarrow).

    ~13 Go de RAM. On évite `datasets` pour ne pas créer de cache Arrow et pour
    un accès aléatoire rapide avec `take`.
    """

    def __init__(self, titles, texts):
        self.titles = titles  # pyarrow.ChunkedArray ou list
        self.texts = texts
        if not isinstance(texts, list):
            # ChunkedArray.take recopie tout le tableau (~100x plus lent) : on prend chunk par chunk.
            self._t_chunks = titles.chunks
            self._x_chunks = texts.chunks
            assert [len(c) for c in self._t_chunks] == [len(c) for c in self._x_chunks]
            self._offsets = np.cumsum([0] + [len(c) for c in self._x_chunks])

    @classmethod
    def from_parquet(cls, pattern=PASSAGES_GLOB):
        import pyarrow as pa
        import pyarrow.parquet as pq

        files = sorted(glob.glob(pattern))
        if not files:
            raise FileNotFoundError(f"Aucun fichier Parquet pour {pattern}")
        t0 = time.time()
        tables = [pq.read_table(f, columns=["title", "text"], memory_map=True) for f in files]
        table = pa.concat_tables(tables)
        log.info(f"Passages chargés : {table.num_rows:,} lignes depuis {len(files)} fichiers "
                 f"({time.time() - t0:.0f}s)")
        return cls(table.column("title"), table.column("text"))

    @classmethod
    def from_lists(cls, titles, texts):
        return cls(list(titles), list(texts))

    def __len__(self):
        return len(self.texts)

    def get(self, ids):
        """ids : séquence d'entiers -> (titres, textes) dans le même ordre."""
        ids = [int(i) for i in ids]
        if isinstance(self.texts, list):
            return [self.titles[i] for i in ids], [self.texts[i] for i in ids]
        import pyarrow as pa

        ids = np.asarray(ids, dtype=np.int64)
        if len(ids) and (ids.min() < 0 or ids.max() >= len(self)):
            raise IndexError("id de passage hors limites")
        ci = np.searchsorted(self._offsets, ids, side="right") - 1
        titles, texts = [None] * len(ids), [None] * len(ids)
        for c in np.unique(ci):
            pos = np.nonzero(ci == c)[0]
            local = pa.array(ids[pos] - self._offsets[c], type=pa.int64())
            ts = self._t_chunks[c].take(local).to_pylist()
            xs = self._x_chunks[c].take(local).to_pylist()
            for j, t, x in zip(pos, ts, xs):
                titles[j], texts[j] = t, x
        return titles, texts


class DenseIndex:
    """Index FAISS en produit scalaire (vecteurs DPR de dimension 768)."""

    def __init__(self, index, ef_search=128, nprobe=64):
        import faiss

        self.faiss = faiss
        self.index = index
        self.ef_search = ef_search
        self.hnsw = None
        inner = faiss.downcast_index(index)
        if hasattr(inner, "hnsw"):
            self.hnsw = inner.hnsw
            self.hnsw.efSearch = ef_search
        try:
            ivf = faiss.extract_index_ivf(index)
            ivf.nprobe = nprobe
            log.info(f"Index IVF : nprobe={nprobe}")
        except Exception:
            pass
        if index.metric_type != faiss.METRIC_INNER_PRODUCT:
            log.warning("L'index n'est pas en METRIC_INNER_PRODUCT : les scores renvoyés "
                        "ne sont pas des produits scalaires.")

    @classmethod
    def load(cls, path, ef_search=128, nprobe=64, num_threads=None):
        import faiss

        if num_threads:
            faiss.omp_set_num_threads(num_threads)
        t0 = time.time()
        index = faiss.read_index(path)
        log.info(f"Index FAISS chargé : {path} ({index.ntotal:,} vecteurs, d={index.d}, "
                 f"{time.time() - t0:.0f}s)")
        return cls(index, ef_search=ef_search, nprobe=nprobe)

    def search(self, q_emb, k):
        """q_emb : np.float32 [B, 768] -> (scores [B, k], ids [B, k])."""
        q = np.ascontiguousarray(q_emb, dtype=np.float32)
        if not np.isfinite(q).all():
            bad = int((~np.isfinite(q).all(1)).sum())
            raise FloatingPointError(
                f"{bad}/{len(q)} embeddings de requête contiennent NaN/inf : le question encoder "
                "a divergé (gradient non fini à un pas précédent ?).")
        if self.hnsw is not None:
            # HNSW renvoie au plus efSearch candidats de qualité : il faut efSearch >= k.
            self.hnsw.efSearch = max(self.ef_search, k)
        scores, ids = self.index.search(q, k)
        if (ids < 0).any() and self.hnsw is not None:
            self.hnsw.efSearch = max(4 * self.ef_search, 4 * k)
            scores, ids = self.index.search(q, k)
            self.hnsw.efSearch = max(self.ef_search, k)
        if (ids < 0).any():
            rows = np.nonzero((ids < 0).any(1))[0].tolist()
            raise RuntimeError(f"FAISS a renvoyé des ids -1 pour les requêtes {rows} (k={k}) ; "
                               f"normes des requêtes : {np.linalg.norm(q[rows], axis=1).round(2).tolist()}")
        return scores, ids


class PrecomputedBM25:
    """Retriever BM25 (ablation de la Table 6) : résultats précalculés par bm25_precompute.py
    (Anserini, index Lucene wikipedia-dpr-100w), lus depuis data/<task>/<split>.bm25.npz.
    Interface identique à un retriever : search_text(questions, k) -> (scores, lignes Parquet)."""

    def __init__(self, data_dir, task):
        import os

        files = sorted(glob.glob(os.path.join(data_dir, task, "*.bm25.npz")))
        if not files:
            raise FileNotFoundError(f"Aucun résultat BM25 précalculé dans {data_dir}/{task} "
                                    f"(lancer bm25_precompute.py --tasks {task})")
        self.table = {}
        for f in files:
            z = np.load(f, allow_pickle=True)
            for q, r, sc in zip(z["inputs"], z["rows"], z["scores"]):
                self.table[str(q)] = (r, sc)
        log.info(f"BM25 précalculé : {len(self.table):,} questions ({', '.join(os.path.basename(f) for f in files)})")

    def search_text(self, questions, k):
        missing = [q for q in questions if q not in self.table]
        if missing:
            raise KeyError(f"{len(missing)} questions sans résultat BM25, ex. : {missing[0]!r}")
        rows = np.stack([self.table[q][0][:k] for q in questions])
        scores = np.stack([self.table[q][1][:k] for q in questions]).astype(np.float32)
        if rows.shape[1] < k:
            raise ValueError(f"BM25 précalculé avec moins de {k} passages par question")
        return scores, rows
