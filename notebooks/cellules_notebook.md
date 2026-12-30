# Cellules utilisées dans le notebook du cluster

Le notebook est lancé depuis la racine du dépôt. Les scripts sont exécutés avec `%run` dans le même
noyau : passages et index FAISS restent en mémoire d'un run à l'autre (`rag.build._CACHE`).

## Table 2 : FEVER avec la tête de l'annexe E, puis tests Jeopardy / MS-MARCO

```python
import os, sys
sys.path.insert(0, os.getcwd())
import rag.nb as nb

for t in ["fever3", "fever2"]:
    nb.safe(nb.train_like, f"runs/m_{t}", f"runs/m_{t}_head", fever_verbalizer=False, epochs=2)
    nb.safe(lambda: nb.evaluate(f"runs/m_{t}_head/best", t, "sequence", "test", nb.load_args(f"runs/m_{t}_head")))

for t in ["jeopardy", "msmarco"]:
    for kind, mode in [("seq", "sequence"), ("tok", "token"), ("bart", "sequence")]:
        nb.safe(lambda: nb.evaluate(nb.find_run(t, kind) + "/best", t, mode, "test",
                                    nb.load_args(nb.find_run(t, kind))))
```

## Table 6 (dev)

```python
nb.main_dev()          # RAG-Token / RAG-Sequence : modèles principaux évalués sur le dev
nb.table6("frozen")    # retriever figé, mêmes hyperparamètres que les runs principaux
nb.table6("bm25")      # BM25 (après scripts/bm25_precompute.py)
```

Une erreur dans une étape est affichée sans arrêter la cellule ; relancer une cellule saute ce qui est
déjà fait et reprend un entraînement interrompu depuis `last/`.
