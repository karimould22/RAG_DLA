"""Lance la Table 6 depuis le terminal, dans UN seul processus Python : les passages et l'index FAISS
restent en mémoire d'un entraînement à l'autre, comme dans le notebook.

  bash run_table6.sh                  # main_dev, frozen puis bm25 (relance automatique si arrêt brutal)
  python run_table6.py frozen:tqa,msmarco bm25   # étapes / tâches choisies

Ce qui est terminé est sauté ; un entraînement interrompu reprend depuis last/state.pt.
"""
import gc
import os
import runpy
import shlex
import sys
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # racine du dépôt
os.chdir(ROOT)
sys.path.insert(0, ROOT)

import torch  # noqa: E402

torch.set_num_threads(8)
try:
    import faiss

    faiss.omp_set_num_threads(8)
except Exception:
    pass

if torch.cuda.is_available():
    free, total = torch.cuda.mem_get_info()
    print(f"GPU {torch.cuda.get_device_name(0)} : {free / 2**30:.1f} Go libres sur {total / 2**30:.1f}", flush=True)
elif not os.environ.get("RAG_ALLOW_CPU"):
    print("GPU non visible depuis ce processus : arrêt", flush=True)
    sys.exit(3)

import rag.nb as nb  # noqa: E402


def runner(cmd):
    """Exécute train.py / evaluate.py dans ce processus (équivalent de %run)."""
    args = shlex.split(cmd)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    old = sys.argv
    sys.argv = args
    try:
        runpy.run_path(os.path.join(ROOT, args[0]), run_name="__main__")
    except SystemExit as e:
        if e.code not in (0, None):
            print(f"!!! {args[0]} arrêté (code {e.code})", flush=True)
    except Exception:
        traceback.print_exc()
    finally:
        sys.argv = old
        sys.stdout.flush()


nb.RUNNER = runner

steps = sys.argv[1:] or ["main_dev", "frozen", "bm25"]
for step in steps:
    name, _, tasks = step.partition(":")
    kw = {"tasks": tasks.split(",")} if tasks else {}
    print(f"\n########## ÉTAPE {step} ##########", flush=True)
    if name == "main_dev":
        nb.main_dev(**kw)
    elif name in ("frozen", "bm25"):
        nb.table6(name, **kw)
    else:
        print(f"étape inconnue : {name}")
print("\n##### TABLE 6 TERMINÉE #####", flush=True)
