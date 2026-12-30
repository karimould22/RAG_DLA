"""Table 2, ligne BART pour FEVER (papier : 64,0 en FEVER-3, 81,1 en FEVER-2) : BART seul, sans retrieval,
avec la même tête de classification (annexe E) et les mêmes hyperparamètres que les runs RAG
runs/m_fever3_head et runs/m_fever2_head ; puis évaluation sur le test.

  bash run_bart_fever.sh        (relance automatique si arrêt brutal ; ce qui est fait est sauté)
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

for t in ["fever3", "fever2"]:
    print(f"\n########## BART {t} ##########", flush=True)
    out = f"runs/m_{t}_bart"
    nb.safe(lambda: nb.train_like(nb.find_run(t, "head"), out, retriever="none"))
    if nb.finished(out):
        nb.safe(lambda: nb.evaluate(f"{out}/best", t, "sequence", "test", nb.load_args(out)))
print("\n##### BART FEVER TERMINÉ #####", flush=True)
