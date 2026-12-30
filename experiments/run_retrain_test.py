"""Expérience : l'écart de la Table 1 vient-il d'un entraînement trop court ?
On réentraîne RAG-Sequence NQ exactement comme runs/m_nq_seq (mêmes hyperparamètres) mais sur 10 époques
au lieu de 6, dans un NOUVEAU dossier (runs/m_nq_seq_e10 ; l'ancien modèle n'est pas touché),
puis on l'évalue sur le dev et le test NQ avec la configuration de l'annexe A (K=50, greedy, thorough).

  bash run_retrain_test.sh      (relance automatique ; un entraînement interrompu reprend depuis last/state.pt)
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

src, out = "runs/m_nq_seq", "runs/m_nq_seq_e10"
print(f"\n########## entraînement {out} (10 époques) ##########", flush=True)
nb.safe(lambda: nb.train_like(src, out, epochs=10))
if nb.finished(out):
    for split in ("test", "dev"):
        print(f"\n########## évaluation {out} sur NQ {split} ##########", flush=True)
        nb.safe(lambda: nb.evaluate(f"{out}/best", "nq", "sequence", split, nb.load_args(out)))
print("\n##### EXPÉRIENCE 10 ÉPOQUES TERMINÉE #####", flush=True)
