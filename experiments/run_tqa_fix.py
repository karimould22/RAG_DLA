"""Correction TriviaQA (annexe D) : le papier entraîne une paire (q, a) par réponse annotée pour NQ et WQ
seulement ; pour TriviaQA il FILTRE les alias (top-1000 passages) mais n'en fait pas des paires séparées.
Nos runs m_tqa_* découpaient chaque alias restant en paire (228 249 paires pour 78 785 questions).
On réentraîne RAG-Seq et RAG-Token TQA avec UNE cible par question (--no_expand_targets : la première cible
gardée, c'est-à-dire la réponse principale si elle est dans les top-1000 passages), 10 époques, mêmes
hyperparamètres sinon, dans de NOUVEAUX dossiers (runs/m_tqa_*_1t ; les anciens ne sont pas touchés),
puis évaluation test et dev (annexe A : Seq K=50 thorough, Token K=15, greedy).

  bash run_tqa_fix.sh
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

for mode, short in (("sequence", "seq"), ("token", "tok")):
    src, out = f"runs/m_tqa_{short}", f"runs/m_tqa_{short}_1t"
    print(f"\n########## entraînement {out} (1 cible / question, 10 époques) ##########", flush=True)
    nb.safe(lambda: nb.train_like(src, out, no_expand_targets=True, epochs=10))
    if nb.finished(out):
        print(f"\n########## évaluation {out} sur TQA test ##########", flush=True)
        nb.safe(lambda: nb.evaluate(f"{out}/best", "tqa", mode, "test", nb.load_args(out)))
for mode, short in (("sequence", "seq"), ("token", "tok")):
    out = f"runs/m_tqa_{short}_1t"
    if nb.finished(out):
        print(f"\n########## évaluation {out} sur TQA dev ##########", flush=True)
        nb.safe(lambda: nb.evaluate(f"{out}/best", "tqa", mode, "dev", nb.load_args(out)))
print("\n##### CORRECTION TQA TERMINÉE #####", flush=True)
