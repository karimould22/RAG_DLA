"""Aides pour lancer les expériences depuis le notebook (le seul noyau qui voit le GPU).

Chaque expérience de la Table 6 reprend **exactement** les hyperparamètres du run principal
correspondant (lus dans runs/m_<tâche>_<mode>/args.json) ; seule change la variante du retriever :
  frozen : --freeze_retriever           (runs/f_<tâche>_<mode>)
  bm25   : --retriever bm25             (runs/b_<tâche>_<mode>)
Les runs déjà terminés et les évaluations déjà faites sont sautés : on peut relancer une cellule
sans rien refaire. Un run interrompu (dossier last/ présent) est repris avec --resume.
"""
import glob
import json
import os
import shlex
import traceback

from .common import PASSAGES_GLOB

ALIASES = {"nq": ["nq"], "tqa": ["tqa"], "wq": ["wq"], "ct": ["ct"],
           "msmarco": ["msm", "msmarco"], "jeopardy": ["jeo", "jeopardy"],
           "fever3": ["fever3"], "fever2": ["fever2"]}
SHORT = {"sequence": "seq", "token": "tok"}
CLS = ("fever3", "fever2")
# Ordre : WQ et CT sont initialisés depuis le modèle NQ de la même variante (comme les runs principaux).
TABLE6_TASKS = ["nq", "wq", "ct", "tqa", "msmarco", "jeopardy", "fever3", "fever2"]
MODEL_KEYS = ["question_encoder", "ctx_encoder", "generator", "retriever", "bm25_dir", "index",
              "ef_search", "nprobe", "faiss_threads", "max_source_len", "bf16", "device", "passages"]
NOT_COPIED = {"out_dir", "resume", "keep_last", "stop_after", "init"}
RUNNER = None  # remplaçable pour les tests ; par défaut %run dans le noyau courant


def safe(fn, *a, **k):
    """Une erreur Python dans une cellule annulerait les cellules en attente : on l'affiche et on continue."""
    try:
        return fn(*a, **k)
    except Exception:
        print("!!! ERREUR (on passe à la suite) :")
        traceback.print_exc()


def _run(cmd):
    print(f"\n>>> {cmd}", flush=True)
    if RUNNER is not None:
        return RUNNER(cmd)
    import gc

    import torch
    from IPython import get_ipython

    gc.collect()  # libérer la mémoire GPU du run précédent (comme _go dans les anciennes cellules)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    # -G : pas d'expansion des * par %run
    get_ipython().run_line_magic("run", "-G " + cmd)


def to_cli(d):
    out = []
    for k, v in d.items():
        if v is None or v is False:
            continue
        out.append(f"--{k}")
        if v is not True:
            out.append(shlex.quote(str(v)))
    return " ".join(out)


def train_keys():
    """Options acceptées par le train.py actuel (les vieux args.json peuvent en avoir d'autres)."""
    import importlib.util

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location("train", os.path.join(root, "scripts", "train.py"))
    _train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_train)

    return {a.dest for a in _train.build_parser()._actions if a.dest != "help"}


def load_args(run_dir):
    """Arguments de la dernière invocation du run (args_resume.json s'il a été repris)."""
    f = os.path.join(run_dir, "args_resume.json")
    if not os.path.exists(f):
        f = os.path.join(run_dir, "args.json")
    a = json.load(open(f))
    if a.get("passages") == PASSAGES_GLOB:
        a["passages"] = None  # valeur par défaut : inutile de la passer
    return a


def find_run(task, kind):
    """runs/m_<tâche>_<kind> ; kind = seq, tok, bart ou head (alias : jeo/jeopardy, msm/msmarco)."""
    cands = [f"runs/m_{al}_{kind}" for al in ALIASES[task]]
    for c in cands:
        if os.path.exists(os.path.join(c, "args.json")):
            return c
    raise FileNotFoundError(f"run introuvable pour {task}/{kind} (essayé : {cands})")


def main_run(task, mode):
    """Run principal (retriever multiset entraîné) ; FEVER : version avec la tête de l'annexe E."""
    return find_run(task, "head" if task in CLS else SHORT[mode])


def train_like(src, out_dir, **over):
    """Entraîne out_dir avec les hyperparamètres du run src, modifiés par over."""
    keys = train_keys()
    a = {k: v for k, v in load_args(src).items() if k not in NOT_COPIED and k in keys}
    a.update(over)
    print(f"\n=== {out_dir} : hyperparamètres de {src} + {over}")
    train(a, out_dir)
    return a


def finished(run_dir):
    log = os.path.join(run_dir, "train.log")
    return (os.path.isdir(os.path.join(run_dir, "best")) and not os.path.exists(os.path.join(run_dir, "last"))
            and os.path.exists(log) and "Terminé" in open(log, errors="ignore").read())


def train(args_dict, out_dir):
    if finished(out_dir):
        print(f"--- {out_dir} : déjà entraîné, sauté")
        return
    d = dict(args_dict, out_dir=out_dir)
    if os.path.exists(os.path.join(out_dir, "last", "state.pt")):
        d["resume"] = True
        print(f"--- {out_dir} : reprise depuis last/")
    _run("scripts/train.py " + to_cli(d))


def evaluate(init, task, mode, split, model_args, **extra):
    out = os.path.join(init, f"eval_{task}_{split}")
    tag = "sequence" if task in CLS else mode
    if glob.glob(os.path.join(out, f"metrics_{tag}_*.json")) and not extra.pop("force", False):
        print(f"--- {out} ({tag}) : déjà évalué, sauté")
        return
    if task in CLS:
        extra.setdefault("n_docs", 10)
    d = {"task": task, "mode": tag, "split": split, "init": init}
    d.update({k: model_args.get(k) for k in MODEL_KEYS})
    d.update(extra)
    _run("scripts/evaluate.py " + to_cli(d))


def variant_run(task, mode, variant):
    prefix = {"frozen": "f_", "bm25": "b_"}[variant]
    al = ALIASES[task][0]
    return f"runs/{prefix}{al}" if task in CLS else f"runs/{prefix}{al}_{SHORT[mode]}"


def _table6_one(task, mode, variant, split):
    over = {"frozen": {"freeze_retriever": True}, "bm25": {"retriever": "bm25"}}[variant]
    src = main_run(task, mode)
    keys = train_keys()
    a = {k: v for k, v in load_args(src).items() if k not in NOT_COPIED and k in keys}
    a.update(over)
    if load_args(src).get("init"):  # WQ / CT : initialisés depuis NQ -> depuis le NQ de la même variante
        nq = variant_run("nq", mode, variant)
        a["init"] = os.path.join(nq, "best")
        if not finished(nq):
            print(f"ATTENTION : {nq} pas encore entraîné, {task}/{mode} sauté")
            return
    out = variant_run(task, mode, variant)
    print(f"\n=== Table 6 [{variant}] {task}/{mode} : copie de {src} -> {out} "
          f"(epochs={a.get('epochs')}, accum={a.get('grad_accum')}, warmup={a.get('warmup_steps')}, "
          f"K={a.get('n_docs')}, init={a.get('init')})")
    train(a, out)
    if finished(out):
        evaluate(os.path.join(out, "best"), task, mode, split, a)


def table6(variant, tasks=TABLE6_TASKS, modes=("sequence", "token"), split="dev"):
    """Entraîne puis évalue (dev, décodage de l'annexe A) une variante de la Table 6 (frozen ou bm25)."""
    for task in tasks:
        for mode in (("sequence",) if task in CLS else modes):  # classification : Seq = Token
            safe(_table6_one, task, mode, variant, split)


def main_dev(tasks=TABLE6_TASKS, modes=("sequence", "token"), split="dev"):
    """Lignes RAG-Token / RAG-Sequence de la Table 6 : modèles principaux évalués sur le dev."""
    for task in tasks:
        for mode in (("sequence",) if task in CLS else modes):
            def one():
                src = main_run(task, mode)
                evaluate(os.path.join(src, "best"), task, mode, split, load_args(src))
            safe(one)
