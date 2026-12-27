"""Diagnostic de l'écart de la Table 1 (test) alors que le dev (Table 6) est proche du papier.

Hypothèse testée : notre « dev » est tiré au hasard du train ; s'il contient beaucoup de questions
quasi identiques à des questions du train, le modèle y répond « par cœur » et le dev surestime ce qu'on
obtient sur le test (questions jamais vues). On mesure, sur le dev et sur le test :
  - la part de questions dont la forme normalisée existe aussi dans le train (recouvrement de questions),
  - la part dont une réponse correcte est aussi une réponse du train (recouvrement de réponses),
  - l'EM sur chaque sous-ensemble.
Plus l'historique dev pendant l'entraînement (train.log) pour voir si le meilleur point est tardif.

  python analysis/table1_diagnostic.py         (CPU, ~1 min ; ne modifie rien)
Sortie : results/table1_diagnostic.json
"""
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
from rag.metrics import exact_match, normalize_answer, regex_match  # noqa: E402

TASKS = ("nq", "tqa", "wq", "ct")
PREF = {"sequence": "k50_b1", "token": "k15_b1"}
OUT = {}


def qnorm(q):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", q.lower()).split())


def read(f):
    with open(f) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def pct(a, b):
    return 100 * a / b if b else float("nan")


for task in TASKS:
    if not os.path.exists(f"data/{task}/train.jsonl"):
        continue
    train = read(f"data/{task}/train.jsonl")
    tq = {qnorm(r["input"]) for r in train}
    ta = {normalize_answer(a) for r in train for a in r.get("answers", [])}
    print(f"\n{'=' * 90}\n{task.upper()}  (train : {len(train)} questions)\n{'=' * 90}")
    for mode, short in (("sequence", "seq"), ("token", "tok")):
        run = f"runs/m_{task}_{short}"
        if not os.path.isdir(run):
            continue
        # historique dev pendant l'entraînement
        hist = []
        log = f"{run}/train.log"
        if os.path.exists(log):
            for line in open(log, errors="ignore"):
                m = re.search(r"\[dev @ (\d+)\] (\{.*\})", line)
                if m:
                    d = json.loads(m.group(2))
                    hist.append((int(m.group(1)), d.get("em")))
        print(f"\nRAG-{short}  historique dev (pas : EM) : " + "  ".join(f"{u}:{e:.1f}" for u, e in hist if e is not None))
        res = {"history": hist}
        for split in ("dev", "test"):
            f = f"{run}/best/eval_{task}_{split}/preds_{mode}_{PREF[mode]}.jsonl"
            if not os.path.exists(f):
                fs = sorted(glob.glob(f"{run}/best/eval_{task}_{split}/preds_{mode}_*_b1.jsonl"))
                if not fs:
                    print(f"   {split} : pas de prédictions")
                    continue
                f = fs[-1]
            rows = read(f)
            groups = {"tout": [], "question vue au train": [], "question nouvelle": [],
                      "réponse vue au train": [], "réponse nouvelle": []}
            for r in rows:
                em = 100.0 * (regex_match(r["pred"], r["answers"]) if task == "ct" else exact_match(r["pred"], r["answers"]))
                qseen = qnorm(r["input"]) in tq
                aseen = any(normalize_answer(a) in ta for a in r["answers"])
                groups["tout"].append(em)
                groups["question vue au train" if qseen else "question nouvelle"].append(em)
                groups["réponse vue au train" if aseen else "réponse nouvelle"].append(em)
            n = len(rows)
            line = f"   {split:<4} ({os.path.basename(f)}, n={n})"
            print(line)
            res[split] = {}
            for g, v in groups.items():
                em = sum(v) / len(v) if v else float("nan")
                print(f"      {g:<24} {len(v):>6} ({pct(len(v), n):5.1f} %)   EM {em:5.1f}")
                res[split][g] = {"n": len(v), "part": pct(len(v), n), "em": em}
        OUT.setdefault(task, {})[mode] = res

os.makedirs("results", exist_ok=True)
json.dump(OUT, open("results/table1_diagnostic.json", "w"), indent=1)
print("\n-> results/table1_diagnostic.json")
