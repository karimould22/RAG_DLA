"""Format unifié des données : un JSONL par split, une ligne par exemple :
  {"id": str, "input": str, "targets": [str, ...], "answers": [str, ...]}
- input   : x (question, entité Jeopardy, claim FEVER)
- targets : cibles d'entraînement (une paire (x, y) par cible si expand=True, annexe D)
- answers : références pour l'évaluation (regex pour CuratedTrec, label pour FEVER)
"""
import json
import os
import random

FEVER_LABELS = {
    "fever3": ["SUPPORTS", "REFUTES", "NOT ENOUGH INFO"],
    "fever2": ["SUPPORTS", "REFUTES"],
}
# Verbalisation des classes en cibles textuelles courtes (§3.4).
FEVER_VERBALIZER = {"SUPPORTS": "supports", "REFUTES": "refutes", "NOT ENOUGH INFO": "not enough info"}

QA_TASKS = ("nq", "tqa", "wq", "ct")
GEN_TASKS = ("msmarco", "jeopardy")
CLS_TASKS = ("fever3", "fever2")


def read_jsonl(path, limit=None):
    out = []
    with open(path) as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
                if limit and len(out) >= limit:
                    break
    return out


def write_jsonl(rows, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_split(data_dir, task, split, limit=None):
    return read_jsonl(os.path.join(data_dir, task, f"{split}.jsonl"), limit)


def training_pairs(examples, expand=True, seed=0):
    """Liste de (input, target). expand=True : chaque cible devient une paire (annexe D, NQ/WQ)."""
    pairs = []
    for ex in examples:
        tg = [t for t in ex["targets"] if t and t.strip()]
        if not tg:
            continue
        if expand:
            seen = set()
            for t in tg:
                if t not in seen:
                    seen.add(t)
                    pairs.append((ex["input"], t))
        else:
            pairs.append((ex["input"], tg[0]))
    random.Random(seed).shuffle(pairs)
    return pairs
