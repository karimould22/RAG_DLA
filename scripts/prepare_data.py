"""Convertit les datasets HF en JSONL unifiés data/<task>/{train,dev,test}.jsonl.

Splits : tailles de la Table 7 du papier (splits DPR pour la QA ouverte). Quand HF ne fournit
pas de dev, on en découpe un dans le train avec une graine fixe (mêmes tailles que le papier,
mais pas exactement les mêmes exemples que DPR ; voir --dpr_dir pour les fichiers DPR exacts).

  python prepare_data.py --tasks nq wq tqa ct
  python prepare_data.py --tasks msmarco jeopardy fever3 fever2
  python prepare_data.py --tasks nq --inspect     # affiche colonnes et exemples sans rien écrire

Pour CuratedTrec et TriviaQA, lancer ensuite prepare_answers.py (annexe D), qui a besoin du retriever.
"""
import os as _os, sys as _sys  # racine du dépôt dans le path (import du paquet rag)
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import argparse
import csv
import gzip
import json
import os
import random

import rag.common  # noqa: F401
from rag.data import FEVER_VERBALIZER, write_jsonl

# MS-MARCO et Jeopardy : le « test » utilisé est le dev officiel (test officiel caché) ; on découpe
# seulement 2 000 exemples du train pour choisir le meilleur modèle, pour garder le train complet.
DEV_SIZE = {"nq": 8757, "tqa": 8837, "wq": 361, "ct": 133, "msmarco": 2000, "jeopardy": 2000}

HF = {
    "nq": ("google-research-datasets/nq_open", None),
    "wq": ("Stanford/web_questions", None),
    "tqa": ("mandarjoshi/trivia_qa", "unfiltered.nocontext"),
    "ct": ("brmson/dataset-factoid-curated (GitHub)", None),  # "curated_trec" n'existe plus sur le Hub
    "msmarco": ("microsoft/ms_marco", "v2.1"),
    "jeopardy": ("lucadiliello/searchqa", None),
    "fever": ("copenlu/fever_gold_evidence", None),
}


def col(row, names, what):
    for n in names:
        if n in row:
            return row[n]
    raise KeyError(f"Colonne {what} introuvable parmi {names} ; colonnes disponibles : {list(row.keys())}")


def as_list(x):
    if x is None:
        return []
    if isinstance(x, str):
        return [x]
    return list(x)


def load_hf(name, config, split):
    from datasets import load_dataset

    return load_dataset(name, config, split=split) if config else load_dataset(name, split=split)


BRMSON_URL = "https://raw.githubusercontent.com/brmson/dataset-factoid-curated/dev/large2180-{split}.tsv"


def load_brmson_ct(split, cache_dir="data_raw/curatedtrec"):
    """CuratedTrec, version « large2180 » utilisée par DrQA, puis DPR et RAG (branche dev du dépôt
    brmson/dataset-factoid-curated) : train = 1 486 questions (1 353 train + 133 dev chez DPR),
    test = 694. La version « curated » de la branche master n'a que 430 + 430 questions.
    Format TSV : id <tab> type <tab> question <tab> regex de réponse."""
    import urllib.request

    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"large2180-{split}.tsv")
    if not os.path.exists(path):
        url = BRMSON_URL.format(split=split)
        try:
            urllib.request.urlretrieve(url, path)
        except Exception as e:  # noqa: BLE001
            raise SystemExit(f"Téléchargement impossible ({e}). Télécharger à la main :\n  wget -O {path} {url}")
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            cols = [c.strip() for c in line.rstrip("\n").split("\t")]
            if len(cols) >= 4:
                q, ans = cols[2], cols[3:]
            elif len(cols) == 3:
                q, ans = cols[1], cols[2:]
            else:
                continue
            ans = [a for a in ans if a]
            if q and ans:
                rows.append({"question": q, "golden_answers": ans})
    expected = {"train": 1486, "test": 694}[split]
    if len(rows) != expected:
        print(f"ATTENTION : {len(rows)} questions dans {path}, {expected} attendues (DrQA/DPR)")
    return rows


def load_flashrag_ct(split):
    """CuratedTrec (réponses = regex) depuis RUC-NLPIR/FlashRAG_datasets/curatedtrec/{train,test}.jsonl."""
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("RUC-NLPIR/FlashRAG_datasets", f"curatedtrec/{split}.jsonl", repo_type="dataset")
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def carve_dev(rows, n, seed=42):
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    dev_idx = set(idx[:n])
    return [r for i, r in enumerate(rows) if i not in dev_idx], [rows[i] for i in sorted(dev_idx)]


# --------------------------------------------------------------------------- QA ouverte
def qa_rows(ds, prefix, q_names=("question",), a_names=("answer", "answers")):
    out = []
    for i, r in enumerate(ds):
        q = col(r, q_names, "question").strip()
        a = col(r, a_names, "réponses")
        if isinstance(a, dict):  # TriviaQA : {"value", "aliases", "normalized_aliases", ...}
            value = a.get("value", "")
            aliases = as_list(a.get("aliases")) + as_list(a.get("normalized_aliases"))
            answers = list(dict.fromkeys([value] + aliases))
            targets = [value]  # filtré/étendu ensuite par prepare_answers.py (annexe D)
        else:
            answers = [x for x in as_list(a) if x]
            targets = answers
        out.append({"id": f"{prefix}-{i}", "input": q, "targets": targets, "answers": answers})
    return out


def read_dpr_file(path, prefix):
    """Fichiers DPR : *.qa.csv (question\\t["rép", ...]) ou *.json[.gz] (liste de {question, answers})."""
    opener = gzip.open if path.endswith(".gz") else open
    rows = []
    with opener(path, "rt") as f:
        if ".csv" in path:
            for i, (q, a) in enumerate(csv.reader(f, delimiter="\t")):
                a = json.loads(a) if a.startswith("[") else eval(a)  # noqa: S307 (format DPR)
                rows.append({"id": f"{prefix}-{i}", "input": q.strip(), "targets": list(a), "answers": list(a)})
        else:
            for i, r in enumerate(json.load(f)):
                rows.append({"id": f"{prefix}-{i}", "input": r["question"].strip(),
                             "targets": list(r["answers"]), "answers": list(r["answers"])})
    return rows


def prep_qa(task, args):
    if args.dpr_dir:
        d = {s: read_dpr_file(os.path.join(args.dpr_dir, f), f"{task}-{s}")
             for s, f in json.loads(args.dpr_files).items()}
        return d["train"], d["dev"], d["test"]
    name, cfg = HF[task]
    if task == "ct":
        load = load_brmson_ct if args.ct_source == "brmson" else load_flashrag_ct
        tr = qa_rows(load("train"), "ct-train", ("question",), ("golden_answers", "answers"))
        te = qa_rows(load("test"), "ct-test", ("question",), ("golden_answers", "answers"))
        tr, dv = carve_dev(tr, DEV_SIZE[task])
        for r in tr + dv + te:
            r["targets"] = regex_to_strings(r["answers"])  # repli ; remplacé par prepare_answers.py
        return tr, dv, te
    test_split = "validation" if task in ("nq", "tqa") else "test"
    tr = qa_rows(load_hf(name, cfg, "train"), f"{task}-train")
    te = qa_rows(load_hf(name, cfg, test_split), f"{task}-test")
    tr, dv = carve_dev(tr, DEV_SIZE[task])
    return tr, dv, te


# --------------------------------------------------------------------------- regex CuratedTrec (annexe D, repli)
def regex_to_strings(patterns, cap=20):
    """Énumère les chaînes d'une regex : alternatives développées, symboles non déterministes -> espace."""
    try:
        import re._parser as sp
        from re._constants import (ANY, AT, BRANCH, IN, LITERAL, MAX_REPEAT, MIN_REPEAT, NOT_LITERAL,
                                   SUBPATTERN)
    except ImportError:  # Python < 3.11
        import sre_parse as sp
        from sre_constants import (ANY, AT, BRANCH, IN, LITERAL, MAX_REPEAT, MIN_REPEAT, NOT_LITERAL,
                                   SUBPATTERN)

    def expand(seq):
        outs = [""]
        for op, av in seq:
            if op == LITERAL:
                alts = [chr(av)]
            elif op == SUBPATTERN:
                alts = expand(av[-1])
            elif op == BRANCH:
                alts = [s for branch in av[1] for s in expand(branch)]
            elif op == IN:
                lits = [chr(v) for o, v in av if o == LITERAL]
                alts = lits[:1] if len(lits) == len(av) and lits else [" "]
            elif op in (MAX_REPEAT, MIN_REPEAT):
                lo, hi, item = av
                inner = expand(item)
                if lo == 0 and hi == 1:
                    alts = [""] + inner
                elif lo == 1 and hi == 1:
                    alts = inner
                else:
                    alts = [" "]
            elif op == AT:
                alts = [""]
            elif op in (ANY, NOT_LITERAL):
                alts = [" "]
            else:
                alts = [" "]
            outs = [o + a for o in outs for a in alts][:cap]
        return outs

    res = []
    for pat in patterns:
        try:
            for s in expand(sp.parse(pat)):
                s = " ".join(s.split())
                if s and s not in res:
                    res.append(s)
        except Exception:
            continue
    return res[:cap]


# --------------------------------------------------------------------------- génération / classification
def prep_msmarco(args):
    name, cfg = HF["msmarco"]

    def rows(split, prefix):
        out = []
        for i, r in enumerate(load_hf(name, cfg, split)):
            wfa = [a for a in as_list(col(r, ("wellFormedAnswers",), "wellFormedAnswers"))
                   if a and a.strip() and a.strip() != "[]"]
            if not wfa:  # tâche NLG : seulement les questions avec réponse bien formée
                continue
            out.append({"id": f"{prefix}-{i}", "input": col(r, ("query",), "query").strip(),
                        "targets": wfa, "answers": wfa})
        return out

    tr = rows("train", "msm-train")
    te = rows("validation", "msm-test")  # test officiel caché -> dev officiel comme test
    tr, dv = carve_dev(tr, DEV_SIZE["msmarco"])
    return tr, dv, te


def prep_jeopardy(args):
    """Jeopardy (génération de questions) depuis SearchQA au format MRQA : input = réponse (entité),
    cible = question Jeopardy. Le format MRQA répète une même question pour plusieurs contextes :
    on dédoublonne les paires (réponse, question)."""
    name, cfg = HF["jeopardy"]
    from datasets import get_dataset_split_names

    out = {}
    for s in get_dataset_split_names(name):
        rows, seen = [], set()
        for i, r in enumerate(load_hf(name, cfg, s)):
            ans = as_list(col(r, ("answer", "answers"), "réponse"))
            q = col(r, ("question",), "question").strip()
            if not ans or not q:
                continue
            a = ans[0].strip()
            if (a, q) in seen:
                continue
            seen.add((a, q))
            rows.append({"id": f"jeo-{s}-{i}", "input": a, "targets": [q], "answers": [q]})
        out[s] = rows
        print(f"  jeopardy/{s} : {len(rows)} paires uniques")
    if "test" in out:
        train, test = out["train"], out["test"]
        dev = out.get("validation")
    else:  # SearchQA MRQA : pas de test -> le dev officiel sert de test
        train, test = out["train"], out["validation"]
        dev = None
    if dev is None:
        train, dev = carve_dev(train, DEV_SIZE["jeopardy"])
    return train, dev, test


def prep_fever(task, args):
    """FEVER depuis copenlu/fever_gold_evidence : une ligne par (claim, preuve) -> on garde un exemple
    par claim (original_id). Tailles attendues (papier) : 145 450 / 10 000 / 10 000 pour FEVER-3,
    96 966 / 6 666 / 6 666 pour FEVER-2."""
    name, cfg = HF["fever"]
    from datasets import get_dataset_split_names

    out = {}
    for s in get_dataset_split_names(name):
        rows, seen, conflicts = [], {}, 0
        for i, r in enumerate(load_hf(name, cfg, s)):
            label = col(r, ("label",), "label")
            if isinstance(label, int):
                raise ValueError("Label entier : adapter le mapping (voir --inspect)")
            label = label.strip().upper()
            claim = col(r, ("claim",), "claim").strip()
            key = str(r.get("original_id") or claim)
            if key in seen:
                conflicts += int(seen[key] != label)
                continue
            seen[key] = label
            if task == "fever2" and label == "NOT ENOUGH INFO":
                continue
            rows.append({"id": f"{task}-{s}-{key}", "input": claim,
                         "targets": [FEVER_VERBALIZER[label]], "answers": [label]})
        out[s] = rows
        print(f"  {task}/{s} : {len(rows)} claims uniques" + (f" ({conflicts} labels contradictoires ignorés)" if conflicts else ""))
    return out["train"], out.get("validation") or out.get("dev"), out["test"]


def inspect(task):
    from datasets import get_dataset_split_names

    if task == "ct":
        for s in ("train", "test"):
            rows = load_brmson_ct(s)
            print(f"\n== CuratedTrec (brmson) split={s} n={len(rows)}")
            for r in rows[:3]:
                print(r)
        return
    key = "fever" if task.startswith("fever") else task
    name, cfg = HF[key]
    for s in get_dataset_split_names(name, cfg) if cfg else get_dataset_split_names(name):
        ds = load_hf(name, cfg, s)
        print(f"\n== {name} [{cfg}] split={s} n={len(ds)} colonnes={ds.column_names}")
        r = ds[0]
        print({k: (str(v)[:200]) for k, v in r.items()})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--data_dir", default="data")
    p.add_argument("--inspect", action="store_true")
    p.add_argument("--ct_source", choices=["brmson", "flashrag"], default="brmson",
                   help="brmson = CuratedTrec large2180 (splits DPR 1353/133/694) ; flashrag = sous-ensemble 430/430")
    p.add_argument("--dpr_dir", default=None, help="dossier contenant les fichiers QA de DPR")
    p.add_argument("--dpr_files", default=None,
                   help='JSON {"train": "...", "dev": "...", "test": "..."} relatif à --dpr_dir')
    args = p.parse_args()
    for task in args.tasks:
        if args.inspect:
            try:
                inspect(task)
            except Exception as e:  # noqa: BLE001 : on continue avec les autres tâches
                print(f"\n== {task} : ERREUR {type(e).__name__}: {e}")
            continue
        if task in ("nq", "wq", "tqa", "ct"):
            tr, dv, te = prep_qa(task, args)
        elif task == "msmarco":
            tr, dv, te = prep_msmarco(args)
        elif task == "jeopardy":
            tr, dv, te = prep_jeopardy(args)
        elif task in ("fever3", "fever2"):
            tr, dv, te = prep_fever(task, args)
        else:
            raise ValueError(task)
        for split, rows in (("train", tr), ("dev", dv), ("test", te)):
            write_jsonl(rows, os.path.join(args.data_dir, task, f"{split}.jsonl"))
        print(f"{task}: train={len(tr)} dev={len(dv)} test={len(te)}  ex: {json.dumps(tr[0], ensure_ascii=False)[:300]}")


if __name__ == "__main__":
    main()
