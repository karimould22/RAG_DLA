"""Hot-swap d'index (§4.5) — étape 3 : interroger le modèle RAG entraîné sur NQ avec « who is the {fonction} »
pour 82 dirigeants ayant changé entre décembre 2016 et décembre 2018, une fois avec l'index Wikipédia de 2018
(index principal) et une fois avec celui de 2016 (même encodeur DPR, recherche exacte), sans réentraîner.
On mesure la justesse par rapport aux dirigeants de 2016 et de 2018 (4 combinaisons, comme le papier).

  python scripts/hotswap/evaluate_hotswap.py --run runs/m_nq_seq --mode sequence
"""
import argparse
import glob
import json
import os
import re
import shlex
import sys
import unicodedata

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import numpy as np  # noqa: E402
import torch  # noqa: E402

import rag.nb as nb  # noqa: E402
from rag.build import add_model_args, autocast, build_model  # noqa: E402
from rag.predict import predict  # noqa: E402
from rag.retriever import PassageStore  # noqa: E402


class BruteForceIndex:
    """Recherche exacte (produit scalaire) sur les vecteurs float16 de 2016, fichier par fichier."""

    def __init__(self, emb_dir, device, chunk=1_000_000):
        self.files = sorted(f for f in glob.glob(os.path.join(emb_dir, "train-*.npy")) if ".tmp" not in f)
        self.mats = [np.load(f, mmap_mode="r") for f in self.files]
        self.offsets = np.cumsum([0] + [len(m) for m in self.mats])
        self.ntotal = int(self.offsets[-1])
        self.device, self.chunk = device, chunk

    def search(self, q, k):
        qt = torch.from_numpy(np.asarray(q, dtype=np.float32)).to(self.device)
        best_s = best_i = None
        for off, m in zip(self.offsets[:-1], self.mats):
            for s in range(0, len(m), self.chunk):
                block = torch.from_numpy(np.array(m[s:s + self.chunk])).to(self.device).float()
                with torch.autocast(device_type=torch.device(self.device).type, enabled=False):
                    sc = qt @ block.T   # [B, n], en float32 même sous autocast bf16
                v, i = sc.topk(min(k, sc.size(1)), dim=1)
                i = i + int(off) + s
                if best_s is None:
                    best_s, best_i = v, i
                else:
                    v, j = torch.cat([best_s, v], 1).topk(k, dim=1)
                    best_s, best_i = v, torch.cat([best_i, i], 1).gather(1, j)
        return best_s.float().cpu().numpy(), best_i.cpu().numpy()


def norm(s):
    s = unicodedata.normalize("NFD", s.lower())
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return " " + " ".join(re.sub(r"[^a-z0-9]+", " ", s).split()) + " "


def correct(pred, person):
    p = norm(pred)
    return any(norm(a) in p for a in person["aliases"] + [person["name"]])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="runs/m_nq_seq", help="modèle RAG entraîné sur NQ")
    p.add_argument("--mode", default="sequence", choices=["sequence", "token"])
    p.add_argument("--n_docs", type=int, default=None, help="défaut : annexe A (Sequence 50, Token 15)")
    p.add_argument("--leaders", default="scripts/hotswap/world_leaders.json")
    p.add_argument("--emb_dir", default=os.path.expanduser("~/hotswap/emb_2016"))
    p.add_argument("--passages_2016", default=os.path.expanduser("~/hotswap/psgs_w100_2016/train-*.parquet"))
    p.add_argument("--out", default="results/hotswap")
    a = p.parse_args()
    k = a.n_docs or (50 if a.mode == "sequence" else 15)
    leaders = json.load(open(a.leaders))
    examples = [{"id": x["position"], "input": x["question"], "answers": [x["2018"]["name"]]} for x in leaders]

    mp = argparse.ArgumentParser()
    add_model_args(mp)
    margs = nb.load_args(a.run)
    margs = {kk: margs.get(kk) for kk in nb.MODEL_KEYS}
    args = mp.parse_args(shlex.split(nb.to_cli(dict(margs, init=os.path.join(a.run, "best")))))
    model = build_model(args)
    model.eval()
    amp = autocast(args)

    preds = {}
    print(f"=== index 2018 (principal) : {len(examples)} questions, {a.mode}, K={k}", flush=True)
    preds["2018"] = predict(model, "nq", examples, k, a.mode, amp=amp)
    print("=== index 2016 : recherche exacte sur les vecteurs DPR du Wikipédia de décembre 2016", flush=True)
    model.index = BruteForceIndex(a.emb_dir, model.device)
    model.store = PassageStore.from_parquet(a.passages_2016)
    assert model.index.ntotal == len(model.store), (model.index.ntotal, len(model.store))
    preds["2016"] = predict(model, "nq", examples, k, a.mode, amp=amp)

    rows, acc = [], {}
    for i, x in enumerate(leaders):
        r = {"position": x["position"], "leader_2016": x["2016"]["name"], "leader_2018": x["2018"]["name"]}
        for idx in ("2016", "2018"):
            r[f"pred_index_{idx}"] = preds[idx][i]
            for who in ("2016", "2018"):
                r[f"index_{idx}_correct_{who}"] = bool(correct(preds[idx][i], x[who]))
        rows.append(r)
    for idx in ("2016", "2018"):
        for who in ("2016", "2018"):
            acc[f"index {idx} / dirigeants {who}"] = 100 * np.mean([r[f"index_{idx}_correct_{who}"] for r in rows])
    os.makedirs(a.out, exist_ok=True)
    tag = f"{os.path.basename(a.run)}_{a.mode}_k{k}"
    json.dump({"accuracy": acc, "n": len(rows), "k": k, "mode": a.mode, "run": a.run, "predictions": rows},
              open(os.path.join(a.out, f"hotswap_{tag}.json"), "w"), ensure_ascii=False, indent=1)
    print(f"\n=== Hot-swap ({tag}) : justesse sur {len(rows)} dirigeants", flush=True)
    for kk, v in acc.items():
        print(f"  {kk:<28} {v:5.1f} %", flush=True)
    print("  (papier : 2016/2016 70 %, 2018/2018 68 %, 2018/2016 12 %, 2016/2018 4 %)", flush=True)


if __name__ == "__main__":
    main()
