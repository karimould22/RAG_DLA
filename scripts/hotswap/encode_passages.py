"""Hot-swap (§4.5) — étape 2 : encoder les passages de 2016 avec le MÊME encodeur de documents DPR
(multiset) que l'index de 2018 : [CLS] titre [SEP] texte [SEP], 256 tokens max, vecteur pooler (768).
Un fichier .npy (float16) par fichier Parquet ; les fichiers déjà faits sont sautés (reprise possible).

  python scripts/hotswap/encode_passages.py --passages_dir ~/hotswap/psgs_w100_2016 --out_dir ~/hotswap/emb_2016
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--passages_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--ctx_encoder", default="facebook/dpr-ctx_encoder-multiset-base")
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--max_len", type=int, default=256)
    p.add_argument("--allow_cpu", action="store_true")
    a = p.parse_args()
    from transformers import DPRContextEncoder, DPRContextEncoderTokenizerFast

    if torch.cuda.is_available():
        dev = torch.device("cuda")
        free, total = torch.cuda.mem_get_info()
        print(f"GPU {torch.cuda.get_device_name(0)} : {free / 2**30:.1f} Go libres sur {total / 2**30:.1f}", flush=True)
    elif a.allow_cpu:
        dev = torch.device("cpu")
    else:
        print("GPU non visible : arrêt", flush=True)
        sys.exit(3)
    torch.set_num_threads(8)
    os.makedirs(a.out_dir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.passages_dir, "train-*.parquet")))
    if not files or not os.path.exists(os.path.join(a.passages_dir, "_DONE.json")):
        print("passages 2016 absents ou incomplets : lancer d'abord build_passages.py", flush=True)
        sys.exit(1)
    tok = DPRContextEncoderTokenizerFast.from_pretrained(a.ctx_encoder)
    enc = DPRContextEncoder.from_pretrained(a.ctx_encoder, dtype=torch.float32).to(dev).eval()
    total = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    done_rows = sum(pq.ParquetFile(f).metadata.num_rows for f in files
                    if os.path.exists(os.path.join(a.out_dir, os.path.basename(f).replace(".parquet", ".npy"))))
    print(f"{total:,} passages dans {len(files)} fichiers ; déjà encodés : {done_rows:,}", flush=True)
    t0, n_new = time.time(), 0
    for f in files:
        out = os.path.join(a.out_dir, os.path.basename(f).replace(".parquet", ".npy"))
        if os.path.exists(out):
            continue
        tb = pq.read_table(f, columns=["title", "text"])
        titles, texts = tb.column("title").to_pylist(), tb.column("text").to_pylist()
        order = np.argsort([len(x) for x in texts])  # lots de longueurs proches : moins de padding
        emb = np.empty((len(texts), enc.config.hidden_size), dtype=np.float16)
        with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            for s in range(0, len(order), a.batch_size):
                idx = order[s:s + a.batch_size]
                b = tok([titles[i] for i in idx], [texts[i] for i in idx], padding=True,
                        truncation="only_second", max_length=a.max_len, return_tensors="pt").to(dev)
                emb[idx] = enc(**b).pooler_output.float().cpu().numpy().astype(np.float16)
        tmp = out + ".tmp.npy"
        np.save(tmp, emb)
        os.replace(tmp, out)
        n_new += len(texts)
        done_rows += len(texts)
        el = time.time() - t0
        print(f"  {os.path.basename(out)} : {done_rows:,}/{total:,} passages ({n_new / el:.0f}/s, "
              f"reste ~{(total - done_rows) / max(n_new / el, 1e-9) / 3600:.1f} h)", flush=True)
    json.dump({"passages": total, "dim": enc.config.hidden_size, "dtype": "float16", "encoder": a.ctx_encoder},
              open(os.path.join(a.out_dir, "_DONE.json"), "w"))
    print("ENCODAGE TERMINÉ", flush=True)


if __name__ == "__main__":
    main()
