"""Vérifie que le GPU calcule juste et que BART-large apprend, SANS charger l'index (≈3-5 min).

1. Environnement : versions, driver CUDA, dtype/device par défaut.
2. Opérations élémentaires GPU vs CPU (dont lerp, utilisée par AdamW foreach/boucle).
3. AdamW : chaque implémentation, 5 pas sur un petit réseau, GPU vs CPU.
4. BART-large : loss et gradients GPU (fp32 et bf16) vs CPU fp32 sur un mini-batch.
5. BART-large seul (sans retrieval) sur-apprend UN batch NQ : la loss doit tomber vers 0.
   Testé avec AdamW fused et avec l'AdamW manuel, en bf16.

  python gpu_sanity.py            (ou %run gpu_sanity.py dans le notebook qui voit le GPU)
"""
import os as _os, sys as _sys  # racine du dépôt dans le path (import du paquet rag)
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import argparse
import ctypes
import json

import rag.common  # noqa: F401
import torch
import torch.nn.functional as F

from rag.common import GENERATOR
from rag.model import shift_right
from rag.optim import make_optimizer


def rel(a, b):
    a, b = a.detach().double().cpu(), b.detach().double().cpu()
    return ((a - b).abs().max() / (b.abs().max() + 1e-12)).item()


def driver_version():
    try:
        lib = ctypes.CDLL("libcuda.so.1")
        v = ctypes.c_int()
        lib.cuDriverGetVersion(ctypes.byref(v))
        return f"{v.value // 1000}.{(v.value % 1000) // 10}"
    except Exception as e:  # noqa: BLE001
        return f"? ({e})"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--generator", default=GENERATOR)
    p.add_argument("--data", default="data/nq/train.jsonl")
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--device", default="cuda", help="'cpu' uniquement pour tester le script")
    args = p.parse_args()
    dev = args.device
    if dev == "cuda":
        assert torch.cuda.is_available(), "pas de GPU visible dans ce processus"
    dtype_amp = torch.bfloat16

    print("=== 1. Environnement ===")
    gpu = (f"GPU {torch.cuda.get_device_name(0)} (capability {torch.cuda.get_device_capability(0)})"
           if dev == "cuda" else "CPU (test)")
    print(f"  torch {torch.__version__} (CUDA {torch.version.cuda}), driver CUDA {driver_version()}, {gpu}")
    print(f"  dtype par défaut {torch.get_default_dtype()} ; device par défaut "
          f"{torch.get_default_device() if hasattr(torch, 'get_default_device') else '?'} ; "
          f"TF32 matmul {torch.backends.cuda.matmul.allow_tf32}")

    print("\n=== 2. Opérations élémentaires GPU vs CPU ===")
    torch.manual_seed(0)
    x, y = torch.randn(1000, 1000), torch.randn(1000, 1000)
    xg, yg = x.to(dev), y.to(dev)
    ops = {
        "lerp_": lambda a, b: a.clone().lerp_(b, 0.1),
        "foreach_lerp_": lambda a, b: (lambda l: (torch._foreach_lerp_(l, [b], 0.1), l[0])[1])([a.clone()]),
        "addcmul_": lambda a, b: a.clone().addcmul_(b, b, value=0.001),
        "foreach_mul_add": lambda a, b: (lambda l: (torch._foreach_mul_(l, 0.9), torch._foreach_add_(l, [b], alpha=0.1), l[0])[2])([a.clone()]),
        "sqrt/div": lambda a, b: a.abs().sqrt() / (b.abs() + 1e-8),
        "log_softmax": lambda a, b: F.log_softmax(a, -1),
        "gelu": lambda a, b: F.gelu(a),
        "layer_norm": lambda a, b: F.layer_norm(a, (1000,)),
        "matmul": lambda a, b: a @ b,
    }
    for name, f in ops.items():
        try:
            r = f(x, y)
            g = f(xg, yg)
            print(f"  {name:16s} finis={bool(torch.isfinite(g).all())} erreur relative {rel(g, r):.2e}")
        except Exception as e:  # noqa: BLE001
            print(f"  {name:16s} ERREUR {e}")

    print("\n=== 3. AdamW : 5 pas, GPU vs CPU ===")
    for kind in ("foreach", "loop", "fused", "manual"):
        res = {}
        for d in ("cpu", dev):
            if kind == "fused" and d == "cpu":
                continue
            torch.manual_seed(0)
            net = torch.nn.Sequential(torch.nn.Linear(64, 256), torch.nn.GELU(), torch.nn.Linear(256, 8)).to(d)
            opt = make_optimizer([{"params": net.parameters(), "weight_decay": 0.01}], 1e-3, 1e-8, kind, d)
            for _ in range(5):
                torch.manual_seed(1)
                inp = torch.randn(32, 64).to(d)
                loss = net(inp).pow(2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            res[d] = torch.cat([q.detach().flatten().cpu() for q in net.parameters()])
        ref = res.get("cpu") if dev != "cpu" or kind == "fused" else None
        if kind == "fused" and dev == "cpu":
            continue
        g = res[dev]
        msg = f"finis={bool(torch.isfinite(g).all())}"
        if ref is not None:
            msg += f" écart GPU/CPU {rel(g, ref):.2e}"
        print(f"  AdamW {kind:8s} : {msg}")

    print("\n=== 4. BART-large : loss et gradients GPU vs CPU ===")
    from transformers import AutoTokenizer, BartForConditionalGeneration

    tok = AutoTokenizer.from_pretrained(args.generator)
    rows = [json.loads(l) for _, l in zip(range(8), open(args.data))]
    src = tok([r["input"] for r in rows], return_tensors="pt", padding=True)
    lab = tok([r["targets"][0] for r in rows], return_tensors="pt", padding=True).input_ids

    def loss_of(model, d, amp):
        dt = "cuda" if "cuda" in d else "cpu"
        ctx = torch.autocast(dt, dtype=dtype_amp) if amp else torch.autocast(dt, enabled=False)
        with ctx:
            out = model(input_ids=src.input_ids.to(d), attention_mask=src.attention_mask.to(d),
                        decoder_input_ids=shift_right(lab).to(d)).logits
        lp = F.log_softmax(out.float(), -1).gather(-1, lab.to(d)[..., None]).squeeze(-1)
        return -(lp * (lab.to(d) != 1)).sum(1).mean()

    grads = {}
    for name, d, amp in (("cpu fp32", "cpu", False), ("gpu fp32", dev, False), ("gpu bf16", dev, True)):
        model = BartForConditionalGeneration.from_pretrained(args.generator, dtype=torch.float32).to(d)
        model.eval()  # pas de dropout : calculs comparables
        loss = loss_of(model, d, amp)
        loss.backward()
        grads[name] = (loss.item(), torch.cat([q.grad.flatten().float().cpu() for q in model.parameters()]))
        print(f"  {name} : loss {loss.item():.5f} ; |grad| {grads[name][1].norm():.4e} ; "
              f"dtype des poids {next(model.parameters()).dtype}")
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()
    ref = grads["cpu fp32"][1]
    for name in ("gpu fp32", "gpu bf16"):
        g = grads[name][1]
        cos = F.cosine_similarity(g, ref, dim=0).item()
        print(f"  {name} vs cpu : cosinus des gradients {cos:.5f} (attendu > 0.999 en fp32, > 0.98 en bf16)")

    print("\n=== 5. BART-large seul : sur-apprentissage d'un batch (la loss doit tomber vers 0) ===")
    for kind in (("fused", "manual") if dev == "cuda" else ("foreach", "manual")):
        torch.manual_seed(0)
        model = BartForConditionalGeneration.from_pretrained(args.generator, dtype=torch.float32).to(dev)
        model.train()
        opt = make_optimizer([{"params": model.parameters(), "weight_decay": 0.0}], args.lr, 1e-8, kind, dev)
        traj = []
        for step in range(args.steps):
            loss = loss_of(model, dev, True)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            opt.step()
            if step % 5 == 0 or step == args.steps - 1:
                traj.append(f"{step}:{loss.item():.2f}")
        print(f"  AdamW {kind:6s} lr={args.lr} : " + "  ".join(traj))
        del model, opt
        if dev == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
