"""Diagnostic des NaN pendant l'entraînement (à lancer avec le GPU).

Phase A : SANS aucune mise à jour des poids, on calcule la loss sur 40 batchs de vraies questions NQ
          (mode train, bf16). Si des NaN apparaissent ici, la cause est l'entrée ou le calcul,
          pas l'optimiseur. Pour chaque batch NaN : même calcul en fp32, puis ligne (question, document)
          fautive avec son texte.
Phase B : un pas AdamW (lr 1e-6) sur un batch sain, puis vérification que tous les poids sont finis
          et que la loss du même batch reste finie.

  python diagnose_nan.py --bf16
"""
import os as _os, sys as _sys  # racine du dépôt dans le path (import du paquet rag)
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..")))
import argparse

import rag.common  # noqa: F401
import torch
import torch.nn.functional as F

from rag.build import add_model_args, autocast, build_model
from rag.data import load_split
from rag.model import rag_nll, shift_right


def batch_loss(m, qs, ys, args, ret=None, use_amp=True, mode="sequence"):
    ctx = autocast(args) if use_amp else torch.autocast("cuda" if "cuda" in args.device else "cpu", enabled=False)
    with ctx:
        if ret is None:
            ret = m.retrieve(qs, args.n_docs, train_retriever=True)
        dlp = F.log_softmax(ret.doc_scores.float(), -1)
        inp, attn = m.build_generator_inputs(qs, ret.titles, ret.texts)
        lab = m.tokenize_targets(ys, 32)
        nll, _ = rag_nll(m.generator, inp, attn, lab, dlp, mode)
    return nll, ret, inp, attn, lab


@torch.no_grad()
def bad_rows(m, inp, attn, lab, K, args, use_amp):
    ctx = autocast(args) if use_amp else torch.autocast("cuda" if "cuda" in args.device else "cpu", enabled=False)
    dec = shift_right(lab).repeat_interleave(K, 0)
    with ctx:
        logits = m.generator(input_ids=inp, attention_mask=attn, decoder_input_ids=dec, use_cache=False).logits
        enc = m.generator.get_encoder()(input_ids=inp, attention_mask=attn).last_hidden_state
    rows_logits = (~torch.isfinite(logits.float())).flatten(1).any(1).nonzero().flatten().tolist()
    rows_enc = (~torch.isfinite(enc.float())).flatten(1).any(1).nonzero().flatten().tolist()
    return rows_logits, rows_enc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--n_batches", type=int, default=40)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--n_docs", type=int, default=5)
    add_model_args(p)
    args = p.parse_args()
    torch.manual_seed(0)
    m = build_model(args)
    train = load_split(args.data_dir, "nq", "train", args.n_batches * args.batch_size)
    m.generator.train()
    m.q_encoder.train()
    K = args.n_docs

    print("\n=== Phase A : loss sans mise à jour des poids ===", flush=True)
    n_nan, healthy = 0, None
    for i in range(args.n_batches):
        b = train[i * args.batch_size:(i + 1) * args.batch_size]
        qs, ys = [e["input"] for e in b], [e["targets"][0] for e in b]
        nll, ret, inp, attn, lab = batch_loss(m, qs, ys, args)
        ok = torch.isfinite(nll).item()
        print(f"  batch {i:2d} : loss {nll.item():9.4f} | longueur entrée max {inp.size(1)}", flush=True)
        if ok:
            healthy = healthy or (qs, ys)
            continue
        n_nan += 1
        nll32, *_ = batch_loss(m, qs, ys, args, ret=ret, use_amp=False)
        print(f"    -> NaN en bf16 ; même batch en fp32 : loss {nll32.item():.4f}")
        for amp in (True, False):
            rl, re_ = bad_rows(m, inp, attn, lab, K, args, amp)
            print(f"    {'bf16' if amp else 'fp32'} : lignes avec logits non finis {rl} ; encodeur non fini {re_}")
            for r in rl[:3]:
                n_tok = int(attn[r].sum())
                print(f"      ligne {r} (question {r // K}, doc {r % K}, {n_tok} tokens) : "
                      f"{m.gen_tok.decode(inp[r][:n_tok])[:400]!r}")
        if n_nan >= 3:
            break
    print(f"\nPhase A : {n_nan} batch(s) NaN sur {i + 1}")

    if healthy is None:
        print("Aucun batch sain : phase B ignorée.")
        return
    print("\n=== Phase B : un pas d'optimiseur (plusieurs implémentations) ===", flush=True)
    qs, ys = healthy
    named = [(n, p_) for n, p_ in list(m.generator.named_parameters()) +
             [("q." + n, p_) for n, p_ in m.q_encoder.named_parameters()] if p_.requires_grad]
    params = [p_ for _, p_ in named]
    m.zero_grad(set_to_none=True)
    nll, ret, *_ = batch_loss(m, qs, ys, args)
    nll.backward()
    nonfinite = [n for n, p_ in named if p_.grad is not None and not torch.isfinite(p_.grad).all()]
    gmax = max(p_.grad.abs().max().item() for p_ in params if p_.grad is not None)
    print(f"  loss {nll.item():.4f} ; gradients non finis : {nonfinite[:5]} ; |grad| max = {gmax:.3e}")
    saved_w = [p_.detach().clone() for p_ in params]
    saved_g = [None if p_.grad is None else p_.grad.detach().clone() for p_ in params]

    variants = [("AdamW défaut", dict()), ("AdamW foreach=False", dict(foreach=False))]
    if "cuda" in args.device:
        variants.append(("AdamW fused=True", dict(fused=True)))
    for name, kw in variants:
        with torch.no_grad():
            for p_, w, g in zip(params, saved_w, saved_g):
                p_.copy_(w)
                p_.grad = None if g is None else g.clone()
        opt = torch.optim.AdamW(params, lr=1e-6, **kw)
        opt.step()
        bad = [n for n, p_ in named if not torch.isfinite(p_).all()]
        delta = max((p_.detach() - w).abs().max().item() for p_, w in zip(params, saved_w))
        print(f"  {name:22s} : {len(bad)} tenseurs non finis après le pas {bad[:3]} ; "
              f"variation max des poids {delta:.3e} (attendu ~1e-6)", flush=True)
        del opt
    with torch.no_grad():
        for p_, w in zip(params, saved_w):
            p_.copy_(w)

    print(f"\n  dtype par défaut : {torch.get_default_dtype()} ; device par défaut : "
          f"{torch.get_default_device() if hasattr(torch, 'get_default_device') else '?'} ; torch {torch.__version__}")

    print("\n=== Phase C : arithmétique GPU contre CPU ===", flush=True)
    torch.manual_seed(0)
    x = torch.randn(4096, 4096)
    y = torch.randn(4096, 4096)
    dev = args.device
    checks = {
        "matmul": (x @ y, (x.to(dev) @ y.to(dev)).cpu()),
        "sqrt(x^2)+div": ((x * x).sqrt() / (y.abs() + 1e-8), ((x.to(dev) ** 2).sqrt() / (y.to(dev).abs() + 1e-8)).cpu()),
        "foreach_addcdiv": (None, None),
    }
    a = [x.clone(), y.clone()]
    ag = [t.to(dev) for t in a]
    torch._foreach_addcdiv_(a, [t * 0.5 for t in a], [t.abs() + 1.0 for t in a], value=-1e-3)
    torch._foreach_addcdiv_(ag, [t * 0.5 for t in ag], [t.abs() + 1.0 for t in ag], value=-1e-3)
    checks["foreach_addcdiv"] = (a[0], ag[0].cpu())
    for name, (ref, got) in checks.items():
        err = (ref - got).abs().max().item()
        rel = err / (ref.abs().max().item() + 1e-12)
        print(f"  {name:16s} : finis={bool(torch.isfinite(got).all())} ; erreur relative max {rel:.2e}")

if __name__ == "__main__":
    main()
