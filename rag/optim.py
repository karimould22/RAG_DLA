"""AdamW écrit à la main avec des opérations élémentaires (mul_, add_, addcmul_, sqrt, addcdiv_).

Sert de solution de repli si les implémentations de torch.optim.AdamW se comportent mal sur un GPU
(cf. diagnose_nan.py / gpu_sanity.py). Mathématiquement identique à torch.optim.AdamW (amsgrad=False).
"""
import math

import torch


class ManualAdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            lr, (b1, b2), eps, wd = group["lr"], group["betas"], group["eps"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["m"] = torch.zeros_like(p, dtype=torch.float32)
                    st["v"] = torch.zeros_like(p, dtype=torch.float32)
                st["step"] += 1
                t = st["step"]
                m, v = st["m"], st["v"]
                m.mul_(b1).add_(g, alpha=1 - b1)
                v.mul_(b2).addcmul_(g, g, value=1 - b2)
                bc1 = 1 - b1 ** t
                bc2 = 1 - b2 ** t
                denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                if wd:
                    p.mul_(1 - lr * wd)
                p.addcdiv_(m.to(p.dtype), denom.to(p.dtype), value=-lr / bc1)
        return None


def make_optimizer(groups, lr, eps, kind, device):
    """kind : 'fused' (défaut sur GPU), 'foreach', 'loop' ou 'manual'."""
    if kind == "manual":
        return ManualAdamW(groups, lr=lr, eps=eps)
    if kind == "fused" and "cuda" in device:
        return torch.optim.AdamW(groups, lr=lr, eps=eps, fused=True)
    if kind == "loop":
        return torch.optim.AdamW(groups, lr=lr, eps=eps, foreach=False)
    return torch.optim.AdamW(groups, lr=lr, eps=eps)
