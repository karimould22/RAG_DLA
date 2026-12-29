"""Fine-tuning RAG-Sequence / RAG-Token (§2.4).

Exemple (NQ, RAG-Sequence) :
  python train.py --task nq --mode sequence --out_dir runs/nq_seq --bf16 --epochs 10

WQ / CT : initialiser depuis le modèle NQ (§3.1) :
  python train.py --task wq --mode sequence --init runs/nq_seq/best --out_dir runs/wq_seq --bf16
"""
import os as _os, sys as _sys  # racine du dépôt dans le path (import du paquet rag)
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import argparse
import json
import math
import os
import random
import shutil
import time

import rag.common  # noqa: F401  (ajoute le site --user à sys.path)
import numpy as np
import torch

from rag.build import add_model_args, autocast, build_model
from rag.common import get_logger, save_json, set_seed
from rag.data import CLS_TASKS, FEVER_LABELS, FEVER_VERBALIZER, load_split, training_pairs
from rag.metrics import MAIN_METRIC, compute_metrics
from rag.optim import make_optimizer
from rag.predict import predict

DEFAULT_TARGET_LEN = {"msmarco": 64, "jeopardy": 48, "fever3": 8, "fever2": 8}


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True,
                   choices=["nq", "tqa", "wq", "ct", "msmarco", "jeopardy", "fever3", "fever2"])
    p.add_argument("--data_dir", default="data")
    p.add_argument("--mode", choices=["sequence", "token"], required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--n_docs", type=int, default=5, help="K à l'entraînement (papier : 5 ou 10)")
    p.add_argument("--freeze_retriever", action="store_true", help="ablation « Frozen » (Table 6)")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight_decay", type=float, default=0.001)
    p.add_argument("--warmup_steps", type=int, default=500, help="en pas d'optimiseur")
    p.add_argument("--max_grad_norm", type=float, default=0.1)
    p.add_argument("--label_smoothing", type=float, default=0.0)
    p.add_argument("--optimizer", choices=["fused", "manual", "foreach", "loop"], default="fused")
    p.add_argument("--fever_verbalizer", action="store_true",
                   help="FEVER : générer le nom de la classe au lieu de la tête de classification de l'annexe E")
    p.add_argument("--epochs", type=float, default=10)
    p.add_argument("--max_updates", type=int, default=None, help="limite dure en pas d'optimiseur")
    p.add_argument("--max_target_len", type=int, default=None)
    p.add_argument("--no_expand_targets", action="store_true",
                   help="ne pas créer une paire par réponse (annexe D)")
    p.add_argument("--grad_ckpt", action="store_true", help="gradient checkpointing sur BART")
    p.add_argument("--eval_every", type=int, default=None, help="pas d'optimiseur entre deux évals (défaut : 1 époque)")
    p.add_argument("--eval_max", type=int, default=2000, help="nb d'exemples dev pour la sélection")
    p.add_argument("--eval_batch_size", type=int, default=16)
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--train_limit", type=int, default=None)
    p.add_argument("--save_every", type=int, default=500,
                   help="sauvegarde complète (modèle + optimiseur) tous les N pas, dans <out_dir>/last")
    p.add_argument("--resume", action="store_true", help="reprendre depuis <out_dir>/last/state.pt")
    p.add_argument("--keep_last", action="store_true", help="garder <out_dir>/last à la fin (~6 Go)")
    p.add_argument("--stop_after", type=int, default=None, help="(tests) s'arrêter après N pas")
    p.add_argument("--seed", type=int, default=42)
    add_model_args(p)
    return p


def parse():
    return build_parser().parse_args()


def main():
    args = parse()
    os.makedirs(args.out_dir, exist_ok=True)
    log = get_logger(log_file=os.path.join(args.out_dir, "train.log"))
    save_json(vars(args), os.path.join(args.out_dir, "args_resume.json" if args.resume else "args.json"))
    set_seed(args.seed)
    max_tgt = args.max_target_len or DEFAULT_TARGET_LEN.get(args.task, 32)

    train = load_split(args.data_dir, args.task, "train", args.train_limit)
    dev = load_split(args.data_dir, args.task, "dev", args.eval_max)
    pairs = training_pairs(train, expand=not args.no_expand_targets, seed=args.seed)
    log.info(f"{args.task} : {len(train)} exemples d'entraînement -> {len(pairs)} paires ; dev={len(dev)}")

    model = build_model(args)
    if args.grad_ckpt:
        model.generator.gradient_checkpointing_enable()
    train_retriever = not args.freeze_retriever and args.retriever == "dense"
    if args.retriever == "none":
        args.n_docs = 1
    if not train_retriever:
        for p_ in model.q_encoder.parameters():
            p_.requires_grad_(False)

    use_head = args.task in CLS_TASKS and not args.fever_verbalizer
    label_index = None
    if use_head:
        names = FEVER_LABELS[args.task]
        label_index = {FEVER_VERBALIZER[n]: i for i, n in enumerate(names)}
        if model.cls_head is None:
            model.init_cls_head(len(names))
        log.info(f"FEVER : tête de classification (annexe E), classes {names}")
    params = [(n, p_) for n, p_ in [("cls." + n, p_) for n, p_ in
              (model.cls_head.named_parameters() if model.cls_head is not None else [])] +
              list(model.generator.named_parameters()) +
              [("q." + n, p_) for n, p_ in model.q_encoder.named_parameters()] if p_.requires_grad]
    no_decay = ("bias", "layer_norm", "LayerNorm", "layernorm")
    groups = [
        {"params": [p_ for n, p_ in params if not any(nd in n for nd in no_decay)], "weight_decay": args.weight_decay},
        {"params": [p_ for n, p_ in params if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    # 'fused' sur GPU par défaut. Sur le cluster, foreach / boucle ont produit des NaN avec des
    # gradients finis (diagnose_nan.py) ; 'manual' = AdamW en opérations élémentaires (rag/optim.py).
    opt = make_optimizer(groups, args.lr, 1e-8, args.optimizer, args.device)
    log.info(f"Optimiseur : {type(opt).__name__} ({args.optimizer})")
    n_trainable = sum(p_.numel() for _, p_ in params)
    log.info(f"Paramètres entraînés : {n_trainable / 1e6:.0f}M (retriever entraîné : {train_retriever})")

    micro_per_epoch = math.ceil(len(pairs) / args.batch_size)
    updates_per_epoch = math.ceil(micro_per_epoch / args.grad_accum)
    total_updates = int(updates_per_epoch * args.epochs)
    if args.max_updates:
        total_updates = min(total_updates, args.max_updates)
    eval_every = args.eval_every or updates_per_epoch

    def lr_lambda(step):
        if step < args.warmup_steps:
            return (step + 1) / max(1, args.warmup_steps)
        return max(0.0, (total_updates - step) / max(1, total_updates - args.warmup_steps))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    log.info(f"{updates_per_epoch} pas d'optimiseur / époque, {total_updates} au total "
             f"(batch effectif {args.batch_size * args.grad_accum})")

    metric = MAIN_METRIC[args.task]
    best, history = -1.0, []
    amp = autocast(args)

    def evaluate(update):
        nonlocal best
        t0 = time.time()
        preds = predict(model, args.task, dev, k=args.n_docs, mode=args.mode, num_beams=1,
                        thorough=False, max_new_tokens=max_tgt, batch_size=args.eval_batch_size,
                        amp=autocast(args), log_every=0)
        m = compute_metrics(args.task, preds, dev)
        m.update(update=update, minutes=(time.time() - t0) / 60)
        history.append(m)
        save_json(history, os.path.join(args.out_dir, "dev_history.json"))
        log.info(f"[dev @ {update}] {json.dumps(m)}")
        if m[metric] > best:
            best = m[metric]
            model.save(os.path.join(args.out_dir, "best"))
            log.info(f"  nouveau meilleur {metric}={best:.2f} -> {args.out_dir}/best")
        model.generator.train()
        if model.cls_head is not None:
            model.cls_head.train()
        if train_retriever:
            model.q_encoder.train()

    state_path = os.path.join(args.out_dir, "last", "state.pt")

    def save_state(update, epoch, next_i, micro):
        os.makedirs(os.path.dirname(state_path), exist_ok=True)
        st = {
            "q_encoder": model.q_encoder.state_dict(), "generator": model.generator.state_dict(),
            "cls_head": model.cls_head.state_dict() if model.cls_head is not None else None,
            "opt": opt.state_dict(), "sched": sched.state_dict(),
            "update": update, "epoch": epoch, "next_i": next_i, "micro": micro,
            "best": best, "history": history,
            "rng": {"torch": torch.get_rng_state(), "python": random.getstate(), "numpy": np.random.get_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
        }
        torch.save(st, state_path + ".tmp")
        os.replace(state_path + ".tmp", state_path)  # écriture atomique : jamais de fichier à moitié écrit
        log.info(f"  sauvegarde de reprise -> {state_path} (pas {update})")

    update, micro, n_skipped = 0, 0, 0
    epoch, start_i = 0, 0
    if args.resume:
        if not os.path.exists(state_path):
            raise SystemExit(f"--resume : {state_path} introuvable")
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        model.q_encoder.load_state_dict(st["q_encoder"])
        model.generator.load_state_dict(st["generator"])
        if st.get("cls_head") is not None:
            model.cls_head.load_state_dict(st["cls_head"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        update, epoch, start_i, micro = st["update"], st["epoch"], st["next_i"], st["micro"]
        best, history = st["best"], st["history"]
        torch.set_rng_state(st["rng"]["torch"])
        random.setstate(st["rng"]["python"])
        np.random.set_state(st["rng"]["numpy"])
        if st["rng"]["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st["rng"]["cuda"])
        del st
        log.info(f"Reprise au pas {update}/{total_updates} (époque {epoch}, meilleur {metric} = {best:.2f})")
    else:
        evaluate(0)  # Époque 0 : référence avant fine-tuning.

    run_loss = run_nll = 0.0
    t_start, update_start = time.time(), update
    model.generator.train()
    if model.cls_head is not None:
        model.cls_head.train()
    model.q_encoder.train(train_retriever)
    opt.zero_grad(set_to_none=True)
    while update < total_updates:
        pairs = training_pairs(train, expand=not args.no_expand_targets, seed=args.seed + epoch)
        for i in range(start_i, len(pairs), args.batch_size):
            batch = pairs[i:i + args.batch_size]
            qs, ys = [b[0] for b in batch], [b[1] for b in batch]
            with amp:
                if use_head:
                    loss, nll, _ = model.loss_cls(qs, [label_index[y] for y in ys], k=args.n_docs,
                                                  train_retriever=train_retriever)
                else:
                    loss, nll, _ = model.loss(qs, ys, k=args.n_docs, mode=args.mode,
                                              train_retriever=train_retriever, max_target_len=max_tgt,
                                              label_smoothing=args.label_smoothing)
            (loss / args.grad_accum).backward()
            run_loss += loss.item()
            run_nll += nll.item()
            micro += 1
            if micro % args.grad_accum:
                continue
            gnorm = torch.nn.utils.clip_grad_norm_([p_ for _, p_ in params], args.max_grad_norm)
            if not torch.isfinite(gnorm):
                n_skipped += 1
                log.warning(f"gradient non fini au pas {update} : pas sauté ({n_skipped} de suite)")
                opt.zero_grad(set_to_none=True)
                if n_skipped >= 20:
                    raise SystemExit("20 gradients non finis de suite : arrêt (voir train.log)")
                continue
            n_skipped = 0
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            update += 1
            if update % args.log_every == 0:
                el = time.time() - t_start
                done = update - update_start
                n = args.log_every * args.grad_accum
                log.info(f"ep {epoch} | pas {update}/{total_updates} | loss {run_loss / n:.4f} | "
                         f"nll {run_nll / n:.4f} | lr {sched.get_last_lr()[0]:.2e} | "
                         f"{el / done:.2f}s/pas | reste ~{(total_updates - update) * el / done / 3600:.1f} h")
                run_loss = run_nll = 0.0
            if update % eval_every == 0 or update == total_updates:
                evaluate(update)
            if update >= total_updates:
                break
            if args.save_every and update % args.save_every == 0:
                save_state(update, epoch, i + args.batch_size, micro)
            if args.stop_after and update - update_start >= args.stop_after:
                log.info(f"Arrêt demandé après {args.stop_after} pas (--stop_after)")
                return
        epoch += 1
        start_i = 0
    log.info(f"Terminé. Meilleur {metric} dev = {best:.2f}")
    if not args.keep_last and os.path.isdir(os.path.dirname(state_path)):
        shutil.rmtree(os.path.dirname(state_path))  # ~6 Go : inutile une fois l'entraînement fini


if __name__ == "__main__":
    main()
