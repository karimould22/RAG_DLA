"""Prédiction sur une liste d'exemples (utilisée par evaluate.py et pour le dev pendant train.py)."""
import time

import torch
import torch.nn.functional as F

from .common import chunks, get_logger
from .data import CLS_TASKS, FEVER_LABELS, FEVER_VERBALIZER
from .decoding import classify, decode_tokens, rag_sequence_decode, rag_token_decode

log = get_logger()


@torch.no_grad()
def predict(model, task, examples, k, mode, num_beams=1, thorough=True, max_new_tokens=32,
            min_new_tokens=2, batch_size=8, amp=None, log_every=50, return_docs=False):
    model.eval()
    preds, docs = [], []
    label_seqs = None
    if task in CLS_TASKS:
        names = FEVER_LABELS[task]
        label_seqs = model.gen_tok([FEVER_VERBALIZER[n] for n in names])["input_ids"]
    t0 = time.time()
    for bi, batch in enumerate(chunks(examples, batch_size)):
        questions = [ex["input"] for ex in batch]
        with (amp if amp is not None else torch.autocast("cpu", enabled=False)):
            ret = model.retrieve(questions, k, train_retriever=False)
            doc_lp = F.log_softmax(ret.doc_scores.float(), dim=-1)
            input_ids, attn = model.build_generator_inputs(questions, ret.titles, ret.texts)
            if task in CLS_TASKS and model.cls_head is not None:   # annexe E
                marg = torch.logsumexp(model.cls_logprobs(questions, ret) + doc_lp[:, :, None], dim=1)
                preds += [names[i] for i in marg.argmax(1).tolist()]
            elif task in CLS_TASKS:                                  # verbalisation (ancienne méthode)
                idx = classify(model.generator, input_ids, attn, doc_lp, label_seqs)
                preds += [names[i] for i in idx]
            elif mode == "token":
                seqs = rag_token_decode(model.generator, input_ids, attn, doc_lp, num_beams=num_beams,
                                        max_new_tokens=max_new_tokens, min_new_tokens=min_new_tokens)
                preds += decode_tokens(model.gen_tok, seqs)
            else:
                seqs = rag_sequence_decode(model.generator, input_ids, attn, doc_lp, num_beams=num_beams,
                                           max_new_tokens=max_new_tokens, min_new_tokens=min_new_tokens,
                                           thorough=thorough)
                preds += decode_tokens(model.gen_tok, seqs)
        if return_docs:
            for b in range(len(batch)):
                docs.append({"doc_ids": ret.doc_ids[b].tolist(), "doc_logprobs": doc_lp[b].tolist(),
                             "titles": ret.titles[b]})
        if log_every and (bi + 1) % log_every == 0:
            n = len(preds)
            el = time.time() - t0
            log.info(f"  prédiction {n}/{len(examples)} ({el / n:.2f}s/ex, reste ~{(len(examples) - n) * el / n / 60:.0f} min)")
    return (preds, docs) if return_docs else preds
