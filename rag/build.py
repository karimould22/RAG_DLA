"""Construction du modèle à partir des arguments de ligne de commande (train / evaluate)."""
import os

import torch

from .common import (CTX_ENCODER, GENERATOR, INDEX_COMPRESSED, INDEX_EXACT, PASSAGES_GLOB,
                     QUESTION_ENCODER, get_logger)
from .model import RagModel
from .retriever import DenseIndex, PassageStore, PrecomputedBM25

log = get_logger()


def add_model_args(p):
    g = p.add_argument_group("modèle / mémoire")
    g.add_argument("--init", default=None,
                   help="Checkpoint (dossier avec question_encoder/ et generator/) pour initialiser "
                        "BERT_q et BART, p. ex. le modèle NQ pour WQ et CT (§3.1).")
    g.add_argument("--question_encoder", default=QUESTION_ENCODER)
    g.add_argument("--ctx_encoder", default=CTX_ENCODER)
    g.add_argument("--generator", default=GENERATOR)
    g.add_argument("--retriever", choices=["dense", "bm25", "none"], default="dense",
                   help="'none' = baseline BART seul (sans mémoire non paramétrique)")
    g.add_argument("--bm25_dir", default=None,
                   help="dossier des résultats BM25 précalculés <dir>/<task>/*.bm25.npz (défaut : --data_dir)")
    g.add_argument("--index", default="exact",
                   help="'exact' (HNSW128_SQ8, ~38 Go), 'compressed' (IVF4096 PQ128) ou un chemin .faiss")
    g.add_argument("--ef_search", type=int, default=128)
    g.add_argument("--nprobe", type=int, default=64)
    g.add_argument("--faiss_threads", type=int, default=None)
    g.add_argument("--passages", default=PASSAGES_GLOB, help="glob des fichiers Parquet de passages")
    g.add_argument("--max_source_len", type=int, default=300)
    g.add_argument("--bf16", action="store_true", help="autocast bfloat16 (poids et AdamW restent en fp32)")
    g.add_argument("--device", default="auto",
                   help="'auto' (GPU obligatoire), 'cuda' ou 'cpu' (tests uniquement)")


def resolve_device(args):
    """'auto' exige un GPU : on refuse de lancer un entraînement sur CPU par erreur."""
    if args.device == "auto":
        if not torch.cuda.is_available():
            raise SystemExit(
                "ERREUR : PyTorch ne voit pas de GPU dans ce processus (torch.cuda.is_available() = False).\n"
                f"  python utilisé : {__import__('sys').executable}\n"
                f"  torch {torch.__version__}, compilé pour CUDA {torch.version.cuda}\n"
                "Vérifier le Python du terminal par rapport à celui du notebook, ou passer --device cpu "
                "pour un test volontaire sur CPU.")
        args.device = "cuda"
    log.info(f"Device : {args.device}" + (f" ({torch.cuda.get_device_name(0)})" if args.device == "cuda" else ""))
    return args.device


# Passages (~13 Go) et index (~38 Go) gardés en mémoire entre deux runs du même processus (notebook) :
# pas de rechargement, pas de double occupation de la RAM.
_CACHE = {}


def _cached(key, loader):
    if key not in _CACHE:
        _CACHE[key] = loader()
    else:
        log.info(f"Réutilisation de {key[0]} déjà chargé en mémoire")
    return _CACHE[key]


def build_model(args):
    resolve_device(args)
    store = index = bm25 = None
    if args.retriever != "none":
        store = _cached(("passages", args.passages), lambda: PassageStore.from_parquet(args.passages))
    if args.retriever == "none":
        log.info("Baseline BART : pas de retrieval")
    elif args.retriever == "bm25":
        bm25 = PrecomputedBM25(args.bm25_dir or getattr(args, "data_dir", "data"), getattr(args, "task", None))
    else:
        path = {"exact": INDEX_EXACT, "compressed": INDEX_COMPRESSED}.get(args.index, args.index)
        index = _cached(("index", path, args.ef_search, args.nprobe),
                        lambda: DenseIndex.load(path, ef_search=args.ef_search, nprobe=args.nprobe,
                                                num_threads=args.faiss_threads))
        if index.index.ntotal != len(store):  # alignement ligne à ligne indispensable
            raise RuntimeError(f"Index ({index.index.ntotal}) et passages ({len(store)}) non alignés")

    qenc, gen = args.question_encoder, args.generator
    if args.init:
        qenc = os.path.join(args.init, "question_encoder")
        gen = os.path.join(args.init, "generator")
        log.info(f"Initialisation depuis {args.init}")
    model = RagModel.from_pretrained(qenc, args.ctx_encoder, gen, index=index, store=store, bm25=bm25,
                                     max_source_len=args.max_source_len)
    if args.init and os.path.exists(os.path.join(args.init, "cls_head.pt")):
        model = model.to(args.device)
        model.load_cls_head(os.path.join(args.init, "cls_head.pt"))
    return model.to(args.device)


def autocast(args):
    if args.bf16:
        return torch.autocast(device_type="cuda" if "cuda" in args.device else "cpu", dtype=torch.bfloat16)
    return torch.autocast(device_type="cpu", enabled=False)
