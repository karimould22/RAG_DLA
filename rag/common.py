import json
import logging
import os
import random
import site
import sys

# Paquets installés avec `pip install --user` sur le JupyterHub.
_user_site = site.getusersitepackages()
if _user_site not in sys.path:
    sys.path.append(_user_site)

import numpy as np  # noqa: E402
import torch  # noqa: E402

# ---------------------------------------------------------------------------
# Chemins du cluster (modifiables par variables d'environnement)
# ---------------------------------------------------------------------------
WIKI_DIR = os.environ.get("RAG_WIKI_DIR", os.path.expanduser("~/data/datasets/wiki_dpr"))
PASSAGES_GLOB = os.path.join(WIKI_DIR, "data/psgs_w100/no_embeddings/train-*.parquet")
INDEX_EXACT = os.path.join(WIKI_DIR, "index/psgs_w100.nq.HNSW128_SQ8-IP-train.faiss")
INDEX_COMPRESSED = os.path.join(WIKI_DIR, "index/psgs_w100.nq.IVF4096_HNSW128_PQ128-IP-train.faiss")

QUESTION_ENCODER = os.environ.get("RAG_QENC", "facebook/dpr-question_encoder-single-nq-base")
CTX_ENCODER = os.environ.get("RAG_CENC", "facebook/dpr-ctx_encoder-single-nq-base")
GENERATOR = os.environ.get("RAG_GEN", "facebook/bart-large")

# Ids spéciaux de BART (vérifiés dans RagModel.__init__)
BART_BOS, BART_PAD, BART_EOS = 0, 1, 2


def get_logger(name="rag", log_file=None):
    logger = logging.getLogger(name)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(fmt)
        logger.addHandler(h)
    if log_file:
        # Un seul fichier de log à la fois : on ferme celui d'un run précédent du même processus
        # (sinon, dans un notebook, un 2e run écrit encore dans le fichier du 1er, même supprimé).
        path = os.path.abspath(log_file)
        for h in list(logger.handlers):
            if isinstance(h, logging.FileHandler) and h.baseFilename != path:
                logger.removeHandler(h)
                h.close()
        if not any(isinstance(h, logging.FileHandler) for h in logger.handlers):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            fh = logging.FileHandler(path)
            fh.setFormatter(fmt)
            logger.addHandler(fh)
    return logger


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i:i + n]
