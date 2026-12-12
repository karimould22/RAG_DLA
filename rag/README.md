# rag/ — le modèle

- `retriever.py` : passages Wikipédia et index FAISS (DPR), BM25
- `model.py` : RAG-Sequence et RAG-Token (marginalisation sur les documents, §2.1)
- `decoding.py` : décodage (Thorough / Fast Decoding, annexe A)
- `metrics.py` : EM, BLEU-1, ROUGE-L, Q-BLEU-1, diversité
- `data.py`, `common.py` : données et utilitaires
