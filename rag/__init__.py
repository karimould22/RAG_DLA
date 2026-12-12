"""Reproduction de Lewis et al. (2020), "Retrieval-Augmented Generation for
Knowledge-Intensive NLP Tasks", sans RagRetriever / RagModel de HuggingFace.

Modules :
  common     chemins, seed, logs, sys.path pour les paquets --user
  retriever  FAISS + passages Wikipédia + encodeurs DPR (scores différentiables)
  model      modèle RAG : entrées BART, pertes RAG-Sequence et RAG-Token
  decoding   beam/greedy génériques, RAG-Token, RAG-Sequence Thorough/Fast
  metrics    EM (normalisation DPR/SQuAD), regex CuratedTrec, BLEU-1, ROUGE-L, ...
  data       lecture/écriture des JSONL unifiés {id, input, targets}
"""
