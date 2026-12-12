# Reproduction du papier RAG — *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*

Reproduction de Lewis et al. (NeurIPS 2020) : modèles **RAG-Sequence** et **RAG-Token**
(retriever DPR + index FAISS de Wikipédia + générateur BART-large), sur les 8 tâches du papier
(NQ, TriviaQA, WebQuestions, CuratedTrec, MS-MARCO, Jeopardy, FEVER-3, FEVER-2), avec les
ablations de la Table 6 (retriever figé, BM25).

Projet du module Deep learning avancé — équipe : **OULD HOCINE Karim - YAHIAOUI Mohamed Amir - SERIDI Haithem**.

## Structure du dépôt

```
rag/          le modèle (retriever, RAG-Sequence / RAG-Token, décodage, métriques)
scripts/      points d'entrée : préparation des données, entraînement, évaluation
  hotswap/    échange d'index Wikipédia 2016 / 2018 (§4.5)
analysis/     scripts qui produisent les tableaux et figures du papier
results/      métriques, tableaux et figures finaux
notebooks/    cellules utilisées sur le cluster GPU
tests/        tests sur petits modèles et diagnostics
docs/         écarts avec le papier, rapport, slides
```
