#!/usr/bin/env bash
# Hot-swap, étape 3 : attend la fin des figures (GPU et RAM), puis évalue le modèle NQ avec les index 2016 et 2018,
# en RAG-Sequence puis en RAG-Token. Résultats : results/hotswap/hotswap_*.json
cd "$(dirname "$0")/.."   # racine du dépôt
echo "=== attente de la fin des figures : $(date '+%a %d %H:%M')"
while pgrep -f run_figures.py > /dev/null; do sleep 300; done
for m in sequence token; do
  r=runs/m_nq_seq; [ $m = token ] && r=runs/m_nq_tok
  if ls results/hotswap/hotswap_$(basename $r)_${m}_k*.json > /dev/null 2>&1; then echo "=== $m : déjà fait"; continue; fi
  echo "=== hot-swap $m : $(date '+%a %d %H:%M')"
  OMP_NUM_THREADS=8 python -u scripts/hotswap/evaluate_hotswap.py --run $r --mode $m
done
echo "=== fini : $(date '+%a %d %H:%M')"
