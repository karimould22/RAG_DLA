#!/usr/bin/env bash
# Relance automatiquement run_table6.py s'il est tué (manque de mémoire, etc.) : il reprend où il en était.
cd "$(dirname "$0")/.."   # racine du dépôt
rm -f runs/*/last/state.pt.tmp   # sauvegardes de reprise interrompues (incomplètes)
for i in $(seq 1 20); do
  echo "=== lancement n°$i : $(date '+%a %d %H:%M')"
  OMP_NUM_THREADS=8 python -u experiments/run_table6.py "$@"
  code=$?
  if [ $code -eq 0 ]; then echo "=== fini : $(date '+%a %d %H:%M')"; break; fi
  if [ $code -eq 3 ]; then echo "=== GPU non visible : arrêt"; break; fi
  echo "=== arrêt brutal (code $code) : $(date '+%a %d %H:%M') ; relance dans 2 min"
  rm -f runs/*/last/state.pt.tmp
  sleep ${RAG_RESTART_SLEEP:-120}
done
