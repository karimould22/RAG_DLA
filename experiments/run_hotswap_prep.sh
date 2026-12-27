#!/usr/bin/env bash
# Hot-swap : découpage du Wikipédia 2016 (CPU, tout de suite), puis encodage DPR (GPU) dès que la
# Table 6 est terminée. Relance automatique de l'encodage s'il est tué ; il reprend où il en était.
cd "$(dirname "$0")/.."   # racine du dépôt
HS=${HOTSWAP_DIR:-$HOME/hotswap}
echo "=== découpage en passages : $(date '+%a %d %H:%M')"
OMP_NUM_THREADS=4 python -u scripts/hotswap/build_passages.py --db "$HS/data/wikipedia/docs.db" --out_dir "$HS/psgs_w100_2016" || { echo "=== ÉCHEC du découpage"; exit 1; }
echo "=== attente de la fin de la Table 6 : $(date '+%a %d %H:%M')"
while pgrep -f run_table6.py > /dev/null; do sleep 300; done
for i in $(seq 1 10); do
  echo "=== encodage, lancement n°$i : $(date '+%a %d %H:%M')"
  OMP_NUM_THREADS=8 python -u scripts/hotswap/encode_passages.py --passages_dir "$HS/psgs_w100_2016" --out_dir "$HS/emb_2016" "$@"
  code=$?
  if [ $code -eq 0 ]; then echo "=== fini : $(date '+%a %d %H:%M')"; break; fi
  if [ $code -eq 3 ] || [ $code -eq 1 ]; then echo "=== arrêt (code $code)"; break; fi
  echo "=== arrêt brutal (code $code) ; relance dans 2 min"; rm -f "$HS"/emb_2016/*.tmp.npy; sleep ${RAG_RESTART_SLEEP:-120}
done
