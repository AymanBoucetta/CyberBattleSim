#!/usr/bin/env bash
# Phase 7b-détail : même entraînement que la 7b (contre M1, 600 000 pas, 3 graines), mais on garde en plus
#   - le taux de succès réseau par réseau (24 réseaux d'entraînement + 12 jamais vus) AVEC leur taille,
#     pour comparer entraînement et jamais-vus à taille égale ;
#   - le modèle entraîné de chaque graine (results/models/).
# Sortie : results/phase7_detail_M1_ayman.jsonl
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
STEPS=${STEPS:-600000}
EVAL=${EVAL:-20}
uv sync --quiet
for s in 0 1 2; do
  uv run python -m efm.phase7a --seeds "$s" --timesteps "$STEPS" --eval-episodes "$EVAL" --defender M1 \
    --detail --save-dir results/models --out results/phase7_detail_M1_ayman.jsonl &
done
wait
echo "== TERMINÉ : results/phase7_detail_M1_ayman.jsonl =="
