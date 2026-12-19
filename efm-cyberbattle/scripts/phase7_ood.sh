#!/usr/bin/env bash
# Phase 7d : test sur réseaux cycliques (hors famille d'entraînement), 3 modèles en parallèle.
# Usage : MODELS=~/projets/phase7d/efm-cyberbattle/results/models ./scripts/phase7_ood.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
MODELS=${MODELS:?"indique le dossier des modèles : MODELS=<dossier>/results/models"}
uv sync --quiet
for s in 0 1 2; do
  uv run python -m efm.phase7_ood --model "$MODELS/phase7_M1_s$s.zip" &
done
wait
echo "== TERMINÉ : results/phase7_ood_ayman.jsonl =="
