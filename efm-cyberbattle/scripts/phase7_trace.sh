#!/usr/bin/env bash
# Phase 7e : trace pas à pas des 3 modèles de la phase 7b sur les réseaux cycliques, contre M1.
# Usage : MODELS=~/projets/phase7d/efm-cyberbattle/results/models ./scripts/phase7_trace.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
MODELS=${MODELS:?"indique le dossier des modèles : MODELS=<dossier>/results/models"}
uv sync --quiet
for s in 0 1 2; do
  uv run python -m efm.phase7_trace --model "$MODELS/phase7_M1_s$s.zip" --episodes "${EPISODES:-10}" --budget 1000 &
done
wait
echo "== TERMINÉ : results/phase7_trace_ayman.jsonl =="
