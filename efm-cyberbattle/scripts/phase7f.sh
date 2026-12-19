#!/usr/bin/env bash
# Phase 7f : cycles à l'entraînement. 2 bras (mixte = acycliques + cycliques ; temoin = acycliques seulement) x 3 graines,
# 600 000 pas contre M1, 6 processus en parallèle. Chaque processus écrit sa ligne dès qu'il termine.
# Sortie : results/phase7f_ayman.jsonl ; modèles : results/models/phase7f_<bras>_s<graine>.zip
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
STEPS=${STEPS:-600000}
uv sync --quiet
echo "== garde-fou : tests =="
uv run python -m pytest -q tests/test_netgen_cyclic.py tests/test_netspec.py
for s in 0 1 2; do
  for arm in mixte temoin; do
    uv run python -m efm.phase7f --arm "$arm" --seed "$s" --timesteps "$STEPS" &
  done
done
wait
echo "== TERMINÉ : results/phase7f_ayman.jsonl =="
