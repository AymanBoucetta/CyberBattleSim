#!/usr/bin/env bash
# Phase 7 complète : un seul attaquant entraîné sur beaucoup de réseaux, testé sur des réseaux JAMAIS vus.
#   7a : sans défenseur   (généralisation pure)
#   7b : contre M1        (généralisation sous pression défensive)
# 3 graines d'attaquant par partie, lancées en parallèle (1 processus = 1 coeur).
# Chaque graine écrit sa ligne dans results/phase7_<défenseur>_ayman.jsonl dès qu'elle finit.
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
STEPS_A=${STEPS_A:-300000}
STEPS_B=${STEPS_B:-600000}
EVAL=${EVAL:-20}

uv sync --quiet
echo "== garde-fou : tests =="
uv run python -m pytest -q tests/test_netspec.py tests/test_blue.py
echo "== 7a (sans défenseur) et 7b (M1) : 6 processus =="
for s in 0 1 2; do
  uv run python -m efm.phase7a --seeds "$s" --timesteps "$STEPS_A" --eval-episodes "$EVAL" --defender none &
  uv run python -m efm.phase7a --seeds "$s" --timesteps "$STEPS_B" --eval-episodes "$EVAL" --defender M1 &
done
wait
echo "== TERMINÉ : results/phase7_none_ayman.jsonl et results/phase7_M1_ayman.jsonl =="
