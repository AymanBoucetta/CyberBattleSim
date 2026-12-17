#!/usr/bin/env bash
# Phase 6a : défenseur appris (scan + réimage) contre un attaquant figé (MaskablePPO réglé contre M1).
# 5 graines ; pour chacune : attaquant figé (100 000 pas), défenseur (500 000 pas, 5 points de contrôle), références.
# Durée estimée sur 12 cœurs avec 5 processus : environ 45 min à 1 h. Reprenable : relancer reprend les graines manquantes.
# Prérequis : results/tune_best.json (phase 5b), déjà présent sur ta machine.
#   tmux new -s phase6a
#   bash scripts/phase6a.sh
set -euo pipefail
cd "$(dirname "$0")/.."
uv sync
uv run python -m efm.run_blue --seeds 5 --timesteps 500000 --checkpoints 5 --workers "${WORKERS:-5}" --machine "${MACHINE:-ayman}"
uv run python -m efm.run_blue --report
echo "== terminé. Envoie results/blue_${MACHINE:-ayman}.jsonl et results/blue.md =="
