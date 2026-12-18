#!/usr/bin/env bash
# Phase 6c : co-entraînement équilibré (difficulté adaptative) contre entraînement long contre M1 (src/efm/coevo_adapt.py).
# 2 bras x 5 graines, 3 cycles de 100 000 pas. Part des modèles des phases 6a et 6b (results/models/).
# Durée estimée sur 12 cœurs avec 8 processus : environ 2 h 30. Reprenable.
#   tmux new -s phase6c
#   bash scripts/phase6c.sh
set -euo pipefail
cd "$(dirname "$0")/.."
uv sync
uv run python -m efm.coevo_adapt --seeds 5 --cycles 3 --steps 100000 --workers "${WORKERS:-8}" --machine "${MACHINE:-ayman}"
uv run python -m efm.coevo_adapt --report
echo "== terminé. Envoie results/coevo_adapt_${MACHINE:-ayman}.jsonl et results/coevo_adapt.md =="
