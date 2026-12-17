#!/usr/bin/env bash
# Phase 6b : co-entraînement attaquant / défenseur et question de recherche (voir src/efm/coevo.py).
# 3 bras (coevo, fixe, aleatoire) x 5 graines, 3 cycles de 100 000 pas. Part des modèles de la phase 6a.
# Durée estimée sur 12 cœurs avec 8 processus : 2 h à 3 h. Reprenable.
#   tmux new -s phase6b
#   bash scripts/phase6b.sh
set -euo pipefail
cd "$(dirname "$0")/.."
uv sync
uv run python -m efm.coevo --seeds 5 --cycles 3 --steps 100000 --workers "${WORKERS:-8}" --machine "${MACHINE:-ayman}"
uv run python -m efm.coevo --report
echo "== terminé. Envoie results/coevo_${MACHINE:-ayman}.jsonl et results/coevo.md =="
