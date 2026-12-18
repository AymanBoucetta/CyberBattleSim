#!/usr/bin/env bash
# Phase 6b bis : co-entraînement dans le jeu corrigé (src/efm/coevo2.py). 2 bras x 5 graines, 3 cycles de 100 000 pas.
# Prérequis : modèles des phases 6c (6c_long_s*_a3) et 6a bis (blue_k16_vs_hpM1_s*) dans results/models/.
# Étape 0 : garde-fou avec l'attaquant de départ ; le script s'arrête si le jeu est dégénéré.
# Durée estimée sur 12 cœurs avec 8 processus : 2 h à 2 h 30. Reprenable.
#   tmux new -s phase6b2
#   bash scripts/phase6b2.sh
set -euo pipefail
cd "$(dirname "$0")/.."
uv sync
echo "== 0. Garde-fou avec l'attaquant de départ (6c long) =="
uv run python -m efm.check_game --attacker results/models/6c_long_s0_a3.zip --cooldown 16
echo "== 1. Co-entraînement corrigé =="
uv run python -m efm.coevo2 --seeds 5 --cycles 3 --steps 100000 --workers "${WORKERS:-8}" --machine "${MACHINE:-ayman}"
uv run python -m efm.coevo2 --report
echo "== terminé. Envoie results/coevo2_${MACHINE:-ayman}.jsonl et results/coevo2.md =="
