#!/usr/bin/env bash
# Phase 6a bis : défenseur appris avec la règle corrigée (attente de 16 pas entre deux réimages d'un même nœud).
# Étape 0 : garde-fou. Si le jeu est dégénéré (un défenseur tricheur sans scan suffit), le script s'arrête AVANT les calculs.
# Puis 5 graines, défenseur 500 000 pas contre l'attaquant figé de la phase 6a (déjà dans results/models/).
# Durée estimée sur 12 cœurs avec 5 processus : environ 1 h. Reprenable.
#   tmux new -s phase6a2
#   bash scripts/phase6a2.sh
set -euo pipefail
cd "$(dirname "$0")/.."
K=16
uv sync
echo "== 0. Garde-fou : le jeu est-il dégénéré avec une attente de $K pas ? =="
uv run python -m efm.check_game --attacker results/models/attacker_hpM1_s0.zip --cooldown "$K"
echo "== 1. Défenseur appris, attente $K =="
uv run python -m efm.run_blue --cooldown "$K" --seeds 5 --timesteps 500000 --checkpoints 5 --workers "${WORKERS:-5}" --machine "${MACHINE:-ayman}"
uv run python -m efm.run_blue --cooldown "$K" --report
echo "== terminé. Envoie results/blue_k${K}_${MACHINE:-ayman}.jsonl et results/blue_k${K}.md =="
