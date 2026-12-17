#!/usr/bin/env bash
# Phase 5e : réglage des hyperparamètres directement contre M2, avec Optuna (TPE), puis test sur les graines 0 à 9.
# Durée estimée sur 12 cœurs (4 processus) : 3 h de réglage + 1 h 15 de test. Reprenable : relancer ce script
# reprend là où il s'est arrêté (le réglage reprend dans son journal Optuna, les entraînements déjà faits sont ignorés).
#   tmux new -s phase5e
#   bash scripts/phase5e.sh
set -euo pipefail
cd "$(dirname "$0")/.."
W="${WORKERS:-4}"
M="${MACHINE:-ayman}"

echo "== D. Réglage contre M2 avec Optuna (graines 100 et 101, jamais utilisées pour le test) =="
uv run python -m efm.tune --method optuna --defender M2 --tag M2 --trials 24 --workers "$W"
uv run python -m efm.tune --tag M2 --best

echo "== E. Réglage M2 contre réglage M1 et défaut, contre M2, graines de test 0 à 9 =="
uv run python -m efm.run_train --algos "maskable-ppo,maskable-ppo+hp,maskable-ppo+hp=M2" --defenders M2 \
  --seeds 10 --timesteps 100000 --checkpoints 4 --workers "$W" --machine "$M"

uv run python -m efm.report_train
echo "== terminé. Envoie results/train_${M}.jsonl, results/tune_M2.jsonl, results/tune_M2.md et results/tune_best_M2.json =="
