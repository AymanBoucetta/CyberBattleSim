#!/usr/bin/env bash
# Phase 5b : suite de l'ablation + réglage des hyperparamètres, enchaînés (environ 4 h sur 12 cœurs).
# Reprenable : si ça s'arrête, relancer ce script ignore tout ce qui est déjà fait.
#   tmux new -s phase5b
#   bash scripts/phase5b.sh
set -euo pipefail
cd "$(dirname "$0")/.."
W="${WORKERS:-4}"
M="${MACHINE:-ayman}"
RUN="uv run python -m efm.run_train --defenders M1 --timesteps 100000 --workers $W --machine $M"

echo "== A. Furtivité avec des pénalités plus faibles (0,1 et 1) =="
$RUN --algos "maskable-ppo+stealth=0.1,maskable-ppo+stealth=1" --seeds 5 --checkpoints 8

echo "== B. Référence sur 10 graines (les graines 0 à 4 existent déjà et sont ignorées) =="
$RUN --algos maskable-ppo --seeds 10 --checkpoints 4

echo "== C. Curriculum sur 10 graines =="
$RUN --algos "maskable-ppo+curr" --seeds 10 --checkpoints 8

echo "== D. Réglage des hyperparamètres (graines 100 et 101, jamais utilisées pour le test) =="
uv run python -m efm.tune --trials 24 --workers "$W"
uv run python -m efm.tune --best

echo "== E. Configuration réglée contre la configuration par défaut, graines de test 0 à 9 =="
$RUN --algos "maskable-ppo+hp" --seeds 10 --checkpoints 4

uv run python -m efm.report_train
echo "== terminé. Envoie results/train_${M}.jsonl, results/tune.jsonl et results/tune_best.json =="
