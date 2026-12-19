#!/usr/bin/env bash
# Phase 8 : MÊME expérience que le bras `mixte` de la phase 7f (mêmes réseaux d'entraînement, mêmes graines 0-2, 600 000 pas contre M1,
# mêmes hyperparamètres PPO, même évaluation) mais avec l'observation par machine + la politique graphe. Seule la représentation change.
# Durée : ~3 h (3 processus ; la politique graphe est ~2x plus lente par pas que le perceptron).
# Sortie : results/phase8_ayman.jsonl (+ modèles dans results/models/phase8_mixte_s{0,1,2}.zip)
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv sync --quiet
uv run python -m pytest -q tests/test_graph_policy.py tests/test_netgen_cyclic.py tests/test_netspec.py
for s in 0 1 2; do
  uv run python -m efm.phase7f --arch graph --arm mixte --seed "$s" --timesteps "${STEPS:-600000}" --out results/phase8_ayman.jsonl &
done
wait
echo "== TERMINÉ : results/phase8_ayman.jsonl =="
