#!/usr/bin/env bash
# Phase 8 : donne aux 3 modèles PERCEPTRON `mixte` (phase 7f, déjà entraînés) le même examen « réseaux de 9 à 12 machines » que le modèle graphe.
# Sans réentraînement. Usage : MODELS=<dossier contenant phase7f_mixte_s0.zip ...> ./scripts/phase8_eval_mlp.sh
# Sortie : results/phase8_mlp_big_ayman.jsonl
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
: "${MODELS:?donne le dossier des modèles : MODELS=.../results/models}"
for s in 0 1 2; do
  uv run python -m efm.phase8_eval --arch mlp --arm mixte --models-dir "$MODELS" --prefix phase7f_mixte_s --seeds "$s" --out results/phase8_mlp_big_ayman.jsonl &
done
wait
echo "== TERMINÉ : results/phase8_mlp_big_ayman.jsonl =="
