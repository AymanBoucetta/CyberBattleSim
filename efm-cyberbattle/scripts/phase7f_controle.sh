#!/usr/bin/env bash
# Phase 7f, bras contrôle : 24 acycliques d'origine + 24 acycliques supplémentaires de tailles 4-8 (sans cycle). 3 graines, 600 000 pas contre M1.
# Sert à séparer l'effet « cycles » de l'effet « plus de petits réseaux » (comparaison avec le bras mixte, mêmes graines et mêmes réseaux de test).
# Sortie : results/phase7f_controle_ayman.jsonl
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
uv sync --quiet
uv run python -m pytest -q tests/test_netgen_cyclic.py tests/test_netspec.py
for s in 0 1 2; do
  uv run python -m efm.phase7f --arm controle --seed "$s" --timesteps "${STEPS:-600000}" --out results/phase7f_controle_ayman.jsonl &
done
wait
echo "== TERMINÉ : results/phase7f_controle_ayman.jsonl =="
