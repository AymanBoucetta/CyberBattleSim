# Phase 0 : Préparation de l'environnement

**But.** Avoir un environnement reproductible où le simulateur tourne.

## Ce qui a été fait
- Installation sous WSL2 (Ubuntu 24.04) avec `uv`, Python 3.10, dépendances figées dans `uv.lock`.
- Versions : Gymnasium 0.29.1, NumPy 1.26.4, Stable-Baselines3, sb3-contrib 2.9.2.
- CyberBattleSim est une **dépendance figée** au commit `aebf185ab0a7515f983ee696cb7b71d3fdcd107f`, jamais modifiée (aucun fork de son code).
- Les erreurs d'installation ont été corrigées une par une, puis validées par un test de fumée.

## Fichiers
- `../../pyproject.toml`, `../../uv.lock`, `../../.python-version`
- `../../src/efm/smoke.py` : test de fumée
- `../../tests/test_smoke.py`

## Reproduire
```bash
sudo apt update && sudo apt install -y build-essential
uv sync
uv run pytest -q tests/test_smoke.py
```

## Résultat
Le simulateur tourne et ses tests de fumée passent.
