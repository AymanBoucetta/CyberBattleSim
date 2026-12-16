# EFM CyberBattleSim : attaquant RL puissant et robuste

Projet EFM (ISMAGI) : attaquant par renforcement face à des défenseurs de niveaux croissants,
sur [CyberBattleSim](https://github.com/microsoft/CyberBattleSim) (dépendance figée, jamais modifiée).

## Installation (WSL2 / Ubuntu, dossier Linux, pas /mnt/c)

```bash
sudo apt update && sudo apt install -y build-essential   # compilateur C, une seule fois
uv sync                                                  # Python 3.10 + dépendances figées (uv.lock)
uv run pytest                                            # tests rapides
uv run pytest -m slow                                    # + test de fumée d'entraînement
```

## Commandes utiles (phase 2 : baselines)

```bash
# benchmark complet par défaut (5 graines, 2 réseaux, 3 défenseurs, 5 agents) ; reprenable si interrompu
uv run python -m efm.run_baselines --workers 3
uv run python -m efm.report            # écrit results/baselines.md et results/baselines_success.png
```


```bash
uv run python -m efm.bench --env toyctf-small --defender D1 --steps 20000   # pas/seconde
uv run python -m efm.smoke                                                  # entraînement de fumée
```

## Structure

```
src/efm/
  seeding.py        graines GLOBALES (le défenseur natif utilise random/numpy globaux)
  defenders.py      défenseurs D0, D1 (+ compteur de réinstallations) via l'interface native DefenderAgent
  envs/wrappers.py  POINT D'ADAPTATION UNIQUE : observation -> vecteur, action -> Discrete, masque exact
  envs/factory.py   make_env(preset, defender, max_steps)
  evaluate.py       cadre d'évaluation COMMUN : issues (succès / évincé / timeout), IC95, agrégation par graine
  baselines.py      baselines du dépôt (aléatoire, cred-lookup, Q tabulaire, DQL) mesurées avec notre cadre, agents gelés à l'éval
  run_baselines.py  lanceur parallèle reprenable ; report.py : tableau + figure
  bench.py          vitesse de simulation
  smoke.py          entraînement MaskablePPO de quelques minutes
tests/              formes, masque, aller-retour indice<->action, défenseurs, déterminisme, fumée
```

## Règles du projet

1. Ne jamais modifier le code de CyberBattleSim : tout passe par `efm.envs`.
2. Toute expérience commence par `seed_everything(seed)`.
3. Bornes serrées MAIS avec une machine de marge : `maximum_node_count >= nombre réel de machines + 1` (décalage d'un cran du
   simulateur : l'observation déborde dès que tout le réseau est découvert). Voir `ENV_PRESETS`.
3b. Le but de l'attaquant est `efm.envs.factory.ATTACKER_GOAL` (`low_availability=2.0`). Avec le but par défaut du simulateur,
   la victoire est impossible dès qu'un défenseur est présent.
4. Lancer `uv run pytest` et `uv run python -m efm.smoke` avant toute série longue.
5. Dépendances : `uv add ...` puis commit de `uv.lock`. Jamais `pip install`.

## Optionnel : PyTorch version CPU (installation bien plus légère)

Non testé ici : à n'essayer que si l'espace disque pose problème. Ajouter à `pyproject.toml` :

```toml
[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true

[tool.uv.sources]
torch = { index = "pytorch-cpu" }
```
(à fusionner avec la section `[tool.uv.sources]` existante), puis `uv lock && uv sync`.

## Phases
Chaque phase a son README : voir [`phases/README.md`](phases/README.md).
