# Phase 3 : Comparaison des algorithmes de l'attaquant

**But.** Savoir quel algorithme apprend, et pourquoi.

## Ce qui a été fait
- Outillage d'entraînement parallèle et reprenable : `efm.train`, `efm.run_train`, `efm.report_train`.
- Trois algorithmes : **MaskablePPO** (avec masque), **PPO** (sans masque), **DQN**.
- 5 graines, 10 épisodes d'évaluation par graine, évaluation **stochastique**.
- Correction du but de `toyctf-small` : `own_atleast=6, own_atleast_percent=0.0` (test `tests/test_toyctf_goal.py`).

**Point méthodologique.** L'évaluation déterministe (argmax) donnait 0/10 pour MaskablePPO contre 10/10 en stochastique sur le même modèle : tous les algorithmes sont donc évalués en stochastique.

## Résultats (chain-4, sans défenseur sauf mention)
| Algorithme | 100 000 pas | 500 000 pas |
|---|---|---|
| MaskablePPO | 100 % (≈ 98 % dès 25 000 pas) ; face à D0 : 96 % | non testé |
| PPO sans masque | 0 % | 100 % (5 graines sur 5, décollage entre 125 000 et 375 000 pas) |
| DQN | 0 % | 0 % |

Courbes : `../../docs/resultats/train_curves_100000.png` et `train_curves_500000.png`. Tableaux : `../../docs/resultats/train.md`. Données brutes : `../../docs/resultats/train_ayman.jsonl`.

## Conclusions
- Le masque d'actions donne un gain d'efficacité d'échantillons d'environ 10×.
- DQN est non concluant avec la configuration testée.
- Cela ne montre **pas** que MaskablePPO bat cred-lookup : les intervalles se recouvrent.

## Limites
Un seul réseau fixe (mémorisation possible ; généralisation en Phase 6). La colonne « retour » n'est pas comparable entre défenseurs.

## Reproduire
```bash
uv run python -m efm.run_train --algos maskable-ppo,ppo,dqn --defenders none,D0 --seeds 5 --timesteps 100000 --workers 4 --machine local
uv run python -m efm.run_train --algos ppo,dqn --defenders none --timesteps 500000 --workers 4 --machine local
uv run python -m efm.report_train
```
