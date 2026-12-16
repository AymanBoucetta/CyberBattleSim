# Phase 5 : Innovations de l'attaquant

**But.** Corriger ce qui casse l'attaquant face à un défenseur intermédiaire. Référence : MaskablePPO contre M1, 100 000 pas, **38 %** (cred-lookup : environ 83 %).

## Les trois idées (dans `efm.train`, activées par un suffixe sur le nom de l'algorithme)
| Suffixe | Idée |
|---|---|
| `+best` | garder le meilleur checkpoint, choisi sur 20 épisodes de **validation** (graines séparées du test) |
| `+curr` | curriculum : entraîner contre D0, puis M1, jusqu'au défenseur visé |
| `+stealth` ou `+stealth=0.1` | pénalité de furtivité à l'entraînement : chaque machine réinstallée retire une valeur de la récompense (10 par défaut) |
| `+hp` | hyperparamètres issus du réglage (`results/tune_best.json`, voir `efm.tune`) |

## Résultats de l'ablation 1 (MaskablePPO contre M1, 100 000 pas, 5 graines × 10 épisodes)
| Variante | Succès | Par graine (sur 10) | Test contre la référence |
|---|---|---|---|
| Référence | 38 % | 5, 4, 6, 2, 2 | – |
| `+best` | 48 % | 3, 3, 8, 4, 6 | p = 0,45 : non significatif |
| `+curr` | 46 % | 3, 6, 5, 4, 5 | p = 0,43 : non significatif |
| `+stealth` (10) | **8 %** | 0, 0, 2, 1, 1 | p = 0,02 : nettement pire |
| les trois ensemble | **12 %** | 3, 0, 1, 1, 1 | p = 0,03 : nettement pire |

Tests de Welch et de Mann-Whitney sur les succès par graine.

## Lecture honnête
- **`+best` n'a pas d'effet démontré.** Le meilleur checkpoint était le dernier dans 3 graines sur 5. Le gain apparent vient du bruit : au dernier point seul, la même variante fait déjà 50 %. Le bruit d'un run à l'autre est d'environ ±10 points avec 5 graines.
- **`+curr` : gain possible (46 % contre 38 %) mais non démontré.**
- **`+stealth` à 10 échoue**, sans réduire les réinstallations (47,8 contre 44,1 par épisode). Dans les épisodes réussis elles baissent (16 contre 24) mais il n'y en a que 4. Cause probable, **non démontrée** : 10 points par réinstallation (environ 440 par épisode) écrasent le signal du but. Le réglage a été choisi sans mesure ; on ne peut donc pas distinguer « mauvaise idée » de « pénalité trop forte ».

## Suite (Phase 5b, `scripts/phase5b.sh`, environ 4 h)
A. Furtivité avec des pénalités de 0,1 et de 1. B. Référence sur 10 graines. C. Curriculum sur 10 graines. D. Réglage des hyperparamètres de MaskablePPO (recherche aléatoire, 24 essais, graines de réglage 100 et 101 séparées du test). E. Configuration réglée contre la configuration par défaut, graines 0 à 9.

Choix faits à la main, à justifier dans le rapport : pénalités 0,1 et 1 ; intervalles de recherche (`efm.tune.SPACE`) ; recherche aléatoire plutôt qu'Optuna ; 24 essais.

## Reproduire
```bash
bash scripts/phase5b.sh
uv run python -m efm.report_train
```
