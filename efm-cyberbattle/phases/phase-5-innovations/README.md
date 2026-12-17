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

## Phase 5b : résultats finaux (115 entraînements, `scripts/phase5b.sh`)

MaskablePPO contre M1, 100 000 pas, 10 épisodes d'évaluation par graine au dernier point. Tests de Welch et de Mann-Whitney contre la référence sur **10 graines** (0 à 9).

| Variante | Graines | Succès [IC95] | Par graine (sur 10) | Welch / Mann-Whitney |
|---|---|---|---|---|
| Référence | 10 | 37 % [23, 51] | 5, 4, 6, 2, 2, 7, 1, 5, 3, 2 | – |
| `+curr` | 10 | 41 % [27, 55] | 3, 6, 5, 4, 5, 0, 2, 4, 5, 7 | p = 0,66 / 0,62 : aucun effet |
| `+stealth=0.1` | 5 | 34 % [11, 57] | 3, 6, 4, 3, 1 | p = 0,78 / 0,90 : aucun effet |
| `+stealth=1` | 5 | 34 % [0, 72] | 7, 0, 3, 6, 1 | p = 0,85 / 0,85 : aucun effet |
| `+stealth` (10) | 5 | 8 % [0, 18] | 0, 0, 2, 1, 1 | p = 0,002 / 0,009 : pire |
| `+best+curr+stealth` | 5 | 12 % [0, 26] | 3, 0, 1, 1, 1 | p = 0,008 / 0,02 : pire |
| **`+hp`** | 10 | **84 % [76, 92]** | 10, 7, 10, 8, 7, 7, 9, 8, 9, 9 | **p = 1,4e-5 / 3e-4 : nettement meilleur** |

### Réglage des hyperparamètres (étape D)
Recherche aléatoire, 24 essais × 2 graines de réglage (100, 101), jamais les graines de test. Essai retenu : **22**, 97,5 % en validation (configuration par défaut : 40 %).

| Hyperparamètre | Défaut (phase 3) | Essai 22 |
|---|---|---|
| learning_rate | 3e-4 | 3,14e-4 |
| ent_coef | 0,01 | 9,94e-3 |
| n_steps | 1024 | **2048** |
| batch_size | 256 | 256 |
| gamma | 0,99 | **0,998** |
| gae_lambda | 0,95 | **0,901** |

Les deux configurations ont le même taux d'apprentissage et le même bonus d'entropie. Ce qui change : des rollouts deux fois plus longs (2048), un horizon plus long (gamma 0,998) et un lambda GAE plus bas. On ne sait pas lequel de ces trois changements compte : aucune ablation par hyperparamètre n'a été faite.

## Lecture honnête
- **Le réglage est le seul levier démontré : 37 % → 84 %** sur les graines de test (+47 points, p = 1,4e-5). La pire graine réglée (7/10) égale la meilleure graine de la référence (7/10).
- **Malédiction du gagnant mesurée** : 97,5 % en validation, 84 % en test. Le meilleur de 24 essais était surestimé d'environ 13 points, comme prévu. D'où l'intérêt de ne jamais choisir sur les graines de test.
- **L'échec de la phase 4 venait donc en grande partie des hyperparamètres**, pas seulement de la non-stationnarité.
- **Le curriculum n'a pas d'effet** sur 10 graines (41 % contre 37 %, p = 0,66). Le +8 points de l'ablation 1 était du bruit.
- **La furtivité ne marche à aucune intensité** : 0,1 et 1 ne changent rien, 10 dégrade. Elle ne réduit pas non plus les réinstallations.
- **`+hp` fait moins de réinstallations par épisode (35,5 contre 45,9)** parce qu'il gagne plus vite. Par pas, il en subit un peu plus (0,070 contre 0,058). Ce n'est donc pas un agent plus furtif.
- **Courbe `+hp`** (moyenne sur 10 graines à 25k, 50k, 75k, 100k pas) : 1 %, 24 %, 68 %, 84 %, encore en montée à 100 000 pas.

## Ce qui reste ouvert
- `+hp` contre M2, M3 et D1, et à 500 000 pas.
- Ablation par hyperparamètre (n_steps, gamma, gae_lambda) pour savoir ce qui compte.
- Réglages trouvés sur M1 seulement : rien ne dit qu'ils valent pour les autres défenseurs ou réseaux.
- DQN n'a jamais été réglé.

Choix faits à la main : pénalités 0,1 et 1 ; intervalles de recherche (`efm.tune.SPACE`) ; recherche aléatoire plutôt qu'Optuna ; 24 essais.

## Reproduire
```bash
bash scripts/phase5b.sh
uv run python -m efm.report_train
```
