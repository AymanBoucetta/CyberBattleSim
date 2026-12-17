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

## Phase 5c : les réglages tiennent-ils face aux autres défenseurs ? (20 entraînements de plus, 135 au total)

Mêmes réglages (essai 22, trouvés contre M1), 5 graines, 100 000 pas. `cred-lookup` est l'agent scripté de la phase 4.

| Défenseur | cred-lookup | Référence | `+hp` | Welch / Mann-Whitney |
|---|---|---|---|---|
| M1 (10 graines) | 83 % | 37 % [23, 51] | **84 % [76, 92]** | p = 1,4e-5 / 3e-4 |
| M2 | 47 % | 0 % (0, 0, 0, 0, 0) | 10 % [0, 22] (1, 0, 2, 2, 0) | p = 0,09 / 0,07 : non significatif |
| M3 | 20 % | 4 % (0, 1, 0, 1, 0) | 2 % (0, 0, 1, 0, 0) | p = 0,55 / 0,60 : aucun effet |
| D1 | 0 % | 0 % | 0 % | – |

Courbes moyennes de `+hp` (25k, 50k, 75k, 100k pas) : M2 0 %, 4 %, 8 %, 10 % ; M3 0 %, 2 %, 2 %, 2 % ; D1 0 % partout.

**Lecture.**
- **Les réglages ne se transfèrent pas.** Le gain spectaculaire contre M1 disparaît contre M2 et M3. L'agent réglé reste très loin de l'agent scripté (10 % contre 47 % face à M2).
- Contre M2, la tendance est positive (0 % → 10 %, la courbe monte encore), mais 5 graines ne suffisent pas pour conclure.
- Contre D1, personne ne gagne, même l'agent scripté : D1 est hors de portée pour ce réseau.
- `+hp` subit autant ou plus de réinstallations par épisode (M2 82,5 contre 81,0 ; M3 103,9 contre 88,4 ; D1 129,1 contre 112,7).
- Deux explications possibles, **non départagées** : (1) les réglages sont propres à M1 ; (2) 100 000 pas ne suffisent pas face à un défenseur plus fort. Les tester demande soit un réglage contre M2, soit un budget de 500 000 pas.

## Phase 5d : un budget plus long suffit-il contre M2 ? (5 entraînements de plus, 140 au total)

`+hp` (réglages de l'essai 22) contre M2, 5 graines, **500 000 pas**, 8 points d'évaluation. Référence : MaskablePPO par défaut à 500 000 pas (phase 4).

| Variante contre M2 | 100 000 pas | 500 000 pas | Par graine à 500k (sur 10) |
|---|---|---|---|
| Référence | 0 % | 14 % [0, 46] | 0, 1, 0, 6, 0 |
| `+hp` | 10 % [0, 22] | 6 % [0, 23] | 0, 0, 0, 0, 3 |

`+hp` contre référence à 500k : Welch p = 0,56, Mann-Whitney p = 0,61. `+hp` à 500k contre `+hp` à 100k : p = 0,61.

Courbe moyenne de `+hp` (62,5k → 500k) : 10 %, 6 %, 4 %, 2 %, 0 %, 2 %, 2 %, 6 %. Quatre graines sur cinq tombent à 0 % dès 250 000 pas ; une seule remonte à 3/10 en fin de course.

**Lecture.**
- **Allonger le budget n'aide pas.** Rien ne dépasse les 10 % atteints à 100 000 pas, et l'agent réglé ne fait pas mieux que la référence.
- **Le schéma est celui de la phase 4 contre M1** : un pic précoce puis un effondrement. C'est cohérent avec l'hypothèse de non-stationnarité, sans la prouver.
- **L'hypothèse « budget trop court » est donc écartée** pour ces réglages. Reste : les réglages sont propres à M1, ou M2 demande autre chose qu'un réglage d'hyperparamètres (mémoire, observation plus riche, autre algorithme).
- Les épisodes réussis à 500 000 pas sont très courts (13 à 14 pas en moyenne) : quand l'agent gagne, il gagne vite, ce qui suggère une stratégie rapide qui marche parfois, pas une adaptation au défenseur. Simple observation, non testée.

## Phase 5e : réglage directement contre M2, avec Optuna (48 runs de réglage + 20 entraînements, 160 au total)
`scripts/phase5e.sh`. 24 essais Optuna (TPE, 8 premiers aléatoires) contre M2, graines de réglage 100 et 101, 100 000 pas. Essais imposés : n° 0 = défaut, n° 1 = configuration retenue contre M1.

### Réglage (validation)
Essai retenu : **n° 12**, 47,5 % en validation (40 % et 55 % sur les deux graines) ; défaut : 5 % ; configuration M1 : 20 %. Quatorze essais sur 24 restent à 5 % ou moins. Configuration 12 : learning_rate 4,1e-4, ent_coef 1,8e-4, n_steps 512, batch_size 256, gamma 0,981, gae_lambda 0,915.

### Test (graines 0 à 9, contre M2)
| Agent | Succès [IC95] | Par graine (sur 10) |
|---|---|---|
| Défaut | 6 % [0, 16] | 0, 0, 0, 0, 0, 0, 0, 2, 0, 4 |
| Réglé contre M1 (`+hp`) | 9 % [3, 15] | 1, 0, 2, 2, 0, 0, 1, 0, 1, 2 |
| Réglé contre M2 (`+hp=M2`) | 4 % [0, 9] | 0, 0, 2, 1, 0, 0, 1, 0, 0, 0 |

`+hp=M2` contre défaut : Welch p = 0,68 ; contre `+hp` : p = 0,18. Aucune différence.

### Lecture
- **Le réglage contre M2 échoue : 47,5 % en validation, 4 % en test.** C'est la malédiction du gagnant poussée à l'extrême.
- **Pourquoi : contre M2, le score d'un essai dépend surtout de la graine, pas des hyperparamètres.** Corrélation de rang entre les deux graines de réglage d'un même essai : **0,42 contre M2**, contre **0,84 contre M1**. Exemples : essai 21 = 65 % puis 5 %, essai 7 = 60 % puis 0 %. Avec deux graines par essai, le classement contre M2 est surtout du bruit ; contre M1, il était fiable, d'où le transfert 97,5 % → 84 %.
- **L'importance des hyperparamètres (PED-ANOVA, gae_lambda 0,61) n'est donc pas interprétable ici** : elle est calculée sur des scores bruités.
- **Conclusion de la phase 5 contre M2** : ni le budget (5d) ni le réglage (5e) ne font décoller MaskablePPO. Toutes les variantes restent sous 10 %, loin de l'agent scripté (47 %). La limite semble venir de l'approche (politique sans mémoire face à un environnement non stationnaire), pas des réglages. Hypothèse, non testée.
- **Leçon de méthode** : avant de régler, mesurer si deux graines d'une même configuration sont d'accord. Sinon, il faut plus de graines par essai (au prix du temps de calcul).

## Ce qui reste ouvert
- Contre M2 : plus de graines par essai pour un réglage fiable, ou une politique avec mémoire (RecurrentPPO).
- Piste d'architecture : politique récurrente (RecurrentPPO) pour faire face au défenseur qui change l'environnement.
- Ablation par hyperparamètre (n_steps, gamma, gae_lambda) pour savoir ce qui compte.
- Réglages trouvés sur M1 seulement : la phase 5c montre qu'ils ne valent pas pour M2 et M3 à 100 000 pas.
- DQN n'a jamais été réglé.

Choix faits à la main : pénalités 0,1 et 1 ; intervalles de recherche (`efm.tune.SPACE`) ; recherche aléatoire plutôt qu'Optuna ; 24 essais.

## Reproduire
```bash
bash scripts/phase5b.sh
uv run python -m efm.report_train
```
