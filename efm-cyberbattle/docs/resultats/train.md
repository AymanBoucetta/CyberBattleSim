Fin de l'entraînement, évaluation stochastique, 10 épisodes par graine. Moyenne entre graines avec IC95 (Student). Un tableau par budget : les budgets ne sont jamais mélangés.

### chain-4 : budget de 100000 pas

| Défenseur | Algorithme | Succès | Pas jusqu'au but | Retour (hors bonus) | Machines réinstallées | Graines | Durée d'un run |
|---|---|---|---|---|---|---|---|
| none | maskable-ppo | 100 % [100–100] | 153 ± 31 (5) | 495 ± 7 | 0.0 ± 0.0 | 5 | 8.7 min |
| none | ppo | 0 % [0–0] | – | 243 ± 148 | 0.0 ± 0.0 | 5 | 6.2 min |
| none | dqn | 0 % [0–0] | – | 0 ± 1 | 0.0 ± 0.0 | 5 | 5.9 min |
| D0 | maskable-ppo | 96 % [89–100] | 314 ± 77 (5) | 1302 ± 182 | 8.5 ± 3.5 | 5 | 9.3 min |
| D0 | ppo | 0 % [0–0] | – | 202 ± 112 | 7.7 ± 6.0 | 5 | 6.1 min |
| D0 | dqn | 0 % [0–0] | – | 0 ± 1 | 0.0 ± 0.0 | 5 | 5.7 min |
| M1 | maskable-ppo | 37 % [23–51] | 390 ± 126 (10) | 1475 ± 35 | 45.9 ± 4.1 | 10 | 10.5 min |
| M1 | maskable-ppo+best | 48 % [21–75] | 496 ± 91 (5) | 1484 ± 56 | 46.5 ± 12.1 | 5 | 18.7 min |
| M1 | maskable-ppo+best+curr+stealth | 12 % [0–26] | 488 ± 364 (4) | 1513 ± 4 | 44.8 ± 2.5 | 5 | 18.3 min |
| M1 | maskable-ppo+curr | 41 % [27–55] | 415 ± 69 (9) | 1451 ± 53 | 44.6 ± 3.7 | 10 | 12.4 min |
| M1 | maskable-ppo+hp | 84 % [76–92] | 420 ± 67 (10) | 1464 ± 39 | 35.5 ± 5.6 | 10 | 9.5 min |
| M1 | maskable-ppo+stealth | 8 % [0–18] | 392 ± 411 (3) | 1492 ± 60 | 47.8 ± 5.1 | 5 | 12.5 min |
| M1 | maskable-ppo+stealth=0.1 | 34 % [11–57] | 563 ± 176 (5) | 1486 ± 56 | 50.1 ± 4.4 | 5 | 13.0 min |
| M1 | maskable-ppo+stealth=1 | 34 % [0–72] | 559 ± 435 (4) | 1486 ± 56 | 48.1 ± 6.6 | 5 | 13.0 min |
| M2 | maskable-ppo | 6 % [0–16] | 414 ± 422 (2) | 1500 ± 25 | 75.7 ± 6.2 | 10 | 10.5 min |
| M2 | maskable-ppo+hp | 9 % [3–15] | 322 ± 162 (6) | 1510 ± 3 | 84.3 ± 8.0 | 10 | 13.4 min |
| M2 | maskable-ppo+hp=M2 | 4 % [0–9] | 483 ± 742 (3) | 1429 ± 139 | 73.0 ± 8.3 | 10 | 12.7 min |
| M3 | maskable-ppo | 4 % [0–11] | 343 ± 1207 (2) | 1508 ± 3 | 88.4 ± 13.3 | 5 | 9.7 min |
| M3 | maskable-ppo+hp | 2 % [0–8] | 182 (1) | 1509 ± 6 | 103.9 ± 11.5 | 5 | 15.3 min |
| D1 | maskable-ppo | 0 % [0–0] | – | 1505 ± 4 | 112.7 ± 9.7 | 5 | 15.2 min |
| D1 | maskable-ppo+hp | 0 % [0–0] | – | 1506 ± 3 | 129.1 ± 9.2 | 5 | 15.2 min |

#### Pour comparer : agents de référence du dépôt (chain-4, budget : 20 épisodes d'entraînement)

| Défenseur | Agent | Succès | Pas jusqu'au but | Machines réinstallées |
|---|---|---|---|---|

### chain-4 : budget de 500000 pas

| Défenseur | Algorithme | Succès | Pas jusqu'au but | Retour (hors bonus) | Machines réinstallées | Graines | Durée d'un run |
|---|---|---|---|---|---|---|---|
| none | ppo | 100 % [100–100] | 57 ± 21 (5) | 473 ± 2 | 0.0 ± 0.0 | 5 | 24.3 min |
| none | dqn | 0 % [0–0] | – | 1 ± 1 | 0.0 ± 0.0 | 5 | 28.3 min |
| M1 | maskable-ppo | 20 % [0–50] | 38 ± 70 (3) | 1351 ± 342 | 25.5 ± 16.9 | 5 | 47.8 min |
| M2 | maskable-ppo | 14 % [0–46] | 14 ± 3 (2) | 1374 ± 340 | 36.5 ± 17.5 | 5 | 47.6 min |
| M2 | maskable-ppo+hp | 6 % [0–23] | 13 (1) | 1462 ± 175 | 42.9 ± 17.3 | 5 | 48.6 min |

#### Pour comparer : agents de référence du dépôt (chain-4, budget : 20 épisodes d'entraînement)

| Défenseur | Agent | Succès | Pas jusqu'au but | Machines réinstallées |
|---|---|---|---|---|
