# Compte rendu des phases 0 à 4 : projet EFM CyberBattleSim

Auteur : Ayman Boucetta (ISMAGI, CI3 IA/ML). Encadrant : Pr Khalil Aissa.
Environnement : WSL2 Ubuntu 24.04, Python 3.10, `uv`, CyberBattleSim figé au commit `aebf185ab0a7515f983ee696cb7b71d3fdcd107f`.

Objectif du projet : entraîner un attaquant par apprentissage par renforcement sur CyberBattleSim (Microsoft), le confronter à un défenseur, puis le rendre vraiment puissant et furtif. Les résultats ci-dessous sont mesurés sur le réseau `chain-4` (4 machines).

---

## Phase 0 : Préparation de l'environnement
**But.** Avoir un environnement reproductible qui fait tourner le simulateur.
**Fait.**
- Installation sous WSL2 avec `uv` et un fichier `uv.lock`. Versions figées : Gymnasium 0.29.1, NumPy 1.26.4, Stable-Baselines3, sb3-contrib 2.9.2.
- Les erreurs d'installation ont été corrigées une par une, puis le simulateur a été validé par un test de fumée.
**Choix.** Aucun fork de CyberBattleSim : tout est branché par son interface native.

## Phase 1 : Socle d'architecture et tests
**But.** Une base propre sur laquelle tous les agents se comparent de la même façon.
**Fait.**
- Fabrique d'environnements `efm.envs.factory` avec trois réseaux : `toyctf-small`, `chain-4`, `chain-10`.
- Enveloppes pour SB3 : observation aplatie et **masque d'actions**. Au départ d'un épisode il y a environ 11 868 actions possibles et seulement 3 sont valides.
- Cadre d'évaluation commun (`efm.evaluate`) : succès, éviction, temps écoulé, retour, nombre de machines réinstallées. Statistiques par graine avec intervalle de confiance à 95 %.
- Défenseurs natifs instrumentés (`efm.defenders`) avec compteur de réinstallations.
- Graines fixées pour la reproductibilité. 40 tests automatiques.
**Résultat.** 40 tests passent.

## Phase 2 : Baselines et validation du simulateur
**But.** Mesurer des agents de référence avant d'inventer quoi que ce soit.
**Fait.** 150 runs (réseaux × défenseurs × agents), en 147 min sur ma machine, 12 cœurs.
**Résultats valides (chain-4, agents entraînés 20 épisodes) :**

| Défenseur | cred-lookup | tabular-q | deep-q | random (dépôt) | random valide |
|---|---|---|---|---|---|
| Aucun | 100 % | 66 % | 60 % | 22 % | 6 % |
| D0 (faible) | 100 % | 88 % | 58 % | 0 % | 0 % |
| D1 (agressif) | 0 % | 8 % | 0 % | 0 % | 0 % |

**Problèmes trouvés.**
- **Les 75 runs `toyctf-small` sont invalides.** Le but 100 % est impossible : la solution manuelle complète ne compromet que 6 machines sur 10 (GitHubProject, Sharepoint, Website.Directory et AzureVM ne sont jamais compromises). Le but enregistré par le dépôt lui-même est aussi irréalisable, car le pourcentage vaut 1,0 par défaut. Correction en Phase 3 : `own_atleast=6, own_atleast_percent=0.0`. Ces runs doivent être refaits.
- Le but par défaut du simulateur face à un défenseur n'est gagnable qu'avec `low_availability=2.0`.
- L'éviction mesure 0 % partout : le nœud de départ ne peut pas être réinstallé.

## Phase 3 : Comparaison des algorithmes de l'attaquant
**But.** Savoir quel algorithme apprend, et pourquoi.
**Fait.** Outillage d'entraînement parallèle et reprenable (`efm.train`, `efm.run_train`, `efm.report_train`), 3 algorithmes : MaskablePPO (avec masque), PPO (sans masque), DQN. 5 graines, 10 épisodes d'évaluation par graine, évaluation **stochastique**.
**Point méthodologique.** L'évaluation déterministe (argmax) donnait 0/10 pour MaskablePPO contre 10/10 en stochastique sur le même modèle : le protocole évalue donc tous les algorithmes en stochastique.

**Résultats (chain-4, sans défenseur sauf mention) :**

| Algorithme | 100 000 pas | 500 000 pas |
|---|---|---|
| MaskablePPO | 100 % (≈ 98 % dès 25 000 pas) ; face à D0 : 96 % | non testé |
| PPO sans masque | 0 % | 100 % (5 graines sur 5, décollage entre 125 000 et 375 000 pas) |
| DQN | 0 % | 0 % |

**Conclusions.**
- Le masque d'actions est un gain d'efficacité d'échantillons d'environ 10× (MaskablePPO à 25 000 pas, PPO à plus de 250 000).
- DQN est non concluant avec la configuration testée (tampon 50 000, exploration 0,3).
- Cela ne montre pas que MaskablePPO bat cred-lookup : les intervalles se recouvrent.
**Limites.** Un seul réseau fixe (la mémorisation est possible, la généralisation relève de la Phase 6). Colonne « retour » non comparable entre défenseurs, car les machines réinstallées puis reprises gonflent le retour.

## Phase 4 : Échelle de défenseurs
**But.** D0 est trop faible et D1 est un mur : il faut des niveaux intermédiaires pour mesurer ce que les innovations apportent.
**Fait.**
- Défenseurs paramétrables (`efm.defenders`, noms de la forme `P0.5c2f3` : probabilité, capacité de scan, fréquence).
- Balayage de 27 défenseurs (3 probabilités × 3 capacités × 3 fréquences) avec cred-lookup, 3 graines × 10 épisodes (`efm.calibrate`).
- Trois niveaux intermédiaires retenus : M1 (0,3 / 3 / 5), M2 (0,5 / 2 / 3), M3 (0,5 / 3 / 3).

| Niveau | cred-lookup | MaskablePPO à 100k | MaskablePPO à 500k |
|---|---|---|---|
| D0 | 100 % | 96 % | – |
| M1 | ≈ 83 % | 38 % | 20 % |
| M2 | ≈ 47 % | 0 % | 14 % |
| M3 | ≈ 20 % | 4 % | – |
| D1 | 0 % | – | – |

**Résultats clés.**
- L'agent appris décroche beaucoup plus vite que l'agent scripté.
- Plus de budget n'aide pas : à 500 000 pas la courbe contre M1 monte jusqu'à environ 50 % à 125 000 pas, puis retombe autour de 20 %. Une graine passe de 7/10 à 0/10 : l'apprentissage est instable face au défenseur.
**Limites.** L'échelle est calibrée avec cred-lookup, pas avec l'agent appris. 5 graines : intervalles larges (M1 à 500k : 0 à 50 %).

---

## Phase 5 : innovations de l'attaquant (ablation 1 et phase 5b)
**Objectif.** Faire tenir MaskablePPO face à M1 (référence 37 % sur 10 graines, 100 000 pas).

**Méthode.** Quatre leviers activés par suffixe (`+best`, `+curr`, `+stealth`, `+hp`). Comparaison par graine, tests de Welch et de Mann-Whitney. Réglage des hyperparamètres par recherche aléatoire (24 essais × graines 100 et 101), évaluation finale sur les graines de test 0 à 9, jamais vues pendant le réglage.

**Résultats.**
| Variante | Succès contre M1 | Verdict |
|---|---|---|
| Référence (10 graines) | 37 % [23, 51] | – |
| `+best` (5) | 48 % | non significatif |
| `+curr` (10) | 41 % | aucun effet (p = 0,66) |
| `+stealth` 0,1 / 1 / 10 (5) | 34 % / 34 % / 8 % | aucun effet, puis néfaste |
| **`+hp` (10)** | **84 % [76, 92]** | **p = 1,4e-5** |

**Conclusion.** Le levier qui compte, ce sont les hyperparamètres (n_steps 2048, gamma 0,998, gae_lambda 0,90). Validation 97,5 % contre test 84 % : la malédiction du gagnant est visible et mesurée. Les résultats des phases 3 et 4 sont des bornes basses pour MaskablePPO.

**Transfert (phase 5c, 5 graines).** Les réglages trouvés contre M1 ne tiennent pas face aux défenseurs plus forts : M2 0 % → 10 % (p = 0,09, non significatif ; agent scripté 47 %), M3 4 % → 2 %, D1 0 % pour tous.

**Budget plus long (phase 5d).** `+hp` contre M2 à 500 000 pas : 6 % (référence 14 %, p = 0,56), avec un pic à 10 % puis un effondrement. Un budget plus long n'aide pas.

**Réglage contre M2 (phase 5e, Optuna).** 47,5 % en validation, 4 % en test (défaut 6 %) : contre M2, le score dépend surtout de la graine (corrélation entre graines 0,42, contre 0,84 pour M1), donc le classement des essais était du bruit.

**Limites.** Contre M2, ni le budget ni le réglage n'aident : la piste suivante est une politique avec mémoire, non testée. Pas d'ablation par hyperparamètre.

Détails : `phases/phase-5-innovations/README.md`.

## Reproduire
```bash
uv sync
uv run pytest -q                                                    # 50 tests
uv run python -m efm.run_train --algos maskable-ppo --defenders M1,M2 --timesteps 500000 --workers 4
uv run python -m efm.report_train
uv run python -m efm.calibrate --seeds 3 --workers 2
```
Les résultats bruts sont dans `docs/resultats/` (`train_ayman.jsonl`, `calibration.jsonl`, `tune.jsonl`, `tune_best.json`) et les tableaux dans `train.md` et `calibration.md`.
