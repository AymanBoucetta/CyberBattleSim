# Phase 4 : Échelle de défenseurs

**But.** D0 est trop faible et D1 est un mur : il faut des niveaux intermédiaires pour mesurer ce que les innovations apportent.

## Ce qui a été fait
- Défenseurs paramétrables (`efm.defenders`) : noms de la forme `P0.5c2f3` (probabilité, capacité de scan, fréquence).
- Balayage de 27 défenseurs (3 probabilités × 3 capacités × 3 fréquences) avec cred-lookup, 3 graines × 10 épisodes : `efm.calibrate`.
- Trois niveaux retenus : **M1** (0,3 / 3 / 5), **M2** (0,5 / 2 / 3), **M3** (0,5 / 3 / 3).

## Résultats (chain-4)
| Niveau | cred-lookup | MaskablePPO à 100k | MaskablePPO à 500k |
|---|---|---|---|
| D0 | 100 % | 96 % | – |
| M1 | ≈ 83 % | 38 % | 20 % |
| M2 | ≈ 47 % | 0 % | 14 % |
| M3 | ≈ 20 % | 4 % | – |
| D1 | 0 % | – | – |

Tableau complet des 27 défenseurs : `../../docs/resultats/calibration.md`. Données brutes : `calibration.jsonl` et `train_ayman.jsonl` (même dossier).

## Résultats clés
- L'agent appris décroche beaucoup plus vite que l'agent scripté.
- Plus de budget n'aide pas : à 500 000 pas la courbe contre M1 monte jusqu'à environ 50 % à 125 000 pas, puis retombe autour de 20 %. Une graine passe de 7/10 à 0/10 : l'apprentissage est instable face au défenseur.

## Limites
L'échelle est calibrée avec cred-lookup, pas avec l'agent appris. Avec 5 graines les intervalles restent larges (M1 à 500k : 0 à 50 %).

## Reproduire
```bash
uv run python -m efm.calibrate --seeds 3 --workers 2
uv run python -m efm.run_train --algos maskable-ppo --defenders M1,M2,M3 --timesteps 100000 --workers 4 --machine local
uv run python -m efm.run_train --algos maskable-ppo --defenders M1,M2 --timesteps 500000 --workers 4 --machine local
```

## Suite
Phase 5 : meilleur checkpoint (arrêt anticipé), curriculum D0 → M1 → M2, furtivité.
