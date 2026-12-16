# Phase 2 : Baselines et validation du simulateur

**But.** Mesurer des agents de référence avant de proposer quoi que ce soit.

## Ce qui a été fait
150 runs (réseaux × défenseurs × agents), en 147 min sur 12 cœurs. Agents entraînés 20 épisodes.

## Résultats valides (chain-4)
| Défenseur | cred-lookup | tabular-q | deep-q | random (dépôt) | random valide |
|---|---|---|---|---|---|
| Aucun | 100 % | 66 % | 60 % | 22 % | 6 % |
| D0 (faible) | 100 % | 88 % | 58 % | 0 % | 0 % |
| D1 (agressif) | 0 % | 8 % | 0 % | 0 % | 0 % |

## Problèmes trouvés
- **Les 75 runs `toyctf-small` sont invalides.** Le but à 100 % est impossible : la solution manuelle complète ne compromet que 6 machines sur 10 (GitHubProject, Sharepoint, Website.Directory, AzureVM ne sont jamais compromises). Le but enregistré par le dépôt de Microsoft est aussi irréalisable (le pourcentage vaut 1,0 par défaut). Correction faite en Phase 3 (`own_atleast=6, own_atleast_percent=0.0`). Ces runs restent à refaire.
- Face à un défenseur, le but par défaut du simulateur n'est gagnable qu'avec `low_availability=2.0`.
- L'éviction est à 0 % partout : le nœud de départ ne peut pas être réinstallé.

## Fichiers
- `../../src/efm/baselines.py`, `../../src/efm/run_baselines.py`, `../../src/efm/report.py`, `../../src/efm/bench.py`

## Reproduire
```bash
uv run python -m efm.run_baselines --seeds 5 --presets chain-4 --defenders none,D0,D1
uv run python -m efm.report
```
