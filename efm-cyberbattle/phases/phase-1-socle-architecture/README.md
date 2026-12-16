# Phase 1 : Socle d'architecture et tests

**But.** Une base propre sur laquelle tous les agents sont comparés de la même façon.

## Ce qui a été fait
- Fabrique d'environnements (`efm.envs.factory`) : trois réseaux, `toyctf-small`, `chain-4`, `chain-10`.
- Enveloppes pour Stable-Baselines3 (`efm.envs.wrappers`) : observation aplatie et **masque d'actions**. Au départ d'un épisode, environ 11 868 actions sont possibles et seulement 3 sont valides.
- Cadre d'évaluation commun (`efm.evaluate`) : succès, éviction, temps écoulé, retour, machines réinstallées. Statistiques par graine, intervalle de confiance à 95 % (Student).
- Défenseurs natifs instrumentés (`efm.defenders`) avec compteur de réinstallations.
- Graines fixées (`efm.seeding`) pour la reproductibilité.

## Fichiers
- `../../src/efm/envs/factory.py`, `../../src/efm/envs/wrappers.py`
- `../../src/efm/evaluate.py`, `../../src/efm/defenders.py`, `../../src/efm/seeding.py`
- Tests : `test_wrappers.py`, `test_evaluate.py`, `test_defenders.py`, `test_determinism.py`

## Reproduire
```bash
uv run pytest -q
```

## Résultat
40 tests automatiques passent (tous les tests du projet à ce jour).
