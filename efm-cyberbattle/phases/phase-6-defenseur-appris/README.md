# Phase 6 : défenseur appris

## Objectif
Le cœur de l'EFM : un défenseur qui apprend face à l'attaquant, puis un co-entraînement où les deux évoluent.
Question de recherche : un attaquant co-entraîné contre un défenseur qui apprend généralise-t-il mieux à des défenseurs
jamais vus qu'un attaquant entraîné contre un défenseur fixe ?

## Ce qui a été fait
1. **Audit du code de CyberBattleSim** (`docs/audit_defenseur.md`) : branchement possible sans modifier le simulateur ;
   pas d'action « scanner » ni d'observation pour le défenseur ; le réimage ne fait que retarder (les identifiants restent
   valables) ; le pare-feu ne coûte rien dans le simulateur.
2. **Défenseur** (`src/efm/blue.py`) : observation partielle (ses propres scans, détection 0,5, sans faux positif),
   récompense (coût par nœud compromis, coût de disponibilité, +10 / -8 par réimage juste / injustifié, pénalité si
   l'attaquant gagne proportionnelle aux pas restants), masque d'actions, MaskablePPO.
3. **Le pare-feu rend le jeu trivial** sur `chain-4` et `toyctf-small` : bloquer un seul port d'entrée arrête l'attaquant
   pour toujours (5/5 épisodes, disponibilité 94 %). Le défenseur retenu est donc **scan + réimage** (11 actions sur
   `chain-4`), le même pouvoir que les défenseurs scriptés M1 à M3 ; le pare-feu reste disponible (`firewall=True`)
   pour l'ablation.
4. **Faisabilité** (1 graine, 10 épisodes, machine de développement) : contre l'attaquant réglé contre M1, le défenseur
   appris atteint en 200 000 pas le niveau du défenseur scripté (attaquant 0 % ; retour -3 705 contre -3 730).

## Phase 6a (à lancer)
`bash scripts/phase6a.sh` : 5 graines, défenseur appris 500 000 pas contre attaquant figé, références « rien »,
« aléatoire », « scripté » (même budget de scan que M3). Question : le défenseur appris fait-il mieux que le scripté
(test t apparié sur le retour du défenseur) ?

## Choix non mesurés
Détection 0,5 ; coûts de récompense (2 par nœud compromis, 10 x perte de disponibilité, +10 / -8) ; récompense x 0,01
pour l'apprentissage ; hyperparamètres par défaut de MaskablePPO (n_steps 2048) ; 500 000 pas.

## Suite
6b : co-entraînement par rounds (attaquant et défenseur alternés), puis évaluation de l'attaquant sur les défenseurs
réservés (M2, M3 et nouveaux défenseurs paramétriques).
