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

## Phase 6a : le défenseur appris contre un attaquant figé (5 graines, 49 min)
`scripts/phase6a.sh`. Attaquant figé = MaskablePPO réglé contre M1 (55 à 85 % de succès contre M1 selon la graine).
Défenseur appris 500 000 pas, évalué sur 20 épisodes de 1 000 pas. Résultats complets : `docs/resultats/blue.md`.

| Défenseur | Victoires de l'attaquant | Retour du défenseur | Disponibilité | Réimages | Faux positifs |
|---|---|---|---|---|---|
| Rien | 100 % | -9 696 | 100 % | 0 | 0 |
| Aléatoire | 0 % | -7 772 | 34 % | 249 | 178 |
| Scripté (budget de M3) | 1 % | -3 859 | 67 % | 126 | 0 |
| **Appris, 500 000 pas** | **1 %** | **-2 673** | **75 %** | **95** | **18** |

Par graine (retour appris / scripté) : 1 : -1 609 / -4 081 ; 3 : -1 672 / -4 029 ; 2 : -2 911 / -3 919 ;
0 : -3 669 / -3 636 ; 4 : -3 506 / -3 629. Test t apparié p = 0,09 ; Wilcoxon p = 0,125 (minimum possible avec 5 paires : 0,0625).

**Lecture.**
- Les deux défenseurs arrêtent l'attaquant aussi bien (1 %). Le défenseur appris y parvient **à moindre coût** :
  25 % de réimages en moins et 8 points de disponibilité en plus, en moyenne.
- **Deux régimes distincts.** Sur les graines 1, 3 et 2, le défenseur a basculé vers une stratégie nouvelle : environ
  63 réimages (contre 120 à 130), disponibilité 83 %, mais 26 à 33 réimages « préventifs » de nœuds sains. Il accepte des
  faux positifs pour couper l'attaquant plus tôt. Sur les graines 0 et 4, il est resté proche du scripté.
- **La bascule arrive à des moments différents** : 200 000 pas (graine 1), 400 000 (graine 3), 500 000 (graine 2).
  Les graines 0 et 4 pourraient basculer avec plus d'entraînement : non vérifié.
- Conclusion prudente : meilleur sur 3 graines sur 5, égal sur 2, **pas encore significatif** avec 5 graines.

## Phase 6b (à lancer) : co-entraînement et question de recherche
`bash scripts/phase6b.sh` (2 à 3 h, reprenable). Trois bras, même budget d'attaquant (3 x 100 000 pas), partant des
modèles de la phase 6a :
- **coevo** : attaquant et défenseur s'entraînent à tour de rôle (3 cycles), adversaire tiré à 80 % dans la version la
  plus récente et 20 % dans une plus ancienne ;
- **fixe** : l'attaquant continue contre M1 seul ;
- **aléatoire** : l'attaquant continue contre un défenseur scripté aux paramètres tirés à chaque épisode.

Défenseurs de test, jamais vus à l'entraînement : M2, M3, P0.4c2f2, P0.6c3f4. Hypothèses écrites d'avance :
**H1** coevo > fixe et **H2** coevo > aléatoire (succès moyen de l'attaquant sur ces défenseurs, tests t appariés).
Sortie supplémentaire : matrice croisée des attaquants et défenseurs de chaque cycle.
Risque connu : si tous les bras restent proches de 0 % sur les défenseurs de test, le test n'aura pas de pouvoir.
