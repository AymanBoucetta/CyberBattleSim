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

## Phase 6b : co-entraînement et question de recherche (15 entraînements, 5 graines)
`scripts/phase6b.sh`. Trois bras au même budget d'attaquant (3 x 100 000 pas), partant des modèles de la phase 6a :
**coevo** (attaquant et défenseur appris à tour de rôle, adversaire tiré à 80 % dans la version la plus récente),
**fixe** (l'attaquant continue contre M1), **aléatoire** (défenseur scripté aux paramètres tirés à chaque épisode).
Défenseurs de test, jamais vus : M2, M3, P0.4c2f2, P0.6c3f4. Hypothèses écrites d'avance : H1 coevo > fixe,
H2 coevo > aléatoire. Succès de l'attaquant (moyenne de 5 graines, 20 épisodes par défenseur) ;
résultats complets : `docs/resultats/coevo.md`.

| Bras | M1 | M2 | M3 | P0.4c2f2 | P0.6c3f4 | Moyenne sur les défenseurs de test |
|---|---|---|---|---|---|---|
| Départ (a0, 100 000 pas contre M1) | 67 % | 25 % | 0 % | 12 % | 9 % | 12 % |
| coevo (contre le défenseur appris) | 9 % | 3 % | 3 % | 3 % | 0 % | **2 %** |
| fixe (contre M1) | 100 % | 77 % | 37 % | 59 % | 46 % | **55 %** |
| aléatoire (scriptés tirés au hasard) | 42 % | 8 % | 1 % | 7 % | 9 % | **6 %** |

Tests appariés par graine : **H1 rejetée, et dans le sens inverse** (coevo 2 % contre fixe 55 %, p = 7,7e-5) ;
H2 non significative (p = 0,33). Fixe contre départ : +43 points, p = 5,8e-5 (5 graines sur 5).
Matrice croisée du bras coevo : l'attaquant de chaque cycle ne gagne presque jamais contre aucun défenseur appris
(au plus 8 %, puis 0 % dès le cycle 1).

**Lecture.**
- **Le résultat positif, inattendu : un attaquant entraîné plus longtemps contre M1 généralise.** Avec 300 000 pas de
  plus contre M1 seul, il passe de 12 % à 55 % sur des défenseurs qu'il n'a jamais vus (M2 : 25 % → 77 %).
  En phase 5d, entraîné directement contre M2 pendant 500 000 pas, il plafonnait à 6 %.
- **Le co-entraînement échoue parce que le défenseur appris est trop fort.** Dès le départ, il arrête l'attaquant
  à 98 %. L'attaquant ne gagne presque jamais pendant son entraînement, n'a plus de signal de victoire, et
  **désapprend** : même contre M1, il tombe de 67 % à 9 %.
- **Même mécanisme pour le bras aléatoire** : le tirage contient des défenseurs très durs (probabilité 0,7, capacité 3,
  fréquence 2) ; l'attaquant se dégrade (M1 : 67 % → 42 %), avec des effondrements soudains (graine 2 : 75 % sur M2
  au cycle 2, puis 5 % au cycle 3).
- **Conclusion transversale (phases 5d et 6b) : un attaquant progresse contre un adversaire qu'il peut battre, et se
  détruit contre un adversaire trop fort.** C'est un problème connu de l'apprentissage compétitif : si l'un des deux
  gagne toujours, l'autre ne reçoit plus d'information utile.

**Ce que ça change.** Pour un co-entraînement utile, il faut garder le jeu équilibré : ajuster la force du défenseur
pour que l'attaquant gagne une partie raisonnable des épisodes (difficulté adaptative). C'est l'objet de la phase 6c.

## Choix non mesurés
Détection 0,5 ; coûts de récompense (2 par nœud compromis, 10 x perte de disponibilité, +10 / -8) ; récompense x 0,01
pour l'apprentissage ; hyperparamètres par défaut de MaskablePPO pour le défenseur (n_steps 2048) ; 500 000 pas (6a) ;
80 % / 20 % pour le tirage des adversaires ; défenseurs de test ; 3 cycles de 100 000 pas (6b).

## Phase 6c (à lancer) : co-entraînement équilibré
`bash scripts/phase6c.sh` (environ 2 h 30, reprenable). Corrige la cause de l'échec de 6b : la probabilité de
détection du défenseur appris s'ajuste pour que l'attaquant gagne entre 30 % et 70 % de ses épisodes d'entraînement
(pas de 0,05 sur les 20 derniers épisodes, entre 0,05 et 0,5, départ 0,25). Deux bras au même budget
(3 x 100 000 pas), partant du meilleur attaquant de 6b (`fixe_s*_a3`) :
- **long** : l'attaquant continue contre M1 ;
- **adapt** : co-entraînement attaquant / défenseur appris à difficulté adaptative.

Évaluation sur les défenseurs scriptés de test et, nouveau, sur des **défenseurs appris jamais vus** (ceux de la phase 6a
des deux graines suivantes, à pleine force). Hypothèses écrites d'avance : **H3** adapt > long contre les défenseurs
appris jamais vus ; **H4** adapt n'est pas pire que long sur les scriptés de test (écart supérieur à -10 points).
Choix non mesurés : bande 30–70 %, fenêtre de 20 épisodes, pas de 0,05, bornes 0,05–0,5.
