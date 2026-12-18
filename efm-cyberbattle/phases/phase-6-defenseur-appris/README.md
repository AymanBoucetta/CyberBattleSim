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

## Phase 6c : co-entraînement à difficulté adaptative (10 entraînements, 5 graines)
`scripts/phase6c.sh`. Départ : le meilleur attaquant de 6b (`fixe_s*_a3`). La probabilité de détection du défenseur
appris s'ajuste pour viser 30 à 70 % de victoires de l'attaquant. Deux bras au même budget (3 x 100 000 pas) :
**long** (encore contre M1) et **adapt** (co-entraînement adaptatif). Résultats : `docs/resultats/coevo_adapt.md`.

| Attaquant | M1 | Scriptés de test | Défenseurs appris jamais vus |
|---|---|---|---|
| Départ (400 000 pas contre M1) | 100 % | 55 % | 6 % |
| long (700 000 pas contre M1) | 100 % | **62 %** | **14 %** |
| adapt (co-entraînement adaptatif) | 75 % | 29 % | 9 % |

- **H3 non vérifiée** : adapt 9 % contre long 14 % sur les défenseurs appris jamais vus (p = 0,46).
- **H4 non vérifiée** : adapt perd 34 points sur les scriptés de test (seuil -10 ; p = 0,065). Une graine (4)
  s'effondre complètement (0 % partout), une autre (2) s'effondre au cycle 2 puis remonte.
- **Le contrôleur n'a pas pu équilibrer le jeu** : sur 4 graines sur 5, il a poussé la détection au minimum (0,05)
  et y est resté 74 à 87 % du temps, sans que l'attaquant gagne assez. Baisser la détection n'affaiblit donc pas
  le défenseur appris.
- **Hypothèse** (cohérente avec les 26 à 33 réimages de nœuds sains de la phase 6a) : le défenseur appris réimage par
  anticipation, sans attendre ses scans. La force qu'on réglait n'était pas celle qui compte. Confirmée ensuite (voir la correction ci-dessous).
- **Le bras long continue de progresser** : 55 % → 62 % sur les scriptés de test (p = 0,085) et 6 % → 14 % sur les
  défenseurs appris jamais vus (p = 0,14), 100 % contre M1 sur les 5 graines. C'est le meilleur attaquant à ce jour,
  mais il reste faible contre les défenseurs appris.

## Correction importante : le défenseur appris exploite une faille des règles (vérifié le 18 décembre)
Le « défenseur appris plus efficace » des graines 1 et 3 n'a pas appris une meilleure défense : il garde **le premier
nœud de la chaîne (1_LinuxNode) en réimage permanent**. Un réimage dure 16 pas ; il le relance dès que le nœud revient.
L'attaquant ne peut alors plus jamais sortir de son nœud de départ. Preuves :
- graines 1 et 3 : 62,65 et 63,2 réimages par épisode, soit 1 000 / 16 = 62,5 ; disponibilité 0,8337 et 0,8324,
  soit exactement 5 nœuds sur 6 en marche (0,8333) ;
- un défenseur scripté trivial « réimager 1_LinuxNode dès qu'il revient », **sans aucun scan** (détection 0), donne
  le même résultat contre un attaquant qui gagne 100 % sans défenseur : 0 % de victoires, retour -1 574 (appris :
  -1 609 et -1 672), disponibilité 0,843, 59 réimages.

**Ce n'est pas une erreur du code** (il fait ce qui était spécifié, testé ci-dessus), **c'est une faille de la
conception** : réimager sans limite un nœud qui est un passage obligé revient à le couper du réseau, exactement comme
le blocage d'un port (section 3 de l'audit). Coût pour le défenseur : 1/6 de disponibilité, bien moins que de laisser
l'attaquant avancer. L'apprentissage a trouvé ce raccourci : c'est un cas de « specification gaming ».

**Conséquences sur les résultats :**
- 6a : le défenseur appris n'est pas « plus malin » que le scripté ; sur 2 graines sur 5, il a trouvé la coupure.
- 6b et 6c : le co-entraînement s'est joué contre ce défenseur qui coupe le réseau ; l'attaquant ne pouvait pas gagner,
  quelle que soit la détection. Cela explique l'échec du contrôleur de 6c (le défenseur n'a pas besoin de ses scans).
  Le diagnostic prévu (6d) n'a pas été lancé : la reproduction par un script répond déjà à la question.
- **Restent valides** : tous les résultats de l'attaquant contre les défenseurs scriptés (qui ne font pas cela),
  dont la généralisation de l'entraînement long contre M1 (12 % → 62 % sur les défenseurs de test).

## Règle corrigée et garde-fou (18 décembre)
**Règle** : après un réimage, un nœud doit rester en service au moins 16 pas (la durée d'un réimage) avant d'être
réimagé de nouveau (`reimage_cooldown`). La valeur a été **mesurée**, pas choisie : attaquant réglé contre M1, 10 épisodes.

| Attente | Raccourci « nœud d'entrée » | Défense honnête (scan puis réimage) | Aveugle aléatoire | Aveugle « tout réimager » |
|---|---|---|---|---|
| 0 (règles d'origine) | attaquant 0 %, retour -1 587 | 0 %, -3 754 | 0 %, -7 698 | 0 %, -9 745 |
| **16** | **attaquant 100 %**, -9 362 | **20 %, -4 836** | 10 %, -5 878 | 30 %, -6 011 |
| 32 | 100 % | 60 % | | |
| 64 | 100 % | 90 % | | |

Avec 16 pas, le raccourci ne marche plus du tout, et la défense honnête a le **meilleur retour** de toutes : un défenseur
qui apprend devra donc utiliser ses scans. Au-delà (32, 64), la défense honnête devient trop faible.

**Garde-fou** (`src/efm/check_game.py`) : avant toute expérience, des défenseurs scriptés tricheurs et un défenseur
honnête jouent contre un attaquant figé ; le script refuse le jeu si un tricheur suffit ou fait mieux que l'honnête.
Vérifié : il **refuse** les règles d'origine et **accepte** l'attente de 16 pas. Les scripts d'expérience le lancent en
premier et s'arrêtent s'il échoue.

**Méthode adoptée désormais**, avant chaque expérience : (1) chercher les raccourcis possibles et les tester comme
défenseurs scriptés ; (2) relire les résultats à la recherche de régularités suspectes (comme 62,5 = 1 000 / 16) ;
(3) relire le code ligne par ligne ; (4) un essai court sur la machine de développement.

## Phase 6a bis : défenseur appris dans le jeu corrigé (5 graines, environ 50 min)
`scripts/phase6a2.sh` (le garde-fou est passé : le script s'arrête sinon). Résultats : `docs/resultats/blue_k16.md`.

| Défenseur (attente 16) | Victoires attaquant | Retour défenseur | Disponibilité | Réimages | Faux positifs |
|---|---|---|---|---|---|
| Rien | 100 % | -9 696 | 100 % | 0 | 0 |
| Aléatoire | 14 % | -5 878 | 65 % | 125 | 43 |
| Scripté (scan puis réimage) | 9 % | -4 496 | 73 % | 101 | 0 |
| **Appris, 500 000 pas** | **4 %** | **-4 374** | **71 %** | **110** | **5** |

**Contrôles de cohérence** (nouvelle méthode) : aucune trace du raccourci (101 à 118 réimages par graine, pas 62,5) ;
la disponibilité correspond au nombre de réimages (écart inférieur à 0,015 sur chaque graine) ; peu de réimages de
nœuds sains (3 à 7 par épisode, contre 26 à 33 avec l'ancienne règle).

**Lecture.** Dans le jeu corrigé, le défenseur appris **apprend une défense honnête** (il scanne et réimage surtout des
nœuds réellement compromis) et **atteint le niveau du défenseur scripté** : retour -4 374 contre -4 496 (p = 0,37),
victoires de l'attaquant 4 % contre 9 % (p = 0,19). Il n'est pas significativement meilleur. Le résultat valide de la
phase 6 est donc : un défenseur qui part de zéro apprend, en 200 000 à 300 000 pas, une défense aussi bonne que celle
conçue à la main, sans tricher.

## Phase 6b bis (à lancer) : co-entraînement dans le jeu corrigé
`bash scripts/phase6b2.sh` (2 h à 2 h 30, reprenable, garde-fou en premier). Départ : le meilleur attaquant
(`6c_long_s*_a3`, 700 000 pas contre M1) et le défenseur appris honnête de 6a bis. Bras **coevo** (à tour de rôle) et
**fixe** (encore contre M1), même budget. Évaluation sur les scriptés de test et sur les défenseurs appris honnêtes des
deux autres graines. Hypothèses écrites d'avance : **H5** coevo > fixe contre les défenseurs appris jamais vus ;
**H6** coevo n'est pas pire que fixe de plus de 10 points sur les scriptés de test.
