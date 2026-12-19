# Phase 7 : un attaquant qui s'infiltre dans n'importe quel réseau

## Objectif (la vision du projet)
Un seul attaquant appris qui s'infiltre dans des réseaux qu'il n'a jamais vus, y compris des réseaux qu'on dessine
soi-même dans un fichier. Tout reste abstrait, dans CyberBattleSim : rien n'est connecté à un vrai système.

## Socle construit (vérifié, sans entraînement lourd)
1. **Format de réseau éditable** (`src/efm/netspec.py`, dossier `networks/`) : un fichier YAML décrit les machines,
   leurs liens et la machine de départ. Exemple fourni : `networks/exemple.yaml`, `arbre.yaml`, `deux_chemins.yaml`.
2. **Vocabulaire MITRE ATT&CK** (`src/efm/attack.py`) : chaque action abstraite porte le nom de la technique qu'elle
   représente — T1083 (File and Directory Discovery), T1552.001 (Credentials In Files), T1021.004 (Remote Services:
   SSH), T1046 (Network Service Discovery). Ce sont des étiquettes sur des actions de simulation, rien d'opérationnel.
3. **Vocabulaire commun** : tous les réseaux partagent le même espace d'observation (727) et d'actions (4589), quelle
   que soit leur taille ou leur forme — condition pour qu'UN modèle serve sur tous (vérifié sur 4 réseaux différents).
4. **Vérificateur de solubilité** (`src/efm/solver.py`) : par un simple parcours, dit combien de machines un attaquant
   parfait peut prendre. Sert de garde-fou : on n'entraîne jamais sur un réseau impossible.
5. **Générateur** (`src/efm/netgen.py`) : des réseaux variés, reproductibles par graine, toujours entièrement solubles
   (arbre couvrant + liens supplémentaires). Vérifié sur 30 graines.

Vérification rapide : un attaquant MaskablePPO entraîné sur un réseau généré de 9 machines atteint 100 % en 15 000 pas.

**Bug trouvé et corrigé à la revue de code (18 décembre)** : une borne du simulateur égale au nombre de machines fait
déborder l'observation quand la dernière machine est découverte (IndexError). Corrigé : le simulateur reçoit une borne
d'un cran au-dessus du plus grand réseau autorisé (`NODE_BOUND = MAX_NODES + 1`). Deux tests de non-régression ajoutés
(le plus grand réseau se prend entièrement ; un réseau trop grand est refusé). Également : une machine « centrale » peut
révéler plus de 5 voisins en une action (borne par défaut du simulateur levée).

## Phase 7a (à préparer) : entraîner sur beaucoup de réseaux, tester sur des réseaux jamais vus
Un attaquant entraîné sur N réseaux générés (un tiré au hasard à chaque épisode), évalué sur :
  - des réseaux générés RÉSERVÉS (graines jamais vues à l'entraînement) ;
  - les réseaux dessinés à la main (`networks/*.yaml`).
Hypothèse à écrire avant les résultats : le taux de réussite sur les réseaux réservés est proche de celui sur les
réseaux d'entraînement (il a appris à attaquer, pas un réseau par cœur).

## Choix non mesurés (à décider avant de lancer)
Bornes communes (12 machines, 12 identifiants ; le simulateur reçoit une borne un cran au-dessus) ; sémantique d'une machine (un service SSH, deux vulnérabilités
locales) ; tailles générées (4 à 10 machines) ; probabilité de liens supplémentaires (0,3).

## 7a / 7b : un attaquant, beaucoup de réseaux (lancement : `scripts/phase7.sh`)

**Hypothèse H7 (écrite avant les résultats)** : un attaquant MaskablePPO entraîné sur 24 réseaux générés (un différent par épisode)
réussit sur des réseaux jamais vus (12 graines générées 100-111 + 3 réseaux dessinés à la main) à un taux proche de celui
de l'entraînement, et au-dessus de l'attaquant scripté.

- 7a sans défenseur ; 7b contre M1 (mesuré avant lancement : le scripté tombe de 94 % à 0 % face à M1 sur ces réseaux).
- Premier essai (1 graine, 100 000 pas, 7a) : entraînement 80 %, jamais vus 97 %, dessinés à la main 100 %, scripté 94 % / 93 %.
- Code : `src/efm/netpool.py` (MultiNetEnv, évaluation sur réseau décrit), `src/efm/phase7a.py` (option `--defender`).
- Sorties : `results/phase7_none_ayman.jsonl`, `results/phase7_M1_ayman.jsonl`.

## Résultats 7a / 7b (3 graines d'attaquant, IC95)

| | 7a sans défenseur | 7b contre M1 |
|---|---|---|
| Appris, réseaux générés jamais vus | 98,8 % ±5,4 | 73,8 % ±16,1 |
| Appris, dessinés à la main | 100 % | 70,6 % ±26,6 |
| Scripté, jamais vus | 94,3 % ±3,3 | 14,3 % ±3,3 |
| Appris vs scripté (jamais vus, t apparié) | p = 0,16 | p = 0,0039 |

## Conclusion H7 : CONFIRMÉE (mesure à taille égale, `scripts/phase7_detail.sh`)

À taille de réseau égale (4 à 9 machines, contre M1, 3 graines), l'attaquant réussit autant sur les réseaux jamais vus que sur ceux
de son entraînement :

| Graine | Entraînement | Jamais vus | Écart |
|---|---|---|---|
| 0 | 71,9 % | 73,3 % | +1,4 pts |
| 1 | 70,7 % | 67,5 % | -3,2 pts |
| 2 | 77,1 % | 72,9 % | -4,2 pts |
| Moyenne | 73,3 % | 71,2 % | -2,0 pts (IC95 ±7,5) |

L'écart apparent 21 % / 74 % de la 7b venait de la taille des réseaux évalués (8,7 contre 6,6 machines), pas de la généralisation.

**Le facteur de difficulté est la taille** : contre M1, réussite 100 % (4 à 6 machines), 85 % (7), 19 % (8), 3 % (9), 0 % (10),
connus ou non. C'est la limite de capacité de l'attaquant actuel (MLP sur observation aplatie), cible de l'étape 2 (architecture graphe).

Limites : 3 graines d'attaquant, 1 réseau jamais vu aux tailles 5 et 9 (détail par taille indicatif, comparaison globale solide) ;
valable contre M1 et pour au plus 12 machines, pas encore contre le défenseur appris honnête.
Données brutes : `docs/resultats/phase7_*.jsonl`.

## 7c : le mur de taille (budget de pas contre capacité), `scripts/phase7_diag.sh`
H8 (avant résultats) : avec 3000 puis 6000 pas, la réussite à 9-10 machines monte d'au moins 30 points. **À moitié confirmée** :
8 machines 20 % → 50 % → 67 % (1000/3000/6000 pas), 9 machines 3 % → 8,5 % → 16 %, 10 machines 0,7 % → 1,3 % → 0,7 %.
0 % d'évictions : tous les échecs sont des timeouts. Un budget de pas plus long ne suffit pas au-delà de 8 machines. IC95 très larges
(graine 1 nettement plus faible : 28 % à 8 machines contre 86-88 %).

## 7d : audit et réseaux cycliques, `scripts/phase7_ood.sh`
Audit : aucun réseau de test n'est isomorphe à un réseau d'entraînement ; la machine de départ non réimageable est la règle des
réseaux d'origine de Microsoft ; MAIS les 36 réseaux générés et les 3 dessinés à la main sont TOUS acycliques (limite de la généralisation mesurée).
H9 (avant résultats) : sur des réseaux cycliques l'attaquant reste au-dessus du scripté. Résultat contre M1 (3 modèles) :
anneau 6 machines 95-100 % (scripté 0-5 %) ; maille 7 machines 10-50 % (scripté 0 %) ; **chaîne bidirectionnelle 5 machines 0 % pour les 3 modèles (scripté 20-35 %)**.
H9 **rejetée** pour la chaîne bidirectionnelle. Diagnostic : SANS défenseur, un attaquant de même type réussit 17/20 sur cette chaîne,
20/20 sur l'anneau et la maille : les cycles ne sont pas en cause en eux-mêmes, l'échec apparaît sous défense.

## 7e : trace de l'échec sous défense, `scripts/phase7_trace.sh` (à lancer)
Question : l'attaquant prend-il presque tout puis ne tient pas (le défenseur défait plus vite qu'il ne reprend), ou n'avance-t-il pas ?
Le script enregistre le nombre de machines contrôlées pas à pas (maximum, valeur finale, réimages).

## 7e : trace de l'échec sous défense (résultat, 3 modèles, contre M1)
| Réseau | Victoires | Machines contrôlées au maximum | Lecture |
|---|---|---|---|
| Anneau (6) | 97 % | 6/6 | gagne vite |
| Maille (7) | 33 % | 5,5/7 (6/7 dans plus de la moitié des cas), final 2,9 | approche mais ne tient pas |
| Chaîne bidirectionnelle (5) | 0 % | 3,0/5, n'atteint 4 que dans 17 % des cas, jamais 5 | n'avance pas |
Réfute l'hypothèse « il prend presque tout puis perd » pour la chaîne bidirectionnelle (vraie pour la maille).

## 7f : des cycles à l'entraînement, `scripts/phase7f.sh`
H10 (avant résultats) : un attaquant entraîné sur acycliques + cycliques gagne au moins 30 points sur des cycliques jamais vus par rapport
au témoin (acycliques seulement), sans perdre plus de 10 points sur les acycliques jamais vus ; si la chaîne bidirectionnelle reste à ~0 %,
c'est une limite de représentation (justifie l'architecture graphe). Générateur : `efm.netgen.generate_cyclic` (cycle garanti par un lien
de retour vers un ancêtre de l'arbre, tailles 4-8). Garde-fous : doublons train/test retirés (0 trouvé), solubilité, cycles vérifiés, scripté en référence.

## Résultat 7f (3 graines par bras, 600 000 pas contre M1, mêmes réseaux de test, tests t appariés par graine)
| Réseaux jamais vus | Mixte (acycliques + cycliques) | Témoin (acycliques) | Écart | p |
|---|---|---|---|---|
| Cycliques générés (12) | 75,6 % ±15,1 | 55,1 % ±11,9 | **+20,4 pts** | 0,002 |
| Acycliques générés (12) | 79,7 % ±23,3 | 75,0 % ±11,2 | +4,7 pts | 0,245 |
| Cycliques dessinés à la main (3) | 53,3 % ±23,1 | 37,8 % ±4,8 | +15,6 pts | 0,099 |
Scripté sur les cycliques jamais vus : 15,8 %. Chaîne bidirectionnelle : mixte 20/35/0 %, témoin 0/0/0 %. Maille : mixte 65/35/30 %, témoin 10/25/10 %.
Par taille (cycliques jamais vus, mixte | témoin) : 5 machines 100 | 84 ; 6 machines 96 | 62 ; 7 machines 50 | 28 ; 8 machines 38 | 16.

**H10 : partiellement confirmée.** Le sens est bon et net (les 3 graines du mixte battent les 3 du témoin, p = 0,002, pas de perte sur les
acycliques), mais l'ampleur (+20 pts) est inférieure au seuil fixé (+30 pts). La chaîne bidirectionnelle passe de 0 % à 18 % en moyenne, elle reste le point faible.
Limite connue : le mixte contient davantage de petits réseaux ; le bras `controle` (`scripts/phase7f_controle.sh`, 24 acycliques de tailles 4-8) sépare « cycles » et « plus de petits réseaux ».

## Résultat du bras contrôle (3 graines, mêmes réseaux de test, tests t appariés)
| Jamais vus | Mixte (+cycliques) | Contrôle (+acycliques 4-8) | Témoin | mixte-contrôle | contrôle-témoin |
|---|---|---|---|---|---|
| Cycliques générés (12) | 75,6 % | 66,5 % ±25,9 | 55,1 % | +9,0 pts (p = 0,44) | +11,4 pts (p = 0,32) |
| Cycliques dessinés à la main (3) | 53,3 % | 37,2 % | 37,8 % | +16,1 pts (p = 0,077) | -0,6 pts (p = 0,84) |
| Acycliques générés, tailles <= 8 | 85,6 % | 79,7 % | 81,5 % | +5,9 pts (n.s.) | -1,8 pts (n.s.) |
Chaîne bidirectionnelle : mixte 20/35/0 %, contrôle 0/0/0 %, témoin 0/0/0 %. Maille : mixte 65/35/30 %, contrôle 20/5/10 %, témoin 10/25/10 %.

**Lecture honnête** : sur les cycliques générés, le gain de +20 pts du mixte se répartit en environ +11 pts attribuables à « plus de petits réseaux »
et +9 pts aux cycles, aucune des deux parts n'étant significative avec 3 graines. Sur les deux réseaux cycliques difficiles dessinés à la main,
seuls les cycles à l'entraînement aident (+16 pts, p = 0,077 ; le contrôle égale le témoin), et seul le mixte sort de 0 % sur la chaîne bidirectionnelle.
Conclusion prudente : indice cohérent que les cycles aident sur les structures difficiles, non démontré (3 graines, 3 réseaux à la main). Les tailles
du contrôle et des cycliques sont proches mais pas identiques (limite). Le mur de taille persiste dans les trois bras (8 machines : 38 %, 28 %, 16 %).

---

# Phase 8 : architecture graphe (hypothèse écrite AVANT les résultats)

## Pourquoi
Trois limites mesurées en 7c-7f ont la même cause probable : le perceptron voit un vecteur dont chaque case n'a de sens que pour UN indice de machine.
(1) Le simulateur autorise n'importe quel identifiant sur n'importe quelle cible (`__update_action_mask` : tout identifiant du cache pour toute
cible découverte), donc la quasi-totalité des actions « valides » sont inutiles et le perceptron doit apprendre par cœur quel identifiant ouvre quelle
machine, pour chaque indice. (2) L'attaquant n'a aucune mémoire de ce qu'il a déjà lancé (le simulateur ne le dit pas). (3) Le nombre d'actions croît
avec n² : c'est le mur de taille (38 % à 8 machines, ~0-3 % à 9-10).

## Ce qui est construit (`src/efm/envs/graphobs.py`, `src/efm/graphpolicy.py`)
- **Observation graphe** : par machine (découverte, possédée, perdue, vulnérabilités déjà lancées, tentatives), par identifiant (machine visée, port, essais),
  graphe de ce qui a été RÉVÉLÉ par quelle machine, et variables globales. Même information de jeu que l'observation aplatie + la MÉMOIRE des propres actions de
  l'attaquant. Aucune information cachée (topologie réelle, machines non découvertes) n'est ajoutée.
- **Politique graphe** : encodeurs partagés entre toutes les machines/identifiants, 3 tours de passage de messages, score d'une action calculé à partir des
  vecteurs des éléments qu'elle met en jeu ; `connect(s,t,p,c)` reçoit un terme appris `(delta + f(t,c)) * [c ouvre t sur p]` où l'indicateur est lu dans le cache
  d'identifiants de l'observation. **Le masque d'actions reste celui du simulateur** (rien n'est interdit à la main). Sortie = le même espace de 4589 actions.
- **Vérifications** : `tests/test_graph_policy.py` (6 tests) : dimensions/bornes, état initial, mémoire et arêtes, perte de machine sous M1, **équivariance**
  (renommer machines et identifiants renomme les scores à l'identique, valeur invariante), apprentissage de bout en bout.
- **Coût** : 155 k paramètres (perceptron : 400 k), ~79 pas/s contre 175 (mesuré, 1 cœur) ; évaluation plus lente aussi.

## Hypothèse H11 (même protocole que le bras `mixte` de 7f : mêmes réseaux d'entraînement, graines 0-2, 600 000 pas contre M1, mêmes hyperparamètres PPO)
Le modèle graphe lève le mur de taille, sans perdre ailleurs. Critères (tous écrits avant résultats) :
 (a) **réseaux de 9 à 12 machines jamais vus** (`test_big`, dont 11-12 machines : plus grands que tout l'entraînement) : au moins **+20 points** sur le perceptron `mixte` évalué sur les mêmes réseaux (même graine d'évaluation) ;
 (b) **cycliques jamais vus** : au moins +10 points sur les 75,6 % du perceptron `mixte` ;
 (c) **chaîne bidirectionnelle** dessinée à la main : moyenne au-dessus de 40 % (perceptron `mixte` : 18 %) ;
 (d) **aucune perte de plus de 5 points** sur les acycliques jamais vus (perceptron `mixte` : 79,7 %).
Si (a) échoue, le mur de taille n'est pas un problème de représentation (il faudra alors regarder le budget d'entraînement / un curriculum de tailles).
Comparaisons appariées par graine, tests t (3 graines, donc faible puissance : on rapportera les écarts et p, sans sur-interpréter).
Limite connue d'avance : le jeu d'entraînement contient peu de réseaux de 9-10 machines (13 sur 48) et aucun de 11-12.

## Contrôles de bon sens faits avant le grand run (1 graine, mal armés statistiquement : ils servent à détecter un bug, pas à conclure)
Même graine 0, bras `mixte`, contre M1, 120 000 pas (1/5 du budget), 10 épisodes par réseau :
| | acycliques jamais vus | cycliques jamais vus | cycliques dessinés à la main |
|---|---|---|---|
| perceptron | 40 % | 48 % | 23 % |
| graphe | 54 % | 61 % | 47 % |
Question : le graphe apprend-il, ou n'est-ce que l'a priori de départ ? Même modèle graphe, 20 épisodes par réseau : **2 048 pas : 44 % / 52 %** ; **120 000 pas : 51 % / 59 %** (acycliques / cycliques).
Lecture : l'a priori à lui seul donne déjà ~44-52 % (le scripté fait ~15 %), l'apprentissage ajoute ~+7 points sur les 118 000 premiers pas. Rien ne casse (pas de bug visible), mais
ce n'est PAS une preuve que le graphe fait mieux que le perceptron : c'est le run complet (3 graines, 600 000 pas) qui répond à H11. À rapporter tel quel, y compris le constat que l'a priori pèse beaucoup.
