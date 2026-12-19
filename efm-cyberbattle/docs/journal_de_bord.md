# Journal de bord

Règle : on note ici ce qui est fait, ce qui est décidé, et surtout **ce qui a été choisi sans être mesuré**. Les résultats négatifs y sont aussi.

## Décisions et conventions
- Aucune donnée n'est inventée ou complétée pour combler un manque : ce qui manque est signalé avant de coder.
- Évaluation **stochastique** pour tous les algorithmes (l'évaluation déterministe sous-estimait gravement MaskablePPO : 0/10 contre 10/10 sur le même modèle).
- Les budgets d'entraînement ne sont jamais mélangés dans un tableau.
- Hyperparamètres de la phase 3 : fixés à la main et **non réglés** (volontairement, pour que la comparaison soit équitable). La phase 5b montre qu'ils étaient mauvais pour M1 : les résultats des phases 3 et 4 sont donc des bornes basses pour MaskablePPO.
- Réglage de la phase 5b : graines de réglage (100, 101) disjointes des graines de test (0 à 9).

## Chronologie
- **Phase 0 à 2.** Environnement, socle, 150 runs de baselines. Les 75 runs `toyctf-small` sont invalides (but impossible : la solution complète ne compromet que 6 machines sur 10).
- **Phase 3.** 30 entraînements à 100 000 pas : MaskablePPO 100 % sans défenseur, PPO et DQN 0 %. Puis 10 entraînements à 500 000 pas : PPO atteint 100 % (décollage entre 125 000 et 375 000 pas), DQN reste à 0 %.
- **Phase 4.** Balayage de 27 défenseurs, niveaux M1, M2, M3. MaskablePPO contre M1 : 38 % à 100 000 pas, 20 % à 500 000 pas (instable : courbe jusqu'à 50 % vers 125 000 pas puis descente).
- **Phase 5, ablation 1.** `+best` 48 %, `+curr` 46 % (non significatifs), `+stealth` à 10 : 8 % (nettement pire).
- **Phase 5b (115 entraînements).** Réglage des hyperparamètres : MaskablePPO contre M1 passe de **37 % à 84 %** sur 10 graines de test (p = 1,4e-5). Validation 97,5 % contre test 84 % : malédiction du gagnant d'environ 13 points. Curriculum sans effet sur 10 graines (41 %), furtivité sans effet à 0,1 et 1, néfaste à 10. Voir `phases/phase-5-innovations/README.md`.
- **Phase 5c (20 entraînements, 135 au total).** Les réglages trouvés contre M1 ne se transfèrent pas : M2 0 % → 10 % (p = 0,09, non significatif), M3 4 % → 2 %, D1 0 % partout (agent scripté compris). Réglages propres à M1 ou budget trop court : non départagé.
- **Phase 6 (en cours).** Audit du simulateur côté défenseur ; le pare-feu rend le jeu trivial (un port bloqué suffit) : défenseur appris « scan + réimage » (`blue.py`). Faisabilité : il rejoint le scripté en 200 000 pas. **Phase 6a (5 graines)** : défenseur appris -2 673 contre scripté -3 859 (p = 0,09), 25 % de réimages en moins, disponibilité 75 % contre 67 % ; deux régimes selon la graine. **Phase 6b (15 entraînements)** : H1 rejetée en sens inverse ; le co-entraînement fait désapprendre l'attaquant (2 % sur les défenseurs de test) car le défenseur appris gagne toujours ; le bras « fixe » (300 000 pas de plus contre M1) généralise : 12 % → 55 % (p = 5,8e-5). **Phase 6c** : co-entraînement à difficulté adaptative inefficace (la détection reste au minimum sans que l'attaquant gagne) ; bras long : 62 % sur les scriptés de test, 14 % sur les défenseurs appris jamais vus. **Correction (18 décembre)** : le défenseur appris des graines 1 et 3 garde le nœud d'entrée en réimage permanent (62,5 réimages = 1 000 / 16, disponibilité 5/6) ; reproduit par un script sans scan. Faille de conception, pas de code ; résultats du défenseur 6a à 6c à relire en conséquence ; correction mesurée : attente de 16 pas entre deux réimages d'un même nœud (le raccourci ne marche plus, la défense honnête a le meilleur retour) ; garde-fou `check_game` qui refuse un jeu dégénéré avant tout calcul. **Phase 6a bis (5 graines)** : défenseur appris honnête au niveau du scripté (retour -4 374 contre -4 496, p = 0,37 ; 5 faux positifs par épisode au lieu de 26 à 33). Phase 6b bis (co-entraînement corrigé) préparée. **Phase 7 (socle)** : format de réseau YAML éditable, vocabulaire MITRE ATT&CK (étiquettes sur actions abstraites), espace commun à tous les réseaux (obs 727, actions 4589), vérificateur de solubilité, générateur reproductible. Un attaquant atteint 100 % sur un réseau généré de 9 machines. **Bug de borne trouvé à la revue** (observation qui déborde quand le réseau atteint la borne) corrigé (`NODE_BOUND = MAX_NODES + 1`), avec tests de non-régression. Dépendances ajoutées : `pyyaml`, `scipy`.
- **Phase 5e (68 runs, 160 entraînements au total).** Réglage Optuna (TPE) contre M2 : 47,5 % en validation, **4 % en test** (défaut 6 %, réglage M1 9 %, aucune différence). Les deux graines de réglage d'un même essai ne s'accordent pas (rang 0,42 contre 0,84 pour M1) : le classement était du bruit. Dépendance ajoutée : `optuna`.
- **Phase 5d (5 entraînements, 140 au total).** `+hp` contre M2 à 500 000 pas : 6 % (référence 14 %, p = 0,56). Pic précoce à 10 % puis effondrement sur 4 graines sur 5. Le budget plus long n'aide pas : hypothèse « budget trop court » écartée.

## Choix faits sans mesure (à justifier ou à tester)
| Choix | Valeur | Où |
|---|---|---|
| Pénalité de furtivité par défaut | 10 par machine réinstallée | `efm.train.STEALTH_PENALTY` |
| Pénalités de la phase 5b | 0,1 et 1 | `scripts/phase5b.sh` |
| Épisodes de validation | 20 | `efm.train.VAL_EPISODES` |
| Intervalles de recherche des hyperparamètres | voir `efm.tune.SPACE` | `efm.tune` |
| Nombre d'essais de réglage | 24, 2 graines par essai | `scripts/phase5b.sh` |
| Hyperparamètres DQN | tampon 50 000, exploration 0,3, epsilon final 0,05 : non réglés | `efm.train` |

## Limites connues
- Un seul réseau (`chain-4`) : la généralisation est l'objet de la phase 6.
- Hyperparamètres réglés sur M1 et `chain-4` seulement ; ils ne se transfèrent pas à M2 et M3 (phase 5c), et un réglage fait contre M2 n'aide pas non plus (phase 5e).
- 5 graines : le bruit d'un run à l'autre est d'environ ±10 points sur le taux de succès.
- L'échelle de défenseurs est calibrée avec l'agent scripté cred-lookup, pas avec l'agent appris.
- Dans la vidéo explicative, le réseau de neurones est une illustration (poids aléatoires), pas ton agent ; le point à 0 pas des courbes est un point d'ancrage.


## 2026-12-19 : phases 6b bis et 7
- **6b bis (jeu corrigé, cooldown 16)** : le co-entraînement s'effondre à nouveau (H5 et H6 rejetées : -31,5 et -61,5 points, p = 0,018 et 0,0002). La matrice croisée montre que l'attaquant de départ bat TOUS les défenseurs (jusqu'à 70 %) : ce n'est pas un défenseur imbattable, c'est le processus de co-entraînement qui effondre la politique de l'attaquant. Résultat négatif solide : la bonne recette reste un adversaire fixe et fort. Branche close.
- **7a / 7b** : un seul attaquant entraîné sur 24 réseaux générés réussit 98,8 % (sans défenseur) et 73,8 % (contre M1) sur des réseaux jamais vus, contre 94,3 % et 14,3 % pour le scripté (p = 0,16 puis 0,004).
- **Piège évité** : l'entraînement (21 %) semblait plus bas que l'inconnu (74 %) ; c'était la taille des réseaux évalués. À taille égale l'écart est de -2,0 points (±7,5) : H7 confirmée.
- **Mur identifié** : au-delà de 8 machines l'attaquant échoue (3 % à 9, 0 % à 10) : cible de l'étape 2.

## 2026-12-19 (suite) : phases 7c à 7f
- **7c** : le plafond de 1000 pas explique une partie du mur de taille à 8 machines (20 % -> 67 % avec 6000 pas) mais pas au-delà (9 machines 3 % -> 16 %, 10 machines 0 %). 0 % d'évictions : tous les échecs sont des timeouts.
- **7d** : audit (aucune fuite train/test, machine de départ non réimageable = règle de Microsoft) ; limite trouvée : tous les réseaux étaient acycliques. Sur des réseaux cycliques : anneau 95-100 %, maille 10-50 %, chaîne bidirectionnelle 0 %.
- **7e** : la trace montre deux échecs différents : sur la chaîne bidirectionnelle l'attaquant plafonne à 3 machines sur 5 (n'avance pas) ; sur la maille il approche (6 sur 7) mais ne tient pas.
- **7f** : ajouter des cycles à l'entraînement gagne +20 pts sur des cycliques jamais vus (p = 0,002) sans perte sur les acycliques ; H10 partiellement confirmée (seuil +30 non atteint). À contrôler : plus de petits réseaux dans le mixte (bras `controle`).
- **7f, bras contrôle** : le gain de +20 pts du mixte se décompose en ~+11 (plus de petits réseaux) et ~+9 (cycles), aucun significatif avec 3 graines. Sur les réseaux cycliques difficiles dessinés à la main, seuls les cycles aident (+16 pts, p = 0,077) ; la chaîne bidirectionnelle n'est sortie de 0 % que par le bras mixte. Conclusion : indice, pas preuve. Le mur de taille persiste partout.

## Phase 8 : architecture graphe (décision : pas de PFE, donc on le fait dans l'EFM)
- Constat qui motive : le simulateur laisse n'importe quel identifiant sur n'importe quelle cible (`__update_action_mask`), l'attaquant n'a aucune mémoire de ses actions, et le perceptron doit apprendre « identifiant c ouvre machine t » par indice : la difficulté croît avec n².
- Construit : `envs/graphobs.py` (observation par machine/identifiant + mémoire des propres actions, sans information cachée), `graphpolicy.py` (encodeurs partagés, 3 tours de messages, score d'action structuré ; masque du simulateur inchangé), `tests/test_graph_policy.py` (6 tests dont l'équivariance), option `--arch graph` de `phase7f` (mêmes réseaux, graines, budget, hyperparamètres PPO), groupe `test_big` (9-12 machines), `phase8_eval.py` (évaluer des modèles déjà entraînés). 81 tests passent.
- Hypothèse H11 et ses 4 critères écrits dans le README AVANT résultat.
- Contrôles de bon sens (graine 0, 120 k pas) : graphe > perceptron au même budget, mais le modèle presque vierge (2 k pas) fait déjà 44 %/52 % : l'a priori pèse beaucoup, l'apprentissage ajoute ~+7 pts sur 118 k pas. Le verdict est réservé au run complet.
- Coût : ~79 pas/s contre 175 pour le perceptron ; run complet ~3 h sur 3 processus.
