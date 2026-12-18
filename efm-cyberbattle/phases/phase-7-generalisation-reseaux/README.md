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
3. **Vocabulaire commun** : tous les réseaux partagent le même espace d'observation (487) et d'actions (4589), quelle
   que soit leur taille ou leur forme — condition pour qu'UN modèle serve sur tous (vérifié sur 4 réseaux différents).
4. **Vérificateur de solubilité** (`src/efm/solver.py`) : par un simple parcours, dit combien de machines un attaquant
   parfait peut prendre. Sert de garde-fou : on n'entraîne jamais sur un réseau impossible.
5. **Générateur** (`src/efm/netgen.py`) : des réseaux variés, reproductibles par graine, toujours entièrement solubles
   (arbre couvrant + liens supplémentaires). Vérifié sur 30 graines.

Vérification rapide : un attaquant MaskablePPO entraîné sur un réseau généré de 9 machines atteint 100 % en 15 000 pas.

## Phase 7a (à préparer) : entraîner sur beaucoup de réseaux, tester sur des réseaux jamais vus
Un attaquant entraîné sur N réseaux générés (un tiré au hasard à chaque épisode), évalué sur :
  - des réseaux générés RÉSERVÉS (graines jamais vues à l'entraînement) ;
  - les réseaux dessinés à la main (`networks/*.yaml`).
Hypothèse à écrire avant les résultats : le taux de réussite sur les réseaux réservés est proche de celui sur les
réseaux d'entraînement (il a appris à attaquer, pas un réseau par cœur).

## Choix non mesurés (à décider avant de lancer)
Bornes communes (13 machines, 13 identifiants) ; sémantique d'une machine (un service SSH, deux vulnérabilités
locales) ; tailles générées (4 à 10 machines) ; probabilité de liens supplémentaires (0,3).
