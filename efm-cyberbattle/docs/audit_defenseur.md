# Audit du code de CyberBattleSim côté défenseur

Commit audité : `aebf185ab0a7515f983ee696cb7b71d3fdcd107f` (le code installé dans `.venv` est identique, vérifié par `diff -r`).
Fichiers lus en entier : `_env/defender.py`, `simulation/actions.py` (classe `DefenderAgentActions` et logique d'attaque),
`_env/cyberbattle_env.py` (`step`, `reset`, buts, contraintes, masque), `simulation/model.py` (`NodeInfo`, `ListeningService`,
`FirewallConfiguration`), réseaux `chain-4` et `toyctf-small`. Les points marqués « testé » ont été vérifiés par un script.

## 1. Comment un défenseur se branche
- `CyberBattleEnv.step` appelle, après chaque action de l'attaquant : `defender_actuator.on_attacker_step_taken()` puis
  `defender_agent.step(environment, actions, t)`. Un défenseur appris peut donc être un `DefenderAgent` dont `step` interroge
  une politique : **aucune modification de CyberBattleSim n'est nécessaire**.
- Le défenseur reçoit l'objet `Environment` complet : il voit la **vérité terrain** (`agent_installed` de chaque nœud).
  L'observation partielle du défenseur doit donc être construite par nous.
- L'objet défenseur **survit aux `reset`** et n'a pas de méthode de remise à zéro ; seul `t` repart de 1.
- Les défenseurs fournis utilisent les générateurs globaux `random` et `numpy.random`, pas la graine de l'environnement.

## 2. Actions défensives réellement disponibles (`DefenderAgentActions`)
| Action | Effet | Coût en disponibilité (SLA) | Piège |
|---|---|---|---|
| `reimage_node(n)` | retire l'attaquant du nœud, machine indisponible | nœud à 0 pendant **16 pas** (constante 15, plus un pas : testé) | `assert` si le nœud n'est pas réimageable |
| `block_traffic(n, port, incoming)` | règle de pare-feu BLOCK | **aucun** (testé : disponibilité 1,000) | — |
| `allow_traffic(n, port, incoming)` | règle ALLOW | aucun | — |
| `stop_service(n, port)` | service arrêté | oui (testé : 0,722 après arrêt de SSH/RDP sur les 5 nœuds) | `assert` si la machine n'est pas en marche |
| `start_service(n, port)` | service relancé | rétablit | même `assert` |

Il n'existe **pas d'action « scanner »** : dans `ScanAndReimageCompromisedMachines`, le scan n'est qu'une lecture de
`agent_installed` suivie d'un tirage de probabilité. Un scan devra être simulé par notre wrapper.
Il n'existe pas non plus d'action pour **invalider des identifiants** ni (via l'actionneur) pour corriger une vulnérabilité ;
`ExternalRandomEvents` le fait en modifiant directement l'environnement.

## 3. Ce que chaque action bloque vraiment
- Le pare-feu et les services ne sont vérifiés **que dans `connect_to_remote_machine`**. Les exploits distants les ignorent.
- Sur `chain-4`, toutes les vulnérabilités distantes sont des sondes (`ProbeSucceeded`/`ProbeFailed`) : l'attaquant ne prend
  un nœud **que par connexion SSH/RDP avec identifiant**. Bloquer ou arrêter SSH/RDP l'arrête complètement (testé : -10, échec).
- Sur `toyctf-small`, une partie de la progression passe par des exploits distants : le pare-feu y est bien moins efficace.

## 4. Points critiques pour un défenseur appris
1. **Défense triviale gratuite** : bloquer SSH et RDP en entrée sur tous les nœuds dès le premier pas arrête l'attaque sans
   aucun coût de disponibilité (testé). Sans coût ajouté par notre récompense, un défenseur appris trouvera ce raccourci.
2. **Le réimage ne fait que retarder** : les identifiants volés restent valables ; après 16 pas, l'attaquant se reconnecte
   avec le même identifiant (testé). La reconquête ne lui rapporte rien (récompense 0) : seul le but final l'y pousse.
3. **L'éviction complète est impossible** : le nœud de départ n'est pas réimageable, donc `DefenderGoal(eviction=True)`
   n'est jamais atteint.
4. **Contrainte de SLA** : `maintain_sla` vaut 0 par défaut (jamais violée). Si on la fixe et qu'elle est violée,
   l'épisode s'arrête et c'est **l'attaquant** qui reçoit la récompense de victoire.
5. **But de l'attaquant** : `low_availability` vaut 1,0 par défaut, ce qui empêche l'attaquant de gagner dès qu'un défenseur
   est présent et que la disponibilité vaut 1,0. Notre fabrique le neutralise déjà (`low_availability=2.0`).
6. **Décalage d'un pas** : l'observation et le masque de l'attaquant sont calculés avant l'action du défenseur ; l'attaquant
   voit un réimage au pas suivant.
7. **Récompense de l'attaquant tronquée** : `reward = max(0.0, reward)` à chaque pas ; les pénalités (-10 pour un pare-feu,
   etc.) ne lui parviennent jamais. Cela vaut aussi pour tous nos entraînements des phases 3 à 5.

## 5. Défauts mineurs relevés dans le code fourni
- `ScanAndReimageCompromisedMachines` tire les nœuds avec `random.choices` (avec remise) : un même nœud peut être scanné deux
  fois au même pas, donc la capacité effective est parfois inférieure à `scan_capacity`. Cela concerne D0, D1, M1, M2, M3.
- `ExternalRandomEvents.firewall_change_add` vérifie la liste `incoming` avant d'ajouter une règle `outgoing`.
- Les dates de réimage et de prise de contrôle utilisent l'horloge réelle (`datetime.now()`), pas le numéro de pas.

## 6. MARLon
Le papier (arXiv 2304.11052) décrit l'ajout d'un défenseur entraînable. Aucun dépôt de code public n'a été trouvé
lors de cette vérification : notre wrapper sera écrit par nous.

## 7. Décisions à prendre avant de coder
- Quelles actions donner au défenseur : réimage seul, ou aussi pare-feu et services ?
- Quel coût attribuer au pare-feu (il n'en a aucun dans le simulateur) ?
- Quelle observation (quels scans, quelle probabilité de détection) ?

## 8. Premier essai du défenseur (`src/efm/blue.py`) : le pare-feu rend le jeu trivial
Attaquant MaskablePPO figé (30 000 pas, sans défenseur), 5 épisodes de 1 000 pas sur `chain-4` :

| Défenseur | Victoires de l'attaquant | Retour du défenseur | Disponibilité effective |
|---|---|---|---|
| Rien | 5/5 (en 348 pas) | -8 578 | 1,000 |
| Aléatoire | 0/5 | -7 090 | 0,422 |
| Tout bloquer (SSH et RDP partout) | 0/5 | -2 772 | 0,723 |
| **Bloquer seulement SSH sur 1_LinuxNode** | **0/5** | **-556** | **0,944** |

Une seule action, bloquer le port d'entrée du premier nœud, arrête l'attaquant pour toujours, à un coût minime.
`chain-4` est une chaîne : il n'y a aucun autre chemin. Même constat par analyse sur `toyctf-small` : sans `Website`
(un seul port SSH à bloquer), l'attaquant ne peut posséder que 3 nœuds sur les 6 exigés.
Conséquence : avec le pare-feu, un défenseur appris convergerait vers cette coupure, et l'attaquant n'aurait rien à apprendre
en retour. Pas de co-évolution possible sur ces réseaux.

## 9. Deuxième raccourci trouvé par l'apprentissage : le réimage permanent du nœud d'entrée
Sans limite de réimages, réimager `1_LinuxNode` dès qu'il revient (tous les 16 pas) le garde hors service et bloque
l'attaquant pour toujours, pour 1/6 de disponibilité (vérifié : 0 % de victoires, disponibilité 0,843, aucun scan).
Le défenseur appris de la phase 6a l'a découvert sur 2 graines sur 5. Comme le pare-feu, c'est une coupure du seul
passage de la chaîne. Correction retenue après mesure : attente de 16 pas entre deux réimages d'un même nœud
(`reimage_cooldown`), contrôlée par le garde-fou `src/efm/check_game.py`.
