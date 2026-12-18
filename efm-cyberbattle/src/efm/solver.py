"""Vérificateur : un réseau est-il « soluble » (l'attaquant peut-il contrôler assez de machines) ?

Sert de garde-fou AVANT tout entraînement (phase 7) : on n'entraîne jamais sur un réseau impossible, sinon l'attaquant
ne reçoit aucun signal. C'est aussi la référence qui dit combien de machines un attaquant parfait prend.

Modèle d'accessibilité (identique à la sémantique de netspec, sans hasard) : l'attaquant part de `start` ; depuis toute
machine contrôlée, il découvre les voisins (T1083) et leurs identifiants (T1552.001), donc peut se connecter à eux en SSH
(T1021.004) et les contrôler. L'ensemble contrôlable est donc la composante atteignable depuis `start` en suivant les
liens. On calcule sa taille par un simple parcours en largeur : pas de simulation, pas d'apprentissage, résultat exact.
"""
from __future__ import annotations

from collections import deque
from typing import List

from efm.netspec import NetSpec


def reachable_from_start(spec: NetSpec) -> List[str]:
    """Machines que l'attaquant finit par contrôler, dans l'ordre de découverte (BFS depuis `start`)."""
    spec.validate()
    seen = {spec.start}
    order = [spec.start]
    queue = deque([spec.start])
    while queue:
        current = queue.popleft()
        for nb in spec.machines[current].get("links", []):
            if nb not in seen:
                seen.add(nb)
                order.append(nb)
                queue.append(nb)
    return order


def solvable(spec: NetSpec, own_atleast: int) -> bool:
    """Vrai si l'attaquant peut contrôler au moins `own_atleast` machines."""
    return len(reachable_from_start(spec)) >= own_atleast


def coverage(spec: NetSpec) -> float:
    """Part des machines atteignables depuis `start` (1.0 = réseau entièrement prenable)."""
    return len(reachable_from_start(spec)) / len(spec.machines)
