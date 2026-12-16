"""Défenseurs de l'échelle D0..Dn, branchés par l'interface native `DefenderAgent`.

Aucun fork de CyberBattleSim : un défenseur est un objet avec une méthode
`step(environment, actions, t)` appelée après chaque action de l'attaquant.

Les paramètres D0 et D1 sont des VALEURS INITIALES, à calibrer en phase 4.
"""

from __future__ import annotations

import re
from typing import Optional

from cyberbattle._env.defender import DefenderAgent, ScanAndReimageCompromisedMachines


class _CountingActions:
    """Proxy des actions du défenseur qui compte les réinstallations (base de la mesure de furtivité)."""

    def __init__(self, actions, owner: "InstrumentedScanAndReimage"):
        self._actions = actions
        self._owner = owner

    def reimage_node(self, node_id):
        self._owner.reimage_events += 1
        return self._actions.reimage_node(node_id)

    def __getattr__(self, name):
        return getattr(self._actions, name)


class InstrumentedScanAndReimage(ScanAndReimageCompromisedMachines):
    """Défenseur natif + compteur de machines réinstallées."""

    def __init__(self, probability: float, scan_capacity: int, scan_frequency: int):
        super().__init__(probability, scan_capacity, scan_frequency)
        self.reimage_events = 0

    def step(self, environment, actions, t: int):
        super().step(environment, _CountingActions(actions, self), t)

    def pop_reimage_events(self) -> int:
        """Retourne le nombre de réinstallations depuis le dernier appel, puis remet à zéro."""
        n, self.reimage_events = self.reimage_events, 0
        return n


DEFENDER_PRESETS = {
    "D0": dict(probability=0.3, scan_capacity=1, scan_frequency=5),  # faible
    "D1": dict(probability=0.7, scan_capacity=3, scan_frequency=2),  # agressif : un MUR (cred-lookup 0 %)
    # Niveaux intermédiaires de la phase 4, choisis sur la calibration (results/calibration.md, cred-lookup, 3 graines x 10 épisodes).
    "M1": dict(probability=0.3, scan_capacity=3, scan_frequency=5),  # cred-lookup ~83 %
    "M2": dict(probability=0.5, scan_capacity=2, scan_frequency=3),  # cred-lookup ~47 %
    "M3": dict(probability=0.5, scan_capacity=3, scan_frequency=3),  # cred-lookup ~20 %
}


def parse_params(name: str) -> Optional[dict]:
    """'P0.5c2f3' -> probabilité 0.5, capacité de scan 2, fréquence 3 (un scan tous les 3 pas). None si le nom n'a pas cette forme."""
    m = re.fullmatch(r"P(\d*\.?\d+)c(\d+)f(\d+)", name)
    if not m:
        return None
    return dict(probability=float(m.group(1)), scan_capacity=int(m.group(2)), scan_frequency=int(m.group(3)))


def param_name(probability: float, scan_capacity: int, scan_frequency: int) -> str:
    return f"P{probability:g}c{scan_capacity}f{scan_frequency}"


def make_defender(name: str) -> Optional[DefenderAgent]:
    """'none' -> pas de défenseur ; 'D0' / 'D1' -> défenseur natif instrumenté ; 'P<prob>c<cap>f<freq>' -> défenseur paramétré."""
    if name == "none":
        return None
    params = parse_params(name)
    if params is not None:
        return InstrumentedScanAndReimage(**params)
    if name not in DEFENDER_PRESETS:
        raise ValueError(f"Défenseur inconnu: {name!r}. Choix: none, {', '.join(DEFENDER_PRESETS)}")
    return InstrumentedScanAndReimage(**DEFENDER_PRESETS[name])
