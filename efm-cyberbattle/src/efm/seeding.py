"""Gestion centralisée des graines aléatoires.

Pourquoi un module dédié : le défenseur natif de CyberBattleSim tire ses
nombres aléatoires dans les générateurs GLOBAUX (`random` et `numpy.random`).
`env.reset(seed=...)` ne suffit donc PAS à rendre une expérience reproductible.
Toute expérience doit appeler `seed_everything` au départ.
"""

from __future__ import annotations

import random

import numpy as np


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:  # torch est optionnel pour les tests purement "environnement"
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover
        pass
