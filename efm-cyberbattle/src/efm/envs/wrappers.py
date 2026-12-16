"""Point d'adaptation UNIQUE entre CyberBattleSim et les bibliothèques de RL.

- `FlatObservationWrapper` : observation dict imbriquée -> vecteur float32 (one-hot).
- `FlatMaskedActionWrapper` : action dict -> entier unique (`Discrete`), plus un
  masque booléen exact des actions valides (`action_masks()`), compatible MaskablePPO.

Tout le reste du projet passe par ces deux classes : si le simulateur change,
c'est ici (et seulement ici) qu'on corrige.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

# Ordre FIXE des familles d'actions dans l'indice aplati.
_KINDS = ("connect", "local_vulnerability", "remote_vulnerability")


class FlatObservationWrapper(gym.ObservationWrapper):
    def __init__(self, env: gym.Env):
        super().__init__(env)
        inner = env.observation_space.spaces
        # on écarte le masque (traité à part) et les champs internes "_xxx" (DummySpace)
        self._keys = sorted(k for k in inner if k != "action_mask" and not k.startswith("_"))
        self._inner = spaces.Dict({k: inner[k] for k in self._keys})
        dim = spaces.flatdim(self._inner)
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(dim,), dtype=np.float32)

    def observation(self, observation):
        sub = {k: observation[k] for k in self._keys}
        return spaces.flatten(self._inner, sub).astype(np.float32)


CONNECT_SIZE: dict = {}  # taille totale de l'espace aplati -> nombre d'actions `connect` (rempli à la construction)


class FlatMaskedActionWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env):
        super().__init__(env)
        b = env.unwrapped.bounds
        n, c, p = b.maximum_node_count, b.maximum_total_credentials, b.port_count
        self._shapes = {
            "connect": (n, n, p, c),  # source, cible, port, identifiant
            "local_vulnerability": (n, b.local_attacks_count),  # source, vulnérabilité
            "remote_vulnerability": (n, n, b.remote_attacks_count),  # source, cible, vulnérabilité
        }
        self._offsets = {}
        total = 0
        for kind in _KINDS:
            self._offsets[kind] = total
            total += int(np.prod(self._shapes[kind]))
        self.action_space = spaces.Discrete(total)
        CONNECT_SIZE[total] = int(np.prod(self._shapes['connect']))

    # --- conversions indice <-> action native -------------------------------
    def decode(self, index: int) -> dict:
        index = int(index)
        for kind in reversed(_KINDS):
            if index >= self._offsets[kind]:
                coords = np.unravel_index(index - self._offsets[kind], self._shapes[kind])
                return {kind: np.array(coords, dtype=np.int64)}
        raise ValueError(f"Indice d'action invalide: {index}")

    def encode(self, action: dict) -> int:
        (kind, coords), = action.items()
        return self._offsets[kind] + int(np.ravel_multi_index(tuple(int(x) for x in coords), self._shapes[kind]))

    # --- masque exact des actions valides -----------------------------------
    def action_masks(self) -> np.ndarray:
        mask = self.env.unwrapped.compute_action_mask()
        return np.concatenate([np.asarray(mask[k], dtype=bool).ravel() for k in _KINDS])

    def step(self, action):
        return self.env.step(self.decode(action))
