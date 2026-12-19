"""Phase 7a : entraîner UN SEUL attaquant sur BEAUCOUP de réseaux (généralisation inter-réseaux).

Idée centrale : au lieu d'un attaquant qui mémorise un réseau fixe, on en tire un nouveau à chaque épisode
(`MultiNetEnv`). Tous les réseaux partagent le même espace d'observation et d'actions (bornes communes de netspec),
donc une seule politique MaskablePPO les voit tous de la même façon. S'il réussit ensuite sur des réseaux qu'il n'a
JAMAIS vus (graines tenues à l'écart + réseaux dessinés à la main), c'est qu'il a appris à *attaquer*, pas à mémoriser.

Rien n'est inventé : chaque réseau vient du générateur vérifié (netgen) et le solver confirme qu'il est soluble.
"""
from __future__ import annotations

from typing import Callable, List, Optional

import gymnasium as gym
import numpy as np

from efm.evaluate import EpisodeResult, classify
from efm.envs.factory import WIN_REWARD
from efm.netgen import generate
from efm.netspec import NetSpec, make_spec_env
from efm.solver import reachable_from_start


class MultiNetEnv(gym.Env):
    """Un environnement attaquant qui change de réseau à chaque `reset`.

    Les espaces (observation, action) sont FIXES : ils viennent des bornes communes de netspec et ne dépendent pas de
    la taille du réseau tiré. C'est la condition pour qu'une seule politique serve sur tous les réseaux.
    """

    metadata: dict = {}

    def __init__(self, seeds: Optional[List[int]] = None, max_steps: int = 1000, defender: str = "none", pick_seed: int = 0,
                 specs: Optional[List[NetSpec]] = None, obs: str = "flat"):
        super().__init__()
        self._obs = obs
        # soit des graines (générateur sans cycle, phase 7a), soit des réseaux déjà construits (phase 7f : avec cycles)
        self._specs = list(specs) if specs is not None else [generate(s) for s in (seeds or [])]
        if not self._specs:
            raise ValueError("MultiNetEnv a besoin d'au moins un réseau (seeds ou specs)")
        self._seeds = list(range(len(self._specs)))  # indices dans self._specs
        self._max_steps = max_steps
        self._defender = defender
        self._rng = np.random.default_rng(pick_seed)  # tirage reproductible du réseau à chaque épisode
        # environnement de référence : fige les espaces (identiques pour tous les réseaux grâce aux bornes communes)
        self._inner = self._build(self._seeds[0])
        self.observation_space = self._inner.observation_space
        self.action_space = self._inner.action_space
        self.current_seed = self._seeds[0]

    def _build(self, seed: int) -> gym.Env:
        return make_spec_env(self._specs[seed], defender=self._defender, max_steps=self._max_steps, obs=self._obs)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        self.current_seed = int(self._rng.choice(self._seeds))
        self._inner = self._build(self.current_seed)
        return self._inner.reset()

    def step(self, action):
        return self._inner.step(action)

    def action_masks(self) -> np.ndarray:
        return self._inner.action_masks()

    def render(self):  # pragma: no cover - non utilisé
        return None

    def close(self):
        self._inner.close()


def evaluate_on_env(policy: Callable, env: gym.Env, episodes: int, seed: int) -> List[EpisodeResult]:
    """Évalue une politique aplatie sur UN environnement déjà construit (même protocole que evaluate_flat_policy)."""
    from efm.seeding import seed_everything

    seed_everything(seed)
    rng = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    out: List[EpisodeResult] = []
    for _ in range(episodes):
        total, steps, reward, terminated, truncated = 0.0, 0, 0.0, False, False
        while not (terminated or truncated):
            obs, reward, terminated, truncated, _ = env.step(policy(obs, env.action_masks(), rng))
            total += float(reward)
            steps += 1
        outcome = classify(terminated, float(reward))
        if outcome == "success":
            total -= WIN_REWARD
        out.append(EpisodeResult(outcome, steps, total, 0))
        obs, _ = env.reset()
    return out


def evaluate_spec(policy: Callable, spec: NetSpec, episodes: int, seed: int, max_steps: int = 1000,
                  defender: str = "none", obs: str = "flat") -> List[EpisodeResult]:
    """Évalue sur un réseau décrit (généré ou dessiné à la main). L'objectif est de contrôler TOUTES les machines atteignables."""
    env = make_spec_env(spec, defender=defender, max_steps=max_steps, own_atleast=len(reachable_from_start(spec)), obs=obs)
    try:
        return evaluate_on_env(policy, env, episodes, seed)
    finally:
        env.close()
