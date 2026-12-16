"""Mesure de vitesse : pas de simulation par seconde avec une politique aléatoire valide.

    uv run python -m efm.bench --env toyctf-small --defender D1 --steps 20000
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from efm.envs import make_env
from efm.seeding import seed_everything


def run(env_name: str, defender: str, steps: int, seed: int) -> dict:
    seed_everything(seed)
    env = make_env(env_name, defender=defender)
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    episodes, ep_len, lengths = 0, 0, []
    t0 = time.perf_counter()
    for _ in range(steps):
        valid = np.flatnonzero(env.action_masks())
        _, _, terminated, truncated, _ = env.step(int(rng.choice(valid)))
        ep_len += 1
        if terminated or truncated:
            episodes += 1
            lengths.append(ep_len)
            ep_len = 0
            env.reset()
    dt = time.perf_counter() - t0
    return {
        "env": env_name,
        "defender": defender,
        "steps": steps,
        "seconds": round(dt, 2),
        "steps_per_second": round(steps / dt, 1),
        "episodes": episodes,
        "mean_episode_length": round(float(np.mean(lengths)), 1) if lengths else None,
        "action_space": int(env.action_space.n),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="toyctf-small")
    p.add_argument("--defender", default="none")
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    print(run(a.env, a.defender, a.steps, a.seed))


if __name__ == "__main__":
    main()
