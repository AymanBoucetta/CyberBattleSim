"""Test de fumée : un entraînement MaskablePPO de quelques minutes, à lancer avant toute série longue.

    uv run python -m efm.smoke
"""

from __future__ import annotations

import argparse
import time

import numpy as np
from sb3_contrib import MaskablePPO

from efm.envs import make_env
from efm.seeding import seed_everything


def run(env_name: str = "toyctf-small", defender: str = "D0", timesteps: int = 3000, seed: int = 0) -> dict:
    seed_everything(seed)
    env = make_env(env_name, defender=defender, max_steps=200)
    model = MaskablePPO("MlpPolicy", env, n_steps=256, batch_size=64, seed=seed, verbose=0)
    t0 = time.perf_counter()
    model.learn(total_timesteps=timesteps)
    train_s = time.perf_counter() - t0

    obs, _ = env.reset(seed=seed)
    total, steps, done = 0.0, 0, False
    while not done and steps < 200:
        action, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
        obs, reward, terminated, truncated, _ = env.step(int(action))
        total += float(reward)
        steps += 1
        done = terminated or truncated
    return {"train_seconds": round(train_s, 1), "eval_steps": steps, "eval_return": round(total, 1)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="toyctf-small")
    p.add_argument("--defender", default="D0")
    p.add_argument("--timesteps", type=int, default=3000)
    a = p.parse_args()
    print(run(a.env, a.defender, a.timesteps))


if __name__ == "__main__":
    main()
