import numpy as np

from efm.envs import make_env
from efm.seeding import seed_everything


def _rollout(seed: int, defender: str = "D1", steps: int = 150):
    seed_everything(seed)
    env = make_env("toyctf-small", defender=defender, max_steps=steps)
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(steps):
        idx = int(rng.choice(np.flatnonzero(env.action_masks())))
        _, reward, term, trunc, _ = env.step(idx)
        out.append((idx, float(reward)))
        if term or trunc:
            break
    return out


def test_same_seed_same_trajectory():
    assert _rollout(42) == _rollout(42)


def test_different_seed_changes_trajectory():
    assert _rollout(1) != _rollout(2)
