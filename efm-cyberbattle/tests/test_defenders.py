import numpy as np
import pytest

from cyberbattle._env.defender import DefenderAgent
from efm.defenders import InstrumentedScanAndReimage, make_defender
from efm.envs import make_env
from efm.seeding import seed_everything


class RecordingDefender(DefenderAgent):
    """Défenseur sur mesure : prouve que l'interface native suffit (aucun fork)."""

    def __init__(self):
        self.calls = 0

    def step(self, environment, actions, t):
        self.calls += 1


def test_custom_defender_plugs_in_natively():
    d = RecordingDefender()
    env = make_env("toyctf-small", defender=d, max_steps=50)
    env.reset(seed=0)
    for _ in range(10):
        valid = np.flatnonzero(env.action_masks())
        env.step(int(valid[0]))
    assert d.calls == 10  # appelé après chaque pas de l'attaquant


def test_unknown_defender_is_rejected():
    with pytest.raises(ValueError):
        make_defender("D9")


def test_reimage_counter_counts_defender_actions():
    seed_everything(0)
    d = make_defender("D1")
    assert isinstance(d, InstrumentedScanAndReimage)
    env = make_env("toyctf-small", defender=d, max_steps=300)
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    total = 0
    for _ in range(300):
        _, _, term, trunc, _ = env.step(int(rng.choice(np.flatnonzero(env.action_masks()))))
        total += d.pop_reimage_events()
        if term or trunc:
            env.reset()
    assert total >= 0 and d.reimage_events == 0
