import numpy as np

from efm.envs import make_env


def test_spaces_are_consistent(preset):
    env = make_env(preset, defender="none")
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert env.action_masks().shape == (env.action_space.n,)
    assert env.action_masks().dtype == bool


def test_mask_is_tiny_but_never_empty(env):
    mask = env.action_masks()
    assert mask.sum() >= 1
    assert mask.sum() < 0.01 * mask.size  # le masquage est indispensable


def test_encode_decode_roundtrip(env):
    for idx in np.flatnonzero(env.action_masks()):
        assert env.encode(env.decode(idx)) == idx
    rng = np.random.default_rng(0)
    for idx in rng.integers(0, env.action_space.n, size=500):
        assert env.encode(env.decode(idx)) == idx


def test_every_masked_valid_action_is_really_valid(env):
    base = env.unwrapped
    rng = np.random.default_rng(1)
    for _ in range(100):
        mask = env.action_masks()
        idx = int(rng.choice(np.flatnonzero(mask)))
        assert base.is_action_valid(env.decode(idx))
        _, _, terminated, truncated, _ = env.step(idx)
        if terminated or truncated:
            env.reset()


def test_masked_out_actions_are_invalid(env):
    base = env.unwrapped
    mask = env.action_masks()
    rng = np.random.default_rng(2)
    invalid = rng.choice(np.flatnonzero(~mask), size=200, replace=False)
    assert not any(base.is_action_valid(env.decode(i)) for i in invalid)


def test_bounds_cover_the_real_network(preset):
    env = make_env(preset, defender="none")
    env.reset(seed=0)
    base = env.unwrapped
    assert len(base.environment.network.nodes) <= base.bounds.maximum_node_count


def test_random_valid_rollout_never_overflows_bounds(preset):
    env = make_env(preset, defender="D1", max_steps=1500)
    env.reset(seed=0)
    rng = np.random.default_rng(0)
    for _ in range(1500):
        _, _, terminated, truncated, _ = env.step(int(rng.choice(np.flatnonzero(env.action_masks()))))
        if terminated or truncated:
            env.reset()
