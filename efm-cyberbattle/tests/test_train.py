import pytest

from efm.run_train import parse_shard, select_shard
from efm.train import ALGOS, run_training


def test_shards_partition_without_overlap():
    jobs = list(range(17))
    parts = [select_shard(jobs, i, 3) for i in (1, 2, 3)]
    assert sorted(sum(parts, [])) == jobs
    assert all(not set(a) & set(b) for a in parts for b in parts if a is not b)


def test_shard_syntax_is_checked():
    assert parse_shard("2/4") == (2, 4)
    for bad in ("0/2", "3/2", "a/b"):
        with pytest.raises(ValueError):
            parse_shard(bad)


@pytest.mark.parametrize("algo", ALGOS)
def test_each_algo_trains_and_evaluates(algo):
    res = run_training(algo, "chain-4", "none", seed=0, timesteps=1500, eval_episodes=1, checkpoints=2, max_steps=60)
    assert [c["timesteps"] for c in res["curve"]] == [750, 1500]
    assert all(len(c["episodes"]) == 1 for c in res["curve"])


def test_defender_ladder_and_parametric_names():
    from efm.defenders import make_defender, param_name, parse_params
    assert parse_params("P0.5c2f3") == dict(probability=0.5, scan_capacity=2, scan_frequency=3)
    assert parse_params("D0") is None and param_name(0.5, 2, 3) == "P0.5c2f3"
    for name in ("none", "D0", "M1", "M2", "M3", "D1", "P0.3c1f5"):
        make_defender(name)
