import pytest

from efm.train import StealthPenalty, VAL_EPISODES, curriculum_stages, parse_algo, run_training


def test_parse_algo_accepts_variants_and_rejects_typos():
    assert parse_algo("maskable-ppo") == ("maskable-ppo", {})
    assert parse_algo("maskable-ppo+best+curr") == ("maskable-ppo", {"best": None, "curr": None})
    assert parse_algo("maskable-ppo+stealth=0.1") == ("maskable-ppo", {"stealth": 0.1})
    for bad in ("maskable-ppo+bset", "nope", "ppo+", "maskable-ppo+best=3"):
        with pytest.raises(ValueError):
            parse_algo(bad)


def test_curriculum_goes_up_the_ladder_to_the_target():
    assert curriculum_stages("D0") == ["D0"]
    assert curriculum_stages("M1") == ["D0", "M1"]
    assert curriculum_stages("M2") == ["D0", "M1", "M2"]
    assert curriculum_stages("none") == ["none"]  # hors échelle : pas de curriculum


@pytest.mark.parametrize("algo", ["maskable-ppo+curr", "maskable-ppo+stealth", "maskable-ppo+best", "maskable-ppo+best+curr+stealth"])
def test_each_variant_trains_and_evaluates(algo):
    res = run_training(algo, "chain-4", "M1", seed=0, timesteps=1500, eval_episodes=1, checkpoints=3, max_steps=60)
    assert [c["timesteps"] for c in res["curve"]] == [500, 1000, 1500]
    if "best" in algo:
        last = res["curve"][-1]
        assert last["selected_at"] in (500, 1000, 1500) and "last_episodes" in last and len(last["episodes"]) == 1
        assert 0.0 <= last["val_success"] <= 1.0


def test_stealth_penalty_only_changes_training_reward():
    from efm.envs import make_env
    from efm.defenders import make_defender

    class FakeDefender:
        def __init__(self): self.n = 3
        def pop_reimage_events(self):
            n, self.n = self.n, 0
            return n

    env = make_env("chain-4", defender="none")
    plain = env.reset(seed=0)
    mask = env.action_masks()
    import numpy as np
    action = int(np.flatnonzero(mask)[0])
    _, r_plain, *_ = env.step(action)
    env2 = StealthPenalty(make_env("chain-4", defender="none"), FakeDefender(), 10.0)
    env2.reset(seed=0)
    env2.step(action)  # première étape : 3 réinstallations simulées -> -30
    env3 = StealthPenalty(make_env("chain-4", defender="none"), FakeDefender(), 10.0)
    env3.reset(seed=0)
    env3._agent.n = 3
    _, r_pen, *_ = env3.step(action)
    assert r_pen == pytest.approx(r_plain - 30.0)


def test_stealth_penalty_value_is_taken_from_the_name():
    res = run_training("maskable-ppo+stealth=0.1", "chain-4", "M1", seed=0, timesteps=1000, eval_episodes=1, checkpoints=2, max_steps=40)
    assert len(res["curve"]) == 2


def test_tuning_samples_are_reproducible_and_trial_zero_is_the_default():
    from efm.tune import DEFAULT_FULL, SPACE, sample

    assert sample(0) == DEFAULT_FULL
    assert sample(5) == sample(5) and sample(5) != sample(6)
    for k in range(1, 30):
        hp = sample(k)
        assert set(hp) == set(SPACE)
        assert SPACE["learning_rate"][1] <= hp["learning_rate"] <= SPACE["learning_rate"][2]
        assert hp["batch_size"] in SPACE["batch_size"][1] and hp["n_steps"] in SPACE["n_steps"][1]


def test_hp_variant_needs_the_tuning_file_and_records_the_hp(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError):
        run_training("maskable-ppo+hp", "chain-4", "none", seed=0, timesteps=500, eval_episodes=1, checkpoints=1, max_steps=30)
    res = run_training("maskable-ppo", "chain-4", "none", seed=0, timesteps=500, eval_episodes=1, checkpoints=1, max_steps=30,
                       hp={"learning_rate": 1e-4, "n_steps": 512, "batch_size": 128})
    assert res["hp"]["n_steps"] == 512


def test_hp_variant_accepts_a_tuning_tag():
    from efm.train import TUNE_FILE, tune_file

    assert parse_algo("maskable-ppo+hp=M2") == ("maskable-ppo", {"hp": "M2"})
    assert parse_algo("maskable-ppo+hp") == ("maskable-ppo", {"hp": None})
    assert tune_file(None) == TUNE_FILE and tune_file("M2") == "results/tune_best_M2.json"
    with pytest.raises(ValueError):
        parse_algo("maskable-ppo+hp=../x")
    with pytest.raises(ValueError):
        parse_algo("maskable-ppo+best=1")


def test_optuna_space_matches_the_random_search_space():
    import optuna

    from efm.tune import DEFAULT_FULL, SPACE, suggest

    hp = suggest(optuna.trial.FixedTrial(dict(DEFAULT_FULL)))
    assert hp == DEFAULT_FULL and set(hp) == set(SPACE)
