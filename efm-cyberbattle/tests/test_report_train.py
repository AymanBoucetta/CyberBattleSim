from efm.report_train import curve, final_groups, load


def _row(seed, wins):
    eps = [{"outcome": "success" if i < wins else "timeout", "steps": 100, "ret": 1.0, "reimages": 0} for i in range(10)]
    return {"algo": "ppo", "preset": "chain-4", "defender": "none", "seed": seed, "timesteps": 100, "eval_episodes": 10,
            "curve": [{"timesteps": 50, "episodes": eps}, {"timesteps": 100, "episodes": eps}], "seconds": 1.0, "machine": "t"}


def test_load_merges_machines_and_drops_duplicates(tmp_path):
    import json

    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text(json.dumps(_row(0, 10)) + "\n" + json.dumps(_row(1, 0)) + "\n")
    b.write_text(json.dumps(_row(1, 0)) + "\n" + json.dumps(_row(2, 5)) + "\n")  # seed 1 en double
    rows = load([a, b])
    assert sorted(r["seed"] for r in rows) == [0, 1, 2]


def test_curve_and_final_use_per_seed_rates(tmp_path):
    rows = [_row(0, 10), _row(1, 0)]
    xs, m, h = curve(rows, "chain-4", "none", "ppo", 100)
    assert xs == [50, 100] and abs(m[0] - 0.5) < 1e-9
    assert set(final_groups(rows)[("chain-4", "none", "ppo", 100)]) == {0, 1}


def test_budgets_are_never_mixed():
    short, long_ = _row(0, 10), _row(0, 0)
    long_["timesteps"] = 500
    g = final_groups([short, long_])
    assert set(g) == {("chain-4", "none", "ppo", 100), ("chain-4", "none", "ppo", 500)}
