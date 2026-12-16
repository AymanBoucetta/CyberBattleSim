import numpy as np
import pytest

from efm.envs import ENV_PRESETS, make_env
from efm.evaluate import EpisodeResult, ci95, evaluate_flat_policy, greedy_connect_policy, random_valid_policy, summarize


def test_bounds_have_headroom(preset):
    """maximum_node_count doit dépasser le nombre réel de machines (décalage d'un cran du simulateur)."""
    env = make_env(preset, defender="none")
    env.reset(seed=0)
    base = env.unwrapped
    assert len(base.environment.network.nodes) < base.bounds.maximum_node_count


def test_goal_is_reachable_with_a_defender():
    """But par défaut du simulateur : jamais atteignable avec un défenseur (low_availability=1.0). On le corrige."""
    env = make_env("chain-4", defender="D0")
    goal = env.unwrapped._CyberBattleEnv__attacker_goal
    assert goal.low_availability > 1.0


def test_scripted_attacker_can_win_without_defender():
    """Test de bout en bout du cadre aplati : un attaquant sensé (même lent) possède tout le réseau."""
    eps = evaluate_flat_policy(greedy_connect_policy, "chain-4", "none", episodes=3, seed=0, max_steps=3000)
    assert sum(e.success for e in eps) >= 1


def test_repo_cred_lookup_wins_through_our_adapter():
    """Témoin de bout en bout de l'adaptateur des baselines : l'agent du dépôt bat D0 sur chain-4 (mesuré 4/4)."""
    from efm.baselines import run_repo_baseline

    eps = run_repo_baseline("cred-lookup", "chain-4", "D0", seed=0, train_episodes=0, eval_episodes=3, iterations=1000)
    assert len(eps) == 3
    assert sum(e.success for e in eps) >= 2
    assert all(e.ret >= 0 for e in eps)


def test_repo_adapter_reimage_counts_are_aligned_with_episodes():
    from efm.baselines import run_repo_baseline

    eps = run_repo_baseline("repo-random", "chain-4", "D1", seed=0, train_episodes=0, eval_episodes=3, iterations=300)
    assert len(eps) == 3
    assert all(e.reimages > 0 for e in eps)  # D1 réinstalle des machines dès le 1er épisode (non décalé)


def test_random_policy_does_not_win_the_toy_network():
    eps = evaluate_flat_policy(random_valid_policy, "toyctf-small", "D1", episodes=2, seed=0, max_steps=300)
    assert not any(e.success for e in eps)


def test_summarize_aggregates_per_seed():
    win = EpisodeResult("success", 100, 50.0, 2)
    lose = EpisodeResult("timeout", 1000, 10.0, 5)
    s = summarize({0: [win, win], 1: [win, lose], 2: [lose, lose]})
    assert s["n_seeds"] == 3 and s["n_episodes"] == 6
    assert s["success_rate"]["mean"] == pytest.approx((1.0 + 0.5 + 0.0) / 3)
    assert s["seeds_with_success"] == 2


def test_ci95():
    assert ci95([0.5]) is None
    assert ci95([1.0, 1.0, 1.0]) == 0.0
    assert ci95([0.0, 1.0]) == pytest.approx(12.706 * np.std([0.0, 1.0], ddof=1) / np.sqrt(2))
