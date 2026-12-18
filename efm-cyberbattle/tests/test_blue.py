"""Défenseur appris (phase 6) : interface, coûts et masques. Tests rapides avec un attaquant scripté."""
import numpy as np

from efm.blue import (DefenderEnv, PolicyDefender, effective_availability, make_block_all_policy, noop_policy)
from efm.envs import make_env
from efm.evaluate import greedy_connect_policy


def _env(max_steps=60, firewall=True):
    rng = np.random.default_rng(0)
    return DefenderEnv(lambda o, m: greedy_connect_policy(o, m, rng), "chain-4", max_steps=max_steps, firewall=firewall)


def test_action_space_and_partial_observation():
    env = _env()
    obs, _ = env.reset(seed=0)
    assert len(env.core.actions) == 51 and env.core.actions[0] == ("noop",)
    small = _env(firewall=False)
    o, _ = small.reset(seed=0)
    assert len(small.core.actions) == 11 and {a[0] for a in small.core.actions} == {"noop", "scan", "reimage"}
    assert o.shape == (27,)
    assert obs.shape == env.observation_space.shape and obs.min() >= 0 and obs.max() <= 1
    assert env.action_masks()[0]  # « rien » est toujours permis


def test_blocking_now_costs_availability_unlike_the_simulator():
    env = _env()
    env.reset(seed=0)
    pol = make_block_all_policy(env.core.actions)
    for _ in range(12):
        env.step(pol(None, env.action_masks()))
    sim = env.att_env.unwrapped._defender_actuator.network_availability
    assert sim == 1.0 and effective_availability(env.att_env.unwrapped.environment) < 0.75


def test_masks_forbid_impossible_actions_and_reset_clears_state():
    env = _env()
    env.reset(seed=0)
    i = env.core.actions.index(("block", "1_LinuxNode", "SSH"))
    j = env.core.actions.index(("unblock", "1_LinuxNode", "SSH"))
    assert env.action_masks()[i] and not env.action_masks()[j]
    env.step(i)
    assert not env.action_masks()[i] and env.action_masks()[j]
    env.reset(seed=1)
    assert env.action_masks()[i] and env.core.t == 0


def test_policy_defender_plugs_into_the_attacker_env():
    d = PolicyDefender(noop_policy, max_steps=30, seed=0)
    env = make_env("chain-4", defender=d, max_steps=30)
    env.reset(seed=0)
    for _ in range(5):
        env.step(int(np.flatnonzero(env.action_masks())[0]))
    assert d.core is not None and d.core.t == 5 and d.pop_reimage_events() == 0


def test_scripted_and_noop_references_run_through_the_evaluator():
    from efm.blue import make_scan_reimage_policy
    from efm.run_blue import evaluate

    env = _env(max_steps=40, firewall=False)
    r = evaluate(env, make_scan_reimage_policy(env.core.actions), seed=0, episodes=2)
    assert set(r) == {"attacker_win", "return", "availability", "reimages", "false_positives", "steps"}
    assert r["false_positives"] == 0  # le scripté ne réimage que sur alerte, et il n'y a pas de fausse alerte


def test_coevolution_pools_and_random_scripted_defender():
    from efm.coevo import HELD_OUT, RANDOM_GRID, PoolAttacker, PoolDefender, random_scripted_defender

    # le témoin « aléatoire » ne doit jamais tirer les probabilités des défenseurs de test (0,4 à 0,6)
    assert not set(RANDOM_GRID["probability"]) & {0.4, 0.5, 0.6} and "M1" not in HELD_OUT
    calls = []
    pa = PoolAttacker([lambda o, m: calls.append("old") or 0, lambda o, m: calls.append("new") or 0], seed=0)
    for _ in range(200):
        pa.new_episode()
        pa(None, None)
    assert 0.7 < calls.count("new") / 200 < 0.9  # 80 % la version la plus récente
    d = random_scripted_defender(0)
    env = make_env("chain-4", defender=d, max_steps=20)
    seen = set()
    for ep in range(6):
        env.reset(seed=ep)
        env.step(int(np.flatnonzero(env.action_masks())[0]))
        seen.add((d.probability, d.scan_capacity, d.scan_frequency))
    assert len(seen) > 1
    pd = PoolDefender([noop_policy, noop_policy], seed=0)
    env = make_env("chain-4", defender=pd, max_steps=20)
    env.reset(seed=0)
    env.step(int(np.flatnonzero(env.action_masks())[0]))
    assert pd.current.core.t == 1


def test_adaptive_difficulty_controller_keeps_the_game_balanced():
    from efm.coevo import PoolDefender
    from efm.coevo_adapt import P_MAX, P_MIN, P_START, STEP, WINDOW, AdaptiveAttackerEnv, Difficulty

    c = Difficulty()
    for _ in range(WINDOW):
        c.record(False)  # l'attaquant perd tout : le défenseur doit faiblir
    assert abs(c.p - (P_START - STEP)) < 1e-9
    for _ in range(WINDOW):
        c.record(True)  # l'attaquant gagne tout : le défenseur doit se renforcer
    assert abs(c.p - P_START) < 1e-9
    for _ in range(100 * WINDOW):
        c.record(True)
    assert c.p == P_MAX
    for _ in range(100 * WINDOW):
        c.record(False)
    assert abs(c.p - P_MIN) < 1e-9
    pool = PoolDefender([noop_policy], seed=0)
    env = AdaptiveAttackerEnv(make_env("chain-4", defender=pool, max_steps=3), Difficulty(0.2), pool)
    env.reset(seed=0)
    for _ in range(3):
        env.step(int(np.flatnonzero(env.action_masks())[0]))
    assert pool.members[0].detect_prob == 0.2 and len(env.ctrl.history) == 1


def test_reimage_cooldown_forbids_holding_a_node_down():
    from efm.blue import REIMAGE_STEPS, make_hold_entry_policy

    k = 16
    env = _env(max_steps=200, firewall=False)
    env = DefenderEnv(env.attacker, "chain-4", max_steps=200, reimage_cooldown=k)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (5 * 6 + 2,) and env.core.per_node == 6
    i = env.core.actions.index(("reimage", "1_LinuxNode"))
    hold = make_hold_entry_policy(env.core.actions)
    allowed_at = []
    for t in range(1, 120):
        if env.action_masks()[i]:
            allowed_at.append(t)
        env.step(hold(obs, env.action_masks()))
    gaps = np.diff(allowed_at[::1])
    # après chaque réimage : REIMAGE_STEPS pas d'indisponibilité puis k pas d'attente avant de pouvoir recommencer
    assert len(allowed_at) >= 2 and min(g for g in gaps if g > 1) >= REIMAGE_STEPS + k


def test_original_rules_are_unchanged_by_default():
    env = _env(firewall=False)
    o, _ = env.reset(seed=0)
    assert env.core.reimage_cooldown == 0 and o.shape == (27,)  # les modèles des phases 6a à 6c restent lisibles


def test_coevo2_never_tests_an_attacker_on_its_own_training_defender():
    from efm.coevo2 import unseen_learned

    for n in (3, 5):
        for s in range(n):
            others = unseen_learned(s, n)
            assert s not in others and len(set(others)) == 2
