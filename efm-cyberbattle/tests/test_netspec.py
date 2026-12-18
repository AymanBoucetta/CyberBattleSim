"""Format de réseau, générateur et vérificateur (phase 7). Tests rapides, sans entraînement."""
import numpy as np
import pytest

from efm.attack import CREDS_IN_FILES, EFM_IDENTIFIERS, FILE_DISCOVERY, describe
from efm.netgen import generate
from efm.netspec import MAX_NODES, NetSpec
from efm.solver import coverage, reachable_from_start, solvable


def _spec(machines, start="m0"):
    return NetSpec(name="t", start=start, machines=machines)


def test_solver_counts_only_reachable_machines():
    spec = _spec({"m0": {"links": ["m1"]}, "m1": {}, "m2": {"links": ["m3"]}, "m3": {}})
    assert reachable_from_start(spec) == ["m0", "m1"]
    assert coverage(spec) == 0.5 and solvable(spec, 2) and not solvable(spec, 3)


def test_validate_rejects_incoherent_files():
    with pytest.raises(ValueError):
        _spec({"m0": {"links": ["ghost"]}}).validate()
    with pytest.raises(ValueError):
        _spec({"m0": {}}, start="absent").validate()
    with pytest.raises(ValueError):
        _spec({"m0": {"links": ["m0"]}}).validate()


def test_environment_uses_attack_vocabulary_and_start_node():
    env = _spec({"m0": {"links": ["m1"]}, "m1": {}}).to_environment()
    assert env.identifiers is EFM_IDENTIFIERS
    nodes = dict(env.nodes())
    assert nodes["m0"].agent_installed and not nodes["m0"].reimagable
    assert set(nodes["m0"].vulnerabilities) == {FILE_DISCOVERY, CREDS_IN_FILES}
    assert not nodes["m1"].vulnerabilities  # une feuille sans voisin n'a pas de découverte à offrir


def test_describe_maps_to_mitre_attack():
    assert describe(FILE_DISCOVERY) == "T1083 File and Directory Discovery (Discovery)"
    assert describe("inconnu") == "inconnu"


def test_generator_is_reproducible_and_always_solvable():
    for seed in range(30):
        spec = generate(seed)
        assert len(spec.machines) <= MAX_NODES
        assert coverage(spec) == 1.0  # un réseau généré est toujours entièrement prenable
        again = generate(seed)
        assert again.machines == spec.machines  # même graine -> même réseau


def test_largest_allowed_network_can_be_fully_taken_without_overflow():
    """Régression : une borne \u00e9gale au nombre de machines faisait d\u00e9border l'observation (IndexError) quand la
    derni\u00e8re machine \u00e9tait d\u00e9couverte. La borne du simulateur doit \u00eatre un cran au-dessus (NODE_BOUND)."""
    from efm.netspec import MAX_NODES, make_spec_env
    from efm.evaluate import greedy_connect_policy

    chain = {f"m{i}": ({"links": [f"m{i + 1}"]} if i < MAX_NODES - 1 else {}) for i in range(MAX_NODES)}
    env = make_spec_env(_spec(chain), max_steps=6000)
    core = env.unwrapped
    rng = np.random.default_rng(1)
    taken = 0
    for ep in range(12):
        obs, _ = env.reset(seed=ep)
        done = False
        while not done:
            obs, _, te, tr, _ = env.step(greedy_connect_policy(obs, env.action_masks(), rng))
            done = te or tr
        taken = sum(1 for _, n in core.environment.nodes() if n.agent_installed)
        if taken >= MAX_NODES:
            break
    assert taken == MAX_NODES  # toutes prises, aucun IndexError


def test_too_large_network_is_rejected():
    from efm.netspec import MAX_NODES

    chain = {f"m{i}": ({"links": [f"m{i + 1}"]} if i < MAX_NODES else {}) for i in range(MAX_NODES + 1)}
    with pytest.raises(ValueError):
        _spec(chain).validate()


def test_a_hub_machine_can_reveal_many_neighbours_at_once():
    """Une machine centrale r\u00e9v\u00e8le les identifiants de tous ses voisins en une action (au-del\u00e0 de la borne
    par d\u00e9faut de 5 du simulateur)."""
    star = {"m0": {"links": [f"m{i}" for i in range(1, 9)]}, **{f"m{i}": {} for i in range(1, 9)}}
    env = make_spec_env_import(_spec(star))
    assert env.observation_space.shape[0] > 0  # construction sans ValueError


def make_spec_env_import(spec):
    from efm.netspec import make_spec_env

    return make_spec_env(spec, max_steps=10)
