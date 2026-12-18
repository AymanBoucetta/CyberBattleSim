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
