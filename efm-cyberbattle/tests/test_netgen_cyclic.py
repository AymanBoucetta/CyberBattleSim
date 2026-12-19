"""Garde-fous du générateur cyclique (phase 7f) : cycle garanti, soluble, reproductible, dans les bornes."""
import pytest

from efm.netgen import generate, generate_cyclic, has_cycle
from efm.netspec import MAX_CREDENTIALS, MAX_NODES, NetSpec
from efm.solver import coverage


def test_cyclic_always_has_cycle_and_is_solvable():
    for seed in range(300):
        spec = generate_cyclic(seed)
        assert has_cycle(spec), f"cyc{seed} sans cycle"
        assert coverage(spec) == 1.0


def test_acyclic_generator_has_no_cycle():
    assert not any(has_cycle(generate(s)) for s in range(100))


def test_cyclic_is_reproducible_and_within_bounds():
    assert generate_cyclic(7).machines == generate_cyclic(7).machines
    for seed in range(100):
        spec = generate_cyclic(seed)
        assert len(spec.machines) <= MAX_NODES
        assert sum(len(i.get("links", [])) for i in spec.machines.values()) <= MAX_CREDENTIALS


def test_has_cycle_on_known_networks():
    ring = NetSpec.from_yaml("networks/cycle_anneau.yaml")
    chain = NetSpec.from_yaml("networks/arbre.yaml")
    assert has_cycle(ring) and not has_cycle(chain)


def test_invalid_sizes_rejected():
    with pytest.raises(ValueError):
        generate_cyclic(0, min_nodes=1)
