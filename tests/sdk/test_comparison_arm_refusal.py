"""A comparison study keeps the arm that live admission refuses.

The fluent comparison studies prepare random phases over the whole circle.
On a sparse support the Coupling or Resonance stage of their word then finds
a node with no neighbour inside the U3 phase limit and is refused.  That
refusal is an outcome of the comparison: the arm reports it and the other
arms still run.
"""

from __future__ import annotations

import warnings

import pytest

from tnfr.sdk.builders import TNFRExperimentBuilder as Builders
from tnfr.sdk.fluent import TNFRNetwork


@pytest.fixture(autouse=True)
def _quiet_operator_advisories():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        yield


def test_a_refused_arm_is_reported_and_the_other_arm_still_runs() -> None:
    arms = Builders.phase_transition_study(
        nodes=8, steps_per_level=1, coupling_levels=2, random_seed=0
    )

    sparse, dense = (arms[key] for key in sorted(arms))
    assert sorted(arms) == pytest.approx([sparse.graph.graph["edge_probability"], 0.5])
    assert sparse.word_refusal == {
        "sequence": "network_sync",
        "repeat": 1,
        "operator": "Coupling",
        "reason": (
            "U3 phase gate: U3 phase gate requires at least one coupled "
            "neighbor inside the effective phase limit"
        ),
    }
    assert dense.word_refusal is None
    # Both arms are measured, the refused one at the state of its refusal.
    assert len(sparse.sense_indices) == len(dense.sense_indices) == 8
    assert "Word refused by Coupling" in sparse.summary()
    assert "Word refused" not in dense.summary()
    assert sparse.to_dict()["word_refusal"] == sparse.word_refusal
    assert dense.to_dict()["word_refusal"] is None


def test_the_refusal_is_the_one_the_word_raises_on_that_preparation() -> None:
    # The same arm, built by hand: the word raises exactly what the arm reports.
    from tnfr.operators.preconditions import OperatorPreconditionError

    arm = Builders.phase_transition_study(
        nodes=8, steps_per_level=1, coupling_levels=2, random_seed=0
    )
    refusal = arm[min(arm)].word_refusal
    probability = min(arm)

    from tnfr.sdk.fluent import NetworkConfig

    network = TNFRNetwork("by_hand", config=NetworkConfig(random_seed=0))
    network.add_nodes(8)
    network.connect_nodes(probability, "random")
    with pytest.raises(OperatorPreconditionError) as raised:
        network.apply_sequence("network_sync", repeat=1)

    assert (raised.value.operator, raised.value.reason) == (
        refusal["operator"],
        refusal["reason"],
    )


def test_every_topology_arm_is_returned() -> None:
    refused = {}
    for seed in range(4):
        arms = Builders.compare_topologies(node_count=8, steps=1, random_seed=seed)
        assert list(arms) == ["random", "ring", "small_world"]
        for topology, result in arms.items():
            if result.word_refusal is not None:
                refused[(seed, topology)] = result.word_refusal["operator"]

    assert refused == {(1, "ring"): "Resonance", (3, "random"): "Resonance"}


def test_no_word_means_no_refusal() -> None:
    arms = Builders.compare_topologies(node_count=6, steps=0, random_seed=5)

    assert [result.word_refusal for result in arms.values()] == [None, None, None]
