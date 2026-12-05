"""Atomicity and source isolation of the optional IL crossing rule."""

import pytest

from tests.operators import test_reciprocal_dissonance_renewal as pair
from tnfr.constants.aliases import ALIAS_DNFR
from tnfr.operators import (
    Coherence,
    Resonance,
    execute_resonance_with_dissonance_decision,
)
from tnfr.operators import network_stage as stages
from tnfr.operators.pressure_crossing import (
    install_pressure_crossing_policy,
    last_consumed_pressure_crossing,
    pending_pressure_crossing,
)


def _fixture():
    # A crosses at equality; B starts below and shares the joint OZ only as a target.
    graph = pair._prepare((0.3125, 0.3125), (0.4, 0.35), capacity=0.25)
    install_pressure_crossing_policy(graph, pair.PAIR, request_below=0.4)
    return graph


def _slots(graph, reader):
    return tuple(reader(graph, n) for n in pair.PAIR)


def test_level_voting_cannot_add_a_second_decision_to_the_same_ra():
    graph = _fixture()
    before = pair._checkpoint(graph)
    with pytest.raises(ValueError):
        execute_resonance_with_dissonance_decision(graph, pair.PAIR, request_below=0.4)
    assert pair._checkpoint(graph) == before


def test_failed_coherence_leaves_no_crossing(monkeypatch):
    graph = _fixture()
    before = pair._checkpoint(graph)

    def fail_after_commit(*args, **kwargs):
        raise RuntimeError("synthetic IL failure")

    monkeypatch.setattr(stages, "_emit_coherence_commit_warnings", fail_after_commit)
    with pytest.raises(RuntimeError, match="synthetic IL failure"):
        pair._pointwise(graph, Coherence())
    assert pair._checkpoint(graph) == before
    assert _slots(graph, pending_pressure_crossing) == (None, None)


def test_partial_oz_failure_restores_its_tokens_after_the_committed_ra(monkeypatch):
    graph = _fixture()
    pair._pointwise(graph, Coherence())
    armed = _slots(graph, pending_pressure_crossing)
    assert armed == (2, None)
    before_pressure = pair._values(graph, ALIAS_DNFR)
    original = stages._commit_dissonance_target
    visits = []

    def fail_on_b(subject, proposal):
        visits.append(proposal.node)
        if proposal.node == pair.PAIR[1]:
            raise RuntimeError("synthetic second OZ target failure")
        original(subject, proposal)

    with monkeypatch.context() as patch:
        patch.setattr(stages, "_commit_dissonance_target", fail_on_b)
        with pytest.raises(RuntimeError, match="synthetic second OZ target failure"):
            stages.execute_neighbor_stage(
                graph, Resonance(), pair.PAIR, require_exact_operator=True
            )
    assert visits == list(pair.PAIR)
    pair._context(graph, ("IL", "IL", "RA"), 0)
    assert pair._values(graph, ALIAS_DNFR) == before_pressure
    assert _slots(graph, pending_pressure_crossing) == armed
    assert _slots(graph, last_consumed_pressure_crossing) == (None, None)
    assert all(not graph.nodes[n].get("_oz_propagation") for n in pair.PAIR)

    stages.execute_neighbor_stage(
        graph, Resonance(), pair.PAIR, require_exact_operator=True
    )
    pair._context(graph, ("IL", "IL", "RA", "RA", "OZ"), 1)
    assert _slots(graph, pending_pressure_crossing) == (None, None)
    assert _slots(graph, last_consumed_pressure_crossing) == armed
