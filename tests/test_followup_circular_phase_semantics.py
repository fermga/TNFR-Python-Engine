"""Boundary regressions for circular phase semantics outside operator modules."""

from __future__ import annotations

import math

import networkx as nx
import pytest

from tnfr.dynamics.propagation import propagate_dissonance
from tnfr.operators._phase_gate import U3PhaseGateError, resolve_u3_phase_neighbors
from tnfr.physics.integrity import _postcond_transition
from tnfr.validation.invariants import Invariant5_ExplicitPhaseChecks


def test_dissonance_propagates_to_phase_neighbor_across_wrap() -> None:
    graph = nx.Graph([(0, 1)])
    graph.nodes[0].update(theta=0.01, nu_f=1.0, delta_nfr=0.0)
    graph.nodes[1].update(
        theta=math.tau - 0.01,
        nu_f=1.0,
        delta_nfr=0.0,
    )

    affected = propagate_dissonance(graph, 0, 0.2)

    assert affected == {1}
    event = graph.nodes[1]["_oz_propagation"][0]
    assert event["phase_weight"] == pytest.approx(1.0 - 0.02 / (math.pi / 2.0))


def test_transition_postcondition_rejects_phase_only_full_turn() -> None:
    before = {"vf": 1.0, "theta": 0.0, "dnfr": 0.0}
    after = {"vf": 1.0, "theta": math.tau, "dnfr": 0.0}

    violation = _postcond_transition(nx.Graph(), 0, before, after)

    assert violation is not None
    assert "all unchanged" in violation


def test_phase_invariant_detects_antiphase_multiturn_representative() -> None:
    graph = nx.Graph([(0, 1)])
    graph.nodes[0]["theta"] = 4.0 * math.pi
    graph.nodes[1]["theta"] = math.pi

    violations = Invariant5_ExplicitPhaseChecks().validate(graph)
    edge_violations = [
        item
        for item in violations
        if item.description == "Large phase difference between coupled nodes"
    ]

    assert len(edge_violations) == 1
    assert edge_violations[0].actual_value == pytest.approx(math.pi)


def test_shared_u3_gate_rejects_multiturn_antiphase() -> None:
    theta_i = 4.0 * math.pi
    theta_j = math.pi
    with pytest.raises(U3PhaseGateError, match="no compatible neighbor"):
        resolve_u3_phase_neighbors(
            {"DELTA_PHI_MAX": math.pi / 2.0},
            theta_i,
            (1,),
            phase_getter=lambda node: theta_j,
            operator_code="UM",
        )
