"""Synthetic admission and request wiring for the four acquired supports."""

from copy import deepcopy
from fractions import Fraction
from types import SimpleNamespace

import networkx as nx
import pytest

from tnfr.research import resonance_coupling as law

A, B, C = "core", "peer", "pressure_peer"
AB_WEIGHT = 0.7655710371707345


def _graph(cut=None):
    graph = nx.Graph(
        GRAMMAR_CANON={"enabled": True},
        GRAMMAR_REJECTION_MODE="raise",
        VALIDATE_OPERATOR_PRECONDITIONS=True,
    )
    graph.add_nodes_from((A, B, C))
    graph.add_weighted_edges_from(((B, C, 1.0), (A, C, 1.0), (A, B, AB_WEIGHT)))
    if cut is not None:
        graph.remove_edge(*cut)
    return graph


@pytest.mark.parametrize(
    ("cut", "leaves", "marked", "status"),
    [
        (None, (), (), "no_request"),
        ((A, B), (A, B), (), "no_request"),
        ((A, B), (A, B), (A, B), "ambiguous_requests"),
        ((B, C), (B, C), (B,), "executed"),
        ((A, C), (A, C), (A,), "executed"),
    ],
)
def test_support_only_changes_which_leaves_can_request(
    monkeypatch, cut, leaves, marked, status
):
    graph = _graph(cut)
    calls = []

    def batch(live, *, decision_trace, leaf_resonance_changes):
        assert live is graph and not decision_trace
        assert tuple(leaf_resonance_changes) == leaves
        assert not any(leaf_resonance_changes.values())
        for node in marked:
            leaf_resonance_changes[node] = True
        calls.append("batch")
        return law.BatchArrivalDecision(())

    def refresh(live, *, inplace, n_jobs):
        assert live is graph and inplace and n_jobs == 1
        calls.append("Si")

    def stage(live, operator, targets, **kwargs):
        assert live is graph and type(operator) is law.Coupling
        assert targets == marked and kwargs["validate_preconditions"]
        calls.append("UM")
        return SimpleNamespace(
            glyph="UM", schedule=law.TWO_PHASE_JACOBI, nodes_processed=1
        )

    monkeypatch.setattr(law, "_execute_batch_arrival_decision", batch)
    monkeypatch.setattr(law, "compute_Si", refresh)
    monkeypatch.setattr(law, "execute_coupling_stage", stage)
    result = law.run_acquired_triangle_response(graph)
    assert result.status == status and result.requests == marked
    assert calls == (["batch", "Si", "UM"] if status == "executed" else ["batch"])


def _stub_joint(monkeypatch, graph, marked, stage):
    def batch(live, *, decision_trace, leaf_resonance_changes):
        for node in marked:
            leaf_resonance_changes[node] = True
        return law.BatchArrivalDecision(())

    monkeypatch.setattr(law, "_execute_batch_arrival_decision", batch)
    monkeypatch.setattr(law, "compute_Si", lambda live, *, inplace, n_jobs: None)
    monkeypatch.setattr(law, "execute_coupling_stage", stage)


@pytest.mark.parametrize(
    ("cut", "marked"),
    [(None, ()), ((A, B), (A,)), ((A, B), (A, B)), ((A, C), (A, C))],
)
def test_joint_policy_sends_every_request_to_one_ordinary_stage(
    monkeypatch, cut, marked
):
    graph = _graph(cut)
    stages = []

    def stage(live, operator, targets, **kwargs):
        assert live is graph and type(operator) is law.Coupling
        assert kwargs["validate_preconditions"] is True
        assert "potential_partner" not in kwargs
        stages.append(targets)
        if cut is not None:
            live.add_edge(*cut, weight=0.5)
        return SimpleNamespace(
            glyph="UM", schedule=law.TWO_PHASE_JACOBI, nodes_processed=len(targets)
        )

    _stub_joint(monkeypatch, graph, marked, stage)
    result = law.run_acquired_triangle_response(graph, joint_requests=True)

    assert result.requests == marked and stages == ([marked] if marked else [])
    assert result.status == ("executed" if marked else "no_request")
    assert result.source == (marked[0] if len(marked) == 1 else None)
    assert result.edge_created is bool(marked)


@pytest.mark.parametrize("failure", ["partial_stage", "grammar"])
def test_joint_stage_is_atomic_for_both_requesters(monkeypatch, failure):
    graph = _graph((A, C))
    before = deepcopy(nx.node_link_data(graph))

    def stage(live, operator, targets, **kwargs):
        assert targets == (A, C)
        live.add_edge(A, C, weight=0.5)
        if failure == "grammar":
            raise law.StructuralGrammarError(
                rule="U1", candidate="UM", message="test veto"
            )
        return SimpleNamespace(
            glyph="UM", schedule=law.TWO_PHASE_JACOBI, nodes_processed=1
        )

    _stub_joint(monkeypatch, graph, (A, C), stage)
    if failure == "grammar":
        result = law.run_acquired_triangle_response(graph, joint_requests=True)
        assert result.status == "grammar_rejected" and result.requests == (A, C)
        assert result.source is None and result.stage is None
    else:
        with pytest.raises(RuntimeError, match="did not execute exactly"):
            law.run_acquired_triangle_response(graph, joint_requests=True)
    assert nx.node_link_data(graph) == before


def test_joint_policy_flag_is_a_strict_boolean(monkeypatch):
    graph = _graph((A, C))
    monkeypatch.setattr(
        law,
        "_execute_batch_arrival_decision",
        lambda *a, **kw: pytest.fail("batch opened"),
    )
    with pytest.raises(TypeError, match="joint_requests"):
        law.run_acquired_triangle_response(graph, joint_requests=1)


@pytest.mark.parametrize(
    "bad",
    [
        "order",
        "foreign",
        "loop",
        "isolated",
        "directed",
        "parallel",
        "missing_acquired_weight",
        "transposed_weights",
        True,
        1 + 0j,
        float("nan"),
        float("inf"),
        Fraction.from_float(AB_WEIGHT) + Fraction(1, 2**90),
        Fraction(1) + Fraction(1, 2**90),
    ],
)
def test_invalid_support_fails_before_batch(monkeypatch, bad):
    graph = _graph()
    if bad == "order":
        relabeled = nx.Graph()
        relabeled.add_nodes_from((A, C, B))
        relabeled.add_edges_from(graph.edges(data=True))
        graph = relabeled
    elif bad == "foreign":
        graph = nx.relabel_nodes(graph, {C: "other"})
    elif bad == "loop":
        graph.remove_edge(A, C)
        graph.add_edge(A, A)
    elif bad == "isolated":
        graph.remove_edges_from(((A, B), (A, C)))
    elif bad == "directed":
        graph = nx.DiGraph(graph)
    elif bad == "parallel":
        graph = nx.MultiGraph(graph)
    elif bad == "missing_acquired_weight":
        del graph[A][B]["weight"]
    elif bad == "transposed_weights":
        graph[A][B]["weight"], graph[A][C]["weight"] = 1.0, AB_WEIGHT
    elif isinstance(bad, Fraction) and bad > 1:
        graph[B][C]["weight"] = bad
    else:
        graph[A][B]["weight"] = bad

    before = deepcopy(nx.node_link_data(graph))
    monkeypatch.setattr(
        law,
        "_execute_batch_arrival_decision",
        lambda *a, **kw: pytest.fail("batch opened"),
    )
    with pytest.raises((TypeError, ValueError)):
        law.run_acquired_triangle_response(graph)
    assert nx.node_link_data(graph) == before


def test_old_entry_accepts_original_path_and_rejects_new_weighted_support(monkeypatch):
    graph = _graph((A, B))
    del graph[B][C]["weight"]

    def batch(graph, *, decision_trace, leaf_resonance_changes):
        assert tuple(leaf_resonance_changes) == (A, B)
        return law.BatchArrivalDecision(())

    monkeypatch.setattr(law, "_execute_batch_arrival_decision", batch)
    assert law.run_acquired_triangle_response(graph) == law.run_resonance_coupling(
        graph
    )
    for cut in (None, (A, C), (B, C)):
        with pytest.raises(ValueError, match="unit path"):
            law.run_resonance_coupling(_graph(cut))
