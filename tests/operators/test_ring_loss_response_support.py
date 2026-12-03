"""Synthetic admission and request wiring for a declared ring.

The native batch, the index refresh and the Coupling stage are replaced by
stubs, so no operator executes on a ring here. These controls fix which
supports the entry admits, which nodes can request under each rule and how
the requests reach one stage.
"""

from copy import deepcopy
from fractions import Fraction
from types import SimpleNamespace

import networkx as nx
import pytest

from tnfr.constants.canonical import UM_COMPAT_THRESHOLD
from tnfr.research import resonance_coupling as law

HOLDER = "holder"


def _graph(n=6, cut=None, outside=(HOLDER,)):
    """Ring of ``n`` unit relations followed by isolated nodes, in visit order."""
    members = tuple(f"m{k}" for k in range(n))
    graph = nx.Graph(
        GRAMMAR_CANON={"enabled": True},
        GRAMMAR_REJECTION_MODE="raise",
        VALIDATE_OPERATOR_PRECONDITIONS=True,
    )
    graph.add_nodes_from((*members, *outside))
    for k in range(n):
        graph.add_edge(members[k], members[(k + 1) % n], weight=1.0)
    if cut is not None:
        graph.remove_edge(members[cut], members[(cut + 1) % n])
    return graph, members


def _run(graph, members, outside=(HOLDER,), **policy):
    return law.run_ring_loss_response(graph, members=members, outside=outside, **policy)


def _stub(monkeypatch, graph, marked, seen, *, stage=None):
    def batch(live, *, decision_trace, leaf_resonance_changes):
        assert live is graph and not decision_trace
        assert not any(leaf_resonance_changes.values())
        seen["monitored"] = tuple(leaf_resonance_changes)
        for node in marked:
            leaf_resonance_changes[node] = True
        seen.setdefault("calls", []).append("batch")
        return law.BatchArrivalDecision(())

    def refresh(live, *, inplace, n_jobs):
        assert live is graph and inplace and n_jobs == 1
        seen["calls"].append("Si")

    def default_stage(live, operator, targets, **kwargs):
        assert live is graph and type(operator) is law.Coupling
        assert kwargs["validate_preconditions"] is True
        assert "potential_partner" not in kwargs
        seen["calls"].append("UM")
        seen["targets"] = targets
        return SimpleNamespace(
            glyph="UM", schedule=law.TWO_PHASE_JACOBI, nodes_processed=len(targets)
        )

    monkeypatch.setattr(law, "_execute_batch_arrival_decision", batch)
    monkeypatch.setattr(law, "compute_Si", refresh)
    monkeypatch.setattr(law, "execute_coupling_stage", stage or default_stage)


@pytest.mark.parametrize("n", [5, 6, 7, 8])
@pytest.mark.parametrize("cut", [None, 0, 2])
def test_degree_one_rule_monitors_the_endpoints_of_a_lost_relation(monkeypatch, n, cut):
    graph, members = _graph(n, cut)
    seen = {}
    _stub(monkeypatch, graph, (), seen)
    result = _run(graph, members)
    expected = () if cut is None else (members[cut], members[cut + 1])
    assert seen["monitored"] == expected
    assert result.status == "no_request" and seen["calls"] == ["batch"]


@pytest.mark.parametrize("cut", [None, 0, 2])
@pytest.mark.parametrize("outside", [(), (HOLDER,), (HOLDER, "second")])
def test_rule_without_the_condition_monitors_every_member(monkeypatch, cut, outside):
    graph, members = _graph(6, cut, outside)
    seen = {}
    _stub(monkeypatch, graph, (), seen)
    result = _run(graph, members, outside, degree_one_rule=False)
    # A declared node outside the ring is not a member and cannot request.
    assert seen["monitored"] == members
    assert result.status == "no_request" and seen["calls"] == ["batch"]


@pytest.mark.parametrize(
    ("marked", "joint", "status"),
    [
        ((0,), False, "executed"),
        ((0,), True, "executed"),
        ((0, 5), False, "ambiguous_requests"),
        ((0, 5), True, "executed"),
        ((0, 1, 2, 3, 4, 5), False, "ambiguous_requests"),
    ],
)
def test_requests_reach_one_ordinary_stage(monkeypatch, marked, joint, status):
    graph, members = _graph(6, 5)
    marked = tuple(members[k] for k in marked)
    seen = {}
    _stub(monkeypatch, graph, marked, seen)
    result = _run(graph, members, degree_one_rule=False, joint_requests=joint)
    assert result.status == status and result.requests == marked
    if status == "executed":
        assert seen["calls"] == ["batch", "Si", "UM"] and seen["targets"] == marked
        assert result.source == (marked[0] if len(marked) == 1 else None)
        assert result.edge_created is False
    else:
        assert seen["calls"] == ["batch"] and result.stage is None


def test_a_created_edge_is_reported_and_a_failed_stage_is_rolled_back(monkeypatch):
    graph, members = _graph(6, 5)
    pair = (members[0], members[5])

    def link(live, operator, targets, **kwargs):
        live.add_edge(*pair, weight=0.77)
        return SimpleNamespace(
            glyph="UM", schedule=law.TWO_PHASE_JACOBI, nodes_processed=2
        )

    _stub(monkeypatch, graph, pair, {}, stage=link)
    result = _run(graph, members, degree_one_rule=False, joint_requests=True)
    assert result.status == "executed" and result.edge_created
    assert graph[pair[0]][pair[1]]["weight"] == 0.77

    graph, members = _graph(6, 5)
    before = deepcopy(nx.node_link_data(graph))

    def veto(live, operator, targets, **kwargs):
        live.add_edge(*pair, weight=0.77)
        raise law.OperatorPreconditionError("Coupling", "test veto")

    _stub(monkeypatch, graph, pair, {}, stage=veto)
    result = _run(graph, members, degree_one_rule=False, joint_requests=True)
    assert result.status == "precondition_rejected" and result.stage is None
    assert nx.node_link_data(graph) == before


@pytest.mark.parametrize("weight", [UM_COMPAT_THRESHOLD, 0.7698, 1.0, None])
def test_a_repaired_ring_is_admitted_with_one_weight_of_the_link_range(
    monkeypatch, weight
):
    graph, members = _graph(6)
    if weight is None:
        # An absent weight is the unit weight, as in the triangle entry.
        del graph[members[0]][members[5]]["weight"]
    else:
        graph[members[0]][members[5]]["weight"] = weight
    seen = {}
    _stub(monkeypatch, graph, (), seen)
    assert _run(graph, members).status == "no_request"
    assert seen["monitored"] == ()


def _reject(monkeypatch, graph, members, outside=(HOLDER,), **policy):
    before = deepcopy(nx.node_link_data(graph))
    monkeypatch.setattr(
        law,
        "_execute_batch_arrival_decision",
        lambda *a, **kw: pytest.fail("batch opened"),
    )
    with pytest.raises((TypeError, ValueError)):
        law.run_ring_loss_response(graph, members=members, outside=outside, **policy)
    assert nx.node_link_data(graph) == before


@pytest.mark.parametrize(
    "bad",
    [
        "four",
        "order",
        "holder_first",
        "foreign",
        "chord",
        "holder_attached",
        "two_lost",
        "loop",
        "directed",
        "parallel",
        "two_regained",
        True,
        1 + 0j,
        float("nan"),
        float("inf"),
        0.5,
        Fraction.from_float(UM_COMPAT_THRESHOLD) - Fraction(1, 2**90),
        Fraction(1) + Fraction(1, 2**90),
    ],
)
def test_invalid_support_fails_before_the_batch(monkeypatch, bad):
    graph, members = _graph(6)
    if bad == "four":
        graph, members = _graph(4)
    elif bad == "order":
        members = (members[1], members[0], *members[2:])
    elif bad == "holder_first":
        moved = nx.Graph(**graph.graph)
        moved.add_nodes_from((HOLDER, *members))
        moved.add_edges_from(graph.edges(data=True))
        graph = moved
    elif bad == "foreign":
        graph.add_node("other")
    elif bad == "chord":
        graph.add_edge(members[0], members[2], weight=1.0)
    elif bad == "holder_attached":
        graph.add_edge(members[0], HOLDER, weight=1.0)
    elif bad == "two_lost":
        graph.remove_edge(members[0], members[1])
        graph.remove_edge(members[3], members[4])
    elif bad == "loop":
        graph.add_edge(members[0], members[0], weight=1.0)
    elif bad == "directed":
        graph = nx.DiGraph(graph)
    elif bad == "parallel":
        graph = nx.MultiGraph(graph)
    elif bad == "two_regained":
        graph[members[0]][members[1]]["weight"] = 0.8
        graph[members[2]][members[3]]["weight"] = 0.8
    else:
        graph[members[0]][members[1]]["weight"] = bad
    _reject(monkeypatch, graph, members)


@pytest.mark.parametrize(
    "declaration",
    ["repeated_member", "outside_is_member", "list_members", "list_outside"],
)
def test_invalid_declaration_fails_before_the_batch(monkeypatch, declaration):
    graph, members = _graph(6)
    outside = (HOLDER,)
    if declaration == "repeated_member":
        members = (*members[:5], members[0])
    elif declaration == "outside_is_member":
        outside = (members[0],)
    elif declaration == "list_members":
        members = list(members)
    else:
        outside = [HOLDER]
    _reject(monkeypatch, graph, members, outside)


@pytest.mark.parametrize("flag", ["degree_one_rule", "joint_requests"])
def test_policy_flags_are_strict_booleans(monkeypatch, flag):
    graph, members = _graph(6)
    _reject(monkeypatch, graph, members, **{flag: 1})


def test_the_triangle_entry_keeps_the_degree_one_rule(monkeypatch):
    graph = nx.Graph(
        GRAMMAR_CANON={"enabled": True},
        GRAMMAR_REJECTION_MODE="raise",
        VALIDATE_OPERATOR_PRECONDITIONS=True,
    )
    graph.add_nodes_from(("core", "peer", "pressure_peer"))
    graph.add_weighted_edges_from(
        (("peer", "pressure_peer", 1.0), ("core", "peer", 0.7655710371707345))
    )
    seen = {}
    _stub(monkeypatch, graph, (), seen)
    assert law.run_acquired_triangle_response(graph).status == "no_request"
    assert seen["monitored"] == ("core", "pressure_peer")


@pytest.mark.parametrize("degree_one_rule", [True, False])
def test_stage_receives_the_graph_own_node_objects(monkeypatch, degree_one_rule):
    """Names that are equal to the nodes, and other objects, reach no stage."""
    graph, members = _graph(6, cut=0)
    named = tuple("m" + str(k) for k in range(6))
    assert named == members and all(a is not b for a, b in zip(named, members))
    seen = {}
    _stub(monkeypatch, graph, marked=(named[0], named[1]), seen=seen)
    result = _run(
        graph,
        named,
        outside=("hold" + "er",)[:1],
        degree_one_rule=degree_one_rule,
        joint_requests=True,
    )
    own = {id(node) for node in graph}
    assert result.status == "executed" and result.requests == (members[0], members[1])
    for nodes in (seen["monitored"], seen["targets"], result.requests):
        assert nodes and all(id(node) in own for node in nodes)
