"""The two response laws share only their exact three-node support."""

from copy import deepcopy
from fractions import Fraction

import networkx as nx
import pytest

from tnfr.research import delayed_coupling as delayed
from tnfr.research import resonance_coupling as immediate
from tnfr.research._coupling_support import is_exact_unit_path


def _graph(reverse=False):
    graph = nx.Graph()
    graph.add_nodes_from((2, 1, 0) if reverse else (0, 1, 2))
    graph.add_edges_from(((2, 1), (1, 0)) if reverse else ((0, 1), (1, 2)))
    for node in graph:
        graph.nodes[node].update(EPI=0.25, theta=0.1)
    graph.graph.update(
        VALIDATE_OPERATOR_PRECONDITIONS=True,
        GRAMMAR_CANON={"enabled": True},
        GRAMMAR_REJECTION_MODE="raise",
        EPI_CLIP_MODE="hard",
    )
    return graph


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("weight", [None, 1, 1.0, Fraction(1)])
def test_documented_unit_forms_preserve_order(reverse, weight, monkeypatch):
    graph = _graph(reverse)
    if weight is not None:
        nx.set_edge_attributes(graph, weight, "weight")
    leaves = tuple(n for n in graph if n != 1)
    assert is_exact_unit_path(graph)
    assert delayed._path(graph) == (leaves, 1)
    observed = []

    def sentinel(graph, *, decision_trace, leaf_resonance_changes):
        observed.extend(leaf_resonance_changes)
        return immediate.BatchArrivalDecision(())

    monkeypatch.setattr(immediate, "_execute_batch_arrival_decision", sentinel)
    result = immediate.run_resonance_coupling(graph)
    assert not result.requests and tuple(observed) == leaves


@pytest.mark.parametrize(
    "case",
    [
        True,
        1 + 0j,
        float("inf"),
        float("nan"),
        0.5,
        Fraction(2**60 + 1, 2**60),
        "loop",
        "directed",
        "multi",
        "cycle",
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
def test_laws_reject_before_any_visit_or_mutation(case, reverse, monkeypatch):
    graph = _graph(reverse)
    if case == "loop":
        graph.remove_edge(1, 2)
        graph.add_edge(0, 0)
    elif case == "directed":
        graph = nx.DiGraph(graph)
    elif case == "multi":
        graph = nx.MultiGraph(graph)
    elif case == "cycle":
        graph.add_edge(0, 2)
    else:
        graph.edges[0, 1]["weight"] = case
    before = deepcopy(nx.node_link_data(graph))

    def unexpected(*args, **kwargs):
        pytest.fail("inadmissible support entered the batch")

    monkeypatch.setattr(immediate, "_execute_batch_arrival_decision", unexpected)
    monkeypatch.setattr(delayed, "execute_batch_arrival_decision", unexpected)
    for run in (
        immediate.run_resonance_coupling,
        lambda g: delayed.run_delayed_coupling(g, nonform=0.25),
    ):
        with pytest.raises(ValueError, match="unit path"):
            run(graph)
        assert nx.node_link_data(graph) == before


def test_relational_executor_admits_its_represented_unit_domain():
    from tnfr.dynamics.relational import (
        RelationalExchangeModel,
        evaluate_relational_exchange,
    )

    graph = _graph()
    for n in graph:
        graph.nodes[n].update(nu_f=1.0, delta_nfr=0.0)
    model = RelationalExchangeModel(1.0)
    graph.edges[0, 1]["weight"] = Fraction(2**60 + 1, 2**60)
    assert not is_exact_unit_path(graph)
    evaluate_relational_exchange(graph, model=model)
    for invalid in (True, 1.000001):
        graph.edges[0, 1]["weight"] = invalid
        with pytest.raises((TypeError, ValueError)):
            evaluate_relational_exchange(graph, model=model)
