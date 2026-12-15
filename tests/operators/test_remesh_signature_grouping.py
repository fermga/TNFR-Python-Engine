"""Admission, numerical range and greedy grouping of auxiliary REMESH signatures."""

import math
import sys
from fractions import Fraction

import networkx as nx
import numpy as np
import pytest

from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_EPI, ALIAS_THETA, ALIAS_VF
from tnfr.operators import remesh


@pytest.mark.parametrize("python_only", [False, True])
def test_large_finite_identical_states_have_unit_signatures_and_group(
    monkeypatch, python_only
):
    if python_only:
        monkeypatch.setattr(remesh, "np", None)
    graph = nx.empty_graph(3)
    for _, data in graph.nodes(data=True):
        data.update(EPI=-sys.float_info.max, nu_f=sys.float_info.max)
    signature = remesh.compute_structural_signature(graph, 0)
    assert math.hypot(*signature) == pytest.approx(1.0)
    assert signature[0] == pytest.approx(-1.0 / math.sqrt(2))
    assert signature[1] == pytest.approx(1.0 / math.sqrt(2))
    for metric in ("cosine", "correlation", "euclidean"):
        assert remesh.detect_recursive_patterns(
            graph, metric=metric, threshold=1.0
        ) == [[0, 1, 2]]


@pytest.mark.parametrize(
    "aliases, invalid",
    [
        (ALIAS_EPI, {"continuous": [0.1, -0.1], "discrete": [0.1], "grid": [0.0, 1.0]}),
        (ALIAS_EPI, True),
        (ALIAS_THETA, "0.25"),
        (ALIAS_VF, -0.5),
        (ALIAS_DNFR, Fraction(1, 10**500)),
    ],
)
def test_signature_rejects_invalid_authoritative_coordinates(aliases, invalid):
    graph = nx.path_graph(2)
    graph.nodes[0].update({aliases[0]: invalid, aliases[-1]: 0.25})
    with pytest.raises((ValueError, TypeError)):
        remesh.detect_recursive_patterns(graph)


@pytest.mark.parametrize("python_only", [False, True])
@pytest.mark.parametrize(
    "metric,left,right",
    [
        ("cosine", (1.0, 0, 0, 0, 0, 0, 0), (0.5, 0.5, 0.5, 0.5, 0, 0, 0)),
        ("euclidean", (1.0, 0, 0, 0, 0, 0, 0), (0.75, 0.5, 0.25, 0.25, 0.25, 0, 0)),
        ("correlation", (-0.5, 0.5, 0, 0, 0, 0, 0), (-0.5, 0, 0.5, 0, 0, 0, 0)),
    ],
)
def test_inclusive_mathematical_cutoff_and_adjacent_binary64_values(
    monkeypatch, python_only, metric, left, right
):
    if python_only:
        monkeypatch.setattr(remesh, "np", None)
    graph = nx.empty_graph(2)
    monkeypatch.setattr(
        remesh, "_structural_signature_coordinates", lambda g, node: (left, right)[node]
    )
    for threshold in (math.nextafter(0.5, 0.0), 0.5):
        assert remesh.detect_recursive_patterns(
            graph, threshold=threshold, metric=metric
        ) == [[0, 1]]
    assert (
        remesh.detect_recursive_patterns(
            graph, threshold=math.nextafter(0.5, 1.0), metric=metric
        )
        == []
    )


@pytest.mark.parametrize("metric", ["cosine", "correlation", "euclidean"])
def test_grouping_preserves_greedy_seed_and_iteration_order(monkeypatch, metric):
    graph = nx.cycle_graph(9)
    for i, data in graph.nodes(data=True):
        data.update(
            EPI=math.cos(i), nu_f=(i % 3) / 3.0, phase=0.3 * i, delta_nfr=math.sin(i)
        )
    rows = np.array([remesh.compute_structural_signature(graph, i) for i in graph])
    if metric == "cosine":
        unit = rows / np.linalg.norm(rows, axis=1)[:, None]
        scores = unit @ unit.T
    elif metric == "correlation":
        scores = np.corrcoef(rows)
    else:
        scores = 1 - np.linalg.norm(rows[:, None] - rows[None, :], axis=2) / math.sqrt(
            2
        )
    threshold = 0.58
    expected = []
    pending = list(graph)
    while pending:
        first, *rest = pending
        group = [first] + [n for n in rest if scores[first, n] >= threshold]
        if len(group) >= 2:
            expected.append(group)
        pending = [n for n in rest if n not in group]
    assert remesh.detect_recursive_patterns(graph, threshold, metric) == expected
    monkeypatch.setattr(remesh, "np", None)
    assert remesh.detect_recursive_patterns(graph, threshold, metric) == expected


@pytest.mark.parametrize("capacity", [sys.float_info.max, math.ulp(0.0)])
def test_origin_compares_signed_products_before_overflow_or_underflow(capacity):
    graph = nx.Graph()
    # Both binary64 products overflow or both round to zero.
    strong, weak = (3.0, 2.0) if capacity > 1 else (0.3, 0.2)
    graph.add_node(1, EPI=strong, nu_f=capacity)
    graph.add_node(2, EPI=weak, nu_f=capacity)
    assert remesh.identify_pattern_origin(graph, (1, 2)) == 1
    graph.nodes[1]["EPI"] = -strong
    graph.nodes[2]["EPI"] = -weak
    assert remesh.identify_pattern_origin(graph, (1, 2)) == 2


def test_origin_tie_respects_orderable_and_mixed_labels():
    graph = nx.empty_graph([1, 2, "other"])
    assert remesh.identify_pattern_origin(graph, (1, 2)) == 2
    assert remesh.identify_pattern_origin(graph, (2, "other", 1)) == 2
    assert remesh.identify_pattern_origin(graph, ("other", 2, 1)) == "other"
    assert remesh.identify_pattern_origin(graph, ()) is None


def test_memory_grouping_reaches_propagation_with_mixed_node_labels():
    graph = nx.complete_graph(["first", 1, "last"])
    for _, data in graph.nodes(data=True):
        data.update(EPI=0.2, nu_f=0.5, phase=0.0, delta_nfr=0.0)
    remesh.apply_network_remesh_with_memory(graph)
    (event,) = graph.graph["history"]["structural_memory_events"]
    assert event["cluster_sizes"] == [3]
    assert event["propagation_events"] == [
        {"origin": "first", "n_targets": 2, "targets": [1, "last"]}
    ]
