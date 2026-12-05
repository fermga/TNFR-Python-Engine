"""Trace snapshots retain detached recorded state."""

from types import MappingProxyType

import networkx as nx
import pytest


@pytest.mark.parametrize(
    "graph_key,field",
    [
        ("GAMMA", "gamma"),
        ("GRAMMAR_CANON", "grammar"),
        ("DNFR_WEIGHTS", "dnfr_weights"),
        ("_Si_weights", "si_weights"),
    ],
)
def test_trace_mapping_is_detached_from_later_graph_edits(graph_key, field):
    from tnfr.trace import mapping_field

    graph = nx.Graph()
    graph.graph[graph_key] = {"value": 0.5, "nested": {"values": [1, 2]}}
    snapshot = mapping_field(graph, graph_key, field)[field]
    graph.graph[graph_key]["value"] = 0.9
    graph.graph[graph_key]["nested"]["values"].append(3)
    assert snapshot["value"] == 0.5
    assert snapshot["nested"]["values"] == [1, 2]
    with pytest.raises(TypeError):
        snapshot["value"] = 7


def test_recorded_trace_detaches_custom_field_and_nested_proxy():
    from tnfr.trace import _trace_capture

    graph = nx.Graph()
    graph.graph["TRACE"] = {"enabled": True, "capture": ["custom"]}
    values = {"items": [1], "nested": MappingProxyType({"values": [2]})}
    _trace_capture(graph, "before", {"custom": lambda graph: {"custom": values}})
    snapshot = graph.graph["history"]["trace_meta"][-1]["custom"]
    values["items"].append(9)
    values["nested"]["values"].append(9)
    assert snapshot["items"] == [1]
    assert snapshot["nested"]["values"] == [2]
