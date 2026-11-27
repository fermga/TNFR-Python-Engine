"""Reconstruct an explicitly recorded primitive graph and execution context.

Finite tagged containers do not authenticate execution or invoke a producer.
Declared caches remain absent; scientific admission belongs to consuming owners.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TypeGuard, cast

import networkx as nx

from ..utils.cache import GRAPH_RUNTIME_CACHE_KEYS
from ._recorded_graph_containers import (
    _require,
    _TaggedMapping,
    decode_recorded_container,
    encode_recorded_container,
)

_STORAGE = frozenset({"graph", "_node", "_adj", "__networkx_cache__"})
_VIEWS = frozenset({"nodes", "edges", "degree", "adj"})


def _is_recorded_node_label(value: object) -> TypeGuard[int | str]:
    """Admit exact integer identities and nonempty canonical child labels."""
    return type(value) is int or (type(value) is str and bool(value))


def _admit_omissions(
    omissions: tuple[object, ...], graph: nx.Graph
) -> tuple[tuple[dict[str, str], ...], ...]:
    for index, items in enumerate(omissions):
        if type(items) is not tuple:
            raise ValueError("omission inventories must be tuples")
        fields = {"key", "type", "scope"} | ({"owner"} if index == 0 else set())
        seen = set()
        allowed = (GRAPH_RUNTIME_CACHE_KEYS, _VIEWS, {"__networkx_cache__"})[index]
        for item in items:
            if not (
                type(item) is dict
                and set(item) == fields
                and all(type(value) is str and value for value in item.values())
            ):
                raise ValueError("invalid omission metadata")
            key = item["key"]
            _require(
                key in allowed and key not in seen, "invalid or duplicate omitted key"
            )
            if index == 0:
                _require(key not in graph.graph, "omitted cache is also supplied")
                _require(
                    item["owner"] == "tnfr.utils.cache.GRAPH_RUNTIME_CACHE_KEYS",
                    "invalid cache owner",
                )
            seen.add(key)
    return cast(tuple[tuple[dict[str, str], ...], ...], omissions)


@dataclass(frozen=True)
class RecordedGraphReconstruction:
    """A fresh graph, preserving recorded persistent context and omissions."""

    graph: nx.Graph
    omitted_rebuildable_caches: tuple
    omitted_networkx_views: tuple
    omitted_networkx_cache: tuple


def _keyword_attributes(attributes: Mapping[int | str, object]) -> dict[str, object]:
    if any(not isinstance(key, str) for key in attributes):
        raise TypeError("keywords must be strings")
    return cast(dict[str, object], attributes)


def restore_recorded_graph_state(record: object) -> RecordedGraphReconstruction:
    """Rebuild a simple graph with integer or nonempty string node identities.

    Preserve neighbor order and shared undirected edge attributes. Only the
    last-operator instance field is restored. This is a new preparation from
    recorded inputs, not a complete authenticated checkpoint.
    """
    data = decode_recorded_container(record)
    expected = {
        "graph_type",
        "node_order",
        "neighbor_order",
        "graph",
        "nodes",
        "edges",
        "object_state",
        "omitted_rebuildable_caches",
        "omitted_networkx_views",
        "omitted_networkx_cache",
    }
    if type(data) is not dict or set(data) != expected:
        raise ValueError("invalid graph capture fields")
    _require(
        data["graph_type"] == "networkx.classes.graph.Graph",
        "simple undirected graph required",
    )
    order = data["node_order"]
    if not (
        type(order) is tuple
        and order
        and all((_is_recorded_node_label(node) for node in order))
    ):
        raise ValueError("ordered integer or nonempty string node labels required")
    _require(len(set(order)) == len(order), "duplicate node label")
    if not (type(data["graph"]) is dict):
        raise ValueError("graph attributes must be a mapping")
    graph: nx.Graph = nx.Graph()
    vars(graph)["graph"].update(data["graph"])
    adjacency = vars(graph)["_adj"]
    rows = data["nodes"]
    if not (type(rows) is tuple and len(rows) == len(order)):
        raise ValueError("node records must match node order")
    for node, row in zip(order, rows, strict=True):
        if not (
            type(row) is tuple
            and len(row) == 2
            and _is_recorded_node_label(row[0])
            and (row[0] == node)
            and (type(row[1]) is dict)
        ):
            raise ValueError("node association mismatch")
        graph.add_node(node, **_keyword_attributes(row[1]))
    if not (type(data["edges"]) is tuple):
        raise ValueError("edge records must be ordered")
    edge_order = []
    for row in data["edges"]:
        if not (type(row) is tuple and len(row) == 3):
            raise ValueError("invalid edge record")
        left, right, attributes = row
        _require(
            _is_recorded_node_label(left)
            and _is_recorded_node_label(right)
            and left in graph
            and right in graph
            and left != right,
            "invalid edge endpoints",
        )
        if not (type(attributes) is dict and (not graph.has_edge(left, right))):
            raise ValueError("invalid or duplicate edge")
        graph.add_edge(left, right, **_keyword_attributes(attributes))
        edge_order.append((left, right))
    neighbors = data["neighbor_order"]
    if type(neighbors) is not tuple or len(neighbors) != len(order):
        raise ValueError("neighbor-order records must match nodes")
    for node, row in zip(order, neighbors, strict=True):
        if not (
            type(row) is tuple
            and len(row) == 2
            and _is_recorded_node_label(row[0])
            and (row[0] == node)
        ):
            raise ValueError("neighbor association mismatch")
        sequence = row[1]
        if not (
            type(sequence) is tuple
            and all((_is_recorded_node_label(item) for item in sequence))
        ):
            raise ValueError("ordered neighbor labels required")
        _require(
            len(set(sequence)) == len(sequence) and set(sequence) == set(graph[node]),
            "neighbor support mismatch",
        )
        adjacency[node] = {neighbor: adjacency[node][neighbor] for neighbor in sequence}
    _require(
        tuple(graph.edges) == tuple(edge_order),
        "recorded edge order disagrees with restored node/neighbor order",
    )
    instance = data["object_state"]
    if not (type(instance) is dict and set(instance) <= {"_last_operator_applied"}):
        raise ValueError("unsupported instance state")
    if instance:
        _require(
            type(instance["_last_operator_applied"]) is str,
            "last operator must be text",
        )
        setattr(graph, "_last_operator_applied", instance["_last_operator_applied"])
    omissions = tuple(
        data[key]
        for key in (
            "omitted_rebuildable_caches",
            "omitted_networkx_views",
            "omitted_networkx_cache",
        )
    )
    return RecordedGraphReconstruction(graph, *_admit_omissions(omissions, graph))


def record_graph_state(graph: nx.Graph) -> _TaggedMapping:
    """Capture persistent state with declared cache omissions, without events.

    BEPI uses shared signed admission and canonical mapping serialization.
    """
    _require(type(graph) is nx.Graph, "simple undirected Graph required")
    instance = vars(graph)
    extras = set(instance) - _STORAGE - _VIEWS
    if not (extras <= {"_last_operator_applied"}):
        raise ValueError("unsupported instance state")

    # Capture instance inventory before asking NetworkX for any cached views.
    def inventory(
        items: Iterable[tuple[str, object]], scope: str, *, owner: str | None = None
    ) -> tuple[dict[str, str], ...]:
        result = []
        for key, value in items:
            row = {
                "key": key,
                "type": f"{type(value).__module__}.{type(value).__qualname__}",
                "scope": scope,
            }
            if owner is not None:
                row["owner"] = owner
            result.append(row)
        return tuple(result)

    views = inventory(
        ((key, value) for key, value in instance.items() if key in _VIEWS),
        "view of retained graph storage",
    )
    native = inventory(
        (
            (key, value)
            for key, value in instance.items()
            if key == "__networkx_cache__"
        ),
        "NetworkX rebuildable cache",
    )
    caches = inventory(
        (
            (key, value)
            for key, value in graph.graph.items()
            if key in GRAPH_RUNTIME_CACHE_KEYS
        ),
        "rebuildable payload only; configuration and event state retained",
        owner="tnfr.utils.cache.GRAPH_RUNTIME_CACHE_KEYS",
    )
    # Raw storage iteration avoids populating a cached NetworkX view on input.
    node_data = instance["_node"]
    adjacency = instance["_adj"]
    order = tuple(node_data)
    seen, edges = set(), []
    for left in order:
        for right, attributes in adjacency[left].items():
            if right not in seen:
                edges.append((left, right, attributes))
        seen.add(left)
    state: dict[str, object] = {
        "graph_type": "networkx.classes.graph.Graph",
        "node_order": order,
        "neighbor_order": tuple((node, tuple(adjacency[node])) for node in order),
        "graph": {
            key: value
            for key, value in graph.graph.items()
            if key not in GRAPH_RUNTIME_CACHE_KEYS
        },
        "nodes": tuple(node_data.items()),
        "edges": tuple(edges),
        "object_state": {key: instance[key] for key in extras},
        "omitted_rebuildable_caches": caches,
        "omitted_networkx_views": views,
        "omitted_networkx_cache": native,
    }
    recorded = encode_recorded_container(state)
    restore_recorded_graph_state(recorded)
    return recorded
