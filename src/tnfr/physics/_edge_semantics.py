"""Central edge-channel semantics for TNFR graph read-outs.

``weight`` is the established transport conductance used by the EPI channel.
Structural-potential and coherence-fit path geometry can declare an independent
``length``.  For compatibility, an edge without ``length`` still uses its
``weight`` as the legacy path length; an edge carrying neither attribute has
unit conductance and unit length.

Keeping this compatibility fallback in one module makes the ambiguity visible
and lets new graphs separate coupling strength from metric distance.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator, Sized
from typing import Any, Callable, Mapping, cast

from .._exact_time import finite_represented_real
from ..types import NodeId

EDGE_CONDUCTANCE_ATTRIBUTE = "weight"
EDGE_LENGTH_ATTRIBUTE = "length"

__all__ = [
    "EDGE_CONDUCTANCE_ATTRIBUTE",
    "EDGE_LENGTH_ATTRIBUTE",
    "effective_edge_length",
    "has_explicit_edge_lengths",
    "has_nonpositive_edge_length",
    "structural_path_weight",
    "validate_structural_graph",
    "structural_distance_rows",
]


def effective_edge_length(attributes: Mapping[str, Any]) -> float:
    """Return one finite nonnegative structural path length.

    Explicit ``length`` wins. ``weight`` is accepted only as the historical
    fallback so existing weighted-potential callers retain their result.
    """
    raw = attributes.get(
        EDGE_LENGTH_ATTRIBUTE,
        attributes.get(EDGE_CONDUCTANCE_ATTRIBUTE, 1.0),
    )
    try:
        value, _ = finite_represented_real(raw, "Structural edge length")
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(
            "Structural edge length must be a finite nonnegative real"
        ) from exc
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("Structural edge length must be a finite nonnegative real")
    return value


def validate_structural_graph(graph: Any, nodes: Any) -> None:
    """Admit a complete node order and every component's represented metric."""
    if len(set(nodes)) != len(nodes) or set(nodes) != set(graph):
        raise ValueError(
            "structural node order must contain every graph node exactly once"
        )
    for _, _, attributes in graph.edges(data=True):
        effective_edge_length(attributes)


def structural_distance_rows(
    graph: Any, sources: Iterable[NodeId], *, fixed_metric: bool = False
) -> Iterator[tuple[NodeId, dict[NodeId, float]]]:
    """Stream outgoing paths; fixed-metric readers can reuse admitted lengths."""
    import networkx as nx

    weighted = any(
        "length" in data or "weight" in data for _, _, data in graph.edges(data=True)
    )
    weight = structural_path_weight(graph)
    if fixed_metric and weighted and isinstance(sources, Sized) and len(sources) > 1:
        # Dijkstra revisits the same adjacency from each source. Retain only
        # admitted lengths on reached edges, for this readout's lifetime.
        weight = _reuse_path_lengths(weight, directed=graph.is_directed())
    for source in sources:
        row = (
            nx.single_source_dijkstra_path_length(graph, source, weight=weight)
            if weighted
            else nx.single_source_shortest_path_length(graph, source)
        )
        if any(not math.isfinite(distance) for distance in row.values()):
            raise ValueError(
                "reachable path distance exceeds the finite represented range"
            )
        # NetworkX constructs a fresh dict. Integer hop counts also satisfy float.
        yield source, cast(dict[NodeId, float], row)


def _reuse_path_lengths(
    read: Callable[[NodeId, NodeId, Any], float], *, directed: bool
) -> Callable[[NodeId, NodeId, Any], float]:
    lengths: dict[tuple[NodeId, NodeId], float] = {}

    def weight(source: NodeId, target: NodeId, data: Any) -> float:
        pair = (source, target)
        length = lengths.get(pair)
        if length is None:
            length = lengths[pair] = read(source, target, data)
            if not directed:
                lengths[target, source] = length
        return length

    return weight


def has_explicit_edge_lengths(graph: Any) -> bool:
    """Whether any edge declares the independent ``length`` channel."""
    return any(EDGE_LENGTH_ATTRIBUTE in data for _, _, data in graph.edges(data=True))


def has_nonpositive_edge_length(graph: Any) -> bool:
    """Whether the graph contains a zero structural path length."""
    return any(
        effective_edge_length(data) <= 0.0 for _, _, data in graph.edges(data=True)
    )


def structural_path_weight(graph: Any) -> Callable[[Any, Any, Any], float]:
    """Return a NetworkX weight callback for the structural length channel.

    NetworkX passes a mapping of edge keys to attribute mappings for a
    multigraph. Parallel structural lengths combine by the shortest edge, as
    required by shortest-path geometry.
    """
    multiple = bool(graph.is_multigraph())

    def read(_source: Any, _target: Any, data: Any) -> float:
        if multiple:
            return min(
                (effective_edge_length(attributes) for attributes in data.values()),
                default=1.0,
            )
        return effective_edge_length(data)

    return read
