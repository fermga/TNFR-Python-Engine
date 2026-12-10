"""Detached SDK graph data; runtime caches are rebuilt by their owners."""

import math
from collections.abc import Mapping
from copy import copy, deepcopy
from typing import Any, cast

import networkx as nx

from .._exact_time import finite_represented_real
from ..alias import get_attr
from ..constants.aliases import ALIAS_THETA
from ..errors import TNFRValueError
from ..mathematics.unified_numerical import compute_circular_mean
from ..utils.cache import GRAPH_RUNTIME_CACHE_KEYS


def stored_phase(data: Mapping[str, object]) -> float:
    """Read the authoritative phase without repairing malformed stored values."""
    raw = get_attr(data, ALIAS_THETA, 0.0, strict=True, conv=lambda value: value)
    try:
        return finite_represented_real(raw, "phase")[0]
    except (TypeError, ValueError) as exc:
        raise TNFRValueError(str(exc)) from exc


def observed_mean_phase(graph: nx.Graph) -> float | None:
    """Use the shared circular-mean tolerance for both public SDK interfaces."""
    phases = [stored_phase(data) for _, data in graph.nodes(data=True)]
    if not phases:
        return None
    try:
        mean = compute_circular_mean(phases)
    except TNFRValueError:
        # Input has already been validated. The remaining rejection is the
        # shared owner's undefined finite resultant, not missing/invalid data.
        return None
    period = 2.0 * math.pi
    normalized = mean % period
    return 0.0 if normalized == period else normalized


def copy_graph_state(graph: nx.Graph) -> nx.Graph:
    """Copy graph kind and mutable data while retaining node/key identities.

    Rebuildable TNFR caches are excluded. Registered ``CallbackSpec`` carriers,
    functions and the exact external resources recognized by the transaction
    boundary (standard locks and loggers, plus validated immutable mapping
    proxies) retain identity. Callable objects stored as ordinary data and all
    other values follow Python deepcopy semantics. Mutable state and alias
    topology crossing an external resource remain outside the copy-independence
    boundary. References among retained graph, node and edge attribute mappings
    resolve to their respective mappings on the copy. A data reference to
    the selected graph itself resolves to the detached container.
    """
    from ..operators.network_stage import (
        _runtime_mapping_items,
        _seed_runtime_resource_memo,
    )

    # NetworkX materializes views and preserves the graph class and topology.
    # Its shallow copy alone breaks references to an attribute mapping, which
    # still name the original mapping while the copy installs a fresh one.
    snapshot = graph.copy()
    roots = [(graph.graph, snapshot.graph)]
    roots.extend((data, snapshot.nodes[node]) for node, data in graph.nodes(data=True))
    memo: dict[int, Any] = {id(node): node for node in graph}
    if graph.is_multigraph():
        multi, projected = cast(nx.MultiGraph, graph), cast(nx.MultiGraph, snapshot)
        for u, v, key, data in multi.edges(keys=True, data=True):
            memo[id(key)] = key
            roots.append((data, projected.edges[u, v, key]))
    else:
        roots.extend(
            (data, snapshot.edges[u, v]) for u, v, data in graph.edges(data=True)
        )

    # Anchor every source mapping before copying any payload. A custom factory
    # can share one mapping across edges or even across instances.
    source_ids = {id(source) for source, _ in roots}
    materialized = type(snapshot) in (
        nx.Graph,
        nx.DiGraph,
        nx.MultiGraph,
        nx.MultiDiGraph,
    )
    payloads = []
    for source, shallow in roots:
        if id(source) not in memo:
            target = copy(shallow) if id(shallow) in source_ids else shallow
            if id(target) in source_ids:
                raise TypeError(
                    "graph attribute factory cannot detach its source mapping"
                )
            memo[id(source)] = target
            items = (
                _runtime_mapping_items(source)
                if isinstance(source, dict)
                else tuple(source.items())
            )
            if source is graph.graph:
                items = tuple(
                    (key, value)
                    for key, value in items
                    if key not in GRAPH_RUNTIME_CACHE_KEYS
                )
            payloads.append((target, items))
        if shallow is not memo[id(source)]:
            materialized = False

    # Standard NetworkX already detached the topology and linked each visible
    # data root. Subclasses can carry additional fields or require different
    # receivers for several shallow mappings created by a shared factory.
    if materialized:
        result = snapshot
    else:
        structural_memo = memo.copy()
        structural_memo.update(
            (id(shallow), memo[id(source)]) for source, shallow in roots
        )
        _seed_runtime_resource_memo(
            snapshot,
            structural_memo,
            set(structural_memo) | {id(graph)},
            preserve_bound_methods=False,
        )
        result = deepcopy(snapshot, structural_memo)
        memo.update(structural_memo)
    memo[id(graph)] = result
    seen = set(memo)
    for _, items in payloads:
        for key, value in items:
            _seed_runtime_resource_memo(key, memo, seen, preserve_bound_methods=False)
            _seed_runtime_resource_memo(value, memo, seen, preserve_bound_methods=False)
    for target, items in payloads:
        target.clear()
        target.update(
            (deepcopy(key, memo), deepcopy(value, memo)) for key, value in items
        )
    return result
