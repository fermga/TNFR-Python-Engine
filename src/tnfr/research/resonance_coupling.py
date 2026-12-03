"""One-shot Coupling requests from a leaf's own committed Resonance."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from tnfr._exact_time import bounded_represented_real
from tnfr.constants.canonical import UM_COMPAT_THRESHOLD
from tnfr.dynamics.native_operator_observation import NativeOperatorDecision
from tnfr.metrics.sense_index import compute_Si
from tnfr.operators.coupling import (
    _CANONICAL_COUPLING_CALL,
    _CANONICAL_COUPLING_CLASS,
    _CANONICAL_COUPLING_EXECUTE,
    Coupling,
)
from tnfr.operators.dissonance_selection import (
    BatchArrivalDecision,
    _execute_batch_arrival_decision,
    _require_strict_dissonance,
)
from tnfr.operators.grammar_types import StructuralGrammarError
from tnfr.operators.network_stage import (
    TWO_PHASE_JACOBI,
    GraphTransactionSnapshot,
    NetworkStageResult,
    execute_coupling_stage,
)
from tnfr.operators.preconditions import OperatorPreconditionError
from tnfr.research._coupling_support import is_exact_unit_path


@dataclass(frozen=True, slots=True)
class ResonanceCouplingResult:
    """Requests arising in the batch and the outcome of their arbitration.

    ``source`` names a single requester. A joint stage reports its targets in
    ``requests`` and leaves ``source`` unset.
    """

    status: str
    batch: BatchArrivalDecision
    visits: tuple[tuple[Any, Any], ...]
    requests: tuple[Any, ...]
    source: Any = None
    stage: NetworkStageResult | None = None
    edge_created: bool = False


def run_resonance_coupling(
    graph: Any, *, response_enabled: bool = True
) -> ResonanceCouplingResult:
    """Supply one native batch and spend at most one leaf request at its return.

    On a simple undirected unit path of three NFRs, each leaf has a call-local
    bit written only across its own admitted, returned native RA. Unequal
    represented signed forms set the bit. A failed batch cannot dispatch a
    response. At successful return a unique requesting leaf receives one
    ordinary UM, using current population Si, strict admission and ordinary
    functional links. Multiple requests abstain symmetrically. A completed
    UM may change existing relations without creating an edge.

    The caller owns the graph exclusively and observers preserve its state.
    Native batch failures retain their prefix. Response failures restore the
    completed batch, including the Si readings that preceded the UM refresh.
    Local request bits expire on every exit; result objects are passive.
    """
    if type(response_enabled) is not bool:
        raise TypeError("response_enabled must be bool")
    if not is_exact_unit_path(graph):
        raise ValueError("Resonance-triggered Coupling requires a three-node unit path")
    return _run_leaf_response(graph, response_enabled=response_enabled)


def run_acquired_triangle_response(
    graph: Any, *, joint_requests: bool = False
) -> ResonanceCouplingResult:
    """Apply the leaf response to the intact strong acquisition or one edge cut.

    Admission fixes the original A, B, C visit order and the surviving edge
    weights from the retained strong acquisition. The response itself receives
    only the current graph. The caller supplies the intervention and clock.

    By default several requesting leaves abstain. ``joint_requests=True``
    instead makes every requesting leaf a target of one ordinary two-phase
    Coupling stage, which merges their proposals from a single snapshot. With
    at most one request both policies make the same calls. The stage remains
    atomic: one rejected target leaves the completed batch without any UM.
    """
    if type(joint_requests) is not bool:
        raise TypeError("joint_requests must be bool")
    if (
        graph.is_directed()
        or graph.is_multigraph()
        or tuple(graph) != ("core", "peer", "pressure_peer")
        or graph.number_of_edges() not in (2, 3)
    ):
        raise ValueError("Expected the ordered acquired triangle or one edge cut")
    for u, v, data in graph.edges(data=True):
        if u == v:
            raise ValueError("The acquired triangle cannot contain self-loops")
        # The retained first UM created core--peer. Both links to pressure_peer
        # were supplied with unit weight. Neither endpoint nor weight is sent
        # to the response law as a repair target.
        weight = 1.0 if "pressure_peer" in (u, v) else 0.7655710371707345
        bounded_represented_real(
            data.get("weight", 1),
            "acquired triangle edge weight",
            minimum=weight,
            maximum=weight,
        )
    return _run_leaf_response(
        graph, response_enabled=True, joint_requests=joint_requests
    )


def run_ring_loss_response(
    graph: Any,
    *,
    members: tuple[Any, ...],
    outside: tuple[Any, ...] = (),
    degree_one_rule: bool = True,
    joint_requests: bool = False,
) -> ResonanceCouplingResult:
    """Apply the response to a declared ring with at most one relation removed.

    Admission reads the support only. The graph lists ``members`` in ring
    order and then the ``outside`` nodes, which fixes the visit order. Every
    edge joins two consecutive members, at most one of those relations is
    absent and an outside node has no relation. A ring has at least five
    members. Supplied relations carry unit weight. At most one relation may
    carry another weight, from the canonical link threshold up to one: a
    relation that an earlier response of this law re-created. Neither a lost
    pair nor a weight is sent to the response as a repair target.

    ``degree_one_rule=True`` keeps the retained request rule: the nodes of
    degree one are monitored. ``False`` monitors every member, whatever its
    degree. An outside node never requests. ``joint_requests`` is the
    arbitration of :func:`run_acquired_triangle_response`.

    The monitored nodes are the graph's own node objects, whatever equal
    objects the caller names. A stage stores its targets as adjacency keys,
    and the stage that follows reads those keys by identity.

    The nodal state, the holders of the population maxima, the intervention
    and the clock belong to the caller's preparation and are not admitted.
    """
    for name, flag in (
        ("degree_one_rule", degree_one_rule),
        ("joint_requests", joint_requests),
    ):
        if type(flag) is not bool:
            raise TypeError(f"{name} must be bool")
    if type(members) is not tuple or type(outside) is not tuple:
        raise TypeError("members and outside must be tuples")
    declared = (*members, *outside)
    size = len(members)
    if size < 5 or len(set(declared)) != len(declared):
        raise ValueError("Expected at least five distinct members and outside nodes")
    if graph.is_directed() or graph.is_multigraph() or tuple(graph) != declared:
        raise ValueError("Expected the declared members followed by the outside nodes")
    ring = {frozenset((members[k], members[(k + 1) % size])) for k in range(size)}
    edges = tuple(graph.edges(data=True))
    if not size - 1 <= len(edges) <= size or any(
        u == v or frozenset((u, v)) not in ring for u, v, _ in edges
    ):
        raise ValueError("Expected the declared ring with at most one relation removed")
    recreated = 0
    for _, _, data in edges:
        weight = data.get("weight", 1)
        bounded_represented_real(
            weight, "ring edge weight", minimum=UM_COMPAT_THRESHOLD, maximum=1
        )
        recreated += weight != 1
    if recreated > 1:
        raise ValueError("At most one ring relation can carry a re-created weight")
    return _run_leaf_response(
        graph,
        response_enabled=True,
        joint_requests=joint_requests,
        monitored=None if degree_one_rule else tuple(graph)[:size],
    )


def _run_leaf_response(
    graph: Any,
    *,
    response_enabled: bool,
    joint_requests: bool = False,
    monitored: tuple[Any, ...] | None = None,
) -> ResonanceCouplingResult:
    """Execute the same batch, request arbitration and optional UM on admitted support.

    ``monitored`` names the nodes that can request. Without it the retained
    rule applies: the nodes of degree one.
    """
    leaves = (
        tuple(n for n in graph if graph.degree(n) == 1)
        if monitored is None
        else monitored
    )
    changes = dict.fromkeys(leaves, False) if response_enabled else None
    trace: list[NativeOperatorDecision] = []
    batch = _execute_batch_arrival_decision(
        graph, decision_trace=trace, leaf_resonance_changes=changes
    )
    visits = tuple((event.node, event.applied_glyph) for event in trace)
    if changes is None:
        return ResonanceCouplingResult("disabled", batch, visits, ())
    requests = tuple(n for n in leaves if changes[n])
    if not requests:
        return ResonanceCouplingResult("no_request", batch, visits, ())
    if len(requests) > 1 and not joint_requests:
        return ResonanceCouplingResult("ambiguous_requests", batch, visits, requests)

    # A joint stage has no single source; its targets are the requests.
    source = requests[0] if len(requests) == 1 else None
    result = ResonanceCouplingResult("requested", batch, visits, requests, source)
    _require_strict_dissonance(graph)
    operator = Coupling()
    if (
        type(operator) is not _CANONICAL_COUPLING_CLASS
        or type(operator).__call__ is not _CANONICAL_COUPLING_CALL
        or type(operator)._execute is not _CANONICAL_COUPLING_EXECUTE
    ):
        raise ValueError("a local Resonance response requires canonical Coupling")
    original_neighbors = {node: set(graph[node]) for node in requests}
    transaction = GraphTransactionSnapshot(graph)
    entering_um = False
    try:
        compute_Si(graph, inplace=True, n_jobs=1)
        entering_um = True
        stage = execute_coupling_stage(
            graph,
            operator,
            requests,
            validate_preconditions=True,
            transaction_snapshot=transaction,
        )
        if (stage.glyph, stage.schedule, stage.nodes_processed) != (
            "UM",
            TWO_PHASE_JACOBI,
            len(requests),
        ):
            raise RuntimeError("the requested Coupling did not execute exactly")
        edge_created = any(
            peer not in original_neighbors[node]
            for node in requests
            for peer in graph[node]
        )
        return replace(
            result, status="executed", stage=stage, edge_created=edge_created
        )
    except BaseException as exc:
        if transaction.restore_after_failure(graph, exc) and entering_um:
            if isinstance(exc, StructuralGrammarError):
                return replace(result, status="grammar_rejected")
            if isinstance(exc, OperatorPreconditionError):
                return replace(result, status="precondition_rejected")
        raise
