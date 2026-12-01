"""One opt-in memory and occurrence law on a supplied three-node path."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

from tnfr.alias import _node_scalar_epi
from tnfr.constants.aliases import ALIAS_THETA
from tnfr.dynamics.native_operator_observation import NativeOperatorDecision
from tnfr.dynamics.structural_clip import resolve_clip_policy
from tnfr.metrics.sense_index import compute_Si
from tnfr.operators import Coupling
from tnfr.operators._argument_validation import finite_node_real, finite_real
from tnfr.operators._coupling_stage_kernel import (
    _EPI_SIMILARITY_EPSILON,
    propose_coupling_stage,
)
from tnfr.operators._phase_gate import resolve_u3_phase_limits
from tnfr.operators.dissonance_selection import (
    BatchArrivalDecision,
    execute_batch_arrival_decision,
)
from tnfr.operators.factor_contracts import resolve_runtime_operator_factors
from tnfr.operators.grammar_types import StructuralGrammarError
from tnfr.operators.network_stage import (
    TWO_PHASE_JACOBI,
    GraphTransactionSnapshot,
    NetworkStageResult,
    _detached_stage_graph,
    _preflight_two_phase_stage,
    execute_coupling_stage,
)
from tnfr.operators.preconditions import OperatorPreconditionError
from tnfr.research._coupling_support import is_exact_unit_path
from tnfr.rng import resolve_graph_seed
from tnfr.types import Glyph
from tnfr.utils.cache import ensure_node_offset_map

_SAMPLE = "_delayed_coupling_sample"


@dataclass(frozen=True, slots=True)
class DelayedCouplingResult:
    status: str
    batch: BatchArrivalDecision
    visits: tuple[tuple[Any, Any], ...]
    threshold: float
    source: Any = None
    neighbor: Any = None
    prior_form: float | None = None
    current_form: float | None = None
    inferred_form: float | None = None
    score: float | None = None
    edge_weight: float | None = None
    stage: NetworkStageResult | None = None


def _path(graph: Any) -> tuple[tuple[Any, ...], Any]:
    if not is_exact_unit_path(graph):
        raise ValueError("delayed Coupling requires a simple undirected unit path")
    leaves = tuple(n for n in graph if graph.degree(n) == 1)
    (center,) = (n for n in graph if graph.degree(n) == 2)
    if len(leaves) != 2 or any(_SAMPLE in graph.nodes[n] for n in graph):
        raise ValueError("delayed Coupling requires a fresh register on each leaf")
    if (
        graph.graph.get("VALIDATE_OPERATOR_PRECONDITIONS") is not True
        or graph.graph.get("GRAMMAR_CANON", {}).get("enabled") is not True
        or graph.graph.get("GRAMMAR_REJECTION_MODE") != "raise"
    ):
        raise ValueError("delayed Coupling requires strict canonical admission")
    phases = [
        finite_node_real(
            graph.nodes[n],
            ALIAS_THETA,
            None,
            operator="Coupling",
            label="phase",
            lower=0,
            upper=math.pi / 2,
        )
        for n in graph
    ]
    _, limit = resolve_u3_phase_limits(graph.graph, operator_code="RA")
    if max(phases) - min(phases) >= min(math.pi / 2, limit):
        raise ValueError("the whole short phase arc must be inside the RA gate")
    lo, hi, mode, _ = resolve_clip_policy(graph.graph)
    if mode != "hard" or not all(
        max(lo, 0) < _node_scalar_epi(graph, n) < min(hi, 1) for n in graph
    ):
        raise ValueError("the RA inverse requires positive interior scalar forms")
    return leaves, center


def _current_edge(
    graph: Any, source: Any, peer: Any
) -> tuple[NetworkStageResult | None, float | None]:
    """Preview ordinary UM with fresh Si, then commit the verified live proposal."""
    operator = Coupling()
    options = {"validate_preconditions": True}
    read = _detached_stage_graph(graph)
    compute_Si(read, inplace=True, n_jobs=1)
    try:
        check = _preflight_two_phase_stage(
            read, operator, (source,), sequence_context=None, execution_kwargs=options
        )
    except (StructuralGrammarError, OperatorPreconditionError):
        return None, None
    if not check.exact_stage:
        return None, None
    snapshot = check.snapshot
    factors = resolve_runtime_operator_factors(
        snapshot.graph.get("GLYPH_FACTORS"), Glyph.UM, snapshot.graph
    )
    proposal = propose_coupling_stage(
        snapshot,
        (source,),
        factors,
        resolved_seed=resolve_graph_seed(snapshot),
        node_offsets=dict(ensure_node_offset_map(snapshot)),
    )
    if len(proposal.edges) != 1:
        return None, None
    (edge,) = proposal.edges
    if {edge.left, edge.right} != {source, peer}:
        raise RuntimeError("ordinary UM proposed an unexpected edge")
    transaction = GraphTransactionSnapshot(graph)
    try:
        compute_Si(graph, inplace=True, n_jobs=1)
        stage = execute_coupling_stage(
            graph, operator, (source,), validate_preconditions=True
        )
        weight = graph.edges[source, peer]["weight"]
        if (
            stage.schedule != TWO_PHASE_JACOBI
            or stage.glyph != "UM"
            or stage.nodes_processed != 1
            or weight != edge.weight
        ):
            raise RuntimeError("live Coupling differs from its current proposal")
        return stage, weight
    except BaseException as exc:
        transaction.restore_after_failure(graph, exc)
        raise


def run_delayed_coupling(
    graph: Any, *, nonform: float, observe_memory: bool = True
) -> DelayedCouplingResult:
    """Supply a native batch and let a leaf use one earlier neighbor form.

    Each leaf holds its sample from batch entry to return. This event law
    monitors completed native visits and requires the RA, IL, RA schedule
    (opposite leaf, reading leaf, center). Its decoder uses the two local
    readings, the leaf's form and a supplied earlier directional phase/Si
    contribution in `nonform`. That calibration must refer to the same
    preparation family. Ordinary current admission determines the new edge.
    The caller exclusively owns the graph with state-preserving observers.
    Native batch failures preserve their prefix. Registers expire on every exit.
    """
    if type(observe_memory) is not bool:
        raise TypeError("observe_memory must be bool")
    nonform = finite_real(
        nonform, operator="Coupling", label="nonform", lower=0, upper=0.75
    )
    leaves, center = _path(graph)
    factors = resolve_runtime_operator_factors(
        graph.graph.get("GLYPH_FACTORS"), Glyph.RA, graph.graph
    )
    gain = factors["RA_epi_diff"]
    if gain != 1 / (2 * math.pi):
        raise ValueError("the delayed form decoder requires RA gain 1/(2*pi)")
    threshold = finite_real(
        graph.graph["UM_COMPAT_THRESHOLD"],
        operator="Coupling",
        label="compatibility threshold",
        lower=0,
        upper=1,
    )
    trace: list[NativeOperatorDecision] = []
    try:
        if observe_memory:
            for leaf in leaves:
                graph.nodes[leaf][_SAMPLE] = (
                    center,
                    _node_scalar_epi(graph, center),
                    _node_scalar_epi(graph, leaf),
                )
        batch = execute_batch_arrival_decision(graph, decision_trace=trace)
        visits = tuple((d.node, d.applied_glyph) for d in trace)
        result = DelayedCouplingResult("no_matching_visits", batch, visits, threshold)
        readers = [n for n, g in visits if g == "IL" and n in leaves]
        if len(readers) > 1:
            return replace(result, status="ambiguous_source")
        if len(readers) != 1 or batch.contributions or batch.receiver is not None:
            return result
        (source,) = readers
        (peer,) = (n for n in leaves if n != source)
        if visits != ((peer, "RA"), (source, "IL"), (center, "RA")):
            return result
        result = replace(result, source=source, neighbor=center)
        if not observe_memory:
            return replace(result, status="memory_disabled")
        neighbor, z, old_own = graph.nodes[source][_SAMPLE]
        b = _node_scalar_epi(graph, source)
        if neighbor != center or b != old_own:
            raise ValueError("delayed Coupling lost its local observation domain")
        q = _node_scalar_epi(graph, neighbor)
        inferred = 2 * (q - (1 - gain) * z) / gain - b
        score = nonform + 0.25 * (
            1 - abs(inferred - b) / (abs(inferred) + abs(b) + _EPI_SIMILARITY_EPSILON)
        )
        result = replace(
            result, prior_form=z, current_form=q, inferred_form=inferred, score=score
        )
        if score < threshold:
            return replace(result, status="below_threshold")
        stage, weight = _current_edge(graph, source, peer)
        if stage is None:
            return replace(result, status="edge_unavailable")
        return replace(result, status="coupled", stage=stage, edge_weight=weight)
    finally:
        for leaf in leaves:
            graph.nodes[leaf].pop(_SAMPLE, None)
