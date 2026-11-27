"""An opt-in joint Dissonance request from two members' stored pressures."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ..alias import get_attr
from ..config.parsing import parse_bool
from ..constants import get_param
from ..constants.aliases import ALIAS_DNFR, ALIAS_EPI, ALIAS_THETA, ALIAS_VF
from ..utils import angle_diff
from ._argument_validation import finite_node_real, finite_real
from ._epi_domain import require_real_scalar_epi
from .dissonance import Dissonance
from .grammar_debt import read_grammar_state
from .network_stage import (
    NetworkStageResult,
    _detached_stage_graph,
    _unique_stage_targets,
    execute_dissonance_stage,
    execute_neighbor_stage,
)
from .resonance import Resonance

__all__ = [
    "PressureRequestedDissonance",
    "ResonanceDissonanceDecision",
    "execute_pressure_requested_dissonance",
    "execute_resonance_with_dissonance_decision",
]


@dataclass(frozen=True, slots=True)
class PressureRequestedDissonance:
    """Held readings, individual requests and the optional committed joint OZ."""

    targets: tuple[Any, Any]
    pressures: tuple[float, float]
    request_below: float
    requests: tuple[bool, bool]
    stage_result: NetworkStageResult | None


@dataclass(frozen=True, slots=True)
class ResonanceDissonanceDecision:
    """The committed RA and the single OZ decision made on its successor."""

    resonance: NetworkStageResult
    decision: PressureRequestedDissonance


def _read_post_resonance_member(graph: Any, node: Any) -> tuple[float, float]:
    data = graph.nodes[node]
    if read_grammar_state(data).history[-1:] != ("RA",):
        raise ValueError("each Dissonance request requires its own post-RA context")
    form = require_real_scalar_epi(
        get_attr(data, ALIAS_EPI, None, strict=True, conv=lambda value: value),
        operator="Dissonance",
        label="request form",
    )
    capacity = finite_node_real(
        data, ALIAS_VF, None, operator="Dissonance", label="request capacity"
    )
    pressure = finite_node_real(
        data, ALIAS_DNFR, None, operator="Dissonance", label="request pressure"
    )
    phase = finite_node_real(
        data, ALIAS_THETA, None, operator="Dissonance", label="request phase"
    )
    if min(form, capacity, pressure) <= 0:
        raise ValueError(
            "Dissonance request requires positive form, capacity and pressure"
        )
    return pressure, phase


def execute_pressure_requested_dissonance(
    graph: Any, targets: Sequence[Any], *, request_below: float
) -> PressureRequestedDissonance:
    """At a supplied post-RA opportunity, let either NFR request one joint OZ.

    The two named members form a simple undirected unit edge at aligned
    phases. Both contribute a positive stored pressure before refresh. A
    member requests when its represented reading is strictly below the
    supplied positive cut. Two abstentions leave the graph untouched.
    An admitted request executes the exact propagating two-target OZ stage
    under strict preconditions and incremental grammar in raise mode.

    Each latest RA is read from the member's own history. The caller owns
    the opportunity and the order relative to pressure refresh. Recorded
    history alone cannot establish the provenance of a pressure value.
    Continued Emission depends on the surrounding word, factors, initial
    state and duration. This dispatcher installs no recurring policy.
    """
    pair, cut, snapshot = _prepare_request(graph, targets, request_below)
    return _decide_on_retained_pressures(graph, snapshot, pair, cut)


def execute_resonance_with_dissonance_decision(
    graph: Any, targets: Sequence[Any], *, request_below: float
) -> ResonanceDissonanceDecision:
    """Commit one joint RA and decide on OZ immediately on the same members.

    A fresh exact RA supplies the occasion, even if both histories already
    end in RA. Each stage has its own commit boundary. A rejected RA leaves
    the entry state intact. A later refusal retains the accepted RA. Reading
    the returned observations has no effect. As in ordinary sequential stage
    execution, the caller owns the graph during the call. Pressure provenance
    assumes that user hooks do not mutate the graph.
    """
    pair, cut, _ = _prepare_request(graph, targets, request_below)
    resonance = execute_neighbor_stage(
        graph, Resonance(), pair, require_exact_operator=True
    )
    decision = _decide_on_retained_pressures(
        graph, _detached_stage_graph(graph), pair, cut
    )
    return ResonanceDissonanceDecision(resonance, decision)


def _prepare_request(
    graph: Any, targets: Sequence[Any], request_below: float
) -> tuple[tuple[Any, Any], float, Any]:
    from ..dynamics.propagation import _coupling_weight

    cut = finite_real(request_below, operator="Dissonance", label="request_below")
    if cut <= 0:
        raise ValueError("request_below must be positive")
    pair = _unique_stage_targets(targets)
    if len(pair) != 2 or set(pair) != set(graph):
        raise ValueError("Dissonance request requires the graph's two distinct members")
    a, b = pair
    snapshot = _detached_stage_graph(graph)
    if (
        snapshot.is_directed()
        or snapshot.is_multigraph()
        or snapshot.number_of_edges() != 1
        or not snapshot.has_edge(a, b)
        or _coupling_weight(snapshot, a, b) != 1.0
    ):
        raise ValueError("Dissonance request requires a simple undirected unit edge")
    canon = get_param(snapshot, "GRAMMAR_CANON")
    if not isinstance(canon, Mapping):
        raise TypeError("GRAMMAR_CANON must be a mapping")
    if (
        not parse_bool(canon.get("enabled", False))
        or snapshot.graph.get("GRAMMAR_REJECTION_MODE") != "raise"
        or snapshot.graph.get("VALIDATE_OPERATOR_PRECONDITIONS") is not True
    ):
        raise ValueError(
            "Dissonance request requires strict preconditions and enabled grammar in raise mode"
        )
    return (a, b), cut, snapshot


def _decide_on_retained_pressures(
    graph: Any, snapshot: Any, pair: tuple[Any, Any], cut: float
) -> PressureRequestedDissonance:
    a, b = pair
    p_a, phase_a = _read_post_resonance_member(snapshot, a)
    p_b, phase_b = _read_post_resonance_member(snapshot, b)
    if angle_diff(phase_a, phase_b) != 0.0:
        raise ValueError("Dissonance request requires aligned phases")

    requests = (p_a < cut, p_b < cut)
    stage = None
    if any(requests):
        stage = execute_dissonance_stage(
            graph,
            Dissonance(),
            pair,
            propagate_to_network=True,
            propagation_mode="phase_weighted",
            require_exact_operator=True,
        )
    return PressureRequestedDissonance(pair, (p_a, p_b), cut, requests, stage)
