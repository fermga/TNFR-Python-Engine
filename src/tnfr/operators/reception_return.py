"""Use one actual downward EN to time the next held AL on its closed pair."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

from .._exact_time import finite_represented_real, represented_fraction_as_float
from ..config.thresholds import EPI_LATENT_MAX
from ..constants.aliases import ALIAS_SI
from ..dynamics.integrators import _node_state
from ..errors import TNFRValueError
from ..metrics.sense_index import compute_Si
from ..utils._structural_signature import proof_stamps_are_identical
from ._argument_validation import strict_bool
from ._reception_compatibility import ReceptionCompatibilityPolicy
from .emission_episode import EmissionEpisodeResult, execute_emission_episode
from .native_emission_window import (
    NativeResonanceReceptionDispatch,
    _execute_peer_reception_window,
    execute_native_emission_with_reception_crossing,
)
from .native_positive_window import _MISSING
from .network_stage import GraphTransactionSnapshot, ReceptionStageObservation
from .reception_selection import (
    EligibleReceptionDispatch,
    execute_eligible_reception_stage,
)
from .retained_organization import _protected_state, _signature

__all__ = ("NativeReceptionReturnDispatch", "execute_native_reception_return")

_ReturnReason = Literal[
    "returned",
    "no_crossing",
    "not_downward",
    "nonpositive_rate",
    "unrepresentable_time",
    "unrepresentable_endpoint",
]


@dataclass(frozen=True, slots=True)
class NativeReceptionReturnDispatch:
    """Completed windows. The reference and duration are passive observations."""

    first: NativeResonanceReceptionDispatch
    continuation: NativeResonanceReceptionDispatch | None
    reason: _ReturnReason
    receiver: Any = None
    reference_epi: float | None = None
    duration: float | None = None
    recovery_episode: EmissionEpisodeResult | None = None
    recovery_reception: EligibleReceptionDispatch | None = None


def _exact_float(value: Fraction) -> float | None:
    try:
        represented = represented_fraction_as_float(value, "Reception return time")
    except ValueError:
        return None
    return represented if Fraction.from_float(represented) == value else None


def _return_inputs(graph: Any, nodes: tuple[Any, ...]) -> tuple[Any, ...]:
    """Bind the node state that Si reads, the pair's support, clock and lags."""
    history = graph.graph["history"]
    return (
        _protected_state(graph, nodes),
        _signature(
            graph,
            (
                graph.graph["_t"],
                tuple(
                    (
                        id(graph.nodes[node]),
                        tuple(
                            (key, value)
                            for key, value in graph.nodes[node].items()
                            if key not in ALIAS_SI
                        ),
                    )
                    for node in nodes
                ),
                history["since_AL"],
                history["since_EN"],
            ),
        ),
    )


def _require_completed_decisions(
    continuation: NativeResonanceReceptionDispatch, nodes: tuple[Any, ...]
) -> None:
    """Distinguish an actual native decision (including lag or skip) from failure."""
    source = continuation.window.source_result
    batch = source.native_batch
    decisions = source.native_decisions
    if (
        not batch.completed
        or batch.clock_preserved is not True
        or tuple(row.node for row in decisions) != nodes
    ):
        raise RuntimeError(
            "Reception return did not complete its native decision batch"
        )
    applied = []
    for row in decisions:
        selected = row.selector_evaluated is True and row.lag_reason is None
        forced = row.selector_evaluated is False and row.lag_reason in (
            "al_lag",
            "en_lag",
        )
        if not (selected or forced):
            raise RuntimeError("Reception return has an unresolved native decision")
        if row.status == "applied":
            applied.append((row.node, row.applied_glyph))
        elif row.status == "abstained" and row.mutation_abstention_reason is not None:
            continue
        elif not (selected and row.status == "skipped" and row.requested_glyph is None):
            raise RuntimeError("Reception return has an incomplete native action")
    occurred = tuple((event.node, event.glyph) for event in batch.dispatches)
    if tuple(applied) != occurred or any(
        not event.returned for event in batch.dispatches
    ):
        raise RuntimeError("Reception return decisions disagree with native dispatch")


def _read_at_recovery(
    graph: Any,
    policy: ReceptionCompatibilityPolicy,
    first_read: ReceptionStageObservation,
    episode: EmissionEpisodeResult,
) -> EligibleReceptionDispatch:
    """Read the original peer once from the just-recovered receiver."""
    from ..dynamics._operator_form_history import (
        capture_native_form_history,
        finish_native_form_history,
    )

    node = first_read.node
    sources = first_read.source_nodes
    if sources is None or len(sources) != 1:
        raise RuntimeError("Reception recovery requires one recorded donor")
    (donor,) = sources
    donor_epi = episode.exact_epi_after[episode.nodes.index(donor)]
    before = capture_native_form_history(graph.nodes[node], "EN")
    reception = execute_eligible_reception_stage(
        graph,
        node,
        policy,
        execution_kwargs={"track_sources": False, "validate_preconditions": True},
    )
    stage = reception.stage_result
    if stage is None or reception.compatibility.selected_sources != (donor,):
        raise RuntimeError("Reception recovery lost its original eligible source")
    (reading,) = stage.reception_observations
    if (
        reading.target_epi_before != first_read.target_epi_before
        or reading.neighbor_epi_values != (donor_epi,)
        or graph.graph["_t"] != episode.final_time
    ):
        raise RuntimeError("Reception did not read the recovered endpoint")
    finish_native_form_history(graph.nodes[node], before)
    return reception


def execute_native_reception_return(
    graph: Any,
    policy: ReceptionCompatibilityPolicy,
    *,
    initial_duration: Any,
    method: str | None = None,
    n_jobs: int | None = 1,
    receive_changed_resonance: bool = False,
    recovery_action: Literal["native", "observe", "receive"] = "native",
) -> NativeReceptionReturnDispatch:
    """Supply the first window; a downward peer Reception may time one more.

    Exclusive access to the strict unit pair is required throughout. Before each
    attempted native window the same Si owner measures the pair in place. The
    first genuine EN supplies its own pre- and post-jump signed forms. For a
    downward jump and a positive held receiver rate, the next AL duration is
    their exact represented difference divided by the represented AL rate.
    Both duration and absolute endpoint must be exactly representable.

    Absence of EN, a non-downward jump, a nonpositive receiver rate or a
    nonrepresentable return leaves the first window committed and is reported
    without attempting another window. A successful return records the held
    AL endpoint before native actions. The continuation's native decisions
    distinguish a selected glyph, a forced lag request and an abstention.
    A fresh compatibility crossing retains the ordinary second-window rule.
    With receive_changed_resonance enabled, a returned RA by the original
    donor can also deliver its changed signed form once to the original
    receiver when the edge admits the donor on both sides of RA. The peer
    reads the live donor form through strict EN at batch completion. The
    return ends after this window.

    With recovery_action="observe" the same held AL ends at recovery, before
    either member receives a second native decision. With "receive", reaching
    that endpoint offers exactly one strict EN to the receiver of the first
    EN on its still-compatible edge. The return owns the timing and address;
    choosing this occurrence rule is explicit. Both modes return the actual
    recovery episode and leave continuation empty. Only the latter adds a
    recovery_reception. Changed-Resonance delivery requires "native".
    Strict AL and grammar rejections propagate.
    A stale source during the second Si read or an inconsistent endpoint
    raises RuntimeError. Every second-window failure restores the graph to
    its state immediately after the first window.
    """
    strict_bool(
        receive_changed_resonance,
        operator="Reception",
        label="receive_changed_resonance",
    )
    if type(recovery_action) is not str or recovery_action not in (
        "native",
        "observe",
        "receive",
    ):
        raise ValueError("recovery_action must be 'native', 'observe' or 'receive'")
    if recovery_action != "native" and receive_changed_resonance:
        raise ValueError("receive_changed_resonance requires a native recovery action")
    measurement = GraphTransactionSnapshot(graph)
    initial_clock = _signature(graph, graph.graph.get("_t", 0.0))
    try:
        compute_Si(graph, inplace=True, n_jobs=n_jobs)
    except BaseException as failure:
        measurement.restore_after_failure(graph, failure)
        raise
    try:
        first = execute_native_emission_with_reception_crossing(
            graph, policy, duration=initial_duration, method=method, n_jobs=n_jobs
        )
    except BaseException as failure:
        # An admitted AL must advance the runtime clock. Until then the read
        # of Si belongs to the failed request; a later native failure retains
        # the first owner's already-committed prefix and its initial Si.
        if proof_stamps_are_identical(
            initial_clock, _signature(graph, graph.graph.get("_t", 0.0))
        ):
            measurement.restore_after_failure(graph, failure)
        raise
    del measurement
    if first.reception is None:
        return NativeReceptionReturnDispatch(first, None, "no_crossing")
    stage = first.reception.stage_result
    if stage is None:
        raise RuntimeError("Reception crossing returned without its actual EN stage")
    (reading,) = stage.reception_observations
    node = reading.node
    reference = reading.target_epi_before
    current = reading.target_epi_after

    def abstain(reason: _ReturnReason) -> NativeReceptionReturnDispatch:
        return NativeReceptionReturnDispatch(first, None, reason, node, reference)

    if current >= reference:
        return abstain("not_downward")
    source = first.window.source_result.episode_result
    nodes = source.nodes
    origin, exact_origin = finite_represented_real(source.final_time, "EN clock")
    vf, pressure, _, live_epi = _node_state(graph.nodes[node])
    if live_epi != current or graph.graph["_t"] != origin:
        raise RuntimeError("Reception return source is stale after the first window")
    # AL uses the binary64 product as its held slope on this chart.
    rate, exact_rate = finite_represented_real(vf * pressure, "Emission held rate")
    if exact_rate <= 0:
        return abstain("nonpositive_rate")
    exact_reference = Fraction.from_float(reference)
    exact_current = Fraction.from_float(current)
    delay = (exact_reference - exact_current) / exact_rate
    duration = _exact_float(delay)
    end = _exact_float(exact_origin + delay)
    if duration is None or end is None:
        return abstain("unrepresentable_time")
    if current + duration * rate != reference:
        return abstain("unrepresentable_endpoint")

    transaction = GraphTransactionSnapshot(graph)
    try:
        inputs = _return_inputs(graph, nodes)
        compute_Si(graph, inplace=True, n_jobs=n_jobs)
        if not reading._proof_fields_are_intact() or not proof_stamps_are_identical(
            inputs, _return_inputs(graph, nodes)
        ):
            raise RuntimeError("Reception return source is stale after Si refresh")
        # In the double-rounding boundary case, a rounded AL endpoint can lie
        # below the ceiling even though the held line has already reached it.
        # Ordinary strict AL preconditions own both endpoints in all other cases.
        ceiling, exact_ceiling = finite_represented_real(
            graph.graph.get("EPI_LATENT_MAX", EPI_LATENT_MAX), "EPI_LATENT_MAX"
        )
        for member in nodes:
            capacity, gradient, _, epi = _node_state(graph.nodes[member])
            slope, exact_slope = finite_represented_real(
                capacity * gradient, "Emission held rate"
            )
            projected = Fraction.from_float(epi) + delay * exact_slope
            if projected >= exact_ceiling and epi + duration * slope < ceiling:
                raise TNFRValueError(
                    "AL precondition failed: EPI reached its latent ceiling during return",
                    context={"epi": float(projected), "epi_threshold": ceiling},
                )
        continuation = None
        if recovery_action == "native":
            continuation = _execute_peer_reception_window(
                graph,
                policy,
                duration=duration,
                method=method,
                n_jobs=n_jobs,
                changed_form_receiver=node if receive_changed_resonance else _MISSING,
            )
            _require_completed_decisions(continuation, nodes)
            episode = continuation.window.source_result.episode_result
        else:
            episode = execute_emission_episode(
                graph, nodes, duration=duration, method=method, n_jobs=n_jobs
            )
        index = nodes.index(node)
        if (
            episode.nodes != nodes
            or episode.start_time != origin
            or episode.final_time != end
            or episode.exact_rates[index] != exact_rate
            or episode.exact_epi_before[index] != exact_current
            or episode.exact_epi_after[index] != exact_reference
        ):
            raise RuntimeError("Held AL did not produce the authenticated EN return")
        if recovery_action != "native":
            if (
                not episode._proof_fields_are_intact()
                or not reading._proof_fields_are_intact()
                or episode.targets != nodes
                or _node_state(graph.nodes[node])[3] != reference
                or graph.graph["_t"] != end
            ):
                raise RuntimeError("Reception recovery endpoint is stale")
            reception = (
                _read_at_recovery(graph, policy, reading, episode)
                if recovery_action == "receive"
                else None
            )
            return NativeReceptionReturnDispatch(
                first,
                None,
                "returned",
                node,
                reference,
                duration,
                recovery_episode=episode,
                recovery_reception=reception,
            )
        return NativeReceptionReturnDispatch(
            first, continuation, "returned", node, reference, duration
        )
    except BaseException as failure:
        transaction.restore_after_failure(graph, failure)
        raise
