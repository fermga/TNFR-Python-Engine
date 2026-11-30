"""Opt-in local decisions before and after a committed Dissonance stage."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from .._exact_time import (
    RealInput,
    exact_or_represented_real,
    finite_represented_real,
    require_exact_binary64,
)
from ..alias import get_attr
from ..config.parsing import parse_bool
from ..config.thresholds import EPI_LATENT_MAX
from ..constants import get_param
from ..constants.aliases import ALIAS_DNFR, ALIAS_EPI, ALIAS_THETA, ALIAS_VF
from ..types import Glyph, NodeId, TNFRGraph
from ..utils import angle_diff
from ._argument_validation import finite_node_real, finite_real
from ._dissonance_stage_kernel import DissonanceContribution
from ._epi_domain import require_real_scalar_epi
from ._oz_config import resolve_oz_strict_policy
from ._reception_compatibility import ReceptionCompatibilityPolicy, _policy_payload
from .dissonance import Dissonance
from .emission_episode import EmissionEpisodeResult, execute_emission_episode
from .emission_observation import observe_emission_episode
from .grammar_debt import read_grammar_state
from .network_stage import (
    GraphTransactionSnapshot,
    NetworkStageResult,
    _detached_stage_graph,
    _is_canonical_dissonance,
    _require_canonical_direct_operation,
    _unique_stage_targets,
    execute_dissonance_stage,
    execute_neighbor_stage,
)
from .reception_selection import (
    EligibleReceptionDispatch,
    execute_eligible_reception_stage,
    observe_reception_compatibility,
)
from .resonance import Resonance

if TYPE_CHECKING:
    from ..dynamics.native_operator_observation import (
        NativeOperatorDecision,
        NativeSelectorObservation,
    )
    from .native_positive_window import _NativeSourceBinding

__all__ = [
    "BatchArrivalDecision",
    "CompetingEmissionDissonanceFloorResult",
    "CompetingEmissionResonanceResult",
    "DissonanceArrivalDecision",
    "EmissionDissonanceFloorResult",
    "PressureRequestedDissonance",
    "ResonanceDissonanceDecision",
    "execute_batch_arrival_decision",
    "execute_competing_emission_to_dissonance_floor",
    "execute_competing_emission_with_resonance",
    "execute_dissonance_arrival_decision",
    "execute_emission_to_dissonance_floor",
    "execute_pressure_requested_dissonance",
    "execute_resonance_with_dissonance_decision",
]


@dataclass(frozen=True, slots=True)
class DissonanceArrivalDecision:
    """Source choice, committed arrival and the receiver's subsequent choice."""

    source_proposal: str
    source_stage: NetworkStageResult | None = None
    arrival: DissonanceContribution | None = None
    receiver_proposal: str | None = None
    receiver_applied: str | None = None


def _measured_default_proposal(
    graph: Any, node: Any, *, details: dict[str, Any] | None = None
) -> str:
    from ..dynamics.selectors import DefaultGlyphSelector
    from ..metrics.sense_index import compute_Si

    # Population Si and selector normalization belong to this one decision cut.
    snapshot = _detached_stage_graph(graph)
    compute_Si(snapshot, inplace=True, n_jobs=1)
    selector = DefaultGlyphSelector()
    selector.prepare(snapshot, (node,))
    if details is None:
        return selector.select(snapshot, node)
    return selector.select(snapshot, node, _selection_details=details)


@dataclass(frozen=True, slots=True)
class BatchArrivalDecision:
    """Fresh deliveries in the completed batch and its single optional response."""

    contributions: tuple[DissonanceContribution, ...]
    receiver: Any = None
    receiver_proposal: str | None = None
    receiver_applied: str | None = None
    receiver_selection: NativeSelectorObservation | None = None


def execute_batch_arrival_decision(
    graph: Any,
    *,
    propagate_to_network: bool = True,
    decision_trace: list[NativeOperatorDecision] | None = None,
) -> BatchArrivalDecision:
    """Supply one native batch and let its fresh deliveries offer a local action.

    Population Si is refreshed for the batch. Each admitted OZ uses the
    exact singleton frequency-weighted stage in its own dispatch slot.
    Only after successful completion (including selector cleanup) can one
    distinct recipient open a decision, even if several sources delivered
    to it. Zero or multiple recipients end the call without a local decision.
    The recipient uses a detached, freshly measured population and its live
    grammar and preconditions. Only NAV and RA execute. Other proposals are
    reported as abstentions. No extra batch, lag increment or clock step is
    supplied. The optional trace observes the first batch.

    Batch failures preserve native prefix semantics and cannot offer a
    response. Local dispatch failures restore the completed batch endpoint.
    The returned observations and stored inboxes cannot start another
    decision. The caller owns the graph exclusively and all observers must
    preserve its state, configuration and operator bindings.
    """
    return _execute_batch_arrival_decision(
        graph, propagate_to_network=propagate_to_network, decision_trace=decision_trace
    )


def _execute_batch_arrival_decision(
    graph: Any,
    *,
    propagate_to_network: bool = True,
    decision_trace: list[NativeOperatorDecision] | None = None,
    leaf_resonance_changes: dict[Any, bool] | None = None,
) -> BatchArrivalDecision:
    """Bind an optional producer-owned per-leaf register inside the ordinary batch."""
    from ..dynamics import selectors
    from ..dynamics.native_operator_observation import NativeSelectorObservation
    from ..metrics.sense_index import compute_Si
    from .native_positive_window import _NativeSourceBinding
    from .waiting_emission import _require_default_selector

    if type(propagate_to_network) is not bool:
        raise TypeError("propagate_to_network must be a bool")
    selectors._validate_decision_trace(decision_trace)
    _require_strict_dissonance(graph)
    _require_default_selector(graph, "Batch arrival decision")
    operator = Dissonance()
    if not _is_canonical_dissonance(operator):
        raise ValueError("Batch arrival decision requires canonical Dissonance")
    history = graph.graph["history"]
    guard = _NativeSourceBinding(graph, history)
    guard.leaf_resonance_changes = leaf_resonance_changes
    guard.require_bindings()
    selectors._preflight_glyph_batch(graph, history)
    contributions: list[DissonanceContribution] = []

    def dispatch_dissonance(live: TNFRGraph, node: NodeId, window: int) -> None:
        _require_strict_dissonance(live)
        stage = execute_dissonance_stage(
            live,
            operator,
            (node,),
            window=window,
            propagate_to_network=propagate_to_network,
            propagation_mode="frequency_weighted",
            validate_preconditions=True,
            require_exact_operator=True,
            capture_contributions=True,
        )
        contributions.extend(stage.dissonance_contributions)

    guard.dissonance_dispatch = dispatch_dissonance
    compute_Si(graph, inplace=True, n_jobs=1)
    selectors._apply_native_operator_batch(
        graph, history, decision_trace=decision_trace, _source_guard=guard
    )
    fresh = tuple(contributions)
    recipients = {contribution.neighbor for contribution in fresh}
    if len(recipients) != 1:
        return BatchArrivalDecision(fresh)
    (receiver,) = recipients
    details: dict[str, Any] = {}
    proposal = _measured_default_proposal(graph, receiver, details=details)
    selection = NativeSelectorObservation(**details, selected=proposal)
    applied = None
    if proposal in ("NAV", "RA"):
        _apply_arrival_receiver(graph, receiver, proposal, guard=guard)
        applied = proposal
    return BatchArrivalDecision(fresh, receiver, proposal, applied, selection)


def _apply_arrival_receiver(
    graph: Any,
    receiver: Any,
    proposal: str,
    *,
    guard: _NativeSourceBinding | None = None,
) -> None:
    """Commit an admitted direct local action at the post-source cut."""
    from ..dynamics._operator_form_history import (
        capture_native_form_history,
        finish_native_form_history,
    )
    from . import apply_glyph
    from .grammar_application import enforce_canonical_grammar
    from .preconditions import validate_resonance, validate_transition

    transaction = GraphTransactionSnapshot(graph)
    try:
        _require_strict_dissonance(graph)
        validate = {"NAV": validate_transition, "RA": validate_resonance}[proposal]
        validate(graph, receiver)
        if enforce_canonical_grammar(graph, receiver, proposal) != proposal:
            raise ValueError(
                f"Dissonance arrival requires exact receiver {proposal} admission"
            )
        _require_canonical_direct_operation(Glyph(proposal))
        if guard is not None:
            guard.require_bindings()
        before = capture_native_form_history(graph.nodes[receiver], proposal)
        apply_glyph(graph, receiver, proposal)
        finish_native_form_history(graph.nodes[receiver], before)
        if guard is not None:
            guard.require_bindings()
    except BaseException as failure:
        transaction.restore_after_failure(graph, failure)
        raise


def execute_dissonance_arrival_decision(
    graph: Any, source: Any, receiver: Any, *, propagate_to_network: bool = True
) -> DissonanceArrivalDecision:
    """Open one source OZ decision and, on a fresh arrival, one local NAV decision.

    The caller supplies distinct members and owns the graph exclusively.
    Observers preserve the graph and the operator registry during execution.
    Both decisions use the built-in default selector with fresh population Si on
    their respective cuts. Only a source OZ opens the exact singleton stage.
    With propagation enabled the stage uses frequency weighting. Only this
    commit's positive increment addressed to the named receiver opens its
    decision. Other proposals are reported as abstentions. No peer batch,
    clock or lag advances. The returned record is passive.

    The source stage and direct receiver glyph have separate transactions.
    Receiver rejection or failure preserves the committed source stage.
    """
    if type(propagate_to_network) is not bool:
        raise TypeError("propagate_to_network must be a bool")
    if source == receiver or source not in graph or receiver not in graph:
        raise ValueError("Dissonance arrival requires two distinct graph members")
    _require_strict_dissonance(graph)
    source_proposal = _measured_default_proposal(graph, source)
    if source_proposal != "OZ":
        return DissonanceArrivalDecision(source_proposal)

    stage = execute_dissonance_stage(
        graph,
        Dissonance(),
        (source,),
        propagate_to_network=propagate_to_network,
        propagation_mode="frequency_weighted",
        validate_preconditions=True,
        require_exact_operator=True,
        capture_contributions=True,
    )
    arrival = next(
        (
            item
            for item in stage.dissonance_contributions
            if item.source == source and item.neighbor == receiver
        ),
        None,
    )
    if arrival is None:
        return DissonanceArrivalDecision(source_proposal, stage)
    receiver_proposal = _measured_default_proposal(graph, receiver)
    if receiver_proposal != "NAV":
        return DissonanceArrivalDecision(
            source_proposal, stage, arrival, receiver_proposal
        )

    _apply_arrival_receiver(graph, receiver, "NAV")
    return DissonanceArrivalDecision(
        source_proposal, stage, arrival, receiver_proposal, "NAV"
    )


@dataclass(frozen=True, slots=True)
class EmissionDissonanceFloorResult:
    """One held AL and the optional decision at its source's first floor hit."""

    episode: EmissionEpisodeResult
    exact_floor: Fraction
    exact_crossing_delay: Fraction
    decision: DissonanceArrivalDecision | None


@dataclass(frozen=True, slots=True)
class CompetingEmissionDissonanceFloorResult:
    """Both predicted delays in episode target order and the actual first offer."""

    episode: EmissionEpisodeResult
    exact_floor: Fraction
    exact_crossing_delays: tuple[Fraction, Fraction]
    source: Any | None
    decision: DissonanceArrivalDecision | None


@dataclass(frozen=True, slots=True)
class CompetingEmissionResonanceResult:
    """The first crossing, its source RA and any subsequent completed AL or EN."""

    crossing: CompetingEmissionDissonanceFloorResult
    resonance: NetworkStageResult | None
    continuation: EmissionEpisodeResult | None = None
    reception: EligibleReceptionDispatch | None = None


@dataclass(frozen=True, slots=True)
class _FloorCandidate:
    node: Any
    initial: Fraction
    rate: Fraction
    delay: Fraction


def execute_emission_to_dissonance_floor(
    graph: Any, source: Any, receiver: Any, *, horizon: RealInput
) -> EmissionDissonanceFloorResult:
    """Stop a held AL at the first upward source OZ floor hit or the horizon.

    Both named nodes participate in one serial Euler Emission episode on a
    hard EPI chart. Its bounds contain the entire admitted affine segment.
    Other nodes must have zero held form rate. The source starts strictly below the
    configured signed OZ floor. Rational horizons retain their exact bound.
    A hit at the horizon opens one decision; a stop strictly before the
    crossing only completes AL. The elapsed duration, clock endpoint and
    source form must be exactly realizable on the binary64 path. The
    reported delay extrapolates the held line when the horizon ends first.

    The caller supplies the initial AL and exclusive graph ownership. The
    verified AL, strict source OZ and local receiver NAV commit separately.
    Reading the result does not open a new decision.
    """
    targets = (source, receiver)
    floor, limit = _admit_floor_comparison(graph, targets, horizon)
    row = _read_floor_candidate(graph, source, floor)
    episode = _complete_floor_episode(
        graph, targets, floor, (row,), min(row.delay, limit)
    )
    decision = None
    if row.delay <= limit:
        decision = execute_dissonance_arrival_decision(graph, source, receiver)
    return EmissionDissonanceFloorResult(episode, floor, row.delay, decision)


def execute_competing_emission_to_dissonance_floor(
    graph: Any, node_a: Any, node_b: Any, *, horizon: RealInput
) -> CompetingEmissionDissonanceFloorResult:
    """Offer a decision to the unique first of two emitting nodes to reach the OZ floor.

    Both nodes start strictly below the common signed floor with positive
    held rates. Equal first-hit delays are rejected before any AL, including
    when the horizon precedes the tie. Exact delays follow the supplied AL
    target order. The other participant can respond to a fresh OZ arrival.
    If the horizon is strictly earlier, AL completes without a source offer.
    The two candidate forms, duration and absolute stop must be realizable
    exactly on the same hard-chart episode. The caller owns the graph during
    the call. AL, source OZ and receiver NAV have separate commit boundaries.
    """
    targets = (node_a, node_b)
    floor, limit = _admit_floor_comparison(graph, targets, horizon)
    a, b = _competing_floor_candidates(graph, targets, floor)
    first, other = (a, b) if a.delay < b.delay else (b, a)
    episode = _complete_floor_episode(
        graph, targets, floor, (a, b), min(first.delay, limit)
    )
    source = None
    decision = None
    if first.delay <= limit:
        source = first.node
        decision = execute_dissonance_arrival_decision(graph, source, other.node)
    return CompetingEmissionDissonanceFloorResult(
        episode, floor, (a.delay, b.delay), source, decision
    )


def execute_competing_emission_with_resonance(
    graph: Any,
    node_a: Any,
    node_b: Any,
    *,
    horizon: RealInput,
    resume_on_reset: bool = False,
    reset_reception_policy: ReceptionCompatibilityPolicy | None = None,
) -> CompetingEmissionResonanceResult:
    """Execute RA when the unique first AL crossing selects it at the source.

    The caller supplies the initial AL row owners and horizon, owns the graph
    throughout, and uses observers that preserve its state. The crossing
    supplies the only source decision and retains its OZ/NAV behavior. A
    selected RA runs once on the winner using its phase-compatible neighbors.

    With resume_on_reset, a strict return of the winner's signed form below
    the crossed floor opens one fresh AL admission for the same row owners.
    The episode consumes the remainder of the original horizon in one serial
    Euler step. Its duration and absolute endpoint must be exactly representable.
    At zero remaining time the path ends at RA. The second episode supplies
    no further threshold decision or native visit.

    With reset_reception_policy, the fresh reset instead opens one strict
    EN at the crossing clock, including a hit at the horizon. Exactly one
    distinct outgoing neighbor must select the winner as an incoming EN
    source and it must select the winner alone. Otherwise the offer expires.
    Source compatibility identifies the address before EN checks the
    receiver's pressure and grammar. Each stage commits separately.
    """
    if type(resume_on_reset) is not bool:
        raise TypeError("resume_on_reset must be a bool")
    if reset_reception_policy is not None:
        _policy_payload(reset_reception_policy)
        if resume_on_reset:
            raise ValueError("Choose only one Resonance reset response")
    limit = exact_or_represented_real(horizon, "Emission crossing horizon")
    crossing = execute_competing_emission_to_dissonance_floor(
        graph, node_a, node_b, horizon=limit
    )
    resonance = None
    continuation = None
    reception = None
    if (
        crossing.decision is not None
        and crossing.decision.source_proposal == Glyph.RA.value
    ):
        resonance = execute_neighbor_stage(
            graph,
            Resonance(),
            (crossing.source,),
            require_exact_operator=True,
            validate_preconditions=True,
        )
        if (resume_on_reset or reset_reception_policy is not None) and (
            _winner_returned_below_floor(graph, crossing)
        ):
            if reset_reception_policy is not None:
                reception = _receive_from_reset_winner(
                    graph, crossing.source, reset_reception_policy
                )
            else:
                continuation = _resume_on_resonance_reset(graph, crossing, limit)
    return CompetingEmissionResonanceResult(
        crossing, resonance, continuation, reception
    )


def _winner_returned_below_floor(
    graph: Any, crossing: CompetingEmissionDissonanceFloorResult
) -> bool:
    """Read the signed winner immediately after this call's committed RA."""
    data = graph.nodes[crossing.source]
    form = require_real_scalar_epi(
        get_attr(data, ALIAS_EPI, None, strict=True, conv=lambda value: value),
        operator="Resonance",
        label="returned form",
    )
    if form >= crossing.exact_floor:
        return False
    if graph.graph.get("_t") != crossing.episode.flow_result.schedule.exact_end_time:
        raise RuntimeError("Resonance reset lost the first crossing clock")
    return True


def _receive_from_reset_winner(
    graph: Any, donor: Any, policy: ReceptionCompatibilityPolicy
) -> EligibleReceptionDispatch | None:
    """Address one peer by its actual incoming EN policy at this RA boundary."""
    candidates = []
    # On a directed graph neighbors(donor) are successors. Each successor's
    # own EN source selector inspects its predecessors, including co-sources.
    for peer in graph.neighbors(donor):
        if peer != donor:
            decision = observe_reception_compatibility(graph, peer, policy)
            if donor in decision.selected_sources:
                candidates.append(decision)
    if len(candidates) != 1 or candidates[0].selected_sources != (donor,):
        return None
    return execute_eligible_reception_stage(
        graph,
        candidates[0].node,
        policy,
        execution_kwargs={"validate_preconditions": True, "track_sources": False},
    )


def _resume_on_resonance_reset(
    graph: Any, crossing: CompetingEmissionDissonanceFloorResult, limit: Fraction
) -> EmissionEpisodeResult | None:
    episode = crossing.episode
    schedule = episode.flow_result.schedule
    end = schedule.exact_start_time + limit
    remaining = end - schedule.exact_end_time
    if remaining == 0:
        return None
    duration = require_exact_binary64(remaining, "Emission continuation duration")
    require_exact_binary64(end, "Emission continuation clock endpoint")
    return execute_emission_episode(
        graph, episode.targets, duration=duration, method="euler", n_jobs=1
    )


def _admit_floor_comparison(
    graph: Any, targets: tuple[Any, Any], horizon: RealInput
) -> tuple[Fraction, Fraction]:
    a, b = targets
    if a == b or a not in graph or b not in graph:
        raise ValueError("Emission crossing requires two distinct graph members")
    _require_strict_dissonance(graph)
    limit = exact_or_represented_real(horizon, "Emission crossing horizon")
    if limit <= 0:
        raise ValueError("Emission crossing horizon must be positive")
    floor = Fraction.from_float(resolve_oz_strict_policy(graph.graph).min_epi)
    return floor, limit


def _read_floor_candidate(graph: Any, node: Any, floor: Fraction) -> _FloorCandidate:
    from ..dynamics.integrators import _node_state

    capacity, pressure, _, form = _node_state(graph.nodes[node])
    _, exact_rate = finite_represented_real(capacity * pressure, "Emission held rate")
    initial = Fraction.from_float(form)
    if initial >= floor or exact_rate <= 0:
        raise ValueError(
            "Emission crossing requires a source below the OZ floor with a positive rate"
        )
    return _FloorCandidate(node, initial, exact_rate, (floor - initial) / exact_rate)


def _competing_floor_candidates(
    graph: Any, targets: tuple[Any, Any], floor: Fraction
) -> tuple[_FloorCandidate, _FloorCandidate]:
    a = _read_floor_candidate(graph, targets[0], floor)
    b = _read_floor_candidate(graph, targets[1], floor)
    if a.delay == b.delay:
        raise ValueError("Equal crossing delays give no unique first source")
    return a, b


def _complete_floor_episode(
    graph: Any,
    targets: tuple[Any, Any],
    floor: Fraction,
    candidates: tuple[_FloorCandidate, ...],
    elapsed: Fraction,
    *,
    allow_rounding_below_floor: bool = False,
) -> EmissionEpisodeResult:
    from ..dynamics.integrators import _integration_clip_policy, _node_state

    _, start = finite_represented_real(graph.graph.get("_t", 0.0), "Emission clock")
    duration = require_exact_binary64(elapsed, "Emission crossing duration")
    end = require_exact_binary64(start + elapsed, "Emission crossing clock endpoint")
    endpoints = {}
    for row in candidates:
        ideal = row.initial + row.rate * elapsed
        represented = float(row.initial) + float(row.rate) * duration
        if allow_rounding_below_floor and ideal < floor:
            # Both the increasing affine row and its Euler endpoint must
            # stay strictly on the pre-crossing side of the event surface.
            if represented >= floor:
                raise ValueError("Rounded pre-crossing endpoint reached the floor")
        elif represented != ideal:
            raise ValueError(
                "Emission crossing source endpoint must be exactly representable"
            )
        endpoints[row.node] = Fraction.from_float(represented)

    _, latent_ceiling = finite_represented_real(
        graph.graph.get("EPI_LATENT_MAX", EPI_LATENT_MAX), "EPI_LATENT_MAX"
    )
    _, chart_max, clip_mode, _ = _integration_clip_policy(graph)
    if clip_mode != "hard":
        raise ValueError("Emission crossing requires a hard EPI chart")
    transaction = GraphTransactionSnapshot(graph)
    try:
        episode = execute_emission_episode(
            graph, targets, duration=duration, method="euler", n_jobs=1
        )
        reading = observe_emission_episode(episode)
        if (
            reading.nodes != tuple(graph)
            or reading.targets != targets
            or reading.exact_start_time != start
            or reading.exact_duration != elapsed
            or reading.exact_end_time != start + elapsed
            or graph.graph.get("_t") != end
            or resolve_oz_strict_policy(graph.graph).min_epi != floor
        ):
            raise RuntimeError("Emission crossing lost its admitted source endpoint")
        # Both rows increase from admitted starts. Rounding can conceal an
        # exit from the closed EPI chart or contact with AL's strict ceiling.
        for node in targets:
            i = reading.nodes.index(node)
            exact_form = (
                episode.exact_epi_before[i] + reading.exact_held_rates[i] * elapsed
            )
            if exact_form > chart_max:
                raise ValueError("Emission crossing exceeded the upper EPI chart bound")
            if exact_form >= latent_ceiling:
                raise ValueError(
                    "Emission crossing reached the strict AL latent ceiling"
                )
        for row in candidates:
            i = reading.nodes.index(row.node)
            if (
                reading.exact_held_rates[i] != row.rate
                or episode.exact_epi_before[i] != row.initial
                or episode.exact_epi_after[i] != endpoints[row.node]
                or _node_state(graph.nodes[row.node])[3] != endpoints[row.node]
            ):
                raise RuntimeError(
                    "Emission crossing lost its admitted source endpoint"
                )
    except BaseException as failure:
        transaction.restore_after_failure(graph, failure)
        raise

    return episode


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
    graph: Any, targets: Sequence[Any], request_below: float, *, enrolled: bool = False
) -> tuple[tuple[Any, Any], float, Any]:
    from ..dynamics.propagation import _coupling_weight
    from .pressure_crossing import _POLICY

    if _POLICY in graph.graph and not enrolled:
        raise ValueError("an installed crossing policy already owns the RA decision")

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
    _require_strict_dissonance(snapshot)
    return (a, b), cut, snapshot


def _require_strict_dissonance(graph: Any) -> None:
    canon = get_param(graph, "GRAMMAR_CANON")
    if not isinstance(canon, Mapping):
        raise TypeError("GRAMMAR_CANON must be a mapping")
    if (
        not parse_bool(canon.get("enabled", False))
        or graph.graph.get("GRAMMAR_REJECTION_MODE") != "raise"
        or graph.graph.get("VALIDATE_OPERATOR_PRECONDITIONS") is not True
    ):
        raise ValueError(
            "Dissonance request requires strict preconditions and enabled grammar in raise mode"
        )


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
