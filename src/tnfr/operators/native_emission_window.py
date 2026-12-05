"""An actual Emission episode, native selection and optional growth response.

The supplied orchestration is explicit. Its source commits before the separate
response transaction; no detached report can activate the shared Mutation gate.
"""

from __future__ import annotations

from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from ..types import HistoryState, NodeId, TNFRGraph

if TYPE_CHECKING:
    from ..dynamics.native_epi_source import NativeEPIBatchObservation
    from ..dynamics.native_operator_observation import NativeOperatorDecision
    from .operator_growth import OperatorEPIGrowthObservation
    from .event_timing import OperatorEventSchedule

from .._exact_time import finite_represented_real, represented_fraction
from ..alias import _node_scalar_epi
from ..constants.canonical import ZHIR_THRESHOLD_XI_CANONICAL
from ..dynamics._mutation_occurrence import (
    CONSUME_POLICY,
    MutationOccurrenceAdmission,
    admit_native_mutation_occurrence,
    native_mutation_occurrence_policy,
)
from ..utils._structural_signature import (
    proof_stamps_are_identical,
    structural_proof_signature,
)
from ._argument_validation import validate_common_execution_arguments
from ._mutation_gate import _read_mutation_capacity, mutation_trigger_certificate
from ._reception_compatibility import (
    ReceptionCompatibilityDecision,
    ReceptionCompatibilityPolicy,
    reception_compatibility_matches_graph,
)
from .emission_episode import (
    EmissionEpisodeResult,
    _admit_emission_episode,
    execute_emission_episode,
)
from .emission_observation import (
    EMISSION_INTERIOR,
    SOLVER_DIAGNOSTIC,
    EmissionEpisodeObservation,
    _execute_emission_for_selection,
    _observation_values,
    _require_episode_parametric_selector,
    _selector_acceleration_source,
    observe_emission_episode,
)
from .native_positive_window import (
    _MISSING,
    NativePositiveWindowDispatch,
    NativePositiveWindowGrowth,
    NativePositiveWindowSource,
    _admit_native_batch_domain,
    _observe_native_window_accounting,
)
from .network_stage import GraphTransactionSnapshot
from .operator_growth_mutation import (
    _execute_growth_stage,
    _prepare_growth_request,
    _select_growth_candidates,
    _watermarks,
)
from .reception_selection import (
    EligibleReceptionDispatch,
    execute_eligible_reception_stage,
    observe_reception_compatibility,
)

__all__ = (
    "NativeEmissionWindowSource",
    "NativeEmissionWindowGrowth",
    "NativeEmissionWindowDispatch",
    "execute_native_emission_window",
    "NativeResonanceReceptionDispatch",
    "execute_native_emission_with_reception_crossing",
)


@dataclass(frozen=True, slots=True)
class NativeEmissionWindowSource(NativePositiveWindowSource):
    """Separate actual episode/native records, with no activation constructor."""

    episode_result: EmissionEpisodeResult
    selector_acceleration_source: str = SOLVER_DIAGNOSTIC
    selector_observation: EmissionEpisodeObservation | None = None


@dataclass(frozen=True, slots=True)
class NativeEmissionWindowGrowth(NativePositiveWindowGrowth):
    """Exact endpoint accounting including the actual nonzero Emission flow."""

    source: str = field(default="native_emission_window_net_growth", init=False)


@dataclass(frozen=True, slots=True)
class NativeEmissionWindowDispatch(NativePositiveWindowDispatch):
    """Produced source and its optional phase-only response."""

    source_result: NativeEmissionWindowSource
    growth: NativeEmissionWindowGrowth


def _require_consumption_policy(graph: Any) -> None:
    if native_mutation_occurrence_policy(graph.graph) != CONSUME_POLICY:
        raise ValueError("native Emission window requires consume_timestamped_interval")


def _observe_native_emission_window(
    result: NativeEmissionWindowSource,
) -> NativeEmissionWindowGrowth:
    if type(result) is not NativeEmissionWindowSource:
        raise TypeError("native Emission growth requires its exact produced source")
    episode = result.episode_result
    if (
        type(episode) is not EmissionEpisodeResult
        or not episode._proof_fields_are_intact()
        or result.flow_result is not episode.flow_result
        or result.initial.exact_epi != episode.exact_epi_before
        or result.flow_endpoint.exact_epi != episode.exact_epi_after
    ):
        raise ValueError("native Emission source lost its actual episode binding")
    mode = _selector_acceleration_source(result.selector_acceleration_source)
    if mode == EMISSION_INTERIOR:
        if type(
            result.selector_observation
        ) is not EmissionEpisodeObservation or not proof_stamps_are_identical(
            structural_proof_signature(
                _observation_values(result.selector_observation)
            ),
            structural_proof_signature(
                _observation_values(observe_emission_episode(episode))
            ),
        ):
            raise ValueError(
                "native Emission source lost its typed selector observation"
            )
    elif result.selector_observation is not None:
        raise ValueError(
            "solver diagnostic selection cannot claim typed episode consumption"
        )
    return _observe_native_window_accounting(
        result,
        NativeEmissionWindowSource,
        NativeEmissionWindowGrowth,
        require_zero_flow=False,
    )


def _matching_physical_interval(
    graph: TNFRGraph,
    node: NodeId,
    observation: NativePositiveWindowGrowth | OperatorEPIGrowthObservation,
) -> MutationOccurrenceAdmission | None:
    """Return only the existing own certificate for this exact source window.

    Neither a derivative estimate nor a source report creates physical samples.
    Missing or invalidated temporal evidence has no native receipt to mirror.
    """
    _require_consumption_policy(graph)
    certificate = mutation_trigger_certificate(graph.nodes[node], graph.graph)
    admission = admit_native_mutation_occurrence(
        graph.nodes[node], certificate, CONSUME_POLICY
    )
    if (
        admission.interval is None
        or certificate.current_endpoint_matches_state is not True
        or represented_fraction(admission.interval[1], "physical interval start")
        != observation.exact_start_time
        or represented_fraction(admission.interval[2], "physical interval end")
        != observation.exact_end_time
    ):
        return None
    return admission


def _produce_native_emission_window(
    graph: TNFRGraph,
    schedule: OperatorEventSchedule,
    emission_targets: tuple[NodeId, ...],
    history: HistoryState,
    *,
    method: str | None = None,
    n_jobs: int | None = None,
    episode_window: int | None = None,
    selector_acceleration_source: str = SOLVER_DIAGNOSTIC,
    reception_crossing: _PeerReceptionCrossing | None = None,
) -> NativeEmissionWindowSource:
    """Re-admit this source's entire domain before inserting history or flowing."""
    from ..dynamics import selectors
    from ..dynamics.native_epi_source import _capture_endpoint
    from .event_runtime import _require_runtime_clock

    guard = _admit_native_batch_domain(
        graph, schedule, history, method=method, n_jobs=n_jobs
    )
    guard.reception_crossing = reception_crossing
    mode = _selector_acceleration_source(selector_acceleration_source)
    if mode == EMISSION_INTERIOR:
        _require_episode_parametric_selector(graph)
    _require_consumption_policy(graph)
    _require_runtime_clock(graph, schedule.start_time, boundary="emission_window.start")
    duration = finite_represented_real(
        schedule.exact_total_flow_duration, "episode duration"
    )[0]
    _admit_emission_episode(
        graph,
        emission_targets,
        duration=duration,
        method=method,
        n_jobs=n_jobs,
        window=episode_window,
    )
    with ExitStack() as lifetime:
        retained: list[object] = []
        initial = _capture_endpoint(graph, retained)
        selection_context = None
        if mode == EMISSION_INTERIOR:
            selection_context = lifetime.enter_context(
                _execute_emission_for_selection(
                    graph,
                    emission_targets,
                    duration=duration,
                    method=method,
                    n_jobs=n_jobs,
                    window=episode_window,
                    _history=history,
                )
            )
            episode = selection_context.result
            guard.history_bound = True
        else:
            episode_transaction = GraphTransactionSnapshot(graph)
            try:
                if not guard.history_bound:
                    graph.graph["history"] = history
                    guard.history_bound = True
                episode = execute_emission_episode(
                    graph,
                    emission_targets,
                    duration=duration,
                    method=method,
                    n_jobs=n_jobs,
                    window=episode_window,
                )
            except BaseException as failure:
                episode_transaction.restore_after_failure(graph, failure)
                raise
        guard.require_bindings()
        _require_consumption_policy(graph)
        flow_endpoint = _capture_endpoint(graph, retained)
        decisions: list[NativeOperatorDecision] = []
        captures: list[NativeEPIBatchObservation] = []
        selectors._apply_native_operator_batch(
            graph,
            history,
            decision_trace=decisions,
            epi_trace=captures,
            _source_guard=guard,
            _episode_selection_context=selection_context,
        )
        guard.require_bindings()
        _require_consumption_policy(graph)
        if len(captures) != 1:
            raise ValueError(
                "native Emission source requires exactly one captured batch"
            )
        result = NativeEmissionWindowSource(
            episode.flow_result,
            captures[0],
            tuple(decisions),
            initial,
            flow_endpoint,
            episode,
            mode,
            None if selection_context is None else selection_context.observation,
        )
        _observe_native_emission_window(result)
        return result


def execute_native_emission_window(
    graph: Any,
    emission_targets: tuple[Any, ...],
    *,
    duration: Any,
    candidates: tuple[Any, ...] | None = None,
    method: str | None = None,
    n_jobs: int | None = None,
    episode_window: int | None = None,
    mutation_kwargs: Any = None,
    selector_acceleration_source: str = SOLVER_DIAGNOSTIC,
) -> NativeEmissionWindowDispatch:
    """Execute a real AL episode, native batch and selected canonical response.

    The episode is atomic; later native errors retain its completed source and
    actual sequential prefix. Selection/response failure rolls back only the
    response. Successful native Mutation wins over a supplementary response.
    Matching real physical evidence is consumed on either successful route.
    """
    return _run_native_emission_window(
        graph,
        emission_targets,
        duration=duration,
        candidates=candidates,
        method=method,
        n_jobs=n_jobs,
        episode_window=episode_window,
        mutation_kwargs=mutation_kwargs,
        selector_acceleration_source=selector_acceleration_source,
    )


def _run_native_emission_window(
    graph: Any,
    emission_targets: tuple[Any, ...],
    *,
    duration: Any,
    candidates: tuple[Any, ...] | None = None,
    method: str | None = None,
    n_jobs: int | None = None,
    episode_window: int | None = None,
    mutation_kwargs: Any = None,
    selector_acceleration_source: str = SOLVER_DIAGNOSTIC,
    reception_crossing: _PeerReceptionCrossing | None = None,
) -> NativeEmissionWindowDispatch:
    from ._operator_growth_trigger import _native_emission_window_source_context

    request = GraphTransactionSnapshot(graph)
    try:
        mode = _selector_acceleration_source(selector_acceleration_source)
        if mode == EMISSION_INTERIOR:
            _require_episode_parametric_selector(graph)
        admitted = _admit_emission_episode(
            graph,
            emission_targets,
            duration=duration,
            method=method,
            n_jobs=n_jobs,
            window=episode_window,
        )
        schedule = admitted[0]
        candidates = tuple(graph.nodes) if candidates is None else candidates
        operator, options, before = _prepare_growth_request(
            graph,
            schedule,
            candidates,
            mutation_kwargs,
            request,
        )
        validate_common_execution_arguments(
            graph.graph, options, operator=operator.name
        )
        for node in candidates:
            _read_mutation_capacity(graph.nodes[node], graph.graph)
        _, xi = finite_represented_real(
            graph.graph.get("ZHIR_THRESHOLD_XI", ZHIR_THRESHOLD_XI_CANONICAL),
            "ZHIR_THRESHOLD_XI",
        )
        if xi < 0:
            raise ValueError("ZHIR_THRESHOLD_XI must be nonnegative")
        history = graph.graph.get("history", _MISSING)
        if history is _MISSING:
            history = {}
        _admit_native_batch_domain(
            graph, schedule, history, method=method, n_jobs=n_jobs
        )
        _require_consumption_policy(graph)
    except BaseException as failure:
        request.restore_after_failure(graph, failure)
        raise

    with _native_emission_window_source_context(
        graph,
        schedule,
        emission_targets,
        candidates,
        history,
        method=method,
        n_jobs=n_jobs,
        episode_window=episode_window,
        selector_acceleration_source=mode,
        reception_crossing=reception_crossing,
    ) as source:
        response = GraphTransactionSnapshot(graph)
        try:
            if _watermarks(graph, candidates) != before:
                raise RuntimeError(
                    "Mutation consumption memory changed during native source"
                )
            mutated = tuple(
                item.node
                for item in source.result.native_batch.dispatches
                if item.returned and item.glyph == "ZHIR"
            )
            decisions = _select_growth_candidates(
                source,
                candidates,
                before,
                native_mutated=mutated,
            )
            selected = tuple(item.node for item in decisions if item.selected)
            stage = None
            if selected:
                stage = _execute_growth_stage(
                    graph,
                    source,
                    operator,
                    selected,
                    options,
                    tuple(
                        item.previous_consumed_end
                        for item in decisions
                        if item.selected
                    ),
                )
            else:
                source.validate_live_before_commit(graph)
            return NativeEmissionWindowDispatch(
                source.result,
                source.observation,
                candidates,
                decisions,
                selected,
                stage,
            )
        except BaseException as failure:
            response.restore_after_failure(graph, failure)
            raise


@dataclass(frozen=True, slots=True)
class NativeResonanceReceptionDispatch:
    """Completed window and optional peer EN. Reading this report is passive."""

    window: NativeEmissionWindowDispatch
    reason: str
    before: ReceptionCompatibilityDecision | None = None
    after: ReceptionCompatibilityDecision | None = None
    reception: EligibleReceptionDispatch | None = None


def _closed_unit_pair(graph: Any, label: str) -> tuple[Any, Any]:
    """Return the two members in the engine's actual visit order."""
    from ..dynamics.propagation import _coupling_weight

    pair = tuple(graph.nodes)
    if (
        len(pair) != 2
        or graph.is_directed()
        or graph.is_multigraph()
        or graph.number_of_edges() != 1
        or not graph.has_edge(*pair)
        or _coupling_weight(graph, *pair) != 1.0
    ):
        raise ValueError(f"{label} requires a simple undirected unit pair")
    return pair[0], pair[1]


class _PeerReceptionCrossing:
    """Call-local reads bracketing actual RA dispatch on a closed pair."""

    def __init__(
        self,
        graph: Any,
        policy: ReceptionCompatibilityPolicy,
        changed_form_receiver: Any,
    ) -> None:
        self.pair = _closed_unit_pair(graph, "Reception crossing")
        if graph.graph.get("VALIDATE_OPERATOR_PRECONDITIONS") is not True:
            raise ValueError(
                "Reception crossing requires strict operator preconditions"
            )
        self.policy = policy
        self.changed_form_receiver = changed_form_receiver
        self.pending_change: tuple[float, float] | None = None
        self.returns: list[
            tuple[ReceptionCompatibilityDecision, ReceptionCompatibilityDecision]
        ] = []
        # Admit the policy and both members' actual phase/capacity before AL.
        self._compatibility(graph, self.pair[0])

    def _compatibility(self, graph: Any, source: Any) -> ReceptionCompatibilityDecision:
        a, b = self.pair
        receiver = b if source == a else a
        decision = observe_reception_compatibility(graph, receiver, self.policy)
        if decision.candidates != (source,):
            raise RuntimeError("Reception crossing lost its sole incoming source")
        return decision

    def observe(
        self, graph: Any, source: Any
    ) -> tuple[ReceptionCompatibilityDecision, float | None]:
        before = self._compatibility(graph, source)
        form = None
        if (
            self.changed_form_receiver is not _MISSING
            and before.eligible
            and before.node == self.changed_form_receiver
        ):
            form = _node_scalar_epi(graph, source)
        return before, form

    def record_return(
        self,
        graph: Any,
        source: Any,
        entry: tuple[ReceptionCompatibilityDecision, float | None],
    ) -> None:
        before, form_before = entry
        after = self._compatibility(graph, source)
        if (before.target_phase, before.target_capacity) != (
            after.target_phase,
            after.target_capacity,
        ):
            raise RuntimeError("native RA changed its peer's phase or capacity")
        self.returns.append((before, after))
        if form_before is not None and after.eligible:
            form_after = _node_scalar_epi(graph, source)
            if form_after != form_before:
                self.pending_change = (form_before, form_after)

    def finish(
        self, graph: Any, window: NativeEmissionWindowDispatch
    ) -> NativeResonanceReceptionDispatch:
        source = window.source_result
        resonances = tuple(d for d in source.native_batch.dispatches if d.glyph == "RA")
        observed = tuple(before.candidates[0] for before, _ in self.returns)
        if observed != tuple(d.node for d in resonances):
            raise RuntimeError("Reception crossing lost an actual Resonance boundary")
        change, self.pending_change = self.pending_change, None
        if not self.returns:
            return NativeResonanceReceptionDispatch(window, "no_resonance")
        local_actions = {
            item.applied_glyph
            for item in source.native_decisions
            if item.selector_evaluated
            and item.requested_glyph == item.applied_glyph
            and item.status == "applied"
        }
        if len(self.returns) != 1 or local_actions != {"RA", "IL"}:
            return NativeResonanceReceptionDispatch(window, "competing_native_action")
        before, after = self.returns[0]
        if window.executed:
            return NativeResonanceReceptionDispatch(
                window, "supplementary_mutation", before, after
            )
        if not reception_compatibility_matches_graph(graph, after):
            raise RuntimeError("post-RA peer compatibility changed before Reception")
        if not after.eligible:
            return NativeResonanceReceptionDispatch(
                window, "not_compatible", before, after
            )
        reason = "newly_compatible"
        if before.eligible and change is None:
            return NativeResonanceReceptionDispatch(
                window, "already_compatible", before, after
            )
        if change is not None:
            (dispatch,) = resonances
            index = self.pair.index(dispatch.node)
            left, right = dispatch.before.exact_epi, dispatch.after.exact_epi
            if (
                not dispatch.returned
                or left is None
                or right is None
                or (left[index], right[index]) != change
                or _node_scalar_epi(graph, dispatch.node) != change[1]
            ):
                raise RuntimeError("Changed Resonance lost its source form")
            reason = "changed_resonance"

        from ..dynamics._operator_form_history import (
            capture_native_form_history,
            finish_native_form_history,
        )

        # Keep the completed source on every EN failure. The form-history
        # cleanup shares the EN commit so a changed form cannot revive a
        # pre-jump physical interval. Native waiting counters belong to batches.
        transaction = GraphTransactionSnapshot(graph)
        try:
            if graph.graph.get("VALIDATE_OPERATOR_PRECONDITIONS") is not True:
                raise RuntimeError("Reception crossing lost strict preconditions")
            node = after.node
            form_before = capture_native_form_history(graph.nodes[node], "EN")
            reception = execute_eligible_reception_stage(
                graph, node, self.policy, execution_kwargs={"track_sources": False}
            )
            if not reception.executed or reception.compatibility != after:
                raise RuntimeError("Reception did not consume the post-RA source")
            if change is not None:
                assert reception.stage_result is not None
                (reading,) = reception.stage_result.reception_observations
                if reading.neighbor_epi_values != (change[1],):
                    raise RuntimeError(
                        "Reception did not read the delivered Resonance form"
                    )
            finish_native_form_history(graph.nodes[node], form_before)
            return NativeResonanceReceptionDispatch(
                window, reason, before, after, reception
            )
        except BaseException as failure:
            transaction.restore_after_failure(graph, failure)
            raise


def execute_native_emission_with_reception_crossing(
    graph: Any,
    policy: ReceptionCompatibilityPolicy,
    *,
    duration: Any,
    method: str | None = None,
    n_jobs: int | None = None,
    episode_window: int | None = None,
) -> NativeResonanceReceptionDispatch:
    """Open one EN at a new compatibility crossing from locally selected RA.

    The caller supplies the episode, policy and exclusive use of its unit
    pair. The ordinary source authenticates the held AL and builtin native
    glyphs. Reads immediately around a returned RA identify the other member
    and its incoming source. Both native actions commit first. A different
    peer action from IL or a supplementary Mutation preempts the response.
    The EN has its own transaction. No prior event, counter value or returned
    report can open this crossing again. The stage retains native lag counts.
    """
    return _execute_peer_reception_window(
        graph,
        policy,
        duration=duration,
        method=method,
        n_jobs=n_jobs,
        episode_window=episode_window,
    )


def _execute_peer_reception_window(
    graph: Any,
    policy: ReceptionCompatibilityPolicy,
    *,
    duration: Any,
    method: str | None,
    n_jobs: int | None,
    episode_window: int | None = None,
    changed_form_receiver: Any = _MISSING,
) -> NativeResonanceReceptionDispatch:
    request = GraphTransactionSnapshot(graph)
    try:
        crossing = _PeerReceptionCrossing(graph, policy, changed_form_receiver)
    except BaseException as failure:
        request.restore_after_failure(graph, failure)
        raise
    window = _run_native_emission_window(
        graph,
        crossing.pair,
        duration=duration,
        method=method,
        n_jobs=n_jobs,
        episode_window=episode_window,
        selector_acceleration_source=EMISSION_INTERIOR,
        reception_crossing=crossing,
    )
    return crossing.finish(graph, window)
