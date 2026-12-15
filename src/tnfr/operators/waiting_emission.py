"""Emission waits on native pair visits and at a fresh local Resonance."""

from __future__ import annotations

from collections.abc import Iterator, MutableMapping
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from numbers import Integral
from typing import TYPE_CHECKING, Any

from .._exact_time import RealInput, finite_represented_real, require_exact_binary64
from ..alias import get_attr_str, set_attr
from ..config.thresholds import EPI_LATENT_MAX
from ..constants import get_param
from ..constants.aliases import ALIAS_SI, ALIAS_SOURCE_GLYPH
from ..dynamics.integrators import _node_state
from ..dynamics.native_operator_observation import NativeOperatorDecision
from ..metrics.sense_index import compute_Si
from ..types import Glyph
from ..utils._structural_signature import proof_stamps_are_identical
from ..validation.window import validate_window
from .dissonance_selection import (
    CompetingEmissionResonanceResult,
    _admit_floor_comparison,
    _competing_floor_candidates,
    _complete_floor_episode,
    execute_competing_emission_with_resonance,
)
from .emission_episode import (
    EmissionEpisodeResult,
    _episode_lifecycle_state,
    execute_emission_episode,
)
from .factor_contracts import resolve_runtime_operator_factors
from .grammar_debt import read_grammar_state
from .native_emission_window import _closed_unit_pair
from .native_positive_window import _NativeSourceBinding
from .network_stage import GraphTransactionSnapshot, _detached_stage_graph
from .preconditions.emission import validate_emission_strict

if TYPE_CHECKING:
    from ..dynamics.selectors import _GlyphBatchAdmission

__all__ = (
    "EmissionFloorVisitResult",
    "ResonanceLocalOpportunityResult",
    "ResonanceWaitingEmissionResult",
    "execute_emission_to_floor_visit",
    "execute_native_waiting_emission",
    "execute_resonance_local_opportunity",
    "execute_resonance_waiting_emission",
)


def _waiting_gain(graph: Any) -> float:
    factors = resolve_runtime_operator_factors(
        graph.graph.get("GLYPH_FACTORS"), Glyph.AL, graph.graph
    )
    return finite_represented_real(factors["AL_boost"], "AL_boost")[0]


def _same_counts(actual: MutableMapping[Any, int], expected: dict[Any, int]) -> bool:
    # A bool or float may compare equal to a valid count and fail the next visit.
    return actual.keys() == expected.keys() and all(
        type(actual[key]) is type(value) and actual[key] == value
        for key, value in expected.items()
    )


def execute_native_waiting_emission(
    graph: Any, *, method: str | None = None, n_jobs: int | None = 1
) -> EmissionEpisodeResult:
    """Offer one native visit on a closed unit pair in its stored order (B, A).

    B acts at the entry clock. If B returns and A is then admitted for a
    waiting-driven AL, derive its duration from the configured AL gain and
    live held rate. A completes one episode and consumes its wait atomically.
    A refusal at this boundary retains B's action and the visit increments.
    Requires exclusive graph access. The caller supplies the visit.
    """
    from ..dynamics.selectors import _apply_last_waiting_emission_batch

    if method is not None and type(method) is not str:
        raise TypeError("method must be a string or None")
    if n_jobs is not None and (
        isinstance(n_jobs, bool) or not isinstance(n_jobs, (int, Integral))
    ):
        raise TypeError("n_jobs must be an integer or None")
    peer, emitter = pair = _closed_unit_pair(graph, "Waiting Emission")
    peer_data, emitter_data = graph.nodes[peer], graph.nodes[emitter]
    start, exact_start = finite_represented_real(graph.graph.get("_t", 0.0), "clock")
    history = graph.graph.get("history", {})
    if not isinstance(history, dict):
        raise TypeError("Waiting Emission requires a graph history dictionary")

    def complete(
        peer_glyph: str,
        window: int,
        since_al: MutableMapping[Any, int],
        since_en: MutableMapping[Any, int],
        en_max: int,
    ) -> EmissionEpisodeResult:
        def require_bindings() -> None:
            live_peer, live_emitter = _closed_unit_pair(graph, "Waiting Emission")
            if (
                live_peer is not peer
                or live_emitter is not emitter
                or graph.nodes[peer] is not peer_data
                or graph.nodes[emitter] is not emitter_data
                or graph.graph.get("history") is not history
                or dict.get(history, "since_AL") is not since_al
                or dict.get(history, "since_EN") is not since_en
            ):
                raise RuntimeError("Waiting Emission lost its pair or waiting memory")

        require_bindings()
        old_counts_al, old_counts_en = dict(since_al), dict(since_en)
        transaction = GraphTransactionSnapshot(graph)
        try:
            if (
                finite_represented_real(graph.graph.get("_t", 0.0), "peer clock")[1]
                != exact_start
            ):
                raise RuntimeError("Waiting Emission peer changed the entry clock")
            peer_word = read_grammar_state(graph.nodes[peer])
            peer_lifecycle = _episode_lifecycle_state(graph, (peer,))
            vf, pressure, _, epi = _node_state(graph.nodes[emitter])
            rate = finite_represented_real(vf * pressure, "waiting AL rate")[1]
            gain = _waiting_gain(graph)
            if rate <= 0 or gain <= 0:
                raise ValueError("Waiting Emission requires a positive rate and gain")
            exact_gain = Fraction.from_float(gain)
            exact_duration = exact_gain / rate
            duration = require_exact_binary64(exact_duration, "waiting AL duration")
            end = require_exact_binary64(
                exact_start + exact_duration, "waiting AL endpoint"
            )
            ceiling = finite_represented_real(
                graph.graph.get("EPI_LATENT_MAX", EPI_LATENT_MAX), "EPI_LATENT_MAX"
            )[1]
            if Fraction.from_float(epi) + exact_gain >= ceiling:
                raise ValueError("Waiting AL requires latent state throughout the hold")

            result = execute_emission_episode(
                graph,
                (emitter,),
                duration=duration,
                method=method,
                n_jobs=n_jobs,
                window=window,
            )
            require_bindings()
            validate_emission_strict(graph, emitter)
            if (
                result.nodes != pair
                or result.targets != (emitter,)
                or result.start_time != start
                or result.final_time != end
                or graph.graph.get("_t") != end
                or result.exact_rates != (0, rate)
                or result.effective_boosts != (gain,)
                or _waiting_gain(graph) != gain
                or read_grammar_state(graph.nodes[peer]) != peer_word
                or not proof_stamps_are_identical(
                    peer_lifecycle, _episode_lifecycle_state(graph, (peer,))
                )
                or get_attr_str(peer_data, ALIAS_SOURCE_GLYPH) != peer_glyph
                or get_attr_str(emitter_data, ALIAS_SOURCE_GLYPH) != Glyph.AL.value
                or validate_window(get_param(graph, "EN_MAX_LAG")) != en_max
            ):
                raise RuntimeError(
                    f"Waiting AL lost the admitted completion after {peer_glyph}"
                )
            if not _same_counts(since_al, old_counts_al) or not _same_counts(
                since_en, old_counts_en
            ):
                raise RuntimeError(
                    "Waiting Emission lag memory changed during the episode"
                )
            since_al[emitter] = 0
            capped_en = min(old_counts_en[emitter], en_max)
            since_en[emitter] = capped_en
            require_bindings()
            if not _same_counts(
                since_al, {**old_counts_al, emitter: 0}
            ) or not _same_counts(since_en, {**old_counts_en, emitter: capped_en}):
                raise RuntimeError("Waiting Emission failed to commit its lag reset")
            return result
        except BaseException as failure:
            transaction.restore_after_failure(graph, failure)
            # The graph rollback restores nested history values. The native
            # batch also owns references to the original two mutable counters.
            for key, counts, saved in (
                ("since_AL", since_al, old_counts_al),
                ("since_EN", since_en, old_counts_en),
            ):
                counts.clear()
                counts.update(saved)
                dict.__setitem__(history, key, counts)
            raise

    return _apply_last_waiting_emission_batch(graph, history, pair, complete)


@dataclass(frozen=True, slots=True)
class ResonanceWaitingEmissionResult:
    """The crossing and any waiting AL completed on its last-member RA visit."""

    crossing: CompetingEmissionResonanceResult
    emission: EmissionEpisodeResult | None


def _require_default_selector(graph: Any, label: str) -> None:
    from ..dynamics import selectors

    configured = graph.graph.get("glyph_selector")
    if configured is None:
        configured = selectors.default_glyph_selector
    default_kind = next(
        kind
        for kind, _ in selectors._NATIVE_SOURCE_SELECTOR_BINDINGS
        if kind.__name__ == "DefaultGlyphSelector"
    )
    if configured is not default_kind and type(configured) is not default_kind:
        raise TypeError(f"{label} requires the default selector")


def execute_resonance_waiting_emission(
    graph: Any, *, horizon: RealInput
) -> ResonanceWaitingEmissionResult:
    """Offer one native waiting visit on a fresh RA by the pair's last member.

    The caller owns the graph exclusively and supplies the initial two-target
    Emission. The horizon bounds this first episode alone. The visit uses the
    pair's stored order and freshly measured Si for its default selector.
    Waiting, grammar and latent-state admission determine the last member's AL.
    A rejected waiting AL preserves the crossing, peer action and visit counts.
    The returned record is passive.
    """
    peer, emitter = _closed_unit_pair(graph, "Resonance waiting Emission")
    crossing = execute_competing_emission_with_resonance(
        graph, peer, emitter, horizon=horizon
    )
    if crossing.resonance is None or crossing.crossing.source is not emitter:
        return ResonanceWaitingEmissionResult(crossing, None)

    _require_default_selector(graph, "Resonance waiting Emission")
    _NativeSourceBinding(graph, graph.graph.get("history", {})).require_bindings()

    # Keep measurement caches on the copy and publish both live Si together.
    measurement = GraphTransactionSnapshot(graph)
    try:
        values = compute_Si(_detached_stage_graph(graph), inplace=False, n_jobs=1)
        for node in (peer, emitter):
            set_attr(graph.nodes[node], ALIAS_SI, values[node])
    except BaseException as failure:
        measurement.restore_after_failure(graph, failure)
        raise
    del measurement

    emission = execute_native_waiting_emission(graph, method="euler", n_jobs=1)
    return ResonanceWaitingEmissionResult(crossing, emission)


@dataclass(frozen=True, slots=True)
class ResonanceLocalOpportunityResult:
    """A crossing and the member whose Emission wait received one increment."""

    crossing: CompetingEmissionResonanceResult
    owner: Any | None


@contextmanager
def _preserved_waiting_memory(
    graph: Any, label: str
) -> Iterator[tuple[_NativeSourceBinding, _GlyphBatchAdmission]]:
    """Bind graph-owned waits across a separate committed operator episode."""
    from ..dynamics.selectors import _preflight_glyph_batch

    history = graph.graph.get("history")
    if not isinstance(history, dict):
        raise TypeError(f"{label} requires a graph history dictionary")
    _require_default_selector(graph, label)
    guard = _NativeSourceBinding(graph, history)
    guard.require_bindings()
    # Use the native strict admission and its missing-member zero convention.
    entry = _preflight_glyph_batch(graph, history, waiting_emission=True)
    if (
        dict.get(history, "since_AL") is not entry.h_al
        or dict.get(history, "since_EN") is not entry.h_en
    ):
        raise ValueError(f"{label} requires graph-owned AL and EN wait dictionaries")
    old_al, old_en = dict(entry.h_al), dict(entry.h_en)
    yield guard, entry
    guard.require_bindings()
    _require_default_selector(graph, label)
    if (
        dict.get(history, "since_AL") is not entry.h_al
        or dict.get(history, "since_EN") is not entry.h_en
        or not _same_counts(entry.h_al, old_al)
        or not _same_counts(entry.h_en, old_en)
        or validate_window(get_param(graph, "AL_MAX_LAG")) != entry.al_max
    ):
        raise RuntimeError(f"{label} lost the entry waiting memory or AL limit")


def execute_resonance_local_opportunity(
    graph: Any, *, horizon: RealInput
) -> ResonanceLocalOpportunityResult:
    """Credit one AL opportunity to the unique first hitter on its committed RA.

    The caller supplies a two-target held AL and owns the unit pair exclusively.
    Separate graph-owned AL and EN dictionaries are required. A missing member
    count starts at zero. The credit consumes no time and opens no native visit.
    Its owner's new AL count must remain within the common limit. Refusal at
    this boundary preserves the crossing and RA. A horizon without a hit or
    another selected glyph leaves the waits unchanged. Reading the returned
    record is passive.
    """
    label = "Resonance local opportunity"
    pair = _closed_unit_pair(graph, label)
    with _preserved_waiting_memory(graph, label) as (_, entry):
        steps = {n: read_grammar_state(graph.nodes[n]).operator_step for n in pair}
        crossing = execute_competing_emission_with_resonance(
            graph, *pair, horizon=horizon
        )
    if crossing.resonance is None:
        return ResonanceLocalOpportunityResult(crossing, None)

    owner = crossing.crossing.source
    # The stage itself records only its size. Its live source must have one
    # step for the supplied AL and one more for this call's singleton RA.
    if (
        not any(n is owner for n in pair)
        or crossing.resonance.glyph != Glyph.RA.value
        or crossing.resonance.nodes_processed != 1
        or get_attr_str(graph.nodes[owner], ALIAS_SOURCE_GLYPH) != Glyph.RA.value
        or any(
            read_grammar_state(graph.nodes[n]).operator_step
            != steps[n] + 1 + int(n is owner)
            for n in pair
        )
    ):
        raise RuntimeError(f"{label} requires this crossing's committed singleton RA")
    count = entry.next_al[owner]
    if count > entry.al_max:
        raise ValueError(f"{label} would exceed AL_MAX_LAG on the local credit")
    result = ResonanceLocalOpportunityResult(crossing, owner)
    entry.h_al[owner] = count
    return result


@dataclass(frozen=True, slots=True)
class EmissionFloorVisitResult:
    """Held Emission, first hit and the actual native decisions at that clock."""

    episode: EmissionEpisodeResult
    exact_floor: Fraction
    exact_crossing_delays: tuple[Fraction, Fraction]
    source: Any | None
    decisions: tuple[NativeOperatorDecision, ...]


def execute_emission_to_floor_visit(
    graph: Any, *, horizon: RealInput
) -> EmissionFloorVisitResult:
    """Offer a native pair visit at the unique first hit of a supplied held AL.

    Both positive, held rows start strictly below the shared floor. Their
    represented initial forms and rates determine the exact affine delays.
    A hit must be exactly attained by serial Euler. Every row still below
    at the stop must have its represented endpoint strictly below as well.
    A strictly earlier horizon completes only the episode. The first hit
    opens one ordinary strict native batch, retaining its sequential commit
    semantics on failure. The caller owns the closed unit pair throughout.
    """
    from ..dynamics import selectors

    label = "Emission floor visit"
    pair = _closed_unit_pair(graph, label)
    floor, limit = _admit_floor_comparison(graph, pair, horizon)
    rows = _competing_floor_candidates(graph, pair, floor)
    first = min(rows, key=lambda row: row.delay)
    elapsed = min(first.delay, limit)
    with _preserved_waiting_memory(graph, label) as (guard, entry):
        episode = _complete_floor_episode(
            graph, pair, floor, rows, elapsed, allow_rounding_below_floor=True
        )
    source = None
    decisions: list[NativeOperatorDecision] = []
    if first.delay <= limit:
        source = first.node
        live = selectors._preflight_glyph_batch(
            graph, guard.history, waiting_emission=True
        )
        if live.en_max != entry.en_max:
            raise RuntimeError(f"{label} lost the entry EN limit")
        selectors._apply_native_operator_batch(
            graph, guard.history, decision_trace=decisions, _source_guard=guard
        )
    return EmissionFloorVisitResult(
        episode, floor, (rows[0].delay, rows[1].delay), source, tuple(decisions)
    )
