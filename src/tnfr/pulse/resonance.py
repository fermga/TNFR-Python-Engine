"""Relations that follow resonance, on the law of emission at a floor.

The memory of emissions, the gate, the write of relations and the exchange
of capacity of the pulse law, the reference law of the canon since
2026-12-09 (``theory/PULSE_FOUNDATIONS.md``). The set as it stands is this
module with ``stage``, a ``gate`` of a quarter turn, ``rhythm``,
``proportion`` and an ``exchange``, which :func:`tnfr.pulse.law.run_pulse`
runs. Its other options are research options that the set does not hold.

Units start on a declared medium of pairs that can be related. The floor
reads the pressure of a unit, as in ``run_floor_emission`` with a pressure
share of one. Before the registered Emission (AL) stages of an instant the
law writes the stored phase of every unit from the angle of its form. After
them it rewrites once every pair of the medium with a unit that emitted: its
conductance moves by a declared share toward a declared full conductance
times the weight of the pair. That weight is the registered phase affinity
of the two stored phases above its value at the bound of U3, over what it
can gain inside that bound: one at equal phases and zero from a quarter
turn. A pair whose conductance reaches zero is no relation. A unit that a
rewritten relation brings to its level emits at the same instant, and the
pairs that it opens are read on the phases written before any rise.

Its events are the registered Emission stages, under the live grammar of
the graph, and its weight is read with the registered affinity. The write of a conductance is a rule of this law: no
registered operator rewrites or removes a relation, and the registered
Coupling (UM) creates one only toward an isolated unit or between two
components. The capacity of a unit keeps its ratio to its total
conductance.

With ``stage`` the law keeps a memory of the emissions of every unit: the
time of the last one and its last period, the time between its last two.
The stored phase of a unit that has emitted is then its stage, the time
since its last emission over that period, as a share of a full turn, in
place of the angle of its form. Before its second emission the period of a
unit is the one that it has alone. With a ``gate`` a unit takes the time
since its last emission as its period only when it emits inside that share
of a turn before the end of its own cycle. Emitting earlier, it keeps the
period that it has alone. With ``rhythm`` the weight of a pair is that of
its two stored phases times that of the periods that its two units hold:
one for equal periods and zero when the shorter is three quarters of the
longer or less, the bound of U3 as a share of a turn. The memory, its gate
and the reading of the periods are rules of this law: no registered
operator keeps them, and the registered Mutation (ZHIR) and
Self-organization (THOL) are not executed.

With ``proportion`` the write reads the two periods of a pair in their
whole proportion ``k``, the whole number nearest to the ratio of the longer
to the shorter. The stored phase of the slower unit is counted ``k`` times,
which is its stage on the ``k``-th part of its own cycle, and the weight of
the periods reads the turns of that circle by which ``k`` periods of the
quicker unit miss the period of the slower. At ``k = 1`` that is the write
with ``rhythm``. It is a rule of this law.

With ``words`` the law names its occurrences as operators and puts them to
the live grammar, and nothing that it does to forms, relations or memory
changes. A unit that takes a period executes the registered Coherence (IL).
A unit that an emission reaches outside the quarter turn asks for the
registered Dissonance (OZ): its own emission before three quarters of its
own cycle, or the emission of a related unit while it stands outside the
quarter turn of every emitter among its relations. Both stages run with
the pressure refresh, which takes their write of pressure back. A unit that
returns from a period that it had taken asks for Mutation, and a unit whose
relations the write of an instant moved asks for Self-organization. Those
two are asked of the grammar and recorded in the history of the unit when
admitted: their registered stages are not executed.

With ``gated`` the grammar decides: an occurrence that it refuses does not
act. A relation whose goal lies above it rises as before, since the bound
of U3 holds for its two units. A relation whose goal lies below it falls
only when one of its two units is admitted a Self-organization. A unit that
is refused the Mutation of a break takes the period of its emission.

With ``exchange`` the rates of the units are a state of the law. When an
instant has closed, every pair of the medium with one unit that emitted at
it moves one step of capacity: the unit that did not emit executes the
registered Expansion (VAL) at the declared rise, with its form part off,
and then the registered Coherence (IL), and the emitter executes the
registered Silence (SHA) at the reciprocal factor. Units that emit at one
instant exchange nothing. With ``exchange_on="relations"`` the step of a
pair is the share of its full conductance that it held before the instant,
so two units that hold no relation exchange nothing. A unit that holds the
period that it has alone holds it at its present rate. The stages write a
capacity under the configured rails ``VF_MIN`` and ``VF_MAX``, and the
capacity of a unit is its rate times its total conductance: an exchange
that would carry that product across a rail is refused, so a run needs
rails that hold it. A graph that ``prepare_floor_units`` prepares declares
no ceiling, ``VF_MAX`` at infinity.

With ``rest`` Coherence is read otherwise: a unit executes it after each
of its emissions, where its reorganization comes to rest, and not where it
takes a period.

With ``births`` a unit makes a unit at each Expansion that it executes in
the exchange. That Expansion is then the registered derived member of
Expansion: the maker rises as before, and one unit is born with its form
and no relation. The registered Coupling admits the pair of the two, the
new unit gets a sink as that of its maker, and the run returns so that its
caller continues on the new medium. The making of a unit, the pair that it
adds to the medium and its sink are rules of the law.

With ``exchange_steps`` each unit of a pair takes steps of its own at an
emission of the other, where every unit takes one without them. A medium
of domains is run with the steps that its remesh gives: a domain takes, at
an emission of another one, as many steps as each of its units has pairs
with that domain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping

import networkx as nx

from tnfr.alias import set_attr
from tnfr.constants.aliases import ALIAS_EPI, ALIAS_THETA, ALIAS_VF
from tnfr.constants.canonical import DELTA_PHI_MAX
from tnfr.dynamics.dnfr import default_compute_delta_nfr
from tnfr.metrics.phase_compatibility import compute_phase_coupling_strength
from tnfr.operators.coherence import Coherence
from tnfr.operators.coupling import Coupling
from tnfr.operators.derived_expansion import (
    DerivedExpansionPolicy,
    execute_derived_expansion_stage,
)
from tnfr.operators.dissonance import Dissonance
from tnfr.operators.emission import Emission
from tnfr.operators.expansion import Expansion
from tnfr.operators.grammar import on_applied_glyph, validate_candidate
from tnfr.operators.mutation import Mutation
from tnfr.operators.network_stage import (
    GraphTransactionSnapshot,
    execute_coupling_stage,
    execute_dissonance_stage,
    execute_pointwise_stage,
)
from tnfr.operators.retained_organization import capture_retained_organization
from tnfr.operators.self_organization import SelfOrganization
from tnfr.operators.silence import Silence
from tnfr.pulse.emission import (
    _NEGLIGIBLE_PUSH,
    _PHASE_SCORE_AT_BOUND,
    _RELATIVE,
    FloorEmissionEvent,
    _capacity,
    _configured,
    _form,
    _free_falls,
    _real,
    _refuse_beyond_rails,
    _support,
    run_floor_emission,
    set_capacity_by_total_conductance,
    write_floor_phases,
)
from tnfr.pulse.record import AGAIN, BREAK, FIRST, KEEP, TAKE, PulseInstant
from tnfr.utils import edge_version_update, mark_dnfr_prep_dirty

__all__ = [
    "FloorGrammarDecision",
    "FloorResonanceResult",
    "resonance_weight",
    "run_floor_resonance",
]

# The registered affinity of two phases at the bound of U3.
_AFFINITY_AT_BOUND = compute_phase_coupling_strength(0.0, DELTA_PHI_MAX)
# That bound as a share of a full turn.
_BOUND_IN_TURNS = DELTA_PHI_MAX / math.tau
# Share of its full conductance from which a relation counts as moved.
_MOVED = 1e-9


def resonance_weight(first: float, second: float) -> float:
    """Weight of the resonance of two stored phases, in ``[0, 1]``.

    The registered phase affinity above its value at the bound of U3, over
    what it can gain inside that bound.
    """
    affinity = compute_phase_coupling_strength(first, second)
    return max(0.0, (affinity - _AFFINITY_AT_BOUND) / (1.0 - _AFFINITY_AT_BOUND))


def _proportion_weight(
    first: float, second: float, period_first: float, period_second: float
) -> float:
    """Weight of two units read in the whole proportion of their periods.

    The stored phase of the slower unit is counted as many times as the
    whole number of periods of the quicker nearest to its own, and the
    periods weigh by the turns of that circle by which they miss it.
    """
    short, long = sorted((period_first, period_second))
    count = max(1.0, float(round(long / short)))
    turns_first = count if period_first > period_second else 1.0
    turns_second = count if period_second > period_first else 1.0
    weight = resonance_weight(turns_first * first, turns_second * second)
    missed = count * abs(1.0 - count * short / long)
    return weight * max(0.0, 1.0 - missed / _BOUND_IN_TURNS)


def _admitted_medium(
    graph: Any,
    order: Mapping[Any, int],
    medium: Iterable[tuple[Any, Any]],
    full: float | Mapping[tuple[Any, Any], float],
) -> tuple[list[tuple[Any, Any]], dict[tuple[Any, Any], float]]:
    """Pairs of a medium in the order of the units, and their full conductances.

    ``order`` gives the place of every unit of ``graph``. A pair joins two
    different units, ``full`` gives one value for every pair, and every
    relation of two units of ``graph`` has to be a pair of the medium.
    """
    pairs: list[tuple[Any, Any]] = []
    possible: set[tuple[Any, Any]] = set()
    for left, right in medium:
        if left not in order or right not in order or left == right:
            raise ValueError("medium must join two different units")
        pair = (left, right) if order[left] < order[right] else (right, left)
        if pair not in possible:
            possible.add(pair)
            pairs.append(pair)
    fulls: dict[tuple[Any, Any], float] = {}
    if isinstance(full, Mapping):
        for (left, right), value in full.items():
            pair = (left, right) if (left, right) in possible else (right, left)
            if pair not in possible or pair in fulls:
                raise ValueError("full needs exactly one value per pair of the medium")
            fulls[pair] = _real(value, "full conductance", positive=True)
        if set(fulls) != possible:
            raise ValueError("full needs exactly one value per pair of the medium")
    else:
        fulls = dict.fromkeys(pairs, _real(full, "full conductance", positive=True))
    for left, right in graph.edges:
        if left in order and right in order:
            pair = (left, right) if order[left] < order[right] else (right, left)
            if pair not in possible:
                raise ValueError("every relation of two units must be in the medium")
    return pairs, fulls


def _total(graph: Any, unit: Any) -> float:
    """Total conductance of ``unit``."""
    return sum(
        _real(data.get("weight", 1.0), "conductance") for data in graph[unit].values()
    )


def _periods_alone(
    graph: Any, floor: float | Mapping[Any, float], boost: float
) -> dict[Any, tuple[float, float, float]]:
    """Turn, sink conductance and period alone of every unit of ``graph``.

    The period that a unit has alone is the turn of its free fall over its
    rate times its sink conductance, and its rate is its capacity over its
    total conductance.
    """
    found = {}
    for unit, (_rest, _span, turn) in _free_falls(graph, floor, boost).items():
        held = sum(
            _real(data.get("weight", 1.0), "conductance")
            for other, data in graph[unit].items()
            if _capacity(graph, other) == 0.0
        )
        rate = _capacity(graph, unit) / _total(graph, unit)
        found[unit] = (turn, held, _real(turn / (rate * held), "period alone"))
    return found


def _holds_own(period: float, own: float) -> bool:
    """Whether a held period is the one that its unit has alone.

    A memory that an earlier run or a model returned gives that period by
    an arithmetic of its own, so one that is the own period up to rounding
    is the own period.
    """
    return abs(period - own) <= _RELATIVE * own


@dataclass(frozen=True, slots=True)
class FloorGrammarDecision:
    """One occurrence of the law, put to the live grammar.

    ``code`` is the glyph code of the registered operator. ``allowed`` is
    what the grammar decided on the history that the engine keeps for
    ``unit``, and ``rules`` are the rules that refused it. ``kind`` says what
    occurred: ``take`` for the Coherence of a unit that takes a period;
    ``emission`` and ``reception`` for the Dissonance of an emission that
    comes, or that reaches a related unit, outside the quarter turn;
    ``break`` for a Mutation; and ``raise``, ``lower`` or ``both`` for a
    Self-organization, by the way in which the write of the instant moved
    the relations of the unit.
    """

    instant: int
    unit: Any
    code: str
    allowed: bool
    rules: tuple[str, ...]
    kind: str


@dataclass(frozen=True, slots=True)
class FloorResonanceResult:
    """Record of one run.

    ``events`` are the events of ``run_floor_emission``. ``instants`` gives
    for each of them the number of its instant: the events that rewritten
    relations open at one time share it. ``rewrites`` lists for each event
    the pairs rewritten after it, as ``(left, right, weight, conductance)``.
    ``relations`` are the conductances of the pairs of the medium that are
    relations at ``end_time``, and ``forms`` the unit forms then.

    With a memory of emissions, ``memory`` gives for each unit the time of
    its last emission, or ``None``, and the period that it holds.
    ``refusals`` counts the emissions at which a unit kept the period that
    it has alone, and ``breaks`` those of them at which it held another
    period before.

    With ``words``, ``decisions`` lists what the live grammar decided on
    each occurrence put to it, and ``words`` gives for each unit the glyph
    codes that the run recorded in its history, in order. With ``gated``,
    ``writes`` counts the relations that rose, that fell and that the gate
    kept from falling, and ``taken`` the breaks that the grammar refused.

    ``rates`` are the capacities of the units over their total conductances
    at ``end_time``. With an exchange, ``exchanges`` lists for each instant
    that moved capacity its number and the steps of every unit that moved:
    positive for a unit that rose and negative for an emitter. With
    ``births``, ``births`` lists the maker and the new unit of every birth
    of the exchange at which the run returned.

    ``record`` holds for every instant what occurred at it, as the exact
    kernel of :mod:`tnfr.pulse.kernel` records it: its emitters, what each
    did with its period, the pairs that the write read and the steps of
    the exchange. :mod:`tnfr.pulse.language` reads the words of a run from
    it.
    """

    units: tuple[Any, ...]
    events: tuple[FloorEmissionEvent, ...]
    instants: tuple[int, ...]
    rewrites: tuple[tuple[tuple[Any, Any, float, float], ...], ...]
    end_time: float
    forms: tuple[float, ...]
    relations: tuple[tuple[Any, Any, float], ...]
    memory: tuple[tuple[float | None, float], ...] = ()
    refusals: int = 0
    breaks: int = 0
    decisions: tuple[FloorGrammarDecision, ...] = ()
    words: tuple[tuple[str, ...], ...] = ()
    writes: tuple[int, int, int] = (0, 0, 0)
    taken: int = 0
    rates: tuple[float, ...] = ()
    exchanges: tuple[tuple[int, tuple[tuple[Any, float], ...]], ...] = ()
    births: tuple[tuple[Any, Any], ...] = ()
    record: tuple[PulseInstant, ...] = ()


def run_floor_resonance(
    graph: Any,
    *,
    medium: Iterable[tuple[Any, Any]],
    full: float | Mapping[tuple[Any, Any], float],
    share: float,
    floor: float | Mapping[Any, float],
    boost: float,
    horizon: float,
    step: float,
    tolerance: float = 1e-12,
    max_events: int | None = None,
    stage: bool = False,
    gate: float | None = None,
    rhythm: bool = False,
    proportion: bool = False,
    memory: Mapping[Any, tuple[float | None, float]] | None = None,
    words: bool = False,
    gated: bool = False,
    rest: bool = False,
    exchange: float | None = None,
    exchange_on: str = "pairs",
    births: Callable[[Any], Any] | None = None,
    source_order: str = "post_val",
    exchange_steps: Mapping[tuple[Any, Any], float] | None = None,
) -> FloorResonanceResult:
    """Run floor emission while relations follow the resonance of their units.

    ``medium`` lists the pairs of units that can be related, ``full`` is the
    conductance of two units at equal phases and ``share``, in ``(0, 1]``,
    is the part of the way that a conductance moves at one rewriting. Every
    relation between two units at the start has to be a pair of the medium.
    Every unit needs a held neighbor whose form lies below ``floor``: the
    angle of a unit is read against the mean form of its held neighbors, as
    :func:`tnfr.pulse.emission.write_floor_phases` reads it.

    Every event runs through ``run_floor_emission`` with a pressure share of
    one, so a unit emits when its outflow falls to its level. The stored
    phases are written when the first units of an instant stand at their
    levels, before any of them rises. After the Emission stages of an event
    each pair of the medium with a unit that emitted, and not yet rewritten
    at that instant, takes the conductance
    ``(1 - share) * conductance + share * full * weight``. An instant holds
    the emissions of one time, each unit once. A unit that stands at its
    level after an event and has not emitted at the instant emits in a
    further event of it. One that has emitted is opened by no rise and
    waits: when no other unit stands at its level the instant closes, and
    it emits in the next one, at the same time. The capacity of a unit
    keeps its ratio to its total conductance.

    With ``stage`` the stored phase of a unit that has emitted is written
    from its memory: the time since its last emission over the period that
    it holds, as a share of a full turn. A unit that has not emitted keeps
    the angle of its form. ``gate``, in ``(0, 1/2]``, needs ``stage``: a
    unit then takes the time since its last emission as its period only
    when that time is at least ``1 - gate`` of the period that it has alone,
    and keeps that period otherwise. ``rhythm`` needs ``stage`` as well:
    the weight of a pair is then multiplied by the weight of the periods
    that its two units held before the instant. ``proportion`` needs
    ``rhythm`` and excludes ``words``: the write then reads those periods in
    their whole proportion, with the stored phase of the slower unit
    counted as many times.

    ``floor`` and ``full`` can each be a mapping: one floor for every unit,
    and one full conductance for every pair of the medium, in either order
    of its two units. ``memory`` needs ``stage`` and gives, for the units
    that it names, the time of the last emission, or ``None``, and the
    period held at the start. A held period that is the one that the unit
    has alone, up to rounding, is read as that one, which an exchange moves
    with the rate of the unit. A medium of domains is run with the three:
    see :func:`tnfr.pulse.domains.remesh_floor_domains`.

    ``words`` needs ``stage``. The law then puts its occurrences to the live
    grammar, in this order for a unit at an instant: its Emission; the
    Dissonance of that emission when it comes before ``1 - gate`` of the
    period that the unit has alone; the Coherence of a unit that takes the
    period, or the Mutation of one that returns from a period that it had
    taken; and, once every event of the instant has run, the Dissonance of a
    unit that did not emit and stands outside the quarter turn of every
    emitter among its relations, then the Self-organization of a unit whose
    relations the write of the instant moved by more than ``1e-9`` of their
    full conductance. Coherence and Dissonance execute as registered stages
    with the pressure refresh. Mutation and Self-organization are asked of
    the grammar and recorded when admitted. No form, relation, capacity or
    memory depends on ``words``.

    ``gated`` needs ``words``, and with it the grammar decides. The order of
    an event is then: its Emissions; the Dissonance of those that come
    early; the Dissonance of every unit that has not emitted at the instant,
    is related to an emitter of the event, stands outside the quarter turn
    of each such emitter and has not asked at the instant; the Coherence or
    the Mutation of each emitter; and the write. A pair whose goal lies
    above its relation rises. A pair whose goal lies below it by more than
    ``1e-9`` of its full conductance asks a Self-organization of each of
    its two units, once for a unit and an event, and falls when one of them
    is admitted. A unit that is refused the Mutation of a break takes the
    time since its last emission as its period.

    ``rest`` needs ``words`` too. Every unit that emits then executes
    Coherence right after its Emission, before the Dissonance of that
    emission, and a unit that takes a period executes nothing more.

    ``exchange`` needs ``stage`` and excludes ``words``. It declares a rise
    of capacity greater than one. Once every event of an instant has run,
    and before any flow, each pair of the medium with one emitter of the
    instant moves one step: the other unit executes the registered Expansion
    at the rise, with its form part off, and then the registered Coherence,
    and the emitter executes the registered Silence at the reciprocal
    factor. With ``exchange_on="relations"`` the step of a pair is the share
    of its full conductance that it held before the instant. The law learns
    that an instant has closed from the next event: it then returns the
    graph to the close of the instant, exchanges and flows again. A run
    that ``max_events`` stops inside an instant leaves its exchange undone.
    An exchange that would carry the capacity of a unit across a configured
    rail, ``VF_MIN`` or ``VF_MAX``, is refused before any of its stages.

    ``exchange_steps`` needs the exchange on the pairs and excludes
    ``births``. It gives, for every pair of the medium and in both orders
    of its two units, the steps that the first one rises at an emission of
    the second that it does not share, and that it lowers at one of its own
    that the second does not share. A medium of domains is run with the
    steps of its remesh: see
    :func:`tnfr.pulse.domains.remesh_floor_domains`.

    ``births`` needs ``exchange``. It gives the identity of the unit that a
    maker makes. A unit that rises in an exchange then executes the
    registered derived member of Expansion in the place of the plain
    stage: it rises alike, and one unit is born with its form, its stored
    phase and no relation. ``source_order`` says whether the new unit takes
    the rate of its maker after the rise, ``"post_val"``, or before it,
    ``"pre_val"``: its capacity is that rate on a unit with the sink of its
    maker and no relation. After the Coherence of the maker the registered
    Coupling admits the pair of the two and relates them. The law then
    withdraws that relation, since a pair of its medium holds a conductance
    only once a write gives it one, the new unit gets a sink as that of its
    maker, and the run returns at the close of that instant. Its caller
    adds the pair to the medium and gives the new unit its memory, as
    :func:`tnfr.research.floor_history.run_floor_history` does.

    The other arguments are those of ``run_floor_emission``. ``max_events``
    counts its events. On failure the graph is restored.
    """
    if type(graph) is not nx.Graph:
        raise TypeError("graph must be a simple undirected networkx Graph")
    if (
        not isinstance(stage, bool)
        or not isinstance(rhythm, bool)
        or not isinstance(proportion, bool)
        or not isinstance(words, bool)
        or not isinstance(gated, bool)
        or not isinstance(rest, bool)
    ):
        raise TypeError(
            "stage, rhythm, proportion, words, gated and rest must be Booleans"
        )
    if rhythm and not stage:
        raise ValueError("rhythm needs the memory of emissions: stage=True")
    if proportion and not rhythm:
        raise ValueError("proportion reads the periods of a pair: rhythm=True")
    if proportion and words:
        raise ValueError("proportion is not run with the words of the law")
    if words and not stage:
        raise ValueError("words need the memory of emissions: stage=True")
    if (gated or rest) and not words:
        raise ValueError("gated and rest need the words of the law: words=True")
    if gate is not None:
        if not stage:
            raise ValueError("gate needs the memory of emissions: stage=True")
        gate = _real(gate, "gate", positive=True)
        if gate > 0.5:
            raise ValueError("gate must lie in (0, 1/2]")
    if memory is not None and not stage:
        raise ValueError("memory needs the memory of emissions: stage=True")
    if exchange_on not in ("pairs", "relations"):
        raise ValueError("exchange_on must be 'pairs' or 'relations'")
    if exchange is not None:
        if not stage:
            raise ValueError("exchange needs the memory of emissions: stage=True")
        if words:
            raise ValueError("the exchange is not run with the words of the law")
        exchange = _real(exchange, "exchange", positive=True)
        if exchange <= 1.0:
            raise ValueError("exchange must be greater than one")
    if exchange_steps is not None:
        if exchange is None or exchange_on != "pairs":
            raise ValueError("exchange_steps need the exchange on the pairs")
        if births is not None:
            raise ValueError("no unit is made on a medium with steps of its own")
        if not isinstance(exchange_steps, Mapping):
            raise TypeError("exchange_steps must map two units to a number of steps")
    if births is not None:
        if exchange is None:
            raise ValueError("births need the exchange of capacity")
        if not callable(births):
            raise TypeError("births must give the identity of a new unit")
        if source_order not in ("pre_val", "post_val"):
            raise ValueError("source_order must be 'pre_val' or 'post_val'")
    share = _real(share, "share", positive=True)
    if share > 1.0:
        raise ValueError("share must lie in (0, 1]")
    level: float | dict[Any, float]
    if isinstance(floor, Mapping):
        level = {unit: _real(value, "floor") for unit, value in floor.items()}
    else:
        level = _real(floor, "floor")
    rise = _real(boost, "boost", positive=True)
    horizon = _real(horizon, "horizon", positive=True)
    if max_events is not None and (
        isinstance(max_events, bool)
        or not isinstance(max_events, int)
        or max_events < 1
    ):
        raise ValueError("max_events must be a positive integer or None")

    units = tuple(node for node in graph if _capacity(graph, node) > 0.0)
    order = {node: place for place, node in enumerate(units)}
    pairs, fulls = _admitted_medium(graph, order, medium, full)
    possible = set(pairs)
    counted: dict[tuple[Any, Any], float] | None = None
    if exchange_steps is not None:
        counted = {
            key: _real(value, "steps of a pair", positive=True)
            for key, value in exchange_steps.items()
        }
        wanted = possible | {(right, left) for left, right in possible}
        if set(counted) != wanted:
            raise ValueError(
                "exchange_steps need one value for each pair of the medium, in both orders"
            )

    def total(unit: Any) -> float:
        return _total(graph, unit)

    intrinsic = {unit: _capacity(graph, unit) / total(unit) for unit in units}
    context: dict[str, Any] = {"clock": None, "phases": {}}
    context.update(held={}, settled=False)
    written: set[tuple[Any, Any]] = set()
    emitted: set[Any] = set()
    counter = {"instant": -1, "refusals": 0, "breaks": 0}
    counter.update(raised=0, lowered=0, kept=0, taken=0)

    # The memory of emissions: the last one and the period that a unit holds.
    last: dict[Any, float | None] = dict.fromkeys(units)
    own: dict[Any, float] = {}
    turns: dict[Any, float] = {}
    sinks: dict[Any, float] = {}
    if stage:
        for unit, (turn, held, alone) in _periods_alone(graph, level, rise).items():
            turns[unit], sinks[unit], own[unit] = turn, held, alone
    period = dict(own)
    if memory is not None:
        begin = _real(graph.graph.get("_t", 0.0), "graph clock")
        for unit, (since, held_period) in memory.items():
            if unit not in own:
                raise ValueError("memory names a node that is no unit")
            if since is not None:
                since = _real(since, "last emission")
                if since > begin:
                    raise ValueError("a last emission cannot lie after the start")
            last[unit] = since
            period[unit] = _real(held_period, "held period", positive=True)
    # The units that hold the period that they have alone, and not one that
    # they took: an exchange moves that period with their rate.
    keeps = {unit: _holds_own(period[unit], own[unit]) for unit in own}
    for unit in own:
        if keeps[unit]:
            period[unit] = own[unit]

    # The words of the units: what the run recorded and what the grammar said.
    spoken: dict[Any, list[str]] = {unit: [] for unit in units}
    decisions: list[FloorGrammarDecision] = []
    # What occurred at every instant, for the record that the kernel shares.
    occurred: dict[int, dict[str, list[Any]]] = {}

    def occurrences() -> dict[str, list[Any]]:
        return occurred.setdefault(
            counter["instant"], {"emitters": [], "outcomes": [], "writes": []}
        )

    moves: dict[Any, list[float]] = {}
    present: dict[str, Any] = {"emitters": set(), "related": {}, "apart": set()}

    def ask(unit: Any, operator: Any, kind: str) -> bool:
        verdict = validate_candidate(graph, unit, operator.glyph)
        decisions.append(
            FloorGrammarDecision(
                counter["instant"],
                unit,
                verdict.candidate,
                verdict.allowed,
                tuple(
                    violation.rule
                    for violation in verdict.violations
                    if violation.severity == "error"
                ),
                kind,
            )
        )
        return bool(verdict.allowed)

    def say(unit: Any, operator: Any) -> None:
        on_applied_glyph(graph, unit, operator.glyph)
        spoken[unit].append(str(operator.glyph.value))

    def context_stage(operator: Any, nodes: tuple[Any, ...]) -> None:
        """A registered stage whose write of pressure the refresh takes back."""
        held = (
            tuple(_form(graph, unit) for unit in units),
            tuple(_capacity(graph, unit) for unit in units),
            _support(graph, zero=True),
        )
        if operator is Dissonance:
            with _configured(graph, {}, {"OZ_NOISE_MODE": False}):
                execute_dissonance_stage(
                    graph,
                    Dissonance(),
                    nodes,
                    compute_delta_nfr=default_compute_delta_nfr,
                    require_exact_operator=True,
                    propagate_to_network=False,
                )
        else:
            execute_pointwise_stage(
                graph,
                operator(),
                nodes,
                compute_delta_nfr=default_compute_delta_nfr,
                require_exact_operator=True,
            )
        reached = (
            tuple(_form(graph, unit) for unit in units),
            tuple(_capacity(graph, unit) for unit in units),
            _support(graph, zero=True),
        )
        if reached != held:
            raise RuntimeError(
                "a stage of the context moved a form, a capacity or a relation"
            )
        for node in nodes:
            spoken[node].append(str(operator.glyph.value))

    def at_rest(event: FloorEmissionEvent) -> None:
        """Coherence of every unit that emitted: its reorganization rests."""
        admitted = tuple(unit for unit in event.targets if ask(unit, Coherence, "rest"))
        if admitted:
            context_stage(Coherence, admitted)

    def out_of_phase(event: FloorEmissionEvent) -> None:
        """Dissonance of the emissions that come outside the quarter turn."""
        if gate is None:
            return
        asked = []
        for unit in event.targets:
            since = last.get(unit)
            if since is None or not event.time > since:
                continue
            early = event.time - since < (1.0 - gate) * own[unit]
            if early and ask(unit, Dissonance, "emission"):
                asked.append(unit)
        if asked:
            context_stage(Dissonance, tuple(asked))

    def receptions(event: FloorEmissionEvent) -> None:
        """Dissonance of the units that an event reaches out of phase."""
        phases, related = context["phases"], present["related"]
        asked = []
        for unit in units:
            if unit in emitted or unit in event.targets or unit in present["apart"]:
                continue
            senders = [other for other in related[unit] if other in event.targets]
            if not senders or any(
                resonance_weight(phases[unit], phases[other]) > 0.0 for other in senders
            ):
                continue
            present["apart"].add(unit)
            if ask(unit, Dissonance, "reception"):
                asked.append(unit)
        if asked:
            context_stage(Dissonance, tuple(asked))

    def close_instant() -> None:
        """What an instant leaves once every one of its events has run."""
        emitters = present["emitters"]
        if not emitters:
            return
        phases, related = context["phases"], present["related"]
        asked = []
        for unit in units:
            if unit in emitters:
                continue
            senders = [other for other in related[unit] if other in emitters]
            if not senders or any(
                resonance_weight(phases[unit], phases[other]) > 0.0 for other in senders
            ):
                continue
            if ask(unit, Dissonance, "reception"):
                asked.append(unit)
        if asked:
            context_stage(Dissonance, tuple(asked))
        for unit in units:
            moved = moves.get(unit)
            if not moved:
                continue
            kind = "raise" if min(moved) > 0.0 else "lower"
            if min(moved) < 0.0 < max(moved):
                kind = "both"
            if ask(unit, SelfOrganization, kind):
                say(unit, SelfOrganization)
        moves.clear()
        present["emitters"] = set()

    def owed() -> dict[Any, float]:
        """Steps of capacity that the instant now open moves once it closes."""
        if exchange is None or context["settled"] or not emitted:
            return {}
        steps: dict[Any, float] = {}
        for left, right in pairs:
            if (left in emitted) == (right in emitted):
                continue
            weight = 1.0
            if exchange_on == "relations":
                weight = context["held"].get((left, right), 0.0) / fulls[(left, right)]
            if weight <= 0.0:
                continue
            emitter, other = (left, right) if left in emitted else (right, left)
            up, down = weight, weight
            if counted is not None:
                up, down = counted[(other, emitter)], counted[(emitter, other)]
            steps[other] = steps.get(other, 0.0) + up
            steps[emitter] = steps.get(emitter, 0.0) - down
        return steps

    def relate_birth(maker: Any, child: Any) -> None:
        """The registered Coupling of a birth, and the sink of the new unit."""
        shapes = tuple(_form(graph, unit) for unit in units)
        capacities = tuple(_capacity(graph, unit) for unit in units)
        flags = {
            "UM_SYNC_VF": False,
            "UM_STABILIZE_DNFR": False,
            "UM_BIDIRECTIONAL": True,
            "UM_FUNCTIONAL_LINKS": True,
            "UM_COMPAT_THRESHOLD": _PHASE_SCORE_AT_BOUND,
        }
        with _configured(graph, {"UM_theta_push": _NEGLIGIBLE_PUSH}, flags):
            execute_coupling_stage(
                graph,
                Coupling(),
                (maker,),
                potential_partner=child,
                compute_delta_nfr=default_compute_delta_nfr,
            )
        if not graph.has_edge(maker, child):
            raise RuntimeError("Coupling did not relate a new unit to its maker")
        if (
            tuple(_form(graph, unit) for unit in units) != shapes
            or tuple(_capacity(graph, unit) for unit in units) != capacities
        ):
            raise RuntimeError("the Coupling of a birth changed a form or a capacity")
        held = [other for other in graph[maker] if _capacity(graph, other) == 0.0]
        with edge_version_update(graph):
            # The pair enters the medium with no relation: the edge of the
            # stage is withdrawn until a write gives the pair a conductance.
            graph.remove_edge(maker, child)
            for place, sink in enumerate(held):
                fresh = ("sink", child) if not place else ("sink", child, place)
                if fresh in graph:
                    raise ValueError("the sink of a new unit already exists")
                graph.add_node(fresh)
                set_attr(graph.nodes[fresh], ALIAS_EPI, _form(graph, sink))
                set_attr(graph.nodes[fresh], ALIAS_VF, 0.0)
                set_attr(graph.nodes[fresh], ALIAS_THETA, 0.0)
                graph.add_edge(
                    child,
                    fresh,
                    weight=_real(graph[maker][sink].get("weight", 1.0), "conductance"),
                )
        mark_dnfr_prep_dirty(graph)

    def exchange_capacity() -> tuple[tuple[Any, float], ...]:
        """The exchange of the instant that closed, by registered stages."""
        assert exchange is not None
        steps = owed()
        shapes = tuple(_form(graph, unit) for unit in units)
        before = {unit: _capacity(graph, unit) for unit in units}
        _refuse_beyond_rails(
            graph,
            [
                (before[unit], before[unit] * exchange**number)
                for unit, number in steps.items()
            ],
        )
        groups: dict[float, list[Any]] = {}
        for unit in units:
            if unit in steps:
                groups.setdefault(steps[unit], []).append(unit)
        made: list[tuple[Any, Any]] = []
        for number, nodes in groups.items():
            scale = _real(exchange**number, "exchange factor", positive=True)
            if number > 0.0:
                with _configured(
                    graph, {"VAL_scale": scale}, {"EDGE_AWARE_ENABLED": False}
                ):
                    if births is None:
                        execute_pointwise_stage(
                            graph,
                            Expansion(),
                            tuple(nodes),
                            compute_delta_nfr=default_compute_delta_nfr,
                            require_exact_operator=True,
                        )
                    else:
                        for maker in nodes:
                            # The new unit has the rate of its maker on a
                            # unit with one sink and no relation.
                            policy = DerivedExpansionPolicy(
                                source_order=source_order,
                                form_ratio=1.0,
                                capacity_ratio=sinks[maker] / total(maker),
                            )
                            child = births(maker)
                            execute_derived_expansion_stage(
                                graph,
                                capture_retained_organization(graph, (maker,)),
                                child,
                                policy,
                            )
                            made.append((maker, child))
                execute_pointwise_stage(
                    graph,
                    Coherence(),
                    tuple(nodes),
                    compute_delta_nfr=default_compute_delta_nfr,
                    require_exact_operator=True,
                )
            else:
                with _configured(graph, {"SHA_vf_factor": scale}):
                    execute_pointwise_stage(
                        graph,
                        Silence(),
                        tuple(nodes),
                        compute_delta_nfr=default_compute_delta_nfr,
                        require_exact_operator=True,
                    )
        for unit in units:
            expected = before[unit] * exchange ** steps.get(unit, 0.0)
            reached = _capacity(graph, unit)
            if abs(reached - expected) > _RELATIVE * max(1.0, abs(expected)):
                raise RuntimeError(
                    "the exchange did not move exactly the declared capacities"
                )
        if tuple(_form(graph, unit) for unit in units) != shapes:
            raise RuntimeError("the exchange moved a form")
        for unit in steps:
            intrinsic[unit] = _capacity(graph, unit) / total(unit)
            own[unit] = _real(
                turns[unit] / (intrinsic[unit] * sinks[unit]), "period alone"
            )
            if keeps[unit]:
                period[unit] = own[unit]
        for maker, child in made:
            relate_birth(maker, child)
        context["made"] = tuple(made)
        context["settled"] = True
        return tuple((unit, steps[unit]) for unit in units if unit in steps)

    def read(_live: Any, emitters: tuple[Any, ...]) -> bool:
        clock = _real(graph.graph.get("_t", 0.0), "graph clock")
        if clock != context["clock"] or emitted.issuperset(emitters):
            # Another time, or no unit at its level that has not emitted at
            # this one: a new instant. While one that has not emitted stands
            # at its level the instant goes on, and it emits in it.
            if owed():
                # The instant that closed still owes its exchange: the run
                # stops here, and the exchange acts before any flow.
                return True
            if words:
                if not gated:
                    close_instant()
                present["apart"] = set()
                present["related"] = {
                    unit: {other for other in graph[unit] if other in order}
                    for unit in units
                }
            context["clock"] = clock
            context["settled"] = False
            if exchange is not None and exchange_on == "relations":
                context["held"] = {
                    pair: _real(
                        graph[pair[0]][pair[1]].get("weight", 1.0), "conductance"
                    )
                    for pair in pairs
                    if graph.has_edge(*pair)
                }
            phases = write_floor_phases(graph, floor=level, boost=rise)
            for unit in own:
                since = last[unit]
                if since is None:
                    continue
                phase = math.tau * (((clock - since) / period[unit]) % 1.0)
                phases[unit] = phase
                set_attr(graph.nodes[unit], ALIAS_THETA, phase)
                for other in graph[unit]:
                    if _capacity(graph, other) == 0.0:
                        set_attr(
                            graph.nodes[other],
                            ALIAS_THETA,
                            (phase + math.pi) % math.tau,
                        )
            context["phases"] = phases
            context["periods"] = dict(period)
            written.clear()
            emitted.clear()
            counter["instant"] += 1
        return False

    def remember(event: FloorEmissionEvent) -> None:
        takers = []
        noted = occurrences()
        for unit in event.targets:
            if unit not in own:
                # Without a memory of emissions a unit decides nothing.
                noted["emitters"].append(unit)
                noted["outcomes"].append(FIRST)
                continue
            since = last[unit]
            outcome = FIRST if since is None else AGAIN
            if since is not None and event.time > since:
                kept = event.time - since
                if gate is None or kept >= (1.0 - gate) * own[unit]:
                    period[unit] = kept
                    keeps[unit] = False
                    takers.append(unit)
                    outcome = TAKE
                else:
                    counter["refusals"] += 1
                    returns = True
                    outcome = KEEP
                    if period[unit] != own[unit]:
                        counter["breaks"] += 1
                        outcome = BREAK
                        if words:
                            returns = ask(unit, Mutation, "break")
                            if returns:
                                say(unit, Mutation)
                            returns = returns or not gated
                    if returns:
                        period[unit] = own[unit]
                    else:
                        period[unit] = kept
                        counter["taken"] += 1
                        outcome = TAKE
                    keeps[unit] = returns
            last[unit] = event.time
            noted["emitters"].append(unit)
            noted["outcomes"].append(outcome)
        if words and not rest:
            admitted = tuple(unit for unit in takers if ask(unit, Coherence, "take"))
            if admitted:
                context_stage(Coherence, admitted)

    def rewrite(event: FloorEmissionEvent) -> tuple[tuple[Any, Any, float, float], ...]:
        emitted.update(event.targets)
        phases = context["phases"]
        changes: list[tuple[Any, Any, float, float]] = []
        admitted: dict[Any, bool] = {}
        noted = occurrences()

        def lowers(unit: Any) -> bool:
            if unit not in admitted:
                admitted[unit] = ask(unit, SelfOrganization, "lower")
                if admitted[unit]:
                    say(unit, SelfOrganization)
            return admitted[unit]

        for left, right in pairs:
            if (left, right) in written:
                continue
            if left not in event.targets and right not in event.targets:
                continue
            if proportion:
                weight = _proportion_weight(
                    phases[left],
                    phases[right],
                    context["periods"][left],
                    context["periods"][right],
                )
            else:
                weight = resonance_weight(phases[left], phases[right])
            if rhythm and not proportion:
                short, long = sorted(
                    (context["periods"][left], context["periods"][right])
                )
                weight *= max(0.0, 1.0 - (1.0 - short / long) / _BOUND_IN_TURNS)
            held = (
                _real(graph[left][right].get("weight", 1.0), "conductance")
                if graph.has_edge(left, right)
                else 0.0
            )
            value = _real(
                (1.0 - share) * held + share * fulls[(left, right)] * weight,
                "conductance",
            )
            moved = value - held
            if gated and moved < -_MOVED * fulls[(left, right)]:
                # Both units are asked: one admitted is enough to lower.
                first, second = lowers(left), lowers(right)
                if first or second:
                    counter["lowered"] += 1
                else:
                    counter["kept"] += 1
                    value = held
            elif gated and moved < 0.0:
                value = held
            elif gated and moved > _MOVED * fulls[(left, right)]:
                counter["raised"] += 1
            changes.append((left, right, weight, value))
            noted["writes"].append((left, right, weight, held, value))
            written.add((left, right))
            if words and not gated and abs(moved) > _MOVED * fulls[(left, right)]:
                moves.setdefault(left, []).append(moved)
                moves.setdefault(right, []).append(moved)
        if not changes:
            return ()
        touched: set[Any] = set()
        with edge_version_update(graph):
            for left, right, _weight, value in changes:
                if value > 0.0:
                    graph.add_edge(left, right, weight=value)
                elif graph.has_edge(left, right):
                    graph.remove_edge(left, right)
                touched.update((left, right))
        set_capacity_by_total_conductance(
            graph, {unit: intrinsic[unit] for unit in touched}
        )
        mark_dnfr_prep_dirty(graph)
        return tuple(changes)

    start = _real(graph.graph.get("_t", 0.0), "graph clock")
    end = _real(start + horizon, "end time")
    events: list[FloorEmissionEvent] = []
    instants: list[int] = []
    rewrites: list[tuple[tuple[Any, Any, float, float], ...]] = []
    exchanges: list[tuple[int, tuple[tuple[Any, float], ...]]] = []
    transaction = GraphTransactionSnapshot(graph)
    try:
        while max_events is None or len(events) < max_events:
            clock = _real(graph.graph.get("_t", start), "graph clock")
            if end - clock <= 0.0:
                break
            closing = GraphTransactionSnapshot(graph) if owed() else None
            result = run_floor_emission(
                graph,
                floor=level,
                boost=rise,
                horizon=end - clock,
                step=step,
                tolerance=tolerance,
                max_events=1,
                before_event=read,
                pressure=1.0,
                emitted=emitted,
            )
            if closing is not None and (result.interrupted or not result.events):
                # The instant has closed: back to its close, exchange, and
                # flow again at the capacities that the exchange leaves.
                closing.restore(graph)
                exchanges.append((counter["instant"], exchange_capacity()))
                if context.get("made"):
                    # A unit was made: the caller continues on the new medium.
                    break
                continue
            if not result.events:
                break
            events.append(result.events[0])
            instants.append(counter["instant"])
            if words:
                for unit in result.events[0].targets:
                    spoken[unit].append(str(Emission.glyph.value))
                present["emitters"].update(result.events[0].targets)
                if rest:
                    at_rest(result.events[0])
            if gated:
                out_of_phase(result.events[0])
                receptions(result.events[0])
                remember(result.events[0])
                rewrites.append(rewrite(result.events[0]))
                continue
            rewrites.append(rewrite(result.events[0]))
            if words:
                out_of_phase(result.events[0])
            remember(result.events[0])
        if words and not gated:
            close_instant()
    except BaseException as failure:
        transaction.restore_after_failure(graph, failure)
        raise

    moved = dict(exchanges)
    times: dict[int, float] = {}
    for event, number in zip(events, instants):
        times.setdefault(number, event.time)
    record = tuple(
        PulseInstant(
            number=number,
            time=times[number],
            emitters=tuple(occurred[number]["emitters"]),
            outcomes=tuple(occurred[number]["outcomes"]),
            writes=tuple(occurred[number]["writes"]),
            steps=moved.get(number, ()),
        )
        for number in sorted(times)
    )
    return FloorResonanceResult(
        units=units,
        events=tuple(events),
        instants=tuple(instants),
        rewrites=tuple(rewrites),
        end_time=_real(graph.graph.get("_t", start), "graph clock"),
        forms=tuple(_form(graph, unit) for unit in units),
        relations=tuple(
            (left, right, _real(graph[left][right].get("weight", 1.0), "conductance"))
            for left, right in pairs
            if graph.has_edge(left, right)
        ),
        memory=tuple((last[unit], period[unit]) for unit in own),
        refusals=counter["refusals"],
        breaks=counter["breaks"],
        decisions=tuple(decisions),
        words=tuple(tuple(spoken[unit]) for unit in units) if words else (),
        births=tuple(context.get("made", ())),
        writes=(counter["raised"], counter["lowered"], counter["kept"]),
        taken=counter["taken"],
        rates=tuple(_capacity(graph, unit) / total(unit) for unit in units),
        exchanges=tuple(exchanges),
        record=record,
    )
