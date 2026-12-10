"""What is read from a run of the pulse law and from its graph.

The law stores a form, a capacity and a conductance for every relation, and
its runs record events. Frequency, phase, pressure and the terms of the
nodal balance are read from those, and no rule of the law moves any of them
(``theory/PULSE_FOUNDATIONS.md``, sections 3 to 5). The readers here change
nothing: they read a record or a graph and return numbers.

``nodal_balance`` reads the three terms of the balance of every unit over a
run: the change of its form, what its events carried and what flowed
between them. ``structural_frequencies`` and ``stages`` read the rate of
the events of a unit and its place in its own cycle. ``flow_chart`` reads
the flow of a graph in the chart of the engine, and ``as_one_unit`` what a
set of units adds up to when it is taken as one. ``parts_of`` reads the cut
of a medium, the sets of units that share every emission, and
``relational_coherence`` the share of its full relations that a medium
holds, as a whole, by unit, inside its parts and between them. ``words_of``
reads the word of every unit: the operators that the registered stages of
the run executed on it, in order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from tnfr.pulse.emission import (
    FloorEmissionEvent,
    _capacity,
    _form,
    _real,
    write_floor_pressures,
)
from tnfr.pulse.record import PulseEvent, PulseRun
from tnfr.pulse.resonance import FloorResonanceResult, _total

#: The record of a run of the law, from the staged law or from the kernel.
Run = FloorResonanceResult | PulseRun

__all__ = [
    "AggregateUnit",
    "FlowChart",
    "NodalBalance",
    "RelationalCoherence",
    "as_one_unit",
    "emission_times",
    "flow_chart",
    "nodal_balance",
    "parts_of",
    "relational_coherence",
    "stages",
    "structural_frequencies",
    "words_of",
]


@dataclass(frozen=True, slots=True)
class NodalBalance:
    """The nodal balance of one unit over a stretch.

    ``change`` is the form at the end minus the form at the start,
    ``by_events`` the sum of the jumps of the form at the events of the
    stretch and ``by_flow`` the sum of its changes between them.
    ``emissions`` counts the emissions of the unit and ``duration`` is the
    length of the stretch. In the set as it stands a form jumps at the
    emissions of its unit alone, each time by the boost.

    The three terms are read from one record, so ``change = by_events +
    by_flow`` holds by construction, up to rounding, and tests nothing.
    What the record can show is the jump of each event. That ``by_flow`` is
    the integral of the nodal row needs the row integrated apart from the
    law, from the forms after one event to those before the next.
    """

    unit: Any
    emissions: int
    duration: float
    change: float
    by_events: float
    by_flow: float

    @property
    def frequency(self) -> float:
        """Emissions of the unit per unit time over the stretch."""
        return self.emissions / self.duration

    @property
    def outflow_rate(self) -> float:
        """Mean rate at which form left the unit between events."""
        return -self.by_flow / self.duration

    @property
    def residual(self) -> float:
        """Rounding of the sum of the three terms, which is an identity."""
        return self.change - self.by_events - self.by_flow


@dataclass(frozen=True, slots=True)
class FlowChart:
    """The flow of one unit in the chart of the engine.

    ``capacity`` and ``pressure`` are the stored capacity and the computed
    pressure of the node, ``total`` its total conductance, sink included.
    The inverse rate of the unit is ``total / capacity`` and its outflow
    ``-pressure * total``. Its form changes at the rate
    ``capacity * pressure``, which is minus the outflow over the inverse
    rate.
    """

    unit: Any
    form: float
    capacity: float
    pressure: float
    total: float

    @property
    def inverse_rate(self) -> float:
        return self.total / self.capacity

    @property
    def outflow(self) -> float:
        return -self.pressure * self.total

    @property
    def form_rate(self) -> float:
        return self.capacity * self.pressure


@dataclass(frozen=True, slots=True)
class AggregateUnit:
    """A set of units taken as one unit.

    The inverse rate, the sink conductance and the conductance to every
    unit outside are the sums of those of its members, and the form is
    their mean, each counted by its inverse rate. ``flow`` is the sum over
    the members of the inverse rate times the rate of change of the form:
    what the set as a whole sends to its sinks and to the units outside.
    The relations inside the set do not enter it.
    """

    members: tuple[Any, ...]
    inverse_rate: float
    sink_conductance: float
    form: float
    relations: tuple[tuple[Any, float], ...]
    flow: float


@dataclass(frozen=True, slots=True)
class RelationalCoherence:
    """The share of its full relations that a medium holds.

    ``held`` is the sum of the relations of the pairs read and ``full`` the
    sum of their full conductances. ``by_unit`` gives every unit of those
    pairs the share that its own pairs hold. With a cut, ``inside`` gives
    the share that the pairs inside each part hold and ``between`` the share
    of the pairs that join two parts. A part with no pair inside it, and a
    cut with no pair between its parts, have ``None``.

    A relation is what the write remembers of the resonance of its two
    units, so the share is the resonance of the pairs, each counted by its
    full conductance. It is a ratio of two sums that add when units are
    taken as one, and no change of the chart of the law moves it.
    """

    held: float
    full: float
    by_unit: tuple[tuple[Any, float | None], ...]
    inside: tuple[float | None, ...] = ()
    between: float | None = None

    @property
    def value(self) -> float | None:
        """The share, or ``None`` for a medium with no pair."""
        return self.held / self.full if self.full > 0.0 else None


def _events(result: Any) -> tuple[FloorEmissionEvent | PulseEvent, ...]:
    if not isinstance(result, (FloorResonanceResult, PulseRun)):
        raise TypeError("result must be the record of a run of the law")
    return result.events


def emission_times(result: Run) -> dict[Any, tuple[float, ...]]:
    """The times of the emissions of every unit, in order."""
    times: dict[Any, list[float]] = {unit: [] for unit in result.units}
    for event in _events(result):
        for unit in event.targets:
            times[unit].append(event.time)
    return {unit: tuple(found) for unit, found in times.items()}


def structural_frequencies(
    result: Run, *, since: float | None = None
) -> dict[Any, float | None]:
    """The rate of the events of every unit over a run.

    The rate is read between the first and the last emission of the unit
    at or after ``since``: one less than their number over the time between
    them. It does not depend on where the stretch starts or ends inside a
    cycle. A unit with fewer than two such emissions has none to read.
    """
    least = None if since is None else _real(since, "since")
    found: dict[Any, float | None] = {}
    for unit, times in emission_times(result).items():
        kept = [time for time in times if least is None or time >= least]
        span = kept[-1] - kept[0] if len(kept) > 1 else 0.0
        found[unit] = (len(kept) - 1) / span if span > 0.0 else None
    return found


def stages(result: Run, *, at: float | None = None) -> dict[Any, float | None]:
    """The stage of every unit: its place in its own cycle.

    The stage is the time since the last emission of the unit over the
    period that it holds, a share of a turn, read at ``at`` or at the end of
    the run. It is not wrapped: a unit that is held past its period stands
    above one. A unit that has not emitted has no stage.

    The record keeps the memory of the end of the run, so ``at`` cannot lie
    before the last emission of a unit: the stage that the unit had then
    belongs to an earlier memory, and the reader refuses it.
    """
    if len(result.memory) != len(result.units):
        raise ValueError("the run kept no memory of emissions")
    clock = result.end_time if at is None else _real(at, "at")
    found: dict[Any, float | None] = {}
    for unit, (last, period) in zip(result.units, result.memory):
        if last is not None and clock < last:
            raise ValueError(
                "at lies before the last emission of a unit: the record keeps "
                "the memory of the end of the run"
            )
        found[unit] = None if last is None else (clock - last) / period
    return found


def nodal_balance(
    result: Run,
    start_forms: Mapping[Any, float],
    start_time: float,
) -> dict[Any, NodalBalance]:
    """The nodal balance of every unit over a run.

    ``start_forms`` are the forms of the units when the run started and
    ``start_time`` the clock then. The terms are read from the record: the
    jump of every form at every event, and its change between two events.
    """
    events = _events(result)
    units = result.units
    if set(start_forms) != set(units):
        raise ValueError("start_forms needs exactly one value per unit")
    begin = _real(start_time, "start time")
    duration = result.end_time - begin
    if duration <= 0.0:
        raise ValueError("the run has to end after its start")
    first = [_real(start_forms[unit], "form") for unit in units]
    before = list(first)
    jumped = [0.0] * len(units)
    flowed = [0.0] * len(units)
    count = dict.fromkeys(units, 0)
    for event in events:
        for place in range(len(units)):
            flowed[place] += event.forms_before[place] - before[place]
            jumped[place] += event.forms_after[place] - event.forms_before[place]
        before = list(event.forms_after)
        for unit in event.targets:
            count[unit] += 1
    for place in range(len(units)):
        flowed[place] += result.forms[place] - before[place]
    return {
        unit: NodalBalance(
            unit=unit,
            emissions=count[unit],
            duration=duration,
            change=result.forms[place] - first[place],
            by_events=jumped[place],
            by_flow=flowed[place],
        )
        for place, unit in enumerate(units)
    }


def flow_chart(graph: Any) -> dict[Any, FlowChart]:
    """The flow of every unit of ``graph`` in the chart of the engine.

    The pressure is computed again from the forms, through the pressure
    owner of the engine with its form term alone, and stored.
    """
    pressures = write_floor_pressures(graph)
    return {
        unit: FlowChart(
            unit=unit,
            form=_form(graph, unit),
            capacity=_capacity(graph, unit),
            pressure=pressure,
            total=_total(graph, unit),
        )
        for unit, pressure in pressures.items()
    }


def as_one_unit(graph: Any, members: Iterable[Any]) -> AggregateUnit:
    """What the units ``members`` of ``graph`` add up to, taken as one."""
    part = tuple(members)
    if not part or len(set(part)) != len(part):
        raise ValueError("a set of units names each of its members once")
    chart = flow_chart(graph)
    if any(unit not in chart for unit in part):
        raise ValueError("every member has to be a unit of the graph")
    inside = set(part)
    inverse = sink = moment = flow = 0.0
    outside: dict[Any, float] = {}
    for unit in part:
        one = chart[unit]
        inverse += one.inverse_rate
        moment += one.inverse_rate * one.form
        flow += one.inverse_rate * one.form_rate
        for other, data in graph[unit].items():
            weight = _real(data.get("weight", 1.0), "conductance")
            if other in inside:
                continue
            if other in chart:
                outside[other] = outside.get(other, 0.0) + weight
            else:
                sink += weight
    return AggregateUnit(
        members=part,
        inverse_rate=inverse,
        sink_conductance=sink,
        form=moment / inverse,
        relations=tuple(outside.items()),
        flow=flow,
    )


def parts_of(result: Run, *, since: float | None = None) -> tuple[tuple[Any, ...], ...]:
    """The cut of a medium: the sets of units that share every emission.

    Two units are in one part when they emitted at the same instants of the
    run, read at or after ``since``. A unit with no emission there is a
    part by itself. The parts come in the order of their first units.
    """
    events = _events(result)
    least = None if since is None else _real(since, "since")
    seen: dict[Any, list[int]] = {unit: [] for unit in result.units}
    for event, instant in zip(events, result.instants):
        if least is not None and event.time < least:
            continue
        for unit in event.targets:
            seen[unit].append(instant)
    groups: dict[tuple[int, ...], list[Any]] = {}
    parts: list[list[Any]] = []
    for unit in result.units:
        key = tuple(seen[unit])
        if not key:
            parts.append([unit])
        elif key in groups:
            groups[key].append(unit)
        else:
            groups[key] = [unit]
            parts.append(groups[key])
    return tuple(tuple(part) for part in parts)


def relational_coherence(
    graph: Any,
    pairs: Iterable[tuple[Any, Any]],
    full: float | Mapping[tuple[Any, Any], float],
    *,
    parts: Sequence[Sequence[Any]] | None = None,
) -> RelationalCoherence:
    """The share of their full conductance that the pairs of a medium hold.

    ``pairs`` are the pairs that can relate and ``full`` their full
    conductance, one number or one for each pair, in either order of its
    two units. The relation of a pair is the conductance of its edge in
    ``graph``, and a pair with no edge holds none. ``parts`` is a cut of the
    units of those pairs, as :func:`parts_of` gives it.
    """
    listed = [tuple(pair) for pair in pairs]
    if any(len(pair) != 2 or pair[0] == pair[1] for pair in listed):
        raise ValueError("a pair joins two different units")
    if len({frozenset(pair) for pair in listed}) != len(listed):
        raise ValueError("a pair of the medium is given twice")

    def full_of(pair: tuple[Any, ...]) -> float:
        if not isinstance(full, Mapping):
            return _real(full, "full conductance", positive=True)
        given = [full[key] for key in (pair, (pair[1], pair[0])) if key in full]
        if not given:
            raise ValueError("full needs one value for every pair of the medium")
        values = {_real(value, "full conductance", positive=True) for value in given}
        if len(values) != 1:
            raise ValueError("full gives a pair two values in its two orders")
        return values.pop()

    place: dict[Any, int] = {}
    if parts is not None:
        for index, part in enumerate(parts):
            for unit in part:
                if unit in place:
                    raise ValueError("a cut names every unit once")
                place[unit] = index
    held = total = 0.0
    unit_held: dict[Any, float] = {}
    unit_full: dict[Any, float] = {}
    count = 0 if parts is None else len(parts)
    inside_held, inside_full = [0.0] * count, [0.0] * count
    between_held = between_full = 0.0
    for pair in listed:
        left, right = pair
        if left not in graph or right not in graph:
            raise ValueError("a pair names a node that the graph does not hold")
        limit = full_of(pair)
        relation = 0.0
        if graph.has_edge(left, right):
            relation = _real(graph[left][right].get("weight", 1.0), "relation")
        if not 0.0 <= relation <= limit * (1.0 + 1e-12):
            raise ValueError("a relation lies between zero and its full conductance")
        held += relation
        total += limit
        for unit in pair:
            unit_held[unit] = unit_held.get(unit, 0.0) + relation
            unit_full[unit] = unit_full.get(unit, 0.0) + limit
        if parts is not None:
            if left not in place or right not in place:
                raise ValueError("a cut names every unit of the pairs")
            if place[left] == place[right]:
                inside_held[place[left]] += relation
                inside_full[place[left]] += limit
            else:
                between_held += relation
                between_full += limit
    return RelationalCoherence(
        held=held,
        full=total,
        by_unit=tuple((unit, unit_held[unit] / unit_full[unit]) for unit in unit_full),
        inside=tuple(
            (
                inside_held[index] / inside_full[index]
                if inside_full[index] > 0.0
                else None
            )
            for index in range(count)
        ),
        between=between_held / between_full if between_full > 0.0 else None,
    )


def words_of(result: Run) -> dict[Any, tuple[str, ...]]:
    """The word of every unit: the stages that a run executed on it, in order.

    A unit that emits executes Emission (``AL``). When an instant has
    closed, a unit that the exchange raises executes Expansion and then
    Coherence (``VAL``, ``IL``), and a unit that it lowers executes Silence
    (``SHA``). The word is read from the events and the exchanges of the
    record and holds the glyph codes of those stages. It is the whole word
    of the run, where the engine keeps the last operations of a node.

    The record has to be one of the set as it stands or of the law with
    its memory and no further option: a run with Reception, with the words
    of the named occurrences or with the making of units executes stages
    that this reader does not list. The exact kernel executes no stage: for
    its record the word is the one that the staged law executes on the same
    events.
    """
    events = _events(result)
    exchanged: dict[int, tuple[tuple[Any, float], ...]] = dict(result.exchanges)
    emitted: dict[int, list[Any]] = {}
    for event, instant in zip(events, result.instants):
        if isinstance(event, FloorEmissionEvent) and (
            event.receivers or event.dissonant or event.coherences or event.stepped
        ):
            raise ValueError("the run executed stages beyond those of the set")
        emitted.setdefault(instant, []).extend(event.targets)
    if isinstance(result, FloorResonanceResult) and (
        result.words or result.births or result.decisions
    ):
        raise ValueError("the run executed stages beyond those of the set")
    words: dict[Any, list[str]] = {unit: [] for unit in result.units}
    for instant in sorted(set(emitted) | set(exchanged)):
        for unit in emitted.get(instant, ()):
            words[unit].append("AL")
        for unit, steps in exchanged.get(instant, ()):
            if steps > 0.0:
                words[unit].extend(("VAL", "IL"))
            elif steps < 0.0:
                words[unit].append("SHA")
    return {unit: tuple(codes) for unit, codes in words.items()}
