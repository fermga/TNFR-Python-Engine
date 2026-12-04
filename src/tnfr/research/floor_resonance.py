"""Relations that follow resonance, on the floor emission research law.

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

The law is not canonical. Its events are the registered Emission stages,
under the live grammar of the graph, and its weight is read with the
registered affinity. The write of a conductance is a rule of this law: no
registered operator rewrites or removes a relation, and the registered
Coupling (UM) creates one only toward an isolated unit or between two
components. The capacity of a unit keeps its ratio to its total
conductance.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import networkx as nx

from tnfr.constants.canonical import DELTA_PHI_MAX
from tnfr.metrics.phase_compatibility import compute_phase_coupling_strength
from tnfr.operators.network_stage import GraphTransactionSnapshot
from tnfr.research.floor_emission import (
    FloorEmissionEvent,
    _capacity,
    _form,
    _real,
    run_floor_emission,
    set_capacity_by_total_conductance,
    write_floor_phases,
)
from tnfr.utils import edge_version_update, mark_dnfr_prep_dirty

__all__ = ["FloorResonanceResult", "resonance_weight", "run_floor_resonance"]

# The registered affinity of two phases at the bound of U3.
_AFFINITY_AT_BOUND = compute_phase_coupling_strength(0.0, DELTA_PHI_MAX)


def resonance_weight(first: float, second: float) -> float:
    """Weight of the resonance of two stored phases, in ``[0, 1]``.

    The registered phase affinity above its value at the bound of U3, over
    what it can gain inside that bound.
    """
    affinity = compute_phase_coupling_strength(first, second)
    return max(0.0, (affinity - _AFFINITY_AT_BOUND) / (1.0 - _AFFINITY_AT_BOUND))


@dataclass(frozen=True, slots=True)
class FloorResonanceResult:
    """Record of one run.

    ``events`` are the events of ``run_floor_emission``. ``instants`` gives
    for each of them the number of its instant: the events that rewritten
    relations open at one time share it. ``rewrites`` lists for each event
    the pairs rewritten after it, as ``(left, right, weight, conductance)``.
    ``relations`` are the conductances of the pairs of the medium that are
    relations at ``end_time``, and ``forms`` the unit forms then.
    """

    units: tuple[Any, ...]
    events: tuple[FloorEmissionEvent, ...]
    instants: tuple[int, ...]
    rewrites: tuple[tuple[tuple[Any, Any, float, float], ...], ...]
    end_time: float
    forms: tuple[float, ...]
    relations: tuple[tuple[Any, Any, float], ...]


def run_floor_resonance(
    graph: Any,
    *,
    medium: Iterable[tuple[Any, Any]],
    full: float,
    share: float,
    floor: float,
    boost: float,
    horizon: float,
    step: float,
    tolerance: float = 1e-12,
    max_events: int | None = None,
) -> FloorResonanceResult:
    """Run floor emission while relations follow the resonance of their units.

    ``medium`` lists the pairs of units that can be related, ``full`` is the
    conductance of two units at equal phases and ``share``, in ``(0, 1]``,
    is the part of the way that a conductance moves at one rewriting. Every
    relation between two units at the start has to be a pair of the medium.
    Every unit needs a held neighbor whose form lies below ``floor``: the
    angle of a unit is read against the mean form of its held neighbors, as
    :func:`tnfr.research.floor_emission.write_floor_phases` reads it.

    Every event runs through ``run_floor_emission`` with a pressure share of
    one, so a unit emits when its outflow falls to its level. The stored
    phases are written when the first units of an instant stand at their
    levels, before any of them rises. After the Emission stages of an event
    each pair of the medium with a unit that emitted, and not yet rewritten
    at that instant, takes the conductance
    ``(1 - share) * conductance + share * full * weight``. An event at the
    same time that includes a unit which already emitted there opens a new
    instant. The capacity of a unit keeps its ratio to its total
    conductance.

    The other arguments are those of ``run_floor_emission``. ``max_events``
    counts its events. On failure the graph is restored.
    """
    if type(graph) is not nx.Graph:
        raise TypeError("graph must be a simple undirected networkx Graph")
    full = _real(full, "full conductance", positive=True)
    share = _real(share, "share", positive=True)
    if share > 1.0:
        raise ValueError("share must lie in (0, 1]")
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
    pairs: list[tuple[Any, Any]] = []
    for left, right in medium:
        if left not in order or right not in order or left == right:
            raise ValueError("medium must join two different units")
        pair = (left, right) if order[left] < order[right] else (right, left)
        if pair not in pairs:
            pairs.append(pair)
    possible = set(pairs)
    for left, right in graph.edges:
        if left in order and right in order:
            pair = (left, right) if order[left] < order[right] else (right, left)
            if pair not in possible:
                raise ValueError("every relation of two units must be in the medium")

    def total(unit: Any) -> float:
        return sum(
            _real(data.get("weight", 1.0), "conductance")
            for data in graph[unit].values()
        )

    intrinsic = {unit: _capacity(graph, unit) / total(unit) for unit in units}
    context: dict[str, Any] = {"clock": None, "phases": {}}
    written: set[tuple[Any, Any]] = set()
    emitted: set[Any] = set()
    counter = {"instant": -1}

    def read(_live: Any, emitters: tuple[Any, ...]) -> bool:
        clock = _real(graph.graph.get("_t", 0.0), "graph clock")
        if clock != context["clock"] or emitted.intersection(emitters):
            context["clock"] = clock
            context["phases"] = write_floor_phases(graph, floor=level, boost=rise)
            written.clear()
            emitted.clear()
            counter["instant"] += 1
        return False

    def rewrite(event: FloorEmissionEvent) -> tuple[tuple[Any, Any, float, float], ...]:
        emitted.update(event.targets)
        phases = context["phases"]
        changes: list[tuple[Any, Any, float, float]] = []
        for left, right in pairs:
            if (left, right) in written:
                continue
            if left not in event.targets and right not in event.targets:
                continue
            weight = resonance_weight(phases[left], phases[right])
            held = (
                _real(graph[left][right].get("weight", 1.0), "conductance")
                if graph.has_edge(left, right)
                else 0.0
            )
            value = _real((1.0 - share) * held + share * full * weight, "conductance")
            changes.append((left, right, weight, value))
            written.add((left, right))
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
    transaction = GraphTransactionSnapshot(graph)
    try:
        while max_events is None or len(events) < max_events:
            clock = _real(graph.graph.get("_t", start), "graph clock")
            if end - clock <= 0.0:
                break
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
            )
            if not result.events:
                break
            events.append(result.events[0])
            instants.append(counter["instant"])
            rewrites.append(rewrite(result.events[0]))
    except BaseException as failure:
        transaction.restore_after_failure(graph, failure)
        raise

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
    )
