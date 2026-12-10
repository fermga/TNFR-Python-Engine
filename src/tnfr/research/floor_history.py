"""The history of a medium on the research law of resonant relations.

A medium of floor units runs under ``run_floor_resonance`` with the memory
of emissions and the exchange of capacity. A unit that rises in an exchange
makes a unit: the registered derived member of Expansion (VAL), with the
form and the rate of its maker and no relation, which the registered
Coupling (UM) then relates to its maker. The law of resonant relations
returns at each exchange that made a unit, and this law continues it on the
medium with the new pair. It gives the new unit the last emission of its
maker and a period: the one that the new unit has alone, at the rate that
it took, when its maker holds its own period, and the period that its
maker took otherwise.

The law is not canonical. It supplies what the registered stages do not
derive: that every Expansion of the exchange makes a unit, the identity of
that unit, the ratio one of its form, its rate and the order in which it is
taken, the sink of the new unit and the pair that it adds to the medium.
Under this rule a new unit has no pair but the one with its maker, so the
pairs that a history adds close no cycle. Every stage runs under the live
grammar of the graph.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Iterable

import networkx as nx

from tnfr.research.floor_emission import FloorEmissionEvent, _capacity, _form, _real
from tnfr.research.floor_resonance import (
    _holds_own,
    _periods_alone,
    run_floor_resonance,
)

__all__ = ["FloorHistoryResult", "run_floor_history"]


@dataclass(frozen=True, slots=True)
class FloorHistoryResult:
    """Record of one history.

    ``units`` are the units at ``end_time``, those of the start first and
    then the new ones in the order of their births. ``events`` are the
    emissions in time order. ``births`` lists ``(time, maker, unit)`` for
    each birth, ``medium`` the pairs at ``end_time``, with the pair of every
    new unit and its maker after those of the start, and ``relations`` the
    conductances of the pairs that hold one. ``rates`` are the capacities of
    the units over their total conductances, and ``memory`` the time of the
    last emission of each unit, or ``None``, and the period that it holds.
    """

    units: tuple[Any, ...]
    events: tuple[FloorEmissionEvent, ...]
    births: tuple[tuple[float, Any, Any], ...]
    medium: tuple[tuple[Any, Any], ...]
    end_time: float
    forms: tuple[float, ...]
    relations: tuple[tuple[Any, Any, float], ...]
    rates: tuple[float, ...]
    memory: tuple[tuple[float | None, float], ...]


def run_floor_history(
    graph: Any,
    *,
    medium: Iterable[tuple[Any, Any]],
    full: float,
    share: float,
    floor: float,
    boost: float,
    horizon: float,
    step: float,
    exchange: float,
    gate: float | None = None,
    source_order: str = "post_val",
    most_units: int | None = None,
    tolerance: float = 1e-12,
) -> FloorHistoryResult:
    """Run a medium whose units are made at the Expansions of its exchange.

    ``graph`` holds floor units, as ``prepare_floor_units`` gives them, and
    ``medium`` the pairs that can be related at the start. The law of
    resonant relations runs with the memory of emissions, the weight of the
    periods and the exchange on the pairs, at the rise ``exchange``. Each
    unit that rises in an exchange makes one unit, named ``("unit", k)``
    with ``k`` counted from zero, with the rate of its maker after the rise
    or before it, by ``source_order``, and with the last emission of its
    maker. Where its maker holds the period that it has alone, the new
    unit holds its own at that rate, and it holds the period that its
    maker took otherwise. The run ends at ``horizon``, or at
    the first exchange after which the medium holds ``most_units`` units or
    more. The other arguments are those of ``run_floor_resonance``.
    """
    if type(graph) is not nx.Graph:
        raise TypeError("graph must be a simple undirected networkx Graph")
    if most_units is not None and (
        isinstance(most_units, bool)
        or not isinstance(most_units, int)
        or most_units < 1
    ):
        raise ValueError("most_units must be a positive integer or None")
    horizon = _real(horizon, "horizon", positive=True)
    pairs = [tuple(pair) for pair in medium]
    names = itertools.count()

    def name(_maker: Any) -> Any:
        fresh = ("unit", next(names))
        while fresh in graph:
            fresh = ("unit", next(names))
        return fresh

    start = _real(graph.graph.get("_t", 0.0), "graph clock")
    end = _real(start + horizon, "end time")
    events: list[FloorEmissionEvent] = []
    births: list[tuple[float, Any, Any]] = []
    memory: dict[Any, tuple[float | None, float]] | None = None
    while True:
        clock = _real(graph.graph.get("_t", start), "graph clock")
        if end - clock <= 0.0:
            break
        result = run_floor_resonance(
            graph,
            medium=pairs,
            full=full,
            share=share,
            floor=floor,
            boost=boost,
            horizon=end - clock,
            step=step,
            tolerance=tolerance,
            stage=True,
            gate=gate,
            rhythm=True,
            memory=memory,
            exchange=exchange,
            births=name,
            source_order=source_order,
        )
        events.extend(result.events)
        memory = dict(zip(result.units, result.memory))
        if not result.births:
            break
        alone = _periods_alone(graph, floor, boost)
        for maker, child in result.births:
            pairs.append((maker, child))
            since, held = memory[maker]
            if _holds_own(held, alone[maker][2]):
                # A maker that holds its own period makes a unit that
                # holds its own, at the rate that it took.
                held = alone[child][2]
            memory[child] = (since, held)
            births.append((result.end_time, maker, child))
        if most_units is not None and len(memory) >= most_units:
            break
    if memory is None:
        raise RuntimeError("the history did not run")
    # A last reading of the medium as it stands, with no flow.
    units = tuple(memory)
    relations = tuple(
        (left, right, _real(graph[left][right].get("weight", 1.0), "conductance"))
        for left, right in pairs
        if graph.has_edge(left, right) and graph[left][right].get("weight", 1.0) > 0.0
    )

    def total(unit: Any) -> float:
        return sum(
            _real(data.get("weight", 1.0), "conductance")
            for data in graph[unit].values()
        )

    return FloorHistoryResult(
        units=units,
        events=tuple(events),
        births=tuple(births),
        medium=tuple(pairs),
        end_time=_real(graph.graph.get("_t", start), "graph clock"),
        forms=tuple(_form(graph, unit) for unit in units),
        relations=relations,
        rates=tuple(_capacity(graph, unit) / total(unit) for unit in units),
        memory=tuple(memory[unit] for unit in units),
    )
