"""Relations created at emissions, on the floor emission research law.

Units start on a declared medium of possible partners. When a unit reaches
its floor, and before it emits, the registered Coupling (UM) relates it to
every possible partner that its admission accepts: a unit inside the bound
of U3, in another component of the support, with every relation of the
units that write phase inside that bound. The event then runs on the new
support, so a new relation acts at the event that creates it.

With a declared pressure the floor reads the outflow of a unit, as in
``run_floor_emission``. A creation then changes the outflows of its two
units before any of them rises: the units that stand at their levels on the
new support emit, and a creation can lift its emitter above its level, in
which case no unit emits at that instant.

The law is not canonical. It supplies what the registered stage does not
derive in this set: the stored phase of a unit is written from the angle of
its form, the stored phase of a held neighbor is that of its unit, and the
conductance of a created relation is declared. The stage also scores a new
relation by its phases, by the Sense Index and by forms measured from the
zero of form, and admits it above a threshold. The set has neither a Sense
Index nor a zero of form, so the law sets that threshold to the value that
the phase part alone reaches at the bound of U3: the phase gate decides.
The stage pushes the stored phases toward each other and checks its gate
again. No rule of the set reads the stored phase, which is written from
form before every stage, so the law makes that push negligible. Every stage
runs under the live grammar of the graph.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

import networkx as nx

from tnfr.alias import set_attr
from tnfr.constants.aliases import ALIAS_THETA, ALIAS_VF
from tnfr.constants.canonical import DELTA_PHI_MAX
from tnfr.dynamics.dnfr import default_compute_delta_nfr
from tnfr.operators.coupling import Coupling
from tnfr.operators.network_stage import (
    GraphTransactionSnapshot,
    execute_coupling_stage,
)
from tnfr.research.floor_emission import (
    ConductanceLaw,
    FloorEmissionEvent,
    _capacity,
    _configured,
    _form,
    _real,
    run_floor_emission,
)
from tnfr.utils import edge_version_update, mark_dnfr_prep_dirty

__all__ = ["FloorAssemblyResult", "run_floor_assembly"]

_QUARTER = DELTA_PHI_MAX / (2.0 * math.pi)
# Half of the link score is the phase affinity, which is one half at the
# bound of U3.
_PHASE_SCORE_AT_BOUND = 0.25
# The registered contract asks a positive phase push.
_NEGLIGIBLE_PUSH = 1e-9
_RELATIVE = 1e-12


@dataclass(frozen=True, slots=True)
class FloorAssemblyResult:
    """Record of one run.

    ``created`` lists ``(time, emitter, partner)`` for each relation in the
    order of its creation, and ``refused`` counts the pairs inside the bound
    of U3 that the admission of the stage did not accept. ``forms`` are the
    unit forms at ``end_time``.
    """

    units: tuple[Any, ...]
    events: tuple[FloorEmissionEvent, ...]
    created: tuple[tuple[float, Any, Any], ...]
    refused: int
    end_time: float
    forms: tuple[float, ...]


def run_floor_assembly(
    graph: Any,
    *,
    medium: Iterable[tuple[Any, Any]],
    relation: float,
    floor: float,
    boost: float,
    horizon: float,
    step: float,
    tolerance: float = 1e-12,
    two_way: bool = True,
    reception: float | None = None,
    holding: float | None = None,
    exchange: float | None = None,
    conductance: ConductanceLaw | None = None,
    pressure: float | None = None,
) -> FloorAssemblyResult:
    """Run floor emission while emissions create relations on ``medium``.

    ``medium`` lists the pairs of units that can become related and
    ``relation`` is the conductance of a created relation. Every unit needs
    a held neighbor whose form lies below ``floor``: the angle of a unit is
    read against the mean form of its held neighbors, as for the holding
    event of ``run_floor_emission``.

    When units reach their floors, each of them is offered its possible
    partners in the order of ``medium``. A partner is requested from the
    registered Coupling stage when it is within a quarter turn of the
    emitter, no chain of relations joins the two, and every relation of the
    units that write phase lies within a quarter turn: the emitter alone
    with ``two_way`` off, and also its partner and the units already related
    to it with ``two_way`` on, which is the registered default. The stage
    runs with its capacity and pressure channels off, with its link
    threshold at the phase score of the bound of U3 and with a negligible
    push of stored phase. A request that the
    stage refuses fails the run. The capacity of a unit keeps its ratio to
    its total conductance when it gains a relation.

    The other arguments are those of ``run_floor_emission``, which executes
    every event. With a conductance law the created relations move and no
    other pair becomes a relation. With ``pressure`` the floor reads that
    share of the relations of a unit, the partners are offered to the units
    whose outflows stand at their levels, and the event runs for the units
    at their levels on the new support, which need not be those units. On
    failure the graph is restored.
    """
    if type(graph) is not nx.Graph:
        raise TypeError("graph must be a simple undirected networkx Graph")
    if type(two_way) is not bool:
        raise TypeError("two_way must be a bool")
    relation = _real(relation, "relation", positive=True)
    level = _real(floor, "floor")
    rise = _real(boost, "boost", positive=True)
    horizon = _real(horizon, "horizon", positive=True)

    units = tuple(node for node in graph if _capacity(graph, node) > 0.0)
    order = {node: place for place, node in enumerate(units)}
    possible: dict[Any, list[Any]] = {node: [] for node in units}
    for left, right in medium:
        if left not in order or right not in order or left == right:
            raise ValueError("medium must join two different units")
        if right not in possible[left]:
            possible[left].append(right)
            possible[right].append(left)

    held: dict[Any, tuple[Any, ...]] = {}
    rests: dict[Any, float] = {}
    for unit in units:
        sinks = tuple(other for other in graph[unit] if other not in order)
        weight = sum(
            _real(graph[unit][sink]["weight"], "conductance") for sink in sinks
        )
        if weight <= 0.0:
            raise ValueError("every unit needs a held neighbor")
        rests[unit] = (
            sum(graph[unit][sink]["weight"] * _form(graph, sink) for sink in sinks)
            / weight
        )
        if level <= rests[unit]:
            raise ValueError("the floor must lie above the rest form of every unit")
        held[unit] = sinks

    def angle(unit: Any) -> float:
        span = level + rise - rests[unit]
        return math.log(span / (_form(graph, unit) - rests[unit])) / math.log(
            span / (level - rests[unit])
        )

    def apart(first: Any, second: Any) -> float:
        gap = abs(angle(first) - angle(second)) % 1.0
        return min(gap, 1.0 - gap)

    def relatives(unit: Any) -> list[Any]:
        return [other for other in graph[unit] if other in order]

    def bounded(unit: Any) -> bool:
        return all(apart(unit, other) <= _QUARTER for other in relatives(unit))

    def admits(emitter: Any, partner: Any) -> bool:
        if not bounded(emitter):
            return False
        if not two_way:
            return True
        return bounded(partner) and all(bounded(other) for other in relatives(emitter))

    def total(unit: Any) -> float:
        return sum(
            _real(data["weight"], "conductance") for data in graph[unit].values()
        )

    created: list[tuple[float, Any, Any]] = []
    counters = {"refused": 0}
    handled: set[float] = set()

    def relate(emitter: Any, partner: Any, clock: float) -> None:
        for unit in units:
            phase = 2.0 * math.pi * (angle(unit) % 1.0)
            set_attr(graph.nodes[unit], ALIAS_THETA, phase)
            for sink in held[unit]:
                set_attr(graph.nodes[sink], ALIAS_THETA, phase)
        shapes = tuple(_form(graph, unit) for unit in units)
        capacities = {unit: _capacity(graph, unit) for unit in units}
        before = {unit: total(unit) for unit in (emitter, partner)}
        flags = {
            "UM_SYNC_VF": False,
            "UM_STABILIZE_DNFR": False,
            "UM_BIDIRECTIONAL": two_way,
            "UM_COMPAT_THRESHOLD": _PHASE_SCORE_AT_BOUND,
        }
        with _configured(graph, {"UM_theta_push": _NEGLIGIBLE_PUSH}, flags):
            execute_coupling_stage(
                graph,
                Coupling(),
                (emitter,),
                potential_partner=partner,
                potential_scope="disjoint_components",
                compute_delta_nfr=default_compute_delta_nfr,
            )
        if not graph.has_edge(emitter, partner):
            raise RuntimeError("Coupling did not create the requested relation")
        if tuple(_form(graph, unit) for unit in units) != shapes or any(
            _capacity(graph, unit) != capacity for unit, capacity in capacities.items()
        ):
            raise RuntimeError("Coupling changed a form or a capacity")
        with edge_version_update(graph):
            graph[emitter][partner]["weight"] = relation
        for unit in (emitter, partner):
            scaled = capacities[unit] * (before[unit] + relation) / before[unit]
            set_attr(graph.nodes[unit], ALIAS_VF, _real(scaled, "capacity"))
        mark_dnfr_prep_dirty(graph)
        created.append((clock, emitter, partner))

    def create(_live: Any, emitters: tuple[Any, ...]) -> bool:
        clock = _real(graph.graph.get("_t", 0.0), "graph clock")
        if clock in handled:
            return False
        handled.add(clock)
        made = False
        for emitter in emitters:
            for partner in possible[emitter]:
                if partner in emitters or graph.has_edge(emitter, partner):
                    continue
                if partner in nx.node_connected_component(graph, emitter):
                    continue
                if apart(emitter, partner) > _QUARTER:
                    continue
                if not admits(emitter, partner):
                    counters["refused"] += 1
                    continue
                relate(emitter, partner, clock)
                made = True
        return made

    start = _real(graph.graph.get("_t", 0.0), "graph clock")
    end = _real(start + horizon, "end time")
    events: list[FloorEmissionEvent] = []
    transaction = GraphTransactionSnapshot(graph)
    try:
        while True:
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
                reception=reception,
                conductance=conductance,
                holding=holding,
                exchange=exchange,
                before_event=create,
                pressure=pressure,
            )
            events.extend(result.events)
            if not result.events and not result.interrupted:
                break
    except BaseException as failure:
        transaction.restore_after_failure(graph, failure)
        raise

    return FloorAssemblyResult(
        units=units,
        events=tuple(events),
        created=tuple(created),
        refused=counters["refused"],
        end_time=_real(graph.graph.get("_t", start), "graph clock"),
        forms=tuple(_form(graph, unit) for unit in units),
    )
