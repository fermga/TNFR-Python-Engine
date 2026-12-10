"""Emission at a local floor on the default form row.

The flow and the emission of the pulse law, the reference law of the canon
since 2026-12-09 (``theory/PULSE_FOUNDATIONS.md``). Between events every
form follows the default pressure with its form term alone, under held
capacity and support. A node of zero capacity is a held sink. When the form
of a unit falls to its floor, the registered Emission (AL) executes on it
through the atomic pointwise stage, under live grammar.

The rule that opens an Emission reads the form of its own node and, with a
declared pressure, its relations. No selector, Sense Index or stored
pressure takes part in the decision. The set as it stands is the floor on
the pressure with the rules of :mod:`tnfr.pulse.resonance`, which
:func:`tnfr.pulse.law.run_pulse` runs. The other options of this module,
described below, are research options that the set does not hold. The law
is a selected one, and nothing shows that it is the only one that fits the
base.

With a declared reception mix, every unit related to an emitter then executes
the registered Reception (EN) with those emitters as its explicit sources: it
reads the form they emitted.

With a declared holding window, a unit related to an emitter and within that
share of a turn of it executes that Reception at a mix of one: it takes the
emitted form. The angle of a unit is read from its form.

With a declared exchange, each emission moves capacity along its relations:
every related unit executes the registered Expansion (VAL) and the emitter
the registered Silence (SHA), by reciprocal steps. The registered grammar
admits repeated Expansion only with a stabilizer, so each Expansion is
followed by the registered Coherence (IL), which changes nothing that this
law reads.

With a declared pressure the floor reads a share of the pressure of a unit
and not its form alone: a unit emits when its sink term plus that share of
the excess of its form over its relations falls to the level of a unit
alone. An emission then lowers that sum at every unit related to the
emitter and can open its Emission at the same instant.

The angle of a unit is a chart of its form, so the form row is a row for
the angles. With a declared consensus the law carries that angle as the
stored phase. A unit related to an emitter and within the U3 gate of it
then executes the registered Coupling (UM) on its relations, which moves
its stored phase toward its compatible neighbors, and the law moves its
form by the dilation that keeps the form the chart of the phase.

With a declared cycle every unit that emits then executes the registered
Coherence (IL), and a unit related to an emitter that did not emit and lies
outside the U3 gate of it executes the registered Dissonance (OZ) when the
live grammar admits it. With its neighbors held the pressure of a unit is a
chart of its form, and the law carries each of those writes of stored
pressure into the form of its unit.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Collection, Iterable, Iterator, Mapping, Sequence

import networkx as nx

from tnfr._exact_time import finite_represented_real
from tnfr.alias import get_attr, set_attr
from tnfr.constants import inject_defaults
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_EPI, ALIAS_THETA, ALIAS_VF
from tnfr.constants.canonical import DELTA_PHI_MAX
from tnfr.dynamics.dnfr import default_compute_delta_nfr
from tnfr.dynamics.integrators import rk4_coupled_step
from tnfr.operators._capacity_rails import capacity_within_rails, resolve_capacity_rails
from tnfr.operators.coherence import Coherence
from tnfr.operators.coupling import Coupling
from tnfr.operators.dissonance import Dissonance
from tnfr.operators.emission import Emission
from tnfr.operators.expansion import Expansion
from tnfr.operators.grammar import validate_candidate
from tnfr.operators.network_stage import (
    GraphTransactionSnapshot,
    NetworkStageResult,
    execute_coupling_stage,
    execute_dissonance_stage,
    execute_neighbor_stage,
    execute_pointwise_stage,
)
from tnfr.operators.reception import Reception
from tnfr.operators.silence import Silence
from tnfr.types import require_finite_real_scalar_epi
from tnfr.utils import angle_diff, edge_version_update, mark_dnfr_prep_dirty

__all__ = [
    "ConductanceLaw",
    "FloorEmissionEvent",
    "FloorEmissionResult",
    "commit_floor_phases",
    "commit_floor_pressures",
    "prepare_floor_units",
    "run_floor_emission",
    "set_capacity_by_total_conductance",
    "write_floor_phases",
    "write_floor_pressures",
]

_FORM_ONLY = {"phase": 0.0, "epi": 1.0, "vf": 0.0, "topo": 0.0}
_MAX_BISECTIONS = 200
_RELATIVE = 1e-12
# The registered U3 limit as a share of a turn.
_QUARTER = DELTA_PHI_MAX / math.tau
# Coupling on its relations alone: one phase write on its target.
_PHASE_ONLY = {
    "UM_BIDIRECTIONAL": False,
    "UM_FUNCTIONAL_LINKS": False,
    "UM_STABILIZE_DNFR": False,
    "UM_SYNC_VF": False,
}
# Half of the link score of Coupling is the phase affinity, which is one
# half at the bound of U3.
_PHASE_SCORE_AT_BOUND = 0.25
# The registered contract of Coupling asks a positive phase push.
_NEGLIGIBLE_PUSH = 1e-9


@dataclass(frozen=True, slots=True)
class ConductanceLaw:
    """A conductance relaxes toward a gain times the form difference.

    For two units of forms ``x`` and ``y`` joined by the conductance ``k``,
    ``dk/dt = rate * (gain * abs(x - y) - k)``. It reads the two forms and
    its own value.
    """

    rate: float
    gain: float


@dataclass(frozen=True, slots=True)
class FloorEmissionEvent:
    """One atomic Emission stage and the forms of all units around it.

    ``receivers`` are the units that executed Reception after it, in the
    order of the units, and ``held`` those among them that took the emitted
    form inside the holding window. ``receptions`` has one stage per
    distinct set of emitting sources and mix. ``forms_after`` follows every
    stage of the event. ``conductances`` are those of the moving pairs at
    the event, in the order of the result. ``exchanges`` are the Expansion
    and Silence stages of a declared exchange and ``capacities`` the unit
    capacities after them. ``stepped`` are the units that executed the
    Coupling stage of a declared consensus, ``turns`` the moves of their
    phases in turns and ``couplings`` that stage. Under a floor that reads
    pressure, ``targets`` are all the units that emitted at this instant,
    ``stage`` is the first Emission stage and ``waves`` are the further
    ones, each on the units that the stage before it brought to their
    floor. ``coherences`` is the Coherence stage of a declared cycle, on the
    units that emitted. ``dissonant`` are the units that then executed
    Dissonance, ``dissonances`` that stage, and ``refused`` the units whose
    Dissonance the live grammar refused, each with the rules that refused
    it.
    """

    time: float
    targets: tuple[Any, ...]
    forms_before: tuple[float, ...]
    forms_after: tuple[float, ...]
    stage: NetworkStageResult
    receivers: tuple[Any, ...] = ()
    receptions: tuple[NetworkStageResult, ...] = ()
    conductances: tuple[float, ...] = ()
    held: tuple[Any, ...] = ()
    exchanges: tuple[NetworkStageResult, ...] = ()
    capacities: tuple[float, ...] = ()
    stepped: tuple[Any, ...] = ()
    turns: tuple[float, ...] = ()
    couplings: tuple[NetworkStageResult, ...] = ()
    waves: tuple[NetworkStageResult, ...] = ()
    coherences: tuple[NetworkStageResult, ...] = ()
    dissonant: tuple[Any, ...] = ()
    dissonances: tuple[NetworkStageResult, ...] = ()
    refused: tuple[tuple[Any, tuple[str, ...]], ...] = ()


@dataclass(frozen=True, slots=True)
class FloorEmissionResult:
    """Record of one run. ``forms`` are the unit forms at ``end_time``.

    ``steps`` counts the accepted RK4 steps and ``evaluations`` every RK4
    step, including those spent locating a crossing. The numerical error of
    the flow is not certified. With a conductance law, ``pairs`` are the
    moving relations and ``conductances`` their values at ``end_time``.
    ``capacities`` are the unit capacities at ``end_time``. ``interrupted``
    says that a ``before_event`` hook changed the graph and the run stopped
    at an event that it did not execute.
    """

    units: tuple[Any, ...]
    floors: tuple[float, ...]
    boost: float
    reception: float | None
    start_time: float
    end_time: float
    forms: tuple[float, ...]
    events: tuple[FloorEmissionEvent, ...]
    step: float
    tolerance: float
    steps: int
    evaluations: int
    conductance: ConductanceLaw | None = None
    pairs: tuple[tuple[Any, Any], ...] = ()
    conductances: tuple[float, ...] = ()
    holding: float | None = None
    exchange: float | None = None
    capacities: tuple[float, ...] = ()
    interrupted: bool = False
    consensus: float | None = None
    pressure: float | None = None
    cycle: float | None = None


def _real(value: Any, label: str, *, positive: bool = False) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{label} must be a real number, not a Boolean")
    admitted = finite_represented_real(value, label)[0]
    if positive and admitted <= 0.0:
        raise ValueError(f"{label} must be positive")
    return admitted


def _form(graph: Any, node: Any) -> float:
    form: float = get_attr(
        graph.nodes[node],
        ALIAS_EPI,
        0.0,
        strict=True,
        conv=require_finite_real_scalar_epi,
    )
    return form


def _capacity(graph: Any, node: Any) -> float:
    capacity = _real(get_attr(graph.nodes[node], ALIAS_VF, 0.0), "capacity")
    if capacity < 0.0:
        raise ValueError("capacity must be nonnegative")
    return capacity


def _pressure(graph: Any, node: Any) -> float:
    return _real(get_attr(graph.nodes[node], ALIAS_DNFR, 0.0), "stored pressure")


def _support(graph: Any, *, zero: bool = False) -> tuple[Any, ...]:
    """Edges with their conductances; ``zero`` admits a vanishing one."""
    support = tuple(
        (left, right, _real(data.get("weight", 1.0), "conductance"))
        for left, right, data in graph.edges(data=True)
    )
    for _left, _right, weight in support:
        if weight < 0.0 or (weight == 0.0 and not zero):
            raise ValueError("conductance must be positive")
    return support


@contextmanager
def _configured(
    graph: Any, factors: Mapping[str, float], flags: Mapping[str, Any] | None = None
) -> Iterator[None]:
    """Configure operator factors and graph flags for the stages inside."""
    absent = object()
    names = ("GLYPH_FACTORS", *(flags or {}))
    before = {name: graph.graph.get(name, absent) for name in names}
    held = before["GLYPH_FACTORS"]
    graph.graph["GLYPH_FACTORS"] = {
        **({} if held is absent else dict(held)),
        **factors,
    }
    graph.graph.update(flags or {})
    try:
        yield
    finally:
        for name, value in before.items():
            if value is absent:
                graph.graph.pop(name, None)
            else:
                graph.graph[name] = value


def _refuse_beyond_rails(graph: Any, moves: Iterable[tuple[float, float]]) -> None:
    """Refuse an exchange that the configured rails of capacity would cut.

    ``moves`` gives, for each unit that moves, its capacity and the one that
    the exchange declares. The registered stages write a capacity under the
    rails ``VF_MIN`` and ``VF_MAX`` of the graph: from inside them a
    proposal beyond a rail is the rail, which is not the declared capacity.
    The capacity of a unit is its rate times its total conductance, so the
    rails bound that product and not the rate. A graph that
    ``prepare_floor_units`` prepares declares no ceiling, so only a graph
    with rails declared otherwise meets this refusal.
    """
    rails = resolve_capacity_rails(graph.graph)
    for held, declared in moves:
        if capacity_within_rails(held, declared, rails) != declared:
            raise ValueError(
                "the exchange carries a capacity across a configured rail: "
                "declare rails of capacity, VF_MIN and VF_MAX, that hold the run"
            )


def _detached(graph: Any, support: tuple[Any, ...]) -> Any:
    """Rebuild the consumed state: forms, capacities, conductances, weights."""
    detached: Any = nx.Graph()
    detached.add_nodes_from(graph)
    for left, right, weight in support:
        detached.add_edge(left, right, weight=weight)
    inject_defaults(detached)
    if "DNFR_WEIGHTS" in graph.graph:
        detached.graph["DNFR_WEIGHTS"] = dict(graph.graph["DNFR_WEIGHTS"])
    for node in graph:
        data = detached.nodes[node]
        set_attr(data, ALIAS_EPI, _form(graph, node))
        set_attr(data, ALIAS_VF, _capacity(graph, node))
        set_attr(data, ALIAS_THETA, 0.0)
    return detached


def set_capacity_by_total_conductance(
    graph: Any, intrinsic: Mapping[Any, float]
) -> dict[Any, float]:
    """Set the capacity of each listed node to its rate times its conductance.

    The default form row divides the pull of every neighbor by the total
    conductance of the node. With this capacity the pull of a neighbor is the
    intrinsic rate times the conductance of that relation, whatever the other
    relations of the node. ``intrinsic`` maps each node to a positive rate;
    nodes outside it keep their capacity. Returns the capacities written.
    """
    if type(graph) is not nx.Graph:
        raise TypeError("graph must be a simple undirected networkx Graph")
    capacities = {}
    for node, rate in intrinsic.items():
        if node not in graph:
            raise ValueError("every listed node must belong to the graph")
        weights = [
            _real(data.get("weight", 1.0), "conductance")
            for data in graph[node].values()
        ]
        if any(weight < 0.0 for weight in weights):
            raise ValueError("conductance must be nonnegative")
        total = sum(weights)
        if total <= 0.0:
            raise ValueError("a listed node needs a positive total conductance")
        capacities[node] = _real(
            _real(rate, "intrinsic rate", positive=True) * total, "capacity"
        )
    for node, capacity in capacities.items():
        set_attr(graph.nodes[node], ALIAS_VF, capacity)
    return capacities


def prepare_floor_units(
    support: Any,
    *,
    coupling: float,
    sink: float,
    forms: Sequence[float],
    boost: float,
    intrinsic: float = 1.0,
    reception: float | None = None,
) -> Any:
    """Return a graph of units, each joined to a held sink of its own.

    The nodes of ``support`` become the units, in its order, and its edges
    the relations, each with the conductance ``coupling``. A zero coupling
    prepares potential relations for a conductance law. Every unit gets
    the node ``("sink", unit)`` of zero capacity and form ``sink``, joined by
    a unit conductance. ``forms`` gives the unit forms in node order. The
    capacity of a unit is ``intrinsic`` times its total conductance.

    The graph is configured for ``run_floor_emission``: the default pressure
    with its form term alone, Emission with ``boost``, Reception with
    ``reception`` when given, and grammar rejections raised. It declares
    no ceiling of capacity, ``VF_MAX`` at infinity: the capacity of a unit
    is its rate times its total conductance, so a finite ceiling would
    bound that product and not the rate, and the nodal row gives a
    capacity no upper bound.
    """
    if type(support) is not nx.Graph:
        raise TypeError("support must be a simple undirected networkx Graph")
    units = tuple(support)
    if not units or len(forms) != len(units):
        raise ValueError("forms needs one value per unit of a nonempty support")
    coupling = _real(coupling, "coupling")
    if coupling < 0.0:
        raise ValueError("coupling must be nonnegative")
    level = _real(sink, "sink")
    factors = {"AL_boost": _real(boost, "boost", positive=True)}
    if reception is not None:
        factors["EN_mix"] = _real(reception, "reception", positive=True)
        if factors["EN_mix"] > 1.0:
            raise ValueError("reception must lie in (0, 1]")

    graph: Any = nx.Graph()
    graph.add_nodes_from(units)
    graph.add_nodes_from(("sink", unit) for unit in units)
    for left, right in support.edges:
        if left == right:
            raise ValueError("a unit cannot be related to itself")
        graph.add_edge(left, right, weight=coupling)
    for unit in units:
        graph.add_edge(unit, ("sink", unit), weight=1.0)
    inject_defaults(graph)
    graph.graph.update(
        DNFR_WEIGHTS=dict(_FORM_ONLY),
        GLYPH_FACTORS=factors,
        GRAMMAR_REJECTION_MODE="raise",
        VF_MAX=math.inf,
    )
    for unit, form in zip(units, forms):
        set_attr(graph.nodes[unit], ALIAS_EPI, _real(form, "form"))
        set_attr(graph.nodes[unit], ALIAS_THETA, 0.0)
        held = graph.nodes[("sink", unit)]
        set_attr(held, ALIAS_EPI, level)
        set_attr(held, ALIAS_VF, 0.0)
        set_attr(held, ALIAS_THETA, 0.0)
    set_capacity_by_total_conductance(graph, dict.fromkeys(units, intrinsic))
    return graph


def _free_falls(
    graph: Any, floor: float | Mapping[Any, float], boost: float
) -> dict[Any, tuple[float, float, float]]:
    """Rest form, span and turn of the free fall of every unit of ``graph``.

    The rest form of a unit is the conductance-weighted mean form of its held
    neighbors. The span is the height of its raised form above that rest
    form, and the turn is the logarithm of the span over the height of its
    floor.
    """
    boost = _real(boost, "boost", positive=True)
    units = [node for node in graph if _capacity(graph, node) > 0.0]
    if isinstance(floor, Mapping):
        if set(floor) != set(units):
            raise ValueError("floor needs exactly one value per unit")
        floors = {node: _real(floor[node], "floor") for node in units}
    else:
        floors = dict.fromkeys(units, _real(floor, "floor"))
    falls = {}
    for unit in units:
        total = moment = 0.0
        for other, data in graph[unit].items():
            if _capacity(graph, other) == 0.0:
                weight = _real(data.get("weight", 1.0), "conductance")
                total += weight
                moment += weight * _form(graph, other)
        if total <= 0.0:
            raise ValueError("a phase needs a held neighbor for every unit")
        rest = moment / total
        if floors[unit] <= rest:
            raise ValueError(
                "a phase needs every floor above the rest form of its unit"
            )
        span = floors[unit] + boost - rest
        falls[unit] = (rest, span, math.log(span / (floors[unit] - rest)))
    return falls


def write_floor_phases(
    graph: Any, *, floor: float | Mapping[Any, float], boost: float
) -> dict[Any, float]:
    """Write the stored phase of every unit from the angle of its form.

    The angle of a unit is the share of the free fall from its raised form to
    its floor that its form has covered, read against its rest form. Its
    stored phase is that share of a full turn, so a unit that just rose
    stands at phase zero. The form row of the set is a row for these angles:
    a phase written here stays the angle of the form while only that row and
    Emission act.

    A held node has no rhythm. Each one has to belong to a single unit and
    takes the phase half a turn from it, outside every U3 gate, so that no
    registered stage reads it as a source of phase. Returns the phases
    written to the units.
    """
    if type(graph) is not nx.Graph:
        raise TypeError("graph must be a simple undirected networkx Graph")
    phases: dict[Any, float] = {}
    for unit, (rest, span, turn) in _free_falls(graph, floor, boost).items():
        height = _form(graph, unit) - rest
        if height <= 0.0:
            raise ValueError("a phase needs every form above the rest form of its unit")
        phases[unit] = math.tau * ((math.log(span / height) / turn) % 1.0)
    held: dict[Any, float] = {}
    for unit, phase in phases.items():
        for other in graph[unit]:
            if _capacity(graph, other) == 0.0:
                if other in held:
                    raise ValueError("a held node has to belong to a single unit")
                held[other] = (phase + math.pi) % math.tau
    for node, phase in (*phases.items(), *held.items()):
        set_attr(graph.nodes[node], ALIAS_THETA, phase)
    return phases


def commit_floor_phases(
    graph: Any,
    written: Mapping[Any, float],
    *,
    floor: float | Mapping[Any, float],
    boost: float,
) -> dict[Any, float]:
    """Move each form by the dilation that the move of its stored phase asks.

    ``written`` are the phases that :func:`write_floor_phases` returned before
    a registered stage moved some of them. A unit whose stored phase moved by
    a share of a turn has its height above its rest form multiplied by the
    factor that gives its angle the same move, and every phase is then
    written again from the forms. Returns the moves, in turns, of the units
    that moved.

    The dilation is a rule of this law and no registered operator: it keeps
    the form the chart of the phase.
    """
    if type(graph) is not nx.Graph:
        raise TypeError("graph must be a simple undirected networkx Graph")
    falls = _free_falls(graph, floor, boost)
    if set(written) != set(falls):
        raise ValueError("written phases need exactly one value per unit")
    moves: dict[Any, float] = {}
    for unit in falls:
        before = _real(written[unit], "written phase")
        stored = _real(get_attr(graph.nodes[unit], ALIAS_THETA, 0.0), "stored phase")
        move = angle_diff(stored, before) / math.tau
        if move != 0.0:
            moves[unit] = move
    forms = {
        unit: _real(
            falls[unit][0]
            + (_form(graph, unit) - falls[unit][0]) * math.exp(-falls[unit][2] * move),
            "form",
        )
        for unit, move in moves.items()
    }
    for unit, form in forms.items():
        set_attr(graph.nodes[unit], ALIAS_EPI, form)
    write_floor_phases(graph, floor=floor, boost=boost)
    mark_dnfr_prep_dirty(graph)
    return moves


def write_floor_pressures(graph: Any) -> dict[Any, float]:
    """Refresh the stored pressure of every unit and return it.

    The default pressure of a unit, with its form term alone, is the
    conductance-weighted mean form of its neighbors minus its own form. With
    its neighbors held it is a chart of the form of the unit. The graph has
    to configure that pressure, as :func:`prepare_floor_units` does.
    """
    if type(graph) is not nx.Graph:
        raise TypeError("graph must be a simple undirected networkx Graph")
    default_compute_delta_nfr(graph)
    if dict(graph.graph["_DNFR_META"]["weights_norm"]) != _FORM_ONLY:
        raise ValueError(
            "the default pressure must be configured with its form term alone"
        )
    return {
        node: _pressure(graph, node) for node in graph if _capacity(graph, node) > 0.0
    }


def commit_floor_pressures(
    graph: Any, written: Mapping[Any, float]
) -> dict[Any, float]:
    """Move each form by the change of the stored pressure of its unit.

    ``written`` are the pressures that :func:`write_floor_pressures` returned
    before a registered stage, run without a pressure refresh, wrote others.
    A unit whose stored pressure changed takes the form at which the default
    pressure has the written value while its neighbors keep their forms: its
    form moves by minus that change. Every pressure is then refreshed, and
    the moves of form are returned.

    The move is a rule of this law and no registered operator: it keeps the
    stored pressure the pressure of the forms. Units that changed in one
    stage move together, each against the forms that its neighbors had.
    """
    if type(graph) is not nx.Graph:
        raise TypeError("graph must be a simple undirected networkx Graph")
    units = [node for node in graph if _capacity(graph, node) > 0.0]
    if set(written) != set(units):
        raise ValueError("written pressures need exactly one value per unit")
    moves: dict[Any, float] = {}
    for unit in units:
        change = _pressure(graph, unit) - _real(written[unit], "written pressure")
        if change != 0.0:
            moves[unit] = -change
    forms = {
        unit: _real(_form(graph, unit) + move, "form") for unit, move in moves.items()
    }
    for unit, form in forms.items():
        set_attr(graph.nodes[unit], ALIAS_EPI, form)
    mark_dnfr_prep_dirty(graph)
    default_compute_delta_nfr(graph)
    return moves


def _unforced(graph: Any) -> bool:
    gamma = graph.graph.get("GAMMA")
    if gamma is None:
        return True
    return isinstance(gamma, Mapping) and gamma.get("type", "none") == "none"


def run_floor_emission(
    graph: Any,
    *,
    floor: float | Mapping[Any, float],
    boost: float,
    horizon: float,
    step: float,
    tolerance: float = 1e-12,
    max_events: int | None = None,
    reception: float | None = None,
    conductance: ConductanceLaw | None = None,
    holding: float | None = None,
    exchange: float | None = None,
    before_event: Callable[[Any, tuple[Any, ...]], bool] | None = None,
    consensus: float | None = None,
    pressure: float | None = None,
    cycle: float | None = None,
    emitted: Collection[Any] | None = None,
) -> FloorEmissionResult:
    """Run the flow and execute Emission on each unit that reaches its floor.

    A unit is a node of positive capacity. ``floor`` is one value for every
    unit or a mapping with one value per unit. ``boost`` declares the rise of
    each Emission: the graph has to configure it as ``AL_boost``, and a stage
    that raises a target by another amount, for instance at a form bound,
    fails the run. The run starts at the graph clock, lasts ``horizon`` and
    stops earlier after ``max_events`` stages. Units that reach their floors
    within ``tolerance`` at the same located time execute in one stage.
    ``step`` has to resolve one crossing of each unit: the first located
    crossing inside a step is taken as the event.

    ``reception`` declares a mix in ``(0, 1]``, which the graph has to
    configure as ``EN_mix``. After each Emission stage every unit that has a
    relation with an emitter and did not emit executes Reception with those
    emitters as explicit sources, so it moves by the mix toward the mean of
    their raised forms. Units with the same sources share one atomic stage.

    ``conductance`` declares a law for the conductances between units. Every
    edge between two units is then a potential relation, also at zero
    conductance, and its conductance flows with the forms. The capacity of
    each unit keeps the ratio to its total conductance that it has at the
    start. A pair of zero conductance is no relation for Reception.

    ``holding`` declares a window as a share of a turn in ``(0, 1/2]``. The
    angle of a unit is the share of the free fall from its raised form to
    its floor that its form has covered. The fall is read against the rest
    form of the unit, the conductance-weighted mean form of its held
    neighbors, which has to lie below its floor. A unit that just rose
    stands at angle zero. After each Emission stage a unit related to an
    emitter and within the window of angle zero executes Reception at a mix
    of one with those emitters as sources, so it takes the mean of their
    raised forms. The law configures that mix for those stages alone. A
    unit outside the window executes Reception at ``reception`` when that
    is declared.

    ``exchange`` declares a rise of capacity greater than one. After the
    stages above, every unit related to an emitter that did not emit
    executes the registered Expansion with that rise, once for each such
    emitter and with its form part switched off, and every emitter executes
    the registered Silence with the reciprocal factor, once for each such
    unit. The product of the capacities is kept. The law configures those
    factors and that flag for those stages alone. Each Expansion stage is
    followed by a registered Coherence stage on the same units: the
    registered grammar counts Expansion as a destabilizer and admits a
    third one only after a stabilizer. Coherence writes stored pressure,
    which this law refreshes and never reads.

    ``before_event`` is called with the graph and the units at their floors,
    after their forms are committed and before the Emission stage. If it
    returns true it has changed the graph: the run then stops there without
    executing the event, so that a new run can execute it on the changed
    graph. A hook that returns false has to leave the forms, the capacities
    and the support as they are. It may write stored phases: the law writes
    them again from the forms wherever it reads them.

    ``consensus`` declares a share in ``(0, 1]`` and excludes ``holding``.
    The law then carries the angle of every unit as its stored phase, as
    :func:`write_floor_phases` writes it. After each Emission stage a unit
    related to an emitter, which did not emit and lies within the U3 limit
    of it, executes the registered Coupling on its relations: its stored
    phase moves by that share toward the circular mean of its U3-compatible
    neighbors. The law configures that share as ``UM_theta_push`` for that
    stage alone, with the link, capacity, pressure and two-way writes of
    Coupling switched off, and then moves the form of each such unit as
    :func:`commit_floor_phases` does. A unit outside the limit executes
    Reception at ``reception`` when that is declared.

    ``pressure`` declares a share in ``(0, 1]`` of the relations of a unit
    in its floor. The unit then emits when the conductance of its held
    neighbors times the height of its form above its floor, plus that
    share of the conductance-weighted excess of its form over the forms of
    its related units, falls to zero. At a share of one this is a floor on
    the pressure of the unit: the sum is minus that pressure times its
    total conductance, taken above its value at the floor of a unit alone.
    Without relations it is the floor on form. A unit that an Emission
    stage brings to its floor emits in a further stage at the same time,
    and the stages of one instant are one event: Reception, the holding
    event, a consensus and an exchange then act on the units that did not
    emit at that instant. Every unit needs a held neighbor, and a unit may
    start at or below its floor.

    ``emitted`` names the units that a caller holds as having emitted at the
    present instant, in earlier events of it. An instant holds each unit
    once. So an event is of the units at their floors that are not in
    ``emitted``, and a further stage of it opens none that is: a unit of
    ``emitted`` that stands at its floor waits, and emits in an event of
    units of ``emitted`` alone, which the caller takes as another instant.
    The collection is read after ``before_event`` and at every stage, so a
    caller may change it in that hook and between two events.

    ``cycle`` declares the factor in ``(0, 1)`` that the registered
    Coherence writes on stored pressure. After the Emission stages of an
    instant every unit that emitted executes Coherence in one stage, and
    the law moves each of them as :func:`commit_floor_pressures` does:
    toward the conductance-weighted mean form of its neighbors, its sink
    included. A unit related to an emitter, which did not emit and lies
    outside the U3 limit of every emitter among its relations, is then a
    request for the registered Dissonance, which writes the reciprocal
    factor and moves the unit away from that mean. The live grammar decides
    each request before the stage: a refused unit keeps its form, and the
    event records the rules that refused it. The law configures the two
    factors for those stages alone and switches off the propagation and
    the noise of Dissonance. Angles are read on the cycle that a unit alone
    then runs, from the form at which Coherence leaves it down to its
    floor, so the factor has to leave that form above the floor. A
    Dissonance can bring a unit related to its target to its floor: that
    unit emits in a further event at the same time. The cycle excludes
    Reception, the holding event, a consensus, an exchange and a
    conductance law.

    The clock of the graph has to resolve the flow. A stretch at the end of
    the horizon that it does not resolve carries no flow, and the run ends
    at its horizon. A step of the flow or a floor crossing that it does not
    resolve, as at a clock so large that its rounding exceeds what the
    tolerance asks, is refused.

    The graph must be a simple undirected graph whose default pressure is
    configured with its form term alone and without a Gamma source. On
    failure the graph is restored.
    """
    if type(graph) is not nx.Graph:
        raise TypeError("graph must be a simple undirected networkx Graph")
    boost = _real(boost, "boost", positive=True)
    horizon = _real(horizon, "horizon", positive=True)
    step = _real(step, "step", positive=True)
    tolerance = _real(tolerance, "tolerance", positive=True)
    if max_events is not None and (
        isinstance(max_events, bool)
        or not isinstance(max_events, int)
        or max_events < 1
    ):
        raise ValueError("max_events must be a positive integer or None")
    if reception is not None:
        reception = _real(reception, "reception", positive=True)
        if reception > 1.0:
            raise ValueError("reception must lie in (0, 1]")
    mix = 0.0 if reception is None else reception
    if holding is not None:
        holding = _real(holding, "holding", positive=True)
        if holding > 0.5:
            raise ValueError("holding must lie in (0, 1/2]")
    if exchange is not None:
        exchange = _real(exchange, "exchange", positive=True)
        if exchange <= 1.0:
            raise ValueError("exchange must be greater than one")
    if pressure is not None:
        pressure = _real(pressure, "pressure", positive=True)
        if pressure > 1.0:
            raise ValueError("pressure must lie in (0, 1]")
    if consensus is not None:
        consensus = _real(consensus, "consensus", positive=True)
        if consensus > 1.0:
            raise ValueError("consensus must lie in (0, 1]")
        if holding is not None:
            raise ValueError("consensus and holding are two events of one window")
        _free_falls(graph, floor, boost)
    if cycle is not None:
        cycle = _real(cycle, "cycle", positive=True)
        if cycle >= 1.0:
            raise ValueError("cycle must lie in (0, 1)")
        if any(
            option is not None
            for option in (reception, holding, consensus, exchange, conductance)
        ):
            raise ValueError(
                "the cycle excludes Reception, the holding event, a consensus, "
                "an exchange and a conductance law"
            )
    if conductance is not None:
        if type(conductance) is not ConductanceLaw:
            raise TypeError("conductance must be a ConductanceLaw or None")
        conductance = ConductanceLaw(
            _real(conductance.rate, "conductance rate", positive=True),
            _real(conductance.gain, "conductance gain", positive=True),
        )
    if not _unforced(graph):
        raise ValueError("the law is unforced: configure no Gamma source")

    prepared = {node: (_capacity(graph, node), _form(graph, node)) for node in graph}
    units = tuple(node for node, (capacity, _held) in prepared.items() if capacity > 0)
    if not units:
        raise ValueError("at least one node of positive capacity is required")
    size = len(units)
    place = {node: index for index, node in enumerate(units)}
    capacities = tuple(prepared[node][0] for node in units)
    if isinstance(floor, Mapping):
        if set(floor) != set(units):
            raise ValueError("floor needs exactly one value per unit")
        floors = tuple(_real(floor[node], "floor") for node in units)
    else:
        floors = (_real(floor, "floor"),) * size
    forms = tuple(prepared[node][1] for node in units)
    if pressure is None and any(
        value < level - tolerance for value, level in zip(forms, floors)
    ):
        raise ValueError("every unit must start at or above its floor")
    start = _real(graph.graph.get("_t", 0.0), "graph clock")
    end = _real(start + horizon, "end time")

    support = _support(graph, zero=conductance is not None)
    if any(left == right for left, right, _weight in support):
        raise ValueError("a node cannot be related to itself")
    between = [left in place and right in place for left, right, _weight in support]
    if any(
        weight == 0.0 and not both for (_l, _r, weight), both in zip(support, between)
    ):
        raise ValueError("only a relation between two units can have zero conductance")
    pairs: tuple[tuple[Any, Any], ...] = ()
    if conductance is not None:
        pairs = tuple(
            (left, right)
            for (left, right, _weight), both in zip(support, between)
            if both
        )
    moving = len(pairs)
    carried = tuple(
        weight
        for (_left, _right, weight), both in zip(support, between)
        if both and conductance is not None
    )
    # Total conductance of a unit: its held relations plus its moving ones.
    fixed = [0.0] * size
    for (left, right, weight), both in zip(support, between):
        if not (both and conductance is not None):
            for node in (left, right):
                if node in place:
                    fixed[place[node]] += weight

    def totals(values: tuple[float, ...]) -> list[float]:
        total = list(fixed)
        for (left, right), value in zip(pairs, values):
            total[place[left]] += value
            total[place[right]] += value
        return total

    if min(totals(carried)) <= 0.0:
        raise ValueError("every unit needs a positive total conductance")
    # Capacities and intrinsic rates; an exchange moves both at an event.
    held_rates = {
        "capacity": capacities,
        "intrinsic": tuple(
            capacity / total for capacity, total in zip(capacities, totals(carried))
        ),
    }

    def capacity_of(values: tuple[float, ...]) -> tuple[float, ...]:
        if not moving:
            return held_rates["capacity"]
        return tuple(
            rate * total for rate, total in zip(held_rates["intrinsic"], totals(values))
        )

    def related(values: tuple[float, ...]) -> dict[Any, set[Any]]:
        linked: dict[Any, set[Any]] = {node: set() for node in units}
        held = iter(values)
        for (left, right, weight), both in zip(support, between):
            if both:
                if (next(held) if moving else weight) > 0.0:
                    linked[left].add(right)
                    linked[right].add(left)
        return linked

    def weights(values: tuple[float, ...]) -> tuple[Any, ...]:
        held = iter(values)
        return tuple(
            (left, right, next(held) if both and moving else weight)
            for (left, right, weight), both in zip(support, between)
        )

    held_totals = [0.0] * size
    for left, right, weight in support:
        for node, other in ((left, right), (right, left)):
            if node in place and other not in place:
                held_totals[place[node]] += weight
    if pressure is not None and min(held_totals) <= 0.0:
        raise ValueError("pressure needs a held neighbor for every unit")

    def margins(state: tuple[float, ...]) -> tuple[float, ...]:
        """Distance of every unit from its floor, in the reading declared."""
        shapes, values = state[:size], state[size:]
        if pressure is None:
            return tuple(value - level for value, level in zip(shapes, floors))
        excess = [0.0] * size
        for left, right, weight in weights(values):
            if left in place and right in place:
                apart = weight * (shapes[place[left]] - shapes[place[right]])
                excess[place[left]] += apart
                excess[place[right]] -= apart
        return tuple(
            total * (value - level) + pressure * extra
            for total, value, level, extra in zip(held_totals, shapes, floors, excess)
        )

    window = _QUARTER if consensus is not None else holding
    # The cycle reads angles on the fall from the form that Coherence leaves.
    keep = 1.0 if cycle is None else cycle
    reader = "holding" if cycle is None else "the cycle"
    rests: tuple[float, ...] = ()
    if window is not None or cycle is not None:
        pulls = [[0.0, 0.0] for _unit in units]
        for left, right, weight in support:
            for node, other in ((left, right), (right, left)):
                if node in place and other not in place:
                    pulls[place[node]][0] += weight
                    pulls[place[node]][1] += weight * prepared[other][1]
        if any(total <= 0.0 for total, _moment in pulls):
            raise ValueError(f"{reader} needs a held neighbor for every unit")
        rests = tuple(moment / total for total, moment in pulls)
        if any(level <= rest for level, rest in zip(floors, rests)):
            raise ValueError(
                f"{reader} needs every floor above the rest form of its unit"
            )
        if any(
            keep * (level + boost - rest) <= level - rest
            for level, rest in zip(floors, rests)
        ):
            raise ValueError(
                "the cycle needs the form that Coherence leaves above every floor"
            )

    def turn_of(node: Any, form: float) -> float:
        """Angle of ``form`` on the fall of the unit ``node``."""
        index = place[node]
        span = keep * (floors[index] + boost - rests[index])
        return math.log(span / (form - rests[index])) / math.log(
            span / (floors[index] - rests[index])
        )

    def within(node: Any, form: float) -> bool:
        """Whether the angle of ``form`` lies inside the holding window."""
        angle = turn_of(node, form)
        return window is not None and abs(angle - round(angle)) <= window

    detached = _detached(graph, support)
    counters = {"steps": 0, "evaluations": 0}

    def rates(_time: float, state: tuple[float, ...]) -> tuple[float, ...]:
        shapes, values = state[:size], state[size:]
        for node, value in zip(units, shapes):
            set_attr(detached.nodes[node], ALIAS_EPI, value)
        if moving:
            if min(values) < 0.0:
                raise RuntimeError("a conductance became negative: reduce the step")
            with edge_version_update(detached):
                for (left, right), value in zip(pairs, values):
                    detached[left][right]["weight"] = value
            mark_dnfr_prep_dirty(detached)
        default_compute_delta_nfr(detached)
        flow = tuple(
            capacity * _pressure(detached, node)
            for node, capacity in zip(units, capacity_of(values))
        )
        if conductance is None:
            return flow
        return flow + tuple(
            conductance.rate
            * (
                conductance.gain * abs(shapes[place[left]] - shapes[place[right]])
                - value
            )
            for (left, right), value in zip(pairs, values)
        )

    rates(start, forms + carried)
    if dict(detached.graph["_DNFR_META"]["weights_norm"]) != _FORM_ONLY:
        raise ValueError(
            "the default pressure must be configured with its form term alone"
        )

    def advance(
        state: tuple[float, ...], time: float, length: float
    ) -> tuple[float, ...]:
        counters["evaluations"] += 1
        return rk4_coupled_step(state, rates, t=time, dt=length)

    def gap(state: tuple[float, ...]) -> float:
        return min(margins(state))

    def resolved(time: float, length: float) -> bool:
        """Whether the clock tells the stages of a stretch of the flow apart."""
        return time < time + 0.5 * length < time + length

    def commit(state: tuple[float, ...], time: float) -> None:
        shapes, values = state[:size], state[size:]
        for node, value in zip(units, shapes):
            set_attr(graph.nodes[node], ALIAS_EPI, value)
        if moving:
            with edge_version_update(graph):
                for (left, right), value in zip(pairs, values):
                    graph[left][right]["weight"] = value
            for node, capacity in zip(units, capacity_of(values)):
                set_attr(graph.nodes[node], ALIAS_VF, capacity)
            mark_dnfr_prep_dirty(graph)
        graph.graph["_t"] = time

    def unchanged(values: tuple[float, ...]) -> bool:
        expected = dict(zip(units, capacity_of(values)))
        return _support(graph, zero=moving > 0) == weights(values) and all(
            _capacity(graph, node) == expected.get(node, 0.0)
            and (capacity > 0.0 or _form(graph, node) == form)
            for node, (capacity, form) in prepared.items()
        )

    def receive(receivers: list[Any], sources: tuple[Any, ...]) -> NetworkStageResult:
        return execute_neighbor_stage(
            graph,
            Reception(),
            tuple(receivers),
            source_nodes=sources,
            compute_delta_nfr=default_compute_delta_nfr,
            require_exact_operator=True,
        )

    def exchange_capacity(
        emitters: tuple[Any, ...],
        values: tuple[float, ...],
        shapes: tuple[float, ...],
    ) -> list[NetworkStageResult]:
        """Each relation of an emitter moves one step of capacity."""
        assert exchange is not None
        linked = related(values)
        gains: dict[int, list[Any]] = {}
        given = dict.fromkeys(emitters, 0)
        for node in units:
            sources = [emitter for emitter in emitters if emitter in linked[node]]
            if sources and node not in emitters:
                gains.setdefault(len(sources), []).append(node)
                for emitter in sources:
                    given[emitter] += 1
        losses: dict[int, list[Any]] = {}
        for emitter, number in given.items():
            if number:
                losses.setdefault(number, []).append(emitter)

        before = capacity_of(values)
        factor = [1.0] * size
        declared: list[tuple[float, float]] = []
        for moved, way in ((gains, 1), (losses, -1)):
            for number, nodes in moved.items():
                for node in nodes:
                    held = before[place[node]]
                    declared.append((held, held * exchange ** (way * number)))
        _refuse_beyond_rails(graph, declared)
        stages = []
        for number, nodes in gains.items():
            scale = exchange**number
            with _configured(
                graph, {"VAL_scale": scale}, {"EDGE_AWARE_ENABLED": False}
            ):
                stages.append(
                    execute_pointwise_stage(
                        graph,
                        Expansion(),
                        tuple(nodes),
                        compute_delta_nfr=default_compute_delta_nfr,
                        require_exact_operator=True,
                    )
                )
            stages.append(
                execute_pointwise_stage(
                    graph,
                    Coherence(),
                    tuple(nodes),
                    compute_delta_nfr=default_compute_delta_nfr,
                    require_exact_operator=True,
                )
            )
            for node in nodes:
                factor[place[node]] = scale
        for number, nodes in losses.items():
            scale = exchange**-number
            with _configured(graph, {"SHA_vf_factor": scale}):
                stages.append(
                    execute_pointwise_stage(
                        graph,
                        Silence(),
                        tuple(nodes),
                        compute_delta_nfr=default_compute_delta_nfr,
                        require_exact_operator=True,
                    )
                )
            for node in nodes:
                factor[place[node]] = scale

        reached = tuple(_capacity(graph, node) for node in units)
        for old, new, scale in zip(before, reached, factor):
            if abs(new - old * scale) > _RELATIVE * max(1.0, abs(new)):
                raise RuntimeError(
                    "the exchange did not move exactly the declared capacities"
                )
        if tuple(_form(graph, node) for node in units) != shapes:
            raise RuntimeError("the exchange moved a form")
        held_rates["capacity"] = reached
        held_rates["intrinsic"] = tuple(
            capacity / total for capacity, total in zip(reached, totals(values))
        )
        return stages

    def write_pressure(
        operator: Any, nodes: tuple[Any, ...], factor: float
    ) -> NetworkStageResult:
        """One registered write of stored pressure, carried into form."""
        shapes = tuple(_form(graph, node) for node in units)
        written = write_floor_pressures(graph)
        if operator.glyph is Coherence.glyph:
            with _configured(graph, {"IL_dnfr_factor": factor}):
                stage = execute_pointwise_stage(
                    graph, operator, nodes, require_exact_operator=True
                )
        else:
            with _configured(
                graph, {"OZ_dnfr_factor": factor}, {"OZ_NOISE_MODE": False}
            ):
                stage = execute_dissonance_stage(
                    graph,
                    operator,
                    nodes,
                    require_exact_operator=True,
                    propagate_to_network=False,
                )
        for node in units:
            expected = written[node] * (factor if node in nodes else 1.0)
            if abs(_pressure(graph, node) - expected) > _RELATIVE * max(
                1.0, abs(expected)
            ):
                raise RuntimeError(
                    "the stage did not write exactly the declared pressure"
                )
        if tuple(_form(graph, node) for node in units) != shapes:
            raise RuntimeError("a write of pressure moved a form")
        commit_floor_pressures(graph, written)
        return stage

    events: list[FloorEmissionEvent] = []
    interrupted = False
    time = start
    state = forms + carried
    transaction = GraphTransactionSnapshot(graph)
    try:
        while time < end and (max_events is None or len(events) < max_events):
            forms, carried = state[:size], state[size:]
            targets = tuple(
                node
                for node, margin in zip(units, margins(state))
                if margin <= tolerance
            )
            if targets:
                commit(state, time)
                if before_event is not None and before_event(graph, targets):
                    interrupted = True
                    break
                if emitted is not None:
                    # An instant holds each unit once: the units that have
                    # not emitted at it go first, and one that has waits
                    # for an event of its own.
                    fresh = tuple(node for node in targets if node not in emitted)
                    if fresh:
                        targets = fresh
                stage = execute_pointwise_stage(
                    graph,
                    Emission(),
                    targets,
                    compute_delta_nfr=default_compute_delta_nfr,
                    require_exact_operator=True,
                )
                after = tuple(_form(graph, node) for node in units)
                for node, old, new in zip(units, forms, after):
                    rise = boost if node in targets else 0.0
                    if abs((new - old) - rise) > _RELATIVE * max(1.0, abs(new)):
                        raise RuntimeError(
                            "Emission did not raise exactly its targets by the "
                            "declared boost"
                        )
                waves: list[NetworkStageResult] = []
                while pressure is not None:
                    opened = tuple(
                        node
                        for node, margin in zip(units, margins(after + carried))
                        if margin <= tolerance
                        and node not in targets
                        and (emitted is None or node not in emitted)
                    )
                    if not opened:
                        break
                    waves.append(
                        execute_pointwise_stage(
                            graph,
                            Emission(),
                            opened,
                            compute_delta_nfr=default_compute_delta_nfr,
                            require_exact_operator=True,
                        )
                    )
                    risen = tuple(_form(graph, node) for node in units)
                    for node, old, new in zip(units, after, risen):
                        rise = boost if node in opened else 0.0
                        if abs((new - old) - rise) > _RELATIVE * max(1.0, abs(new)):
                            raise RuntimeError(
                                "Emission did not raise exactly its targets by "
                                "the declared boost"
                            )
                    after = risen
                    targets = tuple(
                        node for node in units if node in targets or node in opened
                    )
                groups: dict[tuple[tuple[Any, ...], bool], list[Any]] = {}
                steppers: list[Any] = []
                if reception is not None or window is not None:
                    linked = related(carried)
                    for node, form in zip(units, after):
                        sources = tuple(
                            emitter for emitter in targets if emitter in linked[node]
                        )
                        if not sources or node in targets:
                            continue
                        inside = window is not None and within(node, form)
                        if inside and consensus is not None:
                            steppers.append(node)
                        elif inside or reception is not None:
                            groups.setdefault((sources, inside), []).append(node)
                couplings: list[NetworkStageResult] = []
                turns: tuple[float, ...] = ()
                if consensus is not None:
                    written = write_floor_phases(graph, floor=floor, boost=boost)
                    if steppers:
                        with _configured(
                            graph, {"UM_theta_push": consensus}, _PHASE_ONLY
                        ):
                            couplings.append(
                                execute_coupling_stage(
                                    graph,
                                    Coupling(),
                                    tuple(steppers),
                                    compute_delta_nfr=default_compute_delta_nfr,
                                )
                            )
                        if tuple(_form(graph, node) for node in units) != after:
                            raise RuntimeError("Coupling moved a form")
                        moves = commit_floor_phases(
                            graph, written, floor=floor, boost=boost
                        )
                        if not set(moves) <= set(steppers):
                            raise RuntimeError(
                                "Coupling moved the phase of a unit outside its targets"
                            )
                        turns = tuple(moves.get(node, 0.0) for node in steppers)
                        after = tuple(_form(graph, node) for node in units)
                receptions = []
                for (sources, full), receivers in groups.items():
                    raised = dict(zip(units, after))
                    share = 1.0 if full else mix
                    if full:
                        with _configured(graph, {"EN_mix": 1.0}):
                            receptions.append(receive(receivers, sources))
                    else:
                        receptions.append(receive(receivers, sources))
                    mean = sum(raised[source] for source in sources) / len(sources)
                    received = tuple(_form(graph, node) for node in units)
                    for node, old, new in zip(units, after, received):
                        expected = old
                        if node in receivers:
                            expected = (1.0 - share) * old + share * mean
                        if abs(new - expected) > _RELATIVE * max(1.0, abs(new)):
                            raise RuntimeError(
                                "Reception did not move exactly its targets by the "
                                "declared mix"
                            )
                    after = received
                coherences: list[NetworkStageResult] = []
                dissonances: list[NetworkStageResult] = []
                requests: list[Any] = []
                refused: list[tuple[Any, tuple[str, ...]]] = []
                if cycle is not None:
                    coherences.append(write_pressure(Coherence(), targets, cycle))
                    after = tuple(_form(graph, node) for node in units)
                    if any(
                        margin <= tolerance
                        for node, margin in zip(units, margins(after + carried))
                        if node in targets
                    ):
                        raise RuntimeError(
                            "Coherence left an emitter at its floor: the cycle "
                            "has no rhythm at this factor"
                        )
                    linked = related(carried)
                    angles = {
                        node: turn_of(node, form) for node, form in zip(units, after)
                    }
                    for node in units:
                        senders = [
                            emitter for emitter in targets if emitter in linked[node]
                        ]
                        if node in targets or not senders:
                            continue
                        gaps = [
                            abs(angles[node] - angles[emitter]) % 1.0
                            for emitter in senders
                        ]
                        if min(min(gap, 1.0 - gap) for gap in gaps) <= _QUARTER:
                            continue
                        verdict = validate_candidate(graph, node, Dissonance.glyph)
                        if verdict.allowed:
                            requests.append(node)
                        else:
                            refused.append(
                                (
                                    node,
                                    tuple(
                                        violation.rule
                                        for violation in verdict.violations
                                        if violation.severity == "error"
                                    ),
                                )
                            )
                    if requests:
                        dissonances.append(
                            write_pressure(Dissonance(), tuple(requests), 1.0 / cycle)
                        )
                        after = tuple(_form(graph, node) for node in units)
                if not unchanged(carried):
                    raise RuntimeError("the stage changed capacity, support or a sink")
                exchanges: list[NetworkStageResult] = []
                if exchange is not None:
                    exchanges = exchange_capacity(targets, carried, after)
                moved = {node for group in groups.values() for node in group}
                taken = {
                    node
                    for (_sources, full), group in groups.items()
                    if full
                    for node in group
                }
                events.append(
                    FloorEmissionEvent(
                        time,
                        targets,
                        forms,
                        after,
                        stage,
                        tuple(node for node in units if node in moved),
                        tuple(receptions),
                        carried,
                        tuple(node for node in units if node in taken),
                        tuple(exchanges),
                        capacity_of(carried),
                        tuple(steppers),
                        turns,
                        tuple(couplings),
                        tuple(waves),
                        tuple(coherences),
                        tuple(requests),
                        tuple(dissonances),
                        tuple(refused),
                    )
                )
                state = after + carried
                continue

            left = end - time
            length = min(step, left)
            if not resolved(time, length):
                if length < left:
                    raise ValueError("the clock does not resolve the step of the flow")
                # What is left of the horizon is shorter than the clock
                # resolves, and carries no flow.
                time = end
                break
            trial = advance(state, time, length)
            if gap(trial) < -tolerance:
                early, late = 0.0, length
                for _ in range(_MAX_BISECTIONS):
                    length = 0.5 * (early + late)
                    if not resolved(time, length):
                        raise ValueError(
                            "the clock does not resolve the floor crossing within "
                            "the tolerance"
                        )
                    trial = advance(state, time, length)
                    distance = gap(trial)
                    if distance > tolerance:
                        early = length
                    elif distance < -tolerance:
                        late = length
                    else:
                        break
                else:
                    raise RuntimeError("the floor crossing could not be located")
            state = trial
            time = _real(time + length, "event clock")
            counters["steps"] += 1

        forms, carried = state[:size], state[size:]
        if not interrupted:
            commit(state, time)
            if consensus is not None:
                write_floor_phases(graph, floor=floor, boost=boost)
            default_compute_delta_nfr(graph)
            flow = rates(time, state)[:size]
            for node, capacity, rate in zip(units, capacity_of(carried), flow):
                stored = capacity * _pressure(graph, node)
                if abs(stored - rate) > _RELATIVE * max(1.0, abs(rate)):
                    raise RuntimeError(
                        "the live default pressure differs from the form row of "
                        "the law"
                    )
    except BaseException as failure:
        transaction.restore_after_failure(graph, failure)
        raise

    return FloorEmissionResult(
        units=units,
        floors=floors,
        boost=boost,
        reception=reception,
        start_time=start,
        end_time=time,
        forms=forms,
        events=tuple(events),
        step=step,
        tolerance=tolerance,
        steps=counters["steps"],
        evaluations=counters["evaluations"],
        conductance=conductance,
        pairs=pairs,
        conductances=carried,
        holding=holding,
        exchange=exchange,
        capacities=capacity_of(carried),
        interrupted=interrupted,
        consensus=consensus,
        pressure=pressure,
        cycle=cycle,
    )
