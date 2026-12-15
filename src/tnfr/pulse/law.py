"""The pulse law in its canonical chart: the floor rule set as it stands.

``run_pulse`` runs the reference law of the canon with the rules of the set
and nothing else: the flow of the default form row with its form term
alone, Emission (AL) at a floor on the pressure of a unit, the memory of
emissions with a gate of a quarter turn, the write of relations read on
stages and on periods in their whole proportion, and the exchange of
capacity on the pairs of the medium. The owners of those rules are
:mod:`tnfr.pulse.emission` and :mod:`tnfr.pulse.resonance`, whose other
options are research options that the set does not hold.

The law has four symmetries: a common shift of every form, a common
dilation of them with the boost, a scale of every conductance with every
rate divided by it, and a scale of every rate with every time divided by
it. This module fixes the first three, which leaves the chart in which the
sink stands at zero, the boost is the unit of form and the sink conductance
the unit of conductance. The rates of the units carry the unit of time. A run then receives the two numbers of :class:`PulseNumbers` that
the set supplies, with the rise of the exchange at its registered value
unless another is declared.

The engine holds form between two configured bounds, and the law has no
level of form. ``prepare_medium`` therefore declares the bounds that the
law itself keeps: no form falls below the sink, and none rises above
:func:`form_ceiling`.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any, Final, Iterable, Mapping

import networkx as nx

from tnfr.alias import set_attr
from tnfr.constants.aliases import ALIAS_THETA
from tnfr.constants.canonical import DELTA_PHI_MAX, VAL_SCALE_FACTOR
from tnfr.pulse.emission import (
    _capacity,
    _real,
    prepare_floor_units,
    set_capacity_by_total_conductance,
    write_floor_phases,
)
from tnfr.pulse.resonance import FloorResonanceResult, run_floor_resonance
from tnfr.utils import edge_version_update, mark_dnfr_prep_dirty

__all__ = [
    "BOOST",
    "FLOOR",
    "FULL_CONDUCTANCE",
    "QUARTER_TURN",
    "RAISED",
    "REGISTERED_RISE",
    "SINK_FORM",
    "SINK_RATIO",
    "PulseMedium",
    "PulseNumbers",
    "form_at_stage",
    "form_ceiling",
    "memory_of",
    "prepare_medium",
    "run_pulse",
]

#: The sink ratio at which the capacity of a unit alone is the rate of its
#: events: a premise of the paradigm, adopted on 2026-12-04.
SINK_RATIO: Final[float] = 1.0 - 1.0 / math.e
#: The configured bound of U3 as a share of a turn. The gate and the two
#: weights of the write read it.
QUARTER_TURN: Final[float] = DELTA_PHI_MAX / math.tau
#: The registered step of Expansion, the rise of the exchange.
REGISTERED_RISE: Final[float] = VAL_SCALE_FACTOR
#: The full conductance of a pair over a sink conductance, adopted on
#: 2026-12-15: the one at which the wave of one relation holds a unit down
#: to the share of its rhythm that the gate lets it take as a period. The
#: wave holds as far as ``y`` at the sum ``1 / (exp(y) - 1) - 1 / (e - 1)``
#: of the relations of the unit with those that open it.
FULL_CONDUCTANCE: Final[float] = 1.0 / math.expm1(
    1.0 - QUARTER_TURN
) - 1.0 / math.expm1(1.0)
#: The form of every sink: the origin of form in this chart.
SINK_FORM: Final[float] = 0.0
#: The rise of a form at an emission: the unit of form in this chart.
BOOST: Final[float] = 1.0
#: The floor of a unit alone, above its sink.
FLOOR: Final[float] = BOOST * (1.0 - SINK_RATIO) / SINK_RATIO
#: The form of a unit alone just after its emission.
RAISED: Final[float] = FLOOR + BOOST

_SILENCE_DRIFT = r".*EPI drifted during silence.*"


@dataclass(frozen=True, slots=True)
class PulseNumbers:
    """The numbers without dimension that the set supplies to a run.

    ``full`` is the full conductance of a pair over the sink conductance:
    the set takes :data:`FULL_CONDUCTANCE`, and a run that declares another
    one runs a research option. ``share``, in ``(0, 1]``, is the part of the
    way that a relation moves at one write. ``rise`` is the factor of one
    step of the exchange and stands at the registered step of Expansion
    unless declared. The sink ratio and the quarter turn are fixed by this
    module.
    """

    full: float
    share: float
    rise: float = REGISTERED_RISE

    def __post_init__(self) -> None:
        full = _real(self.full, "full conductance", positive=True)
        share = _real(self.share, "share", positive=True)
        rise = _real(self.rise, "rise", positive=True)
        if share > 1.0:
            raise ValueError("share must lie in (0, 1]")
        if rise <= 1.0:
            raise ValueError("rise must be greater than one")
        object.__setattr__(self, "full", full)
        object.__setattr__(self, "share", share)
        object.__setattr__(self, "rise", rise)


@dataclass(frozen=True, slots=True)
class PulseMedium:
    """A medium prepared in the canonical chart.

    ``graph`` holds the units, each joined to a held sink of its own, and
    the relations of the start. ``units`` are the units in their order and
    ``pairs`` the pairs that can relate.
    """

    graph: Any
    units: tuple[Any, ...]
    pairs: tuple[tuple[Any, Any], ...]
    numbers: PulseNumbers


def form_at_stage(stage: float) -> float:
    """Form of a unit alone that has run ``stage`` of its cycle.

    A unit alone falls from :data:`RAISED` at its emission to
    :data:`FLOOR` one cycle later. ``stage`` is a share of that cycle, from
    zero to one.
    """
    stage = _real(stage, "stage")
    if not 0.0 <= stage <= 1.0:
        raise ValueError("stage must lie in [0, 1]")
    return SINK_FORM + (RAISED - SINK_FORM) * math.exp(-stage)


def form_ceiling(most_full: float, highest: float = RAISED) -> float:
    """A form that no unit of a medium exceeds.

    ``most_full`` is the largest sum of the full conductances of the pairs
    of one unit and ``highest`` the highest form of the start. A unit emits
    at the mean of its floor and of the forms of its relations, each counted
    by its conductance, and rises by the boost. With every form at or below
    ``U`` before an emission, the form after it stays at or below ``U``
    exactly when ``U`` is at least ``FLOOR + BOOST * (1 + most_full)``, and
    the flow lowers the highest form of a medium: Proposition P2 of
    ``theory/PULSE_FOUNDATIONS.md``.
    """
    most_full = _real(most_full, "sum of full conductances")
    if most_full < 0.0:
        raise ValueError("a sum of full conductances is not negative")
    return max(_real(highest, "highest form"), FLOOR + BOOST * (1.0 + most_full))


def prepare_medium(
    rates: Mapping[Any, float],
    forms: Mapping[Any, float],
    pairs: Iterable[tuple[Any, Any]],
    numbers: PulseNumbers,
    *,
    relations: Mapping[tuple[Any, Any], float] | None = None,
) -> PulseMedium:
    """Return a medium of units in the canonical chart.

    ``rates`` gives every unit its rate, the number of its emissions per
    unit time when it is alone, and fixes the order of the units. ``forms``
    gives every unit its form at the start, above the sink:
    :func:`form_at_stage` gives the form of a unit alone at a stage of its
    cycle. ``pairs`` are the pairs of units that can relate. ``relations``
    gives the pairs that hold a relation at the start, each with a
    conductance up to the full one. A pair that it does not name holds
    none.

    The graph is configured as :func:`tnfr.pulse.emission.prepare_floor_units`
    configures it, with no ceiling of capacity, and it declares the bounds
    of form that the law keeps: the sink below and one boost above
    :func:`form_ceiling`.
    """
    if not isinstance(numbers, PulseNumbers):
        raise TypeError("numbers must be a PulseNumbers")
    units = tuple(rates)
    if not units:
        raise ValueError("a medium needs a unit")
    if set(forms) != set(units) or len(forms) != len(units):
        raise ValueError("forms needs exactly one value per unit")
    speeds = {unit: _real(rates[unit], "rate", positive=True) for unit in units}
    shapes = {unit: _real(forms[unit], "form") for unit in units}
    if min(shapes.values()) <= SINK_FORM:
        raise ValueError("every form of the start must lie above the sink")

    place = {unit: index for index, unit in enumerate(units)}
    medium: list[tuple[Any, Any]] = []
    seen: set[frozenset[Any]] = set()
    for pair in pairs:
        if len(pair) != 2:
            raise ValueError("a pair of the medium has two units")
        left, right = pair
        if left not in place or right not in place:
            raise ValueError("a pair of the medium names a node that is no unit")
        if left == right:
            raise ValueError("a pair of the medium joins two different units")
        key = frozenset((left, right))
        if key in seen:
            raise ValueError("a pair of the medium is given twice")
        seen.add(key)
        if place[left] > place[right]:
            left, right = right, left
        medium.append((left, right))

    held: dict[frozenset[Any], float] = {}
    for pair, value in ({} if relations is None else relations).items():
        if len(pair) != 2 or frozenset(pair) not in seen:
            raise ValueError("every relation of the start must be a pair of the medium")
        value = _real(value, "relation")
        if not 0.0 <= value <= numbers.full:
            raise ValueError("a relation lies between zero and the full conductance")
        if frozenset(pair) in held:
            raise ValueError("a relation of the start is given twice")
        if value > 0.0:
            held[frozenset(pair)] = value

    support: Any = nx.Graph()
    support.add_nodes_from(units)
    for left, right in medium:
        if frozenset((left, right)) in held:
            support.add_edge(left, right)
    graph = prepare_floor_units(
        support,
        coupling=numbers.full,
        sink=SINK_FORM,
        forms=[shapes[unit] for unit in units],
        boost=BOOST,
    )
    with edge_version_update(graph):
        for left, right in support.edges:
            graph[left][right]["weight"] = held[frozenset((left, right))]
    set_capacity_by_total_conductance(graph, speeds)
    mark_dnfr_prep_dirty(graph)

    fulls = dict.fromkeys(units, 0.0)
    for left, right in medium:
        fulls[left] += numbers.full
        fulls[right] += numbers.full
    ceiling = form_ceiling(max(fulls.values()), max(shapes.values()))
    graph.graph.update(EPI_MIN=SINK_FORM, EPI_MAX=ceiling + BOOST)
    return PulseMedium(graph=graph, units=units, pairs=tuple(medium), numbers=numbers)


def memory_of(result: Any) -> dict[Any, tuple[float | None, float]]:
    """The memory of every unit at the end of a run, for a run that continues it.

    ``result`` is the record of the staged law or that of the exact kernel.
    """
    if len(result.memory) != len(result.units):
        raise ValueError("the run kept no memory of emissions")
    return dict(zip(result.units, result.memory))


def run_pulse(
    medium: PulseMedium,
    *,
    horizon: float,
    step: float,
    memory: Mapping[Any, tuple[float | None, float]] | None = None,
    max_events: int | None = None,
    tolerance: float = 1e-12,
) -> FloorResonanceResult:
    """Run the set as it stands on ``medium`` over ``horizon``.

    ``step`` is the length of one advance of the flow, which runs on the
    shared RK4 kernel and carries no certificate of its error. ``memory``
    continues an earlier run on the same medium: :func:`memory_of` gives it.
    The result is that of :func:`tnfr.pulse.resonance.run_floor_resonance`:
    the events with their instants, the writes, the exchanges, and the
    forms, the rates, the relations and the memory at the end.

    The registered Silence, which lowers the capacity of an emitter in the
    exchange, also marks its node as latent, and the engine warns when the
    form of a latent node moves. The law holds no latent stretch, so that
    warning is not shown.

    The stages write the stored phases when an instant opens. At the end
    of the run every unit is left with its stage at the clock of the graph
    as its stored phase, as the exact kernel leaves it.
    """
    if not isinstance(medium, PulseMedium):
        raise TypeError("medium must be a PulseMedium")
    numbers = medium.numbers
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=_SILENCE_DRIFT, category=UserWarning)
        result = run_floor_resonance(
            medium.graph,
            medium=medium.pairs,
            full=numbers.full,
            share=numbers.share,
            floor=FLOOR,
            boost=BOOST,
            horizon=horizon,
            step=step,
            tolerance=tolerance,
            max_events=max_events,
            stage=True,
            gate=QUARTER_TURN,
            rhythm=True,
            proportion=True,
            memory=memory,
            exchange=numbers.rise,
        )
    _write_stages(medium.graph, result)
    return result


def _write_stages(graph: Any, result: FloorResonanceResult) -> None:
    """Write the stored phase of every unit from its stage at the end of a run.

    The stage is the time since the last emission of the unit over the
    period that it holds, in turns. A unit that has not emitted takes the
    angle of its form, and each sink stands half a turn from its unit. No
    rule of the law reads a stored phase between two instants.
    """
    write_floor_phases(graph, floor=FLOOR, boost=BOOST)
    for unit, (last, period) in zip(result.units, result.memory):
        if last is None:
            continue
        phase = math.tau * (((result.end_time - last) / period) % 1.0)
        set_attr(graph.nodes[unit], ALIAS_THETA, phase)
        for other in graph[unit]:
            if _capacity(graph, other) == 0.0:
                set_attr(graph.nodes[other], ALIAS_THETA, (phase + math.pi) % math.tau)
