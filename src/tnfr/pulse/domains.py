"""The remesh of a medium of floor units into the medium of its domains.

A *domain* is a set of units that emit as one. ``remesh_floor_domains``
replaces a graph of units, prepared for ``run_floor_resonance``, by the graph
of its domains. Each domain becomes one unit whose sink conductance is the
sum of those of its members, whose rate is the one at which their inverse
rates add, whose form counts every member by its inverse rate, and whose
relation with another domain is the sum of the relations between their
members. Its floor is the level at which a unit of that rate has, alone, the
period of the state in which the domain rests alone with every relation of
the medium inside it full, a period that under a gate every unit of the
domain has to take. Its full conductance with another domain is the
sum of the full conductances of the pairs of the medium between them, and its
memory is that of its members.

The result is a medium of the same law: ``run_floor_resonance`` runs on it
with one floor for every unit and one full conductance for every pair, and it
can be remeshed again.

With the exchange of capacity a domain also takes steps. A unit rises one
step at each emission of a unit of one of its pairs that it does not share,
so a unit of a domain rises, at an emission of another domain, as many
steps as it has pairs of the medium with that domain. Where every unit of a
domain has the same number, the domain takes those steps as one, and the
remesh gives them for ``run_floor_resonance``. Where two of its units have
different numbers the domain takes no one step, and the remesh is refused.

The remesh is a rule of the pulse law, the reference law of the canon since
2026-12-09 (``theory/PULSE_FOUNDATIONS.md``), and carries the function of
Recursivity (REMESH). The registered topological remesh, in its community
mode, also replaces a graph by the graph of its communities. It finds them by
a modularity search, gives each the mean form of its members and rebuilds the
edges from distances of form. Here the communities are given, as the sets of
units that emit as one, and each takes what the form row gives a set of
units. The registered topological remesh is not executed. With a declared
depth the registered Recursivity (REMESH) executes on every domain: that
stage is an advisory, which opens the history of the domain under the live
grammar and moves nothing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import networkx as nx
import numpy as np

from tnfr.alias import set_attr
from tnfr.constants.aliases import ALIAS_EPI
from tnfr.dynamics.dnfr import default_compute_delta_nfr
from tnfr.operators._capacity_rails import resolve_capacity_rails
from tnfr.operators.network_stage import execute_recursivity_stage
from tnfr.operators.recursivity import Recursivity
from tnfr.pulse.emission import (
    _capacity,
    _form,
    _free_falls,
    _real,
    _support,
    prepare_floor_units,
    set_capacity_by_total_conductance,
)
from tnfr.pulse.resonance import _admitted_medium, _periods_alone, _total

__all__ = ["FloorDomainMedium", "domain_at_rest", "remesh_floor_domains"]


@dataclass(frozen=True, slots=True)
class FloorDomainMedium:
    """A medium of domains, ready for ``run_floor_resonance``.

    ``graph`` holds one unit for each domain, numbered in the order of the
    parts, with its held sink. ``members`` gives the units of the remeshed
    graph in each domain. ``floors``, ``medium``, ``full`` and ``memory`` are
    the arguments of that name for ``run_floor_resonance``. ``periods`` are
    the periods that the domains have alone. ``steps`` are its argument
    ``exchange_steps`` when the remesh was asked with the exchange: for two
    domains with pairs of the medium between them, in both orders, the
    steps that the first takes at an emission of the second.
    """

    graph: Any
    members: tuple[tuple[Any, ...], ...]
    floors: dict[Any, float]
    medium: tuple[tuple[Any, Any], ...]
    full: dict[tuple[Any, Any], float]
    memory: dict[Any, tuple[float | None, float]] | None
    periods: tuple[float, ...]
    steps: dict[tuple[Any, Any], float] | None = None


def domain_at_rest(
    sinks: Sequence[float],
    rates: Sequence[float],
    levels: Sequence[float],
    between: Sequence[Sequence[float]],
    boost: float,
) -> tuple[float, tuple[float, ...]] | None:
    """Period and heights of a set of units that emits as one, or ``None``.

    The units have the sink conductances ``sinks``, the intrinsic rates
    ``rates`` and the levels ``levels`` above their sink, and they hold the
    relations ``between``. The state is the fixed point of their linear flow
    over one period followed by the rise of every unit by ``boost``, with the
    period at which the first unit reaches its level. The heights are those
    of the forms above the sink before the emission. ``None`` when the units
    at their level do not open every other one.
    """
    rise = _real(boost, "boost", positive=True)
    held = np.array(
        [_real(value, "sink conductance", positive=True) for value in sinks]
    )
    intrinsic = np.array([_real(value, "rate", positive=True) for value in rates])
    floor = np.array([_real(value, "level", positive=True) for value in levels])
    rows = [list(row) for row in between]
    size = len(held)
    if (
        size == 0
        or len(intrinsic) != size
        or len(floor) != size
        or len(rows) != size
        or any(len(row) != size for row in rows)
    ):
        raise ValueError("a domain needs one sink, rate and level for every unit")
    related = np.array([[_real(value, "relation") for value in row] for row in rows])
    if bool(np.any(related < 0.0)) or not np.allclose(related, related.T):
        raise ValueError("the relations must be nonnegative and symmetric")
    stiff = np.diag(held + related.sum(axis=1)) - related
    values, vectors = np.linalg.eig(-intrinsic[:, None] * stiff)
    inverse = np.linalg.inv(vectors)
    target = held * floor

    def before(period: float) -> Any:
        flow = ((vectors * np.exp(values * period)) @ inverse).real
        return np.linalg.solve(np.eye(size) - flow, np.full(size, rise)) - rise

    unit = 1.0 / float((intrinsic * held).max())
    early, late = 1e-4 * unit, 1e4 * unit
    for _ in range(140):
        middle = math.sqrt(early * late)
        if float((stiff @ before(middle) - target).min()) > 0.0:
            early = middle
        else:
            late = middle
    heights = before(late)
    margin = stiff @ heights - target
    fired: list[int] = []
    while True:
        opened = [
            place
            for place in range(size)
            if place not in fired
            and float(margin[place]) <= 1e-9 * max(1.0, float(held[place]))
        ]
        if not opened:
            break
        fired.extend(opened)
        margin = margin - rise * related[:, opened].sum(axis=1)
    if len(fired) != size:
        return None
    return float(late), tuple(float(height) for height in heights)


def remesh_floor_domains(
    graph: Any,
    parts: Sequence[Sequence[Any]],
    *,
    medium: Iterable[tuple[Any, Any]],
    full: float | Mapping[tuple[Any, Any], float],
    floor: float | Mapping[Any, float],
    boost: float,
    memory: Mapping[Any, tuple[float | None, float]] | None = None,
    gate: float | None = None,
    depth: int | None = None,
    exchange: bool = False,
    steps: Mapping[tuple[Any, Any], float] | None = None,
) -> FloorDomainMedium:
    """Return the medium of the domains ``parts`` of the units of ``graph``.

    ``parts`` splits the units of ``graph`` into its domains. ``medium``,
    ``full``, ``floor``, ``memory`` and ``gate`` are those of
    ``run_floor_resonance`` for ``graph``, and every relation of two units
    of ``graph`` has to be a pair of the medium. Every unit of a domain
    needs the same rest form, and with a ``memory`` the units of a domain
    have to hold the same one. A domain of several units needs a state in
    which it rests alone with every relation of the medium inside it full,
    and with a ``gate`` every unit has to take the period of that state: it
    emits inside that share of a turn before the end of its own cycle.
    Without such a state the remesh is refused.

    With a ``depth`` every domain executes the registered Recursivity of
    that declared depth, under the live grammar of the new graph. That stage
    is an advisory: it opens the history of the domain and moves nothing.

    With ``exchange`` the remesh gives the steps of the exchange of capacity
    on the pairs: a domain takes, at an emission of another domain, as many
    steps as each of its units has pairs of the medium with it. Every unit
    of a domain has to take the same steps, or the remesh is refused.
    ``steps`` needs ``exchange`` and gives the steps of the units of
    ``graph`` when it is itself a medium of domains, for every pair of the
    medium in both orders. Without it a unit takes one step for a pair.
    Under the exchange the rates of the units of a domain step inside a
    cycle, so the period of its rest alone does not tell whether they take
    the period in the medium: such a remesh is asked with no ``gate``, and
    one asked with both is refused.

    ``graph`` is not changed. The new graph is prepared afresh, as
    ``prepare_floor_units`` configures it: of the configuration of
    ``graph`` it keeps the clock, its rails of capacity, ``VF_MIN`` and
    ``VF_MAX``, and its bounds of form, ``EPI_MIN`` and ``EPI_MAX``, and
    nothing else. The form of a domain is a mean of the forms of its
    units, so the bounds that a chart declares for the units hold the
    start of its domains.
    """
    if type(graph) is not nx.Graph:
        raise TypeError("graph must be a simple undirected networkx Graph")
    if not isinstance(exchange, bool):
        raise TypeError("exchange must be a Boolean")
    if steps is not None and not exchange:
        raise ValueError("steps need the exchange of capacity")
    if exchange and gate is not None:
        raise ValueError("a remesh with the exchange is asked with no gate")
    operator = None if depth is None else Recursivity(depth=depth)
    rise = _real(boost, "boost", positive=True)
    if gate is not None:
        gate = _real(gate, "gate", positive=True)
        if gate > 0.5:
            raise ValueError("gate must lie in (0, 1/2]")
    units = tuple(node for node in graph if _capacity(graph, node) > 0.0)
    order = {node: place for place, node in enumerate(units)}
    domains = tuple(tuple(part) for part in parts)
    owner: dict[Any, int] = {}
    for index, part in enumerate(domains):
        for unit in part:
            if unit not in order or unit in owner:
                raise ValueError("parts must split the units of the graph")
            owner[unit] = index
    if len(owner) != len(units) or any(not part for part in domains):
        raise ValueError("parts must split the units of the graph")

    pairs, fulls = _admitted_medium(graph, order, medium, full)
    possible = set(pairs)
    rails = resolve_capacity_rails(graph.graph)

    falls = _free_falls(graph, floor, rise)
    # The sink conductance, the rate and the period alone of a unit, as
    # the law of resonant relations reads them.
    alone = _periods_alone(graph, floor, rise)
    held = {unit: alone[unit][1] for unit in units}
    intrinsic = {unit: _capacity(graph, unit) / _total(graph, unit) for unit in units}

    size = len(domains)
    rests: list[float] = []
    sinks: list[float] = []
    rates: list[float] = []
    forms: list[float] = []
    levels: list[float] = []
    periods: list[float] = []
    for part in domains:
        rest = falls[part[0]][0]
        if any(
            abs(falls[unit][0] - rest) > 1e-12 * max(1.0, abs(rest)) for unit in part
        ):
            raise ValueError("the units of a domain need the same rest form")
        slow = sum(1.0 / intrinsic[unit] for unit in part)
        rate = 1.0 / slow
        sink = sum(held[unit] for unit in part)
        if len(part) == 1:
            unit = part[0]
            level = falls[unit][1] - rise
            period = alone[unit][2]
        else:
            place = {unit: at for at, unit in enumerate(part)}
            inside = np.zeros((len(part), len(part)))
            for (left, right), value in fulls.items():
                if left in place and right in place:
                    inside[place[left], place[right]] = value
                    inside[place[right], place[left]] = value
            found = domain_at_rest(
                [held[unit] for unit in part],
                [intrinsic[unit] for unit in part],
                [falls[unit][1] - rise for unit in part],
                inside.tolist(),
                rise,
            )
            if found is None or (
                gate is not None
                and any(found[0] < (1.0 - gate) * alone[unit][2] for unit in part)
            ):
                raise ValueError("a domain has no state in which it rests alone")
            period = found[0]
            level = rise / math.expm1(sink * rate * period)
        rests.append(rest)
        sinks.append(sink)
        rates.append(rate)
        forms.append(
            _real(rate * sum(_form(graph, u) / intrinsic[u] for u in part), "form")
        )
        levels.append(_real(level, "level", positive=True))
        periods.append(_real(period, "period alone", positive=True))

    relations = np.zeros((size, size))
    for left, right, data in graph.edges(data=True):
        if left in owner and right in owner and owner[left] != owner[right]:
            weight = _real(data.get("weight", 1.0), "conductance")
            relations[owner[left], owner[right]] += weight
            relations[owner[right], owner[left]] += weight
    joined: dict[tuple[int, int], float] = {}
    for (left, right), value in fulls.items():
        first, second = sorted((owner[left], owner[right]))
        if first != second:
            joined[(first, second)] = joined.get((first, second), 0.0) + value

    moved: dict[tuple[Any, Any], float] | None = None
    if exchange:
        taken: dict[tuple[Any, Any], float] = {}
        if steps is None:
            for left, right in pairs:
                taken[(left, right)] = taken[(right, left)] = 1.0
        else:
            taken = {
                key: _real(value, "steps of a pair", positive=True)
                for key, value in steps.items()
            }
            if set(taken) != possible | {(right, left) for left, right in possible}:
                raise ValueError(
                    "steps need one value for each pair of the medium, in both orders"
                )
        moved = {}
        for index, part in enumerate(domains):
            rows = {unit: [0.0] * size for unit in part}
            for (first, second), value in taken.items():
                if first in rows and owner[second] != index:
                    rows[first][owner[second]] += value
            for other in range(size):
                counts = [rows[unit][other] for unit in part]
                if max(counts) - min(counts) > 1e-12 * max(1.0, max(counts)):
                    raise ValueError(
                        "the units of a domain take different steps at an "
                        "emission of another domain"
                    )
                if counts[0] > 0.0:
                    moved[(index, other)] = counts[0]

    held_memory: dict[Any, tuple[float | None, float]] | None = None
    if memory is not None:
        held_memory = {}
        for index, part in enumerate(domains):
            if any(unit not in memory for unit in part):
                raise ValueError("memory needs one value for every unit")
            admitted = [
                (
                    None if last is None else _real(last, "last emission"),
                    _real(period, "held period", positive=True),
                )
                for last, period in (memory[unit] for unit in part)
            ]
            since, kept = admitted[0]
            for emitted, also in admitted[1:]:
                same = (since is None) == (emitted is None) and (
                    since is None
                    or emitted is None
                    or abs(since - emitted) <= 1e-9 * max(1.0, abs(since))
                )
                if not same or abs(kept - also) > 1e-9 * max(1.0, abs(kept)):
                    raise ValueError("the units of a domain hold different memories")
            held_memory[index] = (since, kept)

    support: Any = nx.Graph()
    support.add_nodes_from(range(size))
    for first in range(size):
        for second in range(first + 1, size):
            if relations[first, second] > 0.0:
                support.add_edge(first, second)
    remeshed = prepare_floor_units(
        support, coupling=1.0, sink=rests[0], forms=forms, boost=rise
    )
    for index, part in enumerate(domains):
        remeshed[index][("sink", index)]["weight"] = sinks[index]
        set_attr(remeshed.nodes[("sink", index)], ALIAS_EPI, rests[index])
        remeshed.nodes[index]["members"] = part
    for first, second in support.edges:
        remeshed[first][second]["weight"] = float(relations[first, second])
    set_capacity_by_total_conductance(remeshed, dict(enumerate(rates)))
    remeshed.graph["_t"] = _real(graph.graph.get("_t", 0.0), "graph clock")
    remeshed.graph["VF_MIN"], remeshed.graph["VF_MAX"] = rails
    for bound in ("EPI_MIN", "EPI_MAX"):
        if bound in graph.graph:
            remeshed.graph[bound] = _real(graph.graph[bound], bound)
    if operator is not None:
        prepared = (
            tuple(_form(remeshed, index) for index in range(size)),
            tuple(_capacity(remeshed, index) for index in range(size)),
            _support(remeshed, zero=True),
        )
        execute_recursivity_stage(
            remeshed,
            operator,
            tuple(range(size)),
            compute_delta_nfr=default_compute_delta_nfr,
        )
        reached = (
            tuple(_form(remeshed, index) for index in range(size)),
            tuple(_capacity(remeshed, index) for index in range(size)),
            _support(remeshed, zero=True),
        )
        if reached != prepared:
            raise RuntimeError("Recursivity moved a form, a capacity or a relation")
    return FloorDomainMedium(
        graph=remeshed,
        members=domains,
        floors={index: rests[index] + levels[index] for index in range(size)},
        medium=tuple(sorted(joined)),
        full=joined,
        memory=held_memory,
        periods=tuple(periods),
        steps=moved,
    )
