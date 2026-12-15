"""The parts of a medium as units: the law on counted pairs.

A *part* is a set of units that emits as one. With the exchange of capacity
on the pairs of the medium, a unit rises one step at each emission of a unit
of one of its pairs that it does not share, so a unit of a part rises as
many steps, at an emission of another part, as it has pairs with that part.
A cut is *even* when every unit of a part has the same number of pairs with
each other part. The units of a part then take the same steps, and the part
takes them as one: the pairs between the two parts over its own size.

This module owns the counts of a cut, the rest of a set of units of that law
alone, the exact model of units that have a size, a level of their own and
counted pairs, the remesh of a model into the medium of its parts, at any
level, and the declared reading of the parts: settled media under the write
read on the circle of the pair, their parts run as units against the medium,
a part pushed as one, and the same step taken again on the medium of parts.

Research evidence for the floor rule set; the set is not canonical. No engine
code runs here. ``python -m tests.operators._floor_part_units --out
runs.jsonl`` runs the declared table once, and ``--read runs.jsonl`` reads
its regularities.
"""

import argparse
import copy
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np

from tests.operators import _floor_domain_units as units
from tests.operators import _floor_rate_exchange as rates
from tests.operators import _floor_unit_times as times
from tests.operators import _floor_windings as wind
from tests.operators._floor_emission_model import BOOST
from tests.operators._floor_pressure_sweep import EVENTS_RATIO, start
from tests.operators._floor_proportions import ProportionExchangeModel

RISE, GATE = rates.RISE, rates.GATE
SINK, LEVEL = units.SINK, units.LEVEL
# The level that a part is given: that of a unit, or the one of its own rest.
LEVELS = ("unit", "own")
# Where a part is placed in its cycle: at its mean form, or at its stage.
PLACES = ("mean", "stage")

# The declared table.
EVEN_MEDIA = ("complete6", "complete8", "complete12", "complete16")
FEW_PAIRS = ("ring24", "torus36", "random20")
FULL, SHARES, STARTS = (0.1, 0.3), (1.0, 0.1), (2, 3)
KINDS = units.KINDS
FEW_KINDS = (("step", 0.3), ("draw", 0.15, 72))
# Cycles over which a medium and its parts are followed to their rest, and
# those over which their instants are set side by side.
CYCLES, BESIDE = 150, 20
# The steps by which a part is pushed as one, and the cycles that follow.
PUSHES, PUSHED = (-1.0, -0.25, 0.25, 1.0), 30
# The starts of a medium of parts, for the step taken again.
AGAIN = (4, 5)
# Two periods, lags or instants within this share of a period are the same.
EXACT = 1e-9
# The instants of a pushed medium and of its parts agree within this share.
TOGETHER = 1e-6
# A part taken with the level of a unit misses the period by this share.
MISSED = 1e-6
# With related parts: the period and the lags that a part with its own level
# gives, as shares of the period.
NEAR_PERIOD, NEAR_LAG = 1e-2, 3e-2
# On a cut that is not even: a period missed by more than this share.
FAR = 1e-3
# A pair holds no relation below this share of its full conductance.
NONE = 1e-9
MOST = 0.9

MEDIA = {
    "complete6": lambda: nx.complete_graph(6),
    "complete8": lambda: nx.complete_graph(8),
    "complete12": lambda: nx.complete_graph(12),
    "complete16": lambda: nx.complete_graph(16),
    "ring24": lambda: nx.cycle_graph(24),
    "random20": lambda: nx.random_regular_graph(3, 20, seed=5),
    "torus36": lambda: nx.convert_node_labels_to_integers(
        nx.grid_2d_graph(6, 6, periodic=True), ordering="sorted"
    ),
}


def counted(pairs, parts, size):
    """Place of each unit, pairs between two parts and pairs of each unit.

    ``pairs`` are the pairs of a medium of ``size`` units and ``parts`` a cut
    of them. Returns the part of every unit, the number of pairs between
    every two parts, and for every unit the number of its pairs with the
    units of each part, its own included.
    """
    place = np.empty(size, dtype=int)
    for index, part in enumerate(parts):
        place[list(part)] = index
    count = len(parts)
    between = np.zeros((count, count))
    each = np.zeros((size, count))
    for left, right in pairs:
        each[left, place[right]] += 1.0
        each[right, place[left]] += 1.0
        if place[left] != place[right]:
            between[place[left], place[right]] += 1.0
            between[place[right], place[left]] += 1.0
    return place, between, each


def uneven(parts, each):
    """Largest difference, inside a part, of the pairs of two units with another part."""
    worst = 0.0
    for index, part in enumerate(parts):
        rows = np.delete(each[list(part)], index, axis=1)
        if rows.size:
            worst = max(worst, float((rows.max(axis=0) - rows.min(axis=0)).max()))
    return worst


def steps(sizes, joined):
    """Steps that each part takes at an emission of each other one.

    Row ``a`` holds, for every part ``b``, the pairs between the two over
    the size of ``a``: in an even cut, the pairs of each unit of ``a`` with
    the units of ``b``.
    """
    return np.asarray(joined, float) / np.asarray(sizes, float)[:, None]


def composed(parts, sets):
    """The cut of the units into the sets of their parts."""
    return [
        tuple(sorted(unit for index in chosen for unit in parts[index]))
        for chosen in sets
    ]


def _stiff(sinks, between):
    between = np.asarray(between, float)
    return np.diag(np.asarray(sinks, float) + between.sum(axis=1)) - between


def rest_alone(sinks, intrinsic, levels, between):
    """Period and heights of a set that emits as one alone, or ``None``.

    The units have the sink conductances ``sinks``, the rates ``intrinsic``
    and the levels ``levels`` above the sink, for each unit of their sink,
    and they hold the relations ``between``. The state is the fixed point of
    their flow over one period followed by the rise of every unit, with the
    period at which the first unit stands at its level. ``None`` when the
    units at their level do not open every other one.
    """
    sinks, intrinsic = np.asarray(sinks, float), np.asarray(intrinsic, float)
    between = np.asarray(between, float)
    size = len(sinks)
    stiff = _stiff(sinks, between)
    values, vectors = np.linalg.eig(-intrinsic[:, None] * stiff)
    inverse = np.linalg.inv(vectors)
    target = sinks * np.asarray(levels, float)

    def before(period):
        flow = ((vectors * np.exp(values * period)) @ inverse).real
        return np.linalg.solve(np.eye(size) - flow, flow @ np.full(size, BOOST))

    unit = 1.0 / float((intrinsic * sinks).max())
    early, late = 1e-4 * unit, 1e4 * unit
    for _ in range(140):
        middle = float(np.sqrt(early * late))
        if float((stiff @ before(middle) - target).min()) > 0.0:
            early = middle
        else:
            late = middle
    heights = before(late)
    margin, fired = stiff @ heights - target, []
    while True:
        opened = [
            place
            for place in range(size)
            if place not in fired and margin[place] <= 1e-9 * max(1.0, sinks[place])
        ]
        if not opened:
            break
        fired += opened
        margin = margin - BOOST * between[:, opened].sum(axis=1)
    if len(fired) != size:
        return None
    return late, heights


def level_alone(sinks, intrinsic, levels, between):
    """Level of a set as one unit, for each unit of its sink, or ``None``.

    The level at which a unit with the sum of the sinks of the set, and the
    rate at which its inverse rates add, has alone the period of the rest of
    the set alone.
    """
    if len(sinks) == 1:
        return float(np.asarray(levels, float)[0])
    found = rest_alone(sinks, intrinsic, levels, between)
    if found is None:
        return None
    sink = float(np.sum(sinks))
    rate = 1.0 / float((1.0 / np.asarray(intrinsic, float)).sum())
    return float(BOOST / np.expm1(sink * rate * found[0]))


def time_to_level(sinks, intrinsic, levels, between, heights):
    """Time after which the first unit of a set alone stands at its level."""
    sinks, intrinsic = np.asarray(sinks, float), np.asarray(intrinsic, float)
    stiff = _stiff(sinks, between)
    values, vectors = np.linalg.eig(-intrinsic[:, None] * stiff)
    modes = np.linalg.inv(vectors) @ np.asarray(heights, float)
    target = sinks * np.asarray(levels, float)

    def lowest(time):
        form = (vectors @ (modes * np.exp(values * time))).real
        return float((stiff @ form - target).min())

    if lowest(0.0) <= 0.0:
        return 0.0
    early, late = 0.0, 0.02 / float((intrinsic * sinks).max())
    while lowest(late) > 0.0:
        early, late = late, 2.0 * late
        if late > 1e6:
            raise RuntimeError("no unit of the set reaches its level")
    for _ in range(80):
        middle = 0.5 * (early + late)
        if lowest(middle) > 0.0:
            early = middle
        else:
            late = middle
    return late


class CountedExchangeModel(ProportionExchangeModel):
    """Units of the law that have a size, a level of their own and counted pairs.

    ``sizes`` are the sink conductances of the units, ``joined`` the count of
    each pair and ``levels`` the level of each unit above the sink, for each
    unit of its sink: that of a unit of the set when none is given. A pair
    of the count ``P`` has ``P`` times the full conductance. At an emission
    of one of its units that the other does not share, the other unit rises
    by ``P`` over its own size, in steps of the exchange, and the emitter
    lowers by ``P`` over its own. With sizes and counts of one this is the
    law of the units.
    """

    def __init__(
        self,
        sizes,
        joined,
        relations,
        intrinsic,
        *,
        full,
        levels=None,
        keeps=None,
        **options,
    ):
        sizes = np.asarray(sizes, float)
        count = len(sizes)
        support = nx.empty_graph(count)
        for left in range(count):
            for right in range(left + 1, count):
                if joined[left][right] > 0:
                    weight = float(relations[left][right])
                    support.add_edge(left, right, weight=weight)
        self.sizes, self.joined = sizes, np.asarray(joined, float)
        self.levels = (
            np.full(count, LEVEL) if levels is None else np.asarray(levels, float)
        )
        held = options.get("period") is not None
        super().__init__(
            support,
            full=full,
            sinks=sizes,
            intrinsic=np.asarray(intrinsic, float),
            **options,
        )
        shared = self.joined[self._left, self._right]
        self._scale = full * shared
        self._rise_left = shared / sizes[self._left]
        self._rise_right = shared / sizes[self._right]
        self._falls = np.log1p(BOOST / self.levels)
        self.own = self._falls / (self.intrinsic * self.sinks)
        if keeps is None:
            keeps = np.full(count, not held)
        self.keeps = np.array(keeps, dtype=bool)
        self.period = np.where(self.keeps, self.own, self.period)

    def scale(self, pair):
        return self.full * float(self.joined[pair[0], pair[1]])

    def angles(self, state):
        """Angle of every form on the fall of its unit alone, in turns."""
        height = np.asarray(state, float) - self.sink
        return np.log((self.levels + BOOST) / height) / self._falls

    def _margin(self, state, total, level):
        return super()._margin(state, total, self.sinks * self.levels)

    def _time(self, state, total, level, first):
        return super()._time(state, total, self.sinks * self.levels, first)

    def _after(self, held, last, fired):
        emitters = list(fired)
        self.emitted[emitters] += 1
        for unit in emitters:
            if self.clock > last[unit]:
                kept = self.clock - last[unit]
                took = self.band is None or kept >= (1.0 - self.band) * self.own[unit]
                self.keeps[unit] = not took
        active = np.zeros(len(self.nodes), dtype=bool)
        active[emitters] = True
        chosen = np.flatnonzero(active[self._left] != active[self._right])
        if not chosen.size:
            return
        left, right = self._left[chosen], self._right[chosen]
        emits = active[left]
        up = np.where(emits, self._rise_right[chosen], self._rise_left[chosen])
        down = np.where(emits, self._rise_left[chosen], self._rise_right[chosen])
        change = np.zeros(len(self.nodes))
        np.add.at(change, np.where(emits, right, left), up)
        np.subtract.at(change, np.where(emits, left, right), down)
        self.steps += float(up.sum())
        self.intrinsic = self.intrinsic * self.exchange**change
        self.moved += change
        self.own = self._falls / (self.intrinsic * self.sinks)
        self.period[self.keeps] = self.own[self.keeps]


def numbers(system):
    """Sizes, levels and counts of the pairs of a model, of units or of parts."""
    size = len(system.nodes)
    if isinstance(system, CountedExchangeModel):
        return system.sizes, system.levels, system.joined
    joined = np.zeros((size, size))
    for left, right in system.pairs:
        joined[left, right] = joined[right, left] = 1.0
    return np.asarray(system.sinks, float), np.full(size, LEVEL), joined


def remesh(system, state, parts, level="own", place="stage"):
    """The medium of the parts of a model, and the forms of its parts.

    ``system`` is a model of units or of parts in the state ``state``, and
    ``parts`` a cut of its units. A part has the sum of their sizes, the
    rate at which their inverse rates add, with another part the sum of
    their relations and of the counts of their pairs, and the memory of its
    first unit. With ``level="own"`` it has the level of its own rest alone
    with the full relation on each of its pairs, and with ``"unit"`` that of
    a unit of the set. With ``place="stage"`` its form is the one from which
    a unit of its rate and level, alone, stands at its level when the part
    alone does. With ``"mean"`` it counts every unit by its inverse rate.

    Returns the model, its forms, and the parts that have no rest alone,
    which are given the level of a unit.
    """
    if level not in LEVELS or place not in PLACES:
        raise ValueError("unknown level or place of a part")
    size = len(system.nodes)
    sizes, levels, joined = numbers(system)
    count = len(parts)
    if sorted(unit for part in parts for unit in part) != list(range(size)):
        raise ValueError("parts must split the units of the model")
    state = np.asarray(state, float)
    slow = 1.0 / np.asarray(system.intrinsic, float)
    new_sizes = np.array([sizes[list(part)].sum() for part in parts])
    new_rate = np.array([1.0 / slow[list(part)].sum() for part in parts])
    new_joined = np.zeros((count, count))
    relations = np.zeros((count, count))
    for left in range(count):
        for right in range(left + 1, count):
            block = np.ix_(list(parts[left]), list(parts[right]))
            new_joined[left, right] = new_joined[right, left] = joined[block].sum()
            relations[left, right] = relations[right, left] = system.between[
                block
            ].sum()
    new_levels, forms, without = np.empty(count), np.empty(count), []
    for index, part in enumerate(parts):
        members = list(part)
        inside = np.ix_(members, members)
        found = levels[members[0]] if len(members) == 1 else LEVEL
        if level == "own" and len(members) > 1:
            found = level_alone(
                sizes[members],
                system.intrinsic[members],
                levels[members],
                system.full * joined[inside],
            )
            if found is None:
                without.append(index)
                found = LEVEL
        new_levels[index] = found
        if place == "stage":
            left = time_to_level(
                sizes[members],
                system.intrinsic[members],
                levels[members],
                system.between[inside],
                state[members] - SINK,
            )
            fall = new_rate[index] * new_sizes[index] * left
            forms[index] = SINK + found * float(np.exp(fall))
        else:
            forms[index] = new_rate[index] * float(slow[members] @ state[members])
    first = [part[0] for part in parts]
    reduced = CountedExchangeModel(
        new_sizes,
        new_joined,
        relations,
        new_rate,
        full=system.full,
        levels=new_levels,
        keeps=system.keeps[first],
        step=system.step,
        ratio=EVENTS_RATIO,
        record=False,
        band=GATE,
        rhythm=True,
        reading="pairs",
        last=system.last[first],
        period=system.period[first],
    )
    reduced.clock = system.clock
    return reduced, forms, without


def push(system, part, count):
    """Push the rate of every unit of ``part`` by ``count`` steps of the rise."""
    members = list(part)
    system.intrinsic = np.array(system.intrinsic, dtype=float)
    system.intrinsic[members] *= RISE ** float(count)
    falls = getattr(system, "_falls", system.turn)
    system.own = falls / (system.intrinsic * system.sinks)
    system.period[system.keeps] = system.own[system.keeps]
    system._solve()


def follow(system, state, count, cut=None):
    """``count`` instants of a model from ``state``, and what it holds on the way.

    Returns the instants, each with its clock and its emitters, the state
    after the last one, and with a ``cut`` of the units the largest relation
    that two units of different parts held, over its full conductance.
    """
    record, clock, most = [], 0.0, 0.0
    cross = None
    if cut is not None:
        place = np.empty(len(system.nodes), dtype=int)
        for index, part in enumerate(cut):
            place[list(part)] = index
        cross = place[system._left] != place[system._right]
    for _ in range(count):
        elapsed, fired, state = system.event(state)
        clock += elapsed
        record.append((clock, tuple(fired)))
        if cross is not None and cross.any():
            held = system.between[system._left[cross], system._right[cross]]
            most = max(most, float((held / system._scale[cross]).max()))
    return record, state, most


def in_parts(record, parts):
    """The instants of a record of units as emissions of whole parts.

    Each instant gives its clock and the parts whose units emitted at it.
    ``None`` from the first instant at which a part emits in part.
    """
    owner = {unit: index for index, part in enumerate(parts) for unit in part}
    found = []
    for clock, fired in record:
        chosen = sorted({owner[unit] for unit in fired})
        if sum(len(parts[index]) for index in chosen) != len(fired):
            found.append(None)
            break
        found.append((clock, tuple(chosen)))
    return found


def at_rest(instants, count):
    """Period and lag of each part behind the first, from the last instants.

    ``instants`` hold a clock and the parts that emitted. ``None`` when the
    last ones are not one emission of each of the ``count`` parts alone.
    """
    tail = instants[-(count + 1) :]
    if len(tail) <= count or any(found is None for found in tail):
        return None
    fired = [emitters for _clock, emitters in tail[:-1]]
    if any(len(emitters) != 1 for emitters in fired):
        return None
    order = [emitters[0] for emitters in fired]
    if sorted(order) != list(range(count)) or tail[-1][1] != fired[0]:
        return None
    clocks = [clock for clock, _emitters in tail]
    period = clocks[-1] - clocks[0]
    when = dict(zip(order, clocks))
    return period, [((when[part] - when[0]) / period) % 1.0 for part in range(count)]


def beside(first, second, period):
    """How far the instants of two records of parts stand, and where they part.

    Returns the largest difference of two clocks over ``period`` while the
    two records hold the same emitters, and the place of the first instant
    at which they do not, or ``None``.
    """
    worst = 0.0
    for place, (one, two) in enumerate(zip(first, second)):
        if one is None or two is None or one[1] != two[1]:
            return worst, place
        worst = max(worst, abs(one[0] - two[0]) / period)
    return worst, None


def apart(found, rest):
    """Period of a rest over that of another, less one, and their largest lag apart."""
    gaps = [abs(one - two) % 1.0 for one, two in zip(found[1], rest[1])]
    return found[0] / rest[0] - 1.0, max(min(gap, 1.0 - gap) for gap in gaps)


def settle_on(graph, full, share, kind, seed, windows=units.WINDOWS, after=units.AFTER):
    """A run of a medium under the adopted write, with its model.

    The run has the windows and the stretch of the declared grids, unless
    fewer are asked. Returns the model and its forms after the stretch, and
    what the stretch shows.
    """
    system, size = wind.model_on(graph, full, share, kind, ProportionExchangeModel)
    state = start(size, seed)
    for _ in range(windows):
        for _ in range(units.WINDOW * size):
            _elapsed, _fired, state = system.event(state)
        system.close_window()
    refusals = system.refusals
    instants, _held, state = wind.followed(
        system, state, size, after * units.WINDOW * size
    )
    found = times.stretch(instants, size)
    found["refusals"] = int(system.refusals - refusals)
    return system, state, found


def settle(name, full, share, kind, seed):
    """A run of a declared medium, with the windows of the declared grids."""
    return settle_on(MEDIA[name](), full, share, kind, seed)


def cut_of(system, parts):
    """What a cut of a model is: sizes, counts, steps, relations and rates."""
    size = len(system.nodes)
    sizes, _levels, joined = numbers(system)
    pairs = [(int(left), int(right)) for left, right in system.pairs]
    place, _between, each = counted(pairs, parts, size)
    part_sizes = np.array([sizes[list(part)].sum() for part in parts])
    between = np.zeros((len(parts), len(parts)))
    cross, related = 0, 0
    for (left, right), scale in zip(pairs, system._scale):
        if place[left] == place[right]:
            continue
        between[place[left], place[right]] += joined[left, right]
        between[place[right], place[left]] += joined[left, right]
        cross += 1
        related += int(system.between[left, right] > NONE * scale)
    weighted = np.zeros((size, len(parts)))
    for left, right in pairs:
        weighted[left, place[right]] += joined[left, right] / sizes[left]
        weighted[right, place[left]] += joined[left, right] / sizes[right]
    return {
        "sizes": part_sizes.tolist(),
        "pairs between parts": between.tolist(),
        "steps": steps(part_sizes, between).tolist(),
        "uneven": uneven(parts, weighted),
        "pairs across": cross,
        "related pairs across": related,
        "spread of rates in a part": [
            float(
                system.intrinsic[list(part)].max() / system.intrinsic[list(part)].min()
            )
            for part in parts
        ],
        "interior units": int(
            sum(
                1
                for unit in range(size)
                if np.delete(each[unit], place[unit]).sum() == 0.0
            )
        ),
    }


def against(system, state, parts, cycles=CYCLES, besides=BESIDE):
    """A model at rest against the medium of its parts, at two levels.

    The model is followed from ``state`` and its parts are run as units
    from the same instant, with the level of a unit and with their own.
    Returns the rest of the model, and for each level whether a part has no
    rest alone, how far the first instants stand from those of the model
    and where they part, and the rest of the parts against that of the
    model.
    """
    count = len(parts)
    whole, _state, _most = follow(copy.deepcopy(system), state.copy(), cycles * count)
    whole = in_parts(whole, parts)
    rest = at_rest(whole, count)
    out = {"rest": rest}
    if rest is None:
        return out
    for level in LEVELS:
        reduced, forms, without = remesh(copy.deepcopy(system), state, parts, level)
        record, _state, _most = follow(reduced, forms.copy(), cycles * count)
        seen = at_rest(record, count)
        far, parted = beside(whole[: besides * count], record, rest[0])
        read = {
            "without a rest alone": len(without),
            "instants apart": far,
            "parted at": parted,
            "rest": seen,
        }
        if seen is not None:
            read["period apart"], read["lag apart"] = apart(seen, rest)
        out[level] = read
    return out


def pushed(system, state, parts, counts=PUSHES, cycles=PUSHED):
    """Each part pushed as one, in the model and in the medium of its parts.

    The rates of the units of a part are multiplied by the rise to each of
    ``counts``, the parts are remeshed with their own level at their stage,
    and both are followed. Returns for each push whether the model keeps
    its parts whole, the largest relation that two of its parts held,
    its refusals, how far the instants of the two stand and where they
    part, and the two rests.
    """
    count, found = len(parts), []
    first, _state, _most = follow(copy.deepcopy(system), state.copy(), count + 1)
    period = at_rest(in_parts(first, parts), count)[0]
    for index, part in enumerate(parts):
        for steps_of in counts:
            whole = copy.deepcopy(system)
            push(whole, part, steps_of)
            reduced, forms, without = remesh(whole, state, parts)
            refusals = whole.refusals
            record, _state, most = follow(whole, state.copy(), cycles * count, parts)
            record = in_parts(record, parts)
            other, _state, _most = follow(reduced, forms.copy(), cycles * count)
            far, parted = beside(record, other, period)
            found.append(
                {
                    "part": index,
                    "steps": steps_of,
                    "without a rest alone": len(without),
                    "whole": record[-1] is not None,
                    "relation between parts": most,
                    "refusals": int(whole.refusals - refusals),
                    "refusals of the parts": int(reduced.refusals),
                    "instants apart": far,
                    "parted at": parted,
                    "rest": at_rest(record, count),
                    "rest of the parts": at_rest(other, count),
                    "as one": record[-1] is not None and len(record[-1][1]) == count,
                    "parts as one": len(other[-1][1]) == count,
                }
            )
    return found


def again(system, state, parts, seeds=AGAIN, cycles=CYCLES):
    """The step taken again: the medium of the parts from new starts.

    The parts of ``system`` are remeshed with their own level. Their medium
    is run from the forms of each seed, with no relation and no memory,
    through the windows and the stretch of the declared grids. Where it
    settles in sets of parts, those are remeshed in turn and run against
    it. Returns for each seed what the stretch shows, the cut into sets and
    the sets against the medium of parts.
    """
    reduced, _forms, without = remesh(copy.deepcopy(system), state, parts)
    count, found = len(parts), []
    for seed in seeds:
        spread = np.random.default_rng(seed).uniform(0.02, 0.98, count)
        medium = CountedExchangeModel(
            reduced.sizes,
            reduced.joined,
            np.zeros((count, count)),
            reduced.intrinsic,
            full=reduced.full,
            levels=reduced.levels,
            step=reduced.step,
            ratio=EVENTS_RATIO,
            record=False,
            band=GATE,
            rhythm=True,
            reading="pairs",
        )
        forms = SINK + medium.levels + BOOST * spread
        for _ in range(units.WINDOWS):
            for _ in range(units.WINDOW * count):
                _elapsed, _fired, forms = medium.event(forms)
            medium.close_window()
        instants, _held, forms = wind.followed(
            medium, forms, count, units.AFTER * units.WINDOW * count
        )
        seen = times.stretch(instants, count)
        read = {
            "seed": seed,
            "without a rest alone": len(without),
            "kind": seen["kind"],
            "sets": [list(chosen) for chosen in seen["parts"]],
        }
        if seen["kind"] == "settled":
            sets = [tuple(chosen) for chosen in seen["order"]]
            read["sets"] = [list(chosen) for chosen in sets]
            read["cut"] = cut_of(medium, sets)
            read["against"] = against(medium, forms, sets, cycles)
        found.append(read)
    return found


def run(name, full, share, kind, seed):
    """One declared run: a medium, its parts as units, its pushes and the step again."""
    system, state, found = settle(name, full, share, tuple(kind), seed)
    out = {
        "kind": found["kind"],
        "parts": len(found["parts"]),
        "refusals": found["refusals"],
    }
    if found["kind"] != "settled":
        return out
    parts = [tuple(part) for part in found["order"]]
    out["order"] = [list(part) for part in parts]
    out["cut"] = cut_of(system, parts)
    out["against"] = against(system, state, parts)
    if out["cut"]["uneven"] == 0.0 and out["against"]["rest"] is not None:
        out["pushed"] = pushed(system, state, parts)
        out["again"] = again(system, state, parts)
    return out


def tasks(starts=STARTS):
    """The declared runs."""
    found = [
        (name, full, share, list(kind), seed)
        for name in EVEN_MEDIA
        for full in FULL
        for share in SHARES
        for kind in KINDS
        for seed in starts
    ]
    found += [
        (name, full, share, list(kind), seed)
        for name in FEW_PAIRS
        for full in FULL
        for share in SHARES
        for kind in FEW_KINDS
        for seed in starts
    ]
    return found


def _cell(task):
    try:
        return task, run(*task)
    except Exception as error:  # a run that breaks is recorded and not repeated
        return task, {"error": repr(error)}


def _share(count, total, bar=1.0):
    return [int(count), int(total), bool(total and count >= bar * total)]


def _exact(read):
    return (
        read.get("rest") is not None
        and abs(read["period apart"]) <= EXACT
        and read["lag apart"] <= EXACT
    )


def _far(read, share):
    return read.get("rest") is None or abs(read["period apart"]) > share


def regularities(results):
    """The regularities of the declared reading and what it records."""
    read = [(task, found) for task, found in results if "error" not in found]
    settled = [(task, found) for task, found in read if found["kind"] == "settled"]
    held = [(task, found) for task, found in settled if found["against"]["rest"]]
    even = [(task, found) for task, found in held if found["cut"]["uneven"] == 0.0]
    alone = [item for item in even if item[1]["cut"]["related pairs across"] == 0]
    related = [item for item in even if item[1]["cut"]["related pairs across"] > 0]
    odd = [(task, found) for task, found in held if found["cut"]["uneven"] > 0.0]
    count = Counter()
    for _task, found in alone:
        own = found["against"]["own"]
        count["exact at rest"] += _exact(own)
        count["exact instants"] += (
            own["parted at"] is None and own["instants apart"] <= EXACT
        )
    unlike = [
        item
        for item in alone
        if max(item[1]["cut"]["spread of rates in a part"]) > 1.0 + 1e-9
    ]
    for _task, found in unlike:
        count["unit level misses"] += _far(found["against"]["unit"], MISSED)
    for _task, found in related:
        own = found["against"]["own"]
        count["related near"] += (
            own.get("rest") is not None
            and abs(own["period apart"]) <= NEAR_PERIOD
            and own["lag apart"] <= NEAR_LAG
        )
    few = [(task, found) for task, found in held if task[0] in FEW_PAIRS]
    for _task, found in few:
        count["few pairs uneven"] += found["cut"]["uneven"] > 0.0
    for _task, found in odd:
        count["uneven far"] += _far(found["against"]["own"], FAR)
    pushes = [
        (task, push_)
        for task, found in alone
        for push_ in found.get("pushed", ())
        if push_["whole"]
        and push_["relation between parts"] <= NONE
        and push_["refusals"] == 0
        and push_["refusals of the parts"] == 0
        and push_["without a rest alone"] == 0
    ]
    for _task, push_ in pushes:
        count["pushes together"] += (
            push_["parted at"] is None and push_["instants apart"] <= TOGETHER
        )
    twice = [
        (task, taken)
        for task, found in even
        for taken in found.get("again", ())
        if taken["kind"] == "settled"
        and taken["against"]["rest"] is not None
        and taken["cut"]["related pairs across"] == 0
        and taken["against"]["own"]["without a rest alone"] == 0
        and any(len(chosen) > 1 for chosen in taken["sets"])
    ]
    for _task, taken in twice:
        count["again exact"] += _exact(taken["against"]["own"])
    found = {
        "runs": len(results),
        "broken": len(results) - len(read),
        "L1 a part with its own level, at rest": _share(
            count["exact at rest"], len(alone)
        ),
        "L2 its instants": _share(count["exact instants"], len(alone)),
        "L3 the level of a unit misses": _share(
            count["unit level misses"], len(unlike), MOST
        ),
        "L4 related parts: near": _share(count["related near"], len(related), MOST),
        "L5 few pairs: no even cut": _share(count["few pairs uneven"], len(few)),
        "L6 no unit on an uneven cut": _share(count["uneven far"], len(odd), MOST),
        "L7 a part pushed as one": _share(count["pushes together"], len(pushes)),
        "L8 the step taken again": _share(count["again exact"], len(twice)),
    }
    # Recorded, with no criterion.
    kinds = Counter((task[0], found["kind"]) for task, found in read)
    found["by medium"] = {
        name: {
            kind: kinds[(name, kind)]
            for kind in ("one", "settled", "moving")
            if kinds[(name, kind)]
        }
        for name in EVEN_MEDIA + FEW_PAIRS
    }
    found["settled runs that keep their cut"] = len(held)
    found["even cuts"] = len(even)
    found["even cuts with related parts"] = len(related)
    found["uneven cuts"] = len(odd)
    found["parts of the even cuts"] = dict(
        sorted(Counter(found_["parts"] for _task, found_ in even).items())
    )
    found["largest steps of a part"] = sorted(
        max(max(row) for row in found_["cut"]["steps"]) for _task, found_ in even
    )[-5:]
    return found


def load(path):
    with open(path, encoding="utf-8") as lines:
        return [json.loads(line) for line in lines]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out")
    parser.add_argument("--read")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--starts", type=int, nargs="*")
    arguments = parser.parse_args()
    if arguments.read:
        found = regularities(load(arguments.read))
        print(json.dumps(found, indent=1, default=lambda value: value.item()))
        return
    jobs = tasks(tuple(arguments.starts) if arguments.starts else STARTS)
    with (
        ProcessPoolExecutor(arguments.workers) as pool,
        open(arguments.out, "w", encoding="utf-8") as lines,
    ):
        for task, outcome in pool.map(_cell, jobs, chunksize=1):
            lines.write(json.dumps([task, outcome]) + "\n")
            lines.flush()


if __name__ == "__main__":
    main()
