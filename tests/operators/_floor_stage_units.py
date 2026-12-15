"""The rule of resonant relations read on the stage of a unit, and its grid.

A unit keeps a memory of its own emissions: the time of the last one and its
last period, the time between its last two. Its *stage* is the time since
its last emission over that period. Units that emit as one share it, which
the angle of their forms does not. This module owns the exact model of the
rule when it reads stages, the solution of a set at rest under it, the two
reduced laws of a part as one unit, the declared grid, the function of a run
and the reading of its regularities. Every run uses exact models: no engine
code runs.

Under this rule the units of a part stand at one stage, so both reduced laws
read one weight between two parts. The *bare* law takes a part as a unit of
the set. The *shaped* law lets it emit at the level at which a unit of its
rate has the rhythm of the state in which the part rests alone.

``python -m tests.operators._floor_stage_units --out runs.jsonl`` runs the
whole grid once. ``--read runs.jsonl`` prints the regularities from a file
of runs. The tests run a part of the grid.
"""

import argparse
import functools
import json
import math
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np

from tests.operators import _floor_domain_units as units
from tests.operators import _floor_emission_model as model
from tests.operators._floor_pressure_model import PressureFloorModel
from tests.operators._floor_pressure_sweep import EVENTS_RATIO, MEDIA, start, weighted
from tests.operators._floor_resonant_relation_model import (
    ResonantRelationModel,
    set_at_rest,
    weight,
)
from tests.operators._floor_resonant_relation_sweep import rates_of

NAMES = units.NAMES
FULL = (0.03, 0.05, 0.1, 0.3)
STEPS = units.STEPS
KINDS = units.KINDS
STARTS = units.STARTS
WINDOW, WINDOWS, AFTER = units.WINDOW, units.WINDOWS, units.AFTER


class StageRelationModel(ResonantRelationModel):
    """The rule of resonant relations read on the stage of each unit.

    ``last`` holds the time of the last emission of each unit and ``period``
    its last period. Before its second emission the period of a unit is that
    of a unit alone, and before its first its stage is the angle of its
    form. The rule reads the weight of the distance between two stages,
    before any rise of the instant, where the parent reads two angles.

    ``own`` holds the period that each unit has alone. With a ``band`` a unit
    takes the time since its last emission as its period only when it emits
    inside that share of a turn before the end of its own cycle. Emitting
    earlier, it keeps its own period: a *refusal*, and a *break* when it had
    taken another period before. Without a band every period is taken.

    With ``rhythm`` the weight of a pair is that of its two stages times
    that of the periods that its two units hold: one for equal periods and
    zero when the shorter is three quarters of the longer or less.

    A ``words`` reader receives the occurrences of every instant: the units
    that emitted, what each did with its period, the stages read before the
    rises and the relations held before the instant. It changes nothing.
    """

    def __init__(
        self,
        support,
        *,
        last=None,
        period=None,
        band=None,
        own=None,
        rhythm=False,
        words=None,
        **options,
    ):
        super().__init__(support, **options)
        size = len(self.nodes)
        # A reader of the occurrences of every instant, when one is given.
        self.words = words
        self.clock = 0.0
        self.last = np.full(size, np.nan) if last is None else np.array(last, float)
        alone = self.turn / (self.intrinsic * self.sinks)
        self.own = alone.copy() if own is None else np.array(own, float)
        self.period = self.own.copy() if period is None else np.array(period, float)
        self.band, self.breaks, self.refusals = band, 0, 0
        self.rhythm = rhythm

    def stages(self, state):
        """Stage of every unit now, and the angle of its form before it emits."""
        kept = (self.clock - self.last) / self.period
        return np.where(np.isnan(self.last), self.angles(state), kept)

    def scale(self, pair):
        """Conductance of the two units of ``pair`` at one stage."""
        return self.full

    def event(self, state):
        elapsed, targets, after = PressureFloorModel.event(self, state)
        self.clock += elapsed
        before = after.copy()
        before[list(targets)] -= model.BOOST
        turns = self.stages(before)
        held = None if self.words is None else self.between.copy()
        fired, pending, written = list(targets), list(targets), set()
        while pending:
            for pair in self.pairs:
                if pair in written or not (pair[0] in pending or pair[1] in pending):
                    continue
                gap = abs(turns[pair[0]] - turns[pair[1]]) % 1.0
                share = weight(min(gap, 1.0 - gap), self.gate)
                if self.rhythm:
                    short, long = sorted(self.period[list(pair)])
                    share *= weight(1.0 - short / long, self.gate)
                goal = self.scale(pair) * share
                value = (1.0 - self.step) * self.between[pair] + self.step * goal
                self.between[pair] = self.between[pair[::-1]] = value
                written.add(pair)
                self._read[pair] += 1
                self._heard[pair] += share > 0.0
                self._weights[pair] += share
            self._rewire()
            pending = []
            while True:
                opened = [
                    int(unit)
                    for unit in np.nonzero(self.margin(after) <= 1e-9)[0]
                    if unit not in fired
                ]
                if not opened:
                    break
                after[opened] += model.BOOST
                fired += opened
                pending += opened
        outcomes = {}
        for unit in fired:
            if self.clock > self.last[unit]:
                kept = self.clock - self.last[unit]
                if self.band is None or kept >= (1.0 - self.band) * self.own[unit]:
                    self.period[unit] = kept
                    outcomes[unit] = "take"
                else:
                    self.refusals += 1
                    broke = bool(self.period[unit] != self.own[unit])
                    self.breaks += int(broke)
                    outcomes[unit] = "break" if broke else "refuse"
                    self.period[unit] = self.own[unit]
            self.last[unit] = self.clock
        if self.words is not None:
            self.words.instant(self, fired, outcomes, turns, held)
        np.minimum(self._low, self.between, out=self._low)
        np.maximum(self._high, self.between, out=self._high)
        if self.record:
            self.relations.append(self.between.copy())
        return elapsed, tuple(sorted(fired)), after


def rest_with_full_relations(rates, full, band=None, medium=None):
    """Period and heights of a set at rest with every relation full, or ``None``.

    Under the stage rule a set that emits as one reads the weight one on
    every pair, so its relations rest at ``full``. ``None`` when the units at
    their level do not open every other one. With a ``band`` every unit has
    to take the period of the set: it emits inside that share of a turn
    before the end of its own cycle. ``medium`` holds one where two units of
    the set can relate, and every pair can when it is not given. No model
    runs.
    """
    rates = np.asarray(rates, float)
    size = len(rates)
    if medium is None:
        medium = np.ones((size, size)) - np.eye(size)
    medium = np.asarray(medium, float)
    period, heights, _angles, opens = set_at_rest(rates, full * medium, EVENTS_RATIO)
    turn = math.log(units.SPAN / units.LEVEL)
    if not opens or (band is not None and rates.min() * period < (1.0 - band) * turn):
        return None
    return period, heights


def level_of(rates, full, band=None, medium=None):
    """Level of a part as a unit, for a sink conductance of one, or ``None``.

    The level at which a unit of the rate of the part has the period of the
    state in which the part rests alone under the stage rule, with full
    relations on the pairs of ``medium`` inside it.
    """
    rates = np.asarray(rates, float)
    if len(rates) == 1:
        return units.LEVEL
    found = rest_with_full_relations(rates, full, band, medium)
    if found is None:
        return None
    harmonic = len(rates) / (1.0 / rates).sum()
    return model.BOOST / math.expm1(harmonic * found[0])


class StageUnitsModel(StageRelationModel):
    """Parts of a medium as units under the stage rule.

    Each part has the sink conductance, the rate and the form of its reduced
    unit, one stage, and with another part a relation whose goal is ``full``
    times the number of pairs of their units times the weight of their two
    stages. With ``levels`` a part emits at its own level: the shaped law.

    ``pairs`` counts the pairs of the medium between every two parts. Two
    parts with none hold no relation. Without it the medium is complete.
    """

    def __init__(
        self,
        parts,
        intrinsic,
        *,
        full,
        step,
        relations,
        levels=None,
        pairs=None,
        **memory,
    ):
        size = len(parts)
        support = nx.empty_graph(size)
        for left in range(size):
            for right in range(left + 1, size):
                if pairs is None or pairs[left][right] > 0:
                    support.add_edge(left, right, weight=float(relations[left, right]))
        intrinsic = np.asarray(intrinsic, float)
        super().__init__(
            support,
            full=full,
            step=step,
            sinks=[float(len(part)) for part in parts],
            intrinsic=[1.0 / (1.0 / intrinsic[list(part)]).sum() for part in parts],
            ratio=EVENTS_RATIO,
            record=False,
            **memory,
        )
        self.sizes = [len(part) for part in parts]
        self.count = pairs
        self.excess = np.array(
            [
                0.0 if levels is None else count * (levels[place] - units.LEVEL)
                for place, count in enumerate(self.sizes)
            ]
        )
        if levels is not None:
            # A part with a level of its own has, alone, the period of its rest.
            self.own = np.log1p(model.BOOST / np.asarray(levels, float)) / (
                self.intrinsic * self.sinks
            )

    def margin(self, state):
        """Outflow of every part above its own level of emission."""
        return (super().margin(state) - self.excess) / self.sinks

    def scale(self, pair):
        if self.count is None:
            return self.full * self.sizes[pair[0]] * self.sizes[pair[1]]
        return self.full * float(self.count[pair[0]][pair[1]])


def exact(medium, full, step, kind, begin, band=None, rhythm=False):
    """The exact run under the stage rule, and a recorded stretch after it."""
    relation, seed = begin
    graph = MEDIA[medium]()
    size = graph.number_of_nodes()
    intrinsic = rates_of(size, kind)
    system = StageRelationModel(
        weighted(graph, full if relation == "full" else 0.0),
        full=full,
        step=step,
        intrinsic=intrinsic,
        ratio=EVENTS_RATIO,
        record=False,
        band=band,
        rhythm=rhythm,
    )
    state, held, last, clock = start(size, seed), [], [], 0.0
    for window in range(WINDOWS):
        for _ in range(WINDOW * size):
            elapsed, targets, state = system.event(state)
            if window == WINDOWS - 1:
                clock += elapsed
                units._note(last, clock, elapsed, targets)
        held.append(sorted(system.close_window()[0]))
    parts = units.together(last, size)
    opening = (state.copy(), system.between.copy())
    memory = (system.last - system.clock, system.period.copy())
    earlier = (system.breaks, system.refusals)
    record, total, clock, after = [], np.zeros((size, size)), 0.0, []
    excess = [[] for _ in parts]
    for _ in range(AFTER):
        for _ in range(WINDOW * size):
            before = system.between.copy()
            elapsed, targets, state = system.event(state)
            clock += elapsed
            total += before * elapsed
            units._note(record, clock, elapsed, targets)
            form = state.copy()
            form[list(targets)] -= model.BOOST
            outflow = (form - units.SINK) + before.sum(axis=1) * form - before @ form
            for place, part in enumerate(parts):
                if len(part) > 1 and set(part) <= set(targets):
                    spare = outflow[list(part)].sum() - len(part) * units.LEVEL
                    excess[place].append(float(spare))
        after.append(sorted(system.close_window()[0]))
    return {
        "intrinsic": intrinsic,
        "parts": parts,
        "held": held,
        "viable": held[-1] == held[-2],
        "kept": all(pairs == held[-1] for pairs in after),
        "opening": opening,
        "memory": memory,
        "record": record,
        "relations": total / clock,
        "elapsed": clock,
        "excess": [float(np.mean(found)) if found else None for found in excess],
        "breaks": [earlier[0], system.breaks - earlier[0]],
        "refusals": [earlier[1], system.refusals - earlier[1]],
    }


def reduced(
    parts,
    intrinsic,
    opening,
    memory,
    *,
    full,
    step,
    horizon,
    levels=None,
    band=None,
    rhythm=False,
    pairs=None,
):
    """A reduced run from the exact state and memory over ``horizon``.

    Each part takes the memory of its first unit. ``pairs`` counts the pairs
    of the medium between every two parts, when it is not complete. Returns
    the record of its events and the mean of its relations in time.
    """
    _sinks, _rate, forms, relations = units.reduce(parts, intrinsic, *opening)
    first = [part[0] for part in parts]
    system = StageUnitsModel(
        parts,
        intrinsic,
        full=full,
        step=step,
        relations=relations,
        levels=levels,
        pairs=pairs,
        last=memory[0][first],
        period=memory[1][first],
        band=band,
        rhythm=rhythm,
    )
    size = len(parts)
    record, total, clock, state = [], np.zeros((size, size)), 0.0, forms
    while True:
        before = system.between.copy()
        elapsed, targets, state = system.event(state)
        if clock + elapsed > horizon + 1e-9:
            total += before * (horizon - clock)
            break
        clock += elapsed
        total += before * elapsed
        units._note(record, clock, elapsed, targets)
    return record, total / horizon


def run(medium, full, step, kind, begin, band=None, rhythm=False):
    """One run of the grid: the exact stretch and its two reduced runs.

    On a medium that is not complete a part rests alone with full relations
    on its pairs of the medium, two parts hold ``full`` times the pairs
    between them, and a unit outside a part is read against the units of
    the part that it has a pair with.
    """
    found = exact(medium, full, step, kind, begin, band, rhythm)
    parts, intrinsic = found["parts"], found["intrinsic"]
    times, whole = units.emissions(found["record"], parts)
    several = len(parts) > 1 and any(len(part) > 1 for part in parts)
    held, first = units.formed(found["held"], len(intrinsic))
    graph = MEDIA[medium]()
    near = nx.to_numpy_array(graph, nodelist=sorted(graph.nodes), weight=None)
    size = len(intrinsic)
    # On a complete medium nothing below reads the medium.
    sparse = bool((near + np.eye(size) == 0.0).any())
    count = None
    if sparse:
        count = [
            [
                (
                    float(near[np.ix_(list(left), list(right))].sum())
                    if left != right
                    else 0.0
                )
                for right in parts
            ]
            for left in parts
        ]

    def inside(part):
        return near[np.ix_(list(part), list(part))] if sparse else None

    outcome = {
        "joined": all(nx.is_connected(graph.subgraph(part)) for part in parts),
        "parts": [list(part) for part in parts],
        "domains": held,
        "formed": first,
        "viable": found["viable"],
        "kept": found["kept"],
        "whole": all(whole),
        "scope": bool(several and found["viable"] and all(whole)),
        "spread": [
            1.0 - float(intrinsic[list(part)].min() / intrinsic[list(part)].max())
            for part in parts
        ],
        "same_memory": all(
            np.ptp(found["memory"][0][list(part)]) < 1e-9
            and np.ptp(found["memory"][1][list(part)]) < 1e-9
            for part in parts
        ),
    }
    outcome["breaks"], outcome["refusals"] = found["breaks"], found["refusals"]
    rhythms = [units.rhythm(found_) for found_ in times]
    outcome["slowest"] = min(
        (
            float(intrinsic[list(part)].min()) / rhythms[place]
            for place, part in enumerate(parts)
            if len(part) > 1 and rhythms[place]
        ),
        default=None,
    )
    between = found["opening"][1]
    outcome["unequal"] = max(
        (
            float(np.ptp(between[unit, close])) / full
            for part in parts
            if len(part) > 1
            for unit in range(size)
            if unit not in part
            for close in [[other for other in part if near[unit, other]]]
            if len(close) > 1
        ),
        default=0.0,
    )
    if not several:
        return outcome
    summed = units.reduce(parts, intrinsic, found["opening"][0], found["relations"])[3]
    outcome["exact"] = units._reading(times, summed, parts, full, count)
    apart = [
        outcome["exact"]["relation"][left][right]
        for left in range(len(parts))
        for right in range(left + 1, len(parts))
        if rhythms[left]
        and rhythms[right]
        and min(rhythms[left], rhythms[right])
        < 0.7 * max(rhythms[left], rhythms[right])
        and (count is None or count[left][right] > 0)
    ]
    outcome["disparate"] = [len(apart), max(apart, default=0.0)]
    outcome["exact"]["excess"] = [
        None if spare is None else spare / (len(part) * units.LEVEL)
        for part, spare in zip(parts, found["excess"])
    ]
    levels = [
        level_of(intrinsic[list(part)], full, band, inside(part)) for part in parts
    ]
    rests = [
        (
            None
            if len(part) == 1
            else rest_with_full_relations(
                intrinsic[list(part)], full, band, inside(part)
            )
        )
        for part in parts
    ]
    outcome["alone"] = [
        (
            float(intrinsic[part[0]])
            if len(part) == 1
            else (None if rest is None else 1.0 / rest[0])
        )
        for part, rest in zip(parts, rests)
    ]
    outcome["harmonic"] = [
        float(len(part) / (1.0 / intrinsic[list(part)]).sum()) for part in parts
    ]
    alone = tuple((place,) for place in range(len(parts)))
    laws = {"bare": None}
    if all(level is not None for level in levels):
        laws["shaped"] = levels
    for name, given in laws.items():
        try:
            record, relations = reduced(
                parts,
                intrinsic,
                found["opening"],
                found["memory"],
                full=full,
                step=step,
                horizon=found["elapsed"],
                levels=given,
                band=band,
                rhythm=rhythm,
                pairs=count,
            )
            outcome[name] = units._reading(
                units.emissions(record, alone)[0], relations, parts, full, count
            )
        except Exception as error:  # a reduced run that breaks is recorded
            outcome[name] = {"error": repr(error)}
    return outcome


def tasks(names=NAMES):
    """The runs of the declared grid on the media ``names``."""
    return [
        (medium, full, step, kind, begin)
        for medium in names
        for full in FULL
        for step in STEPS
        for kind in KINDS
        for begin in STARTS
    ]


def _cell(task, band=None, rhythm=False):
    try:
        return task, run(*task, band=band, rhythm=rhythm)
    except Exception as error:  # a run that breaks is recorded and not repeated
        return task, {"error": repr(error)}


def organization(results, band=None):
    """How the rule joins the units of each run, by full conductance.

    Counts the runs that end with every unit in one part, with several parts
    and with no part of several units, and the runs whose solution finds a
    state in which every unit rests in one domain.
    """
    read = {}
    for task, outcome in results:
        if "error" in outcome:
            continue
        entry = read.setdefault(
            f"{task[0]} {task[1]}",
            {"runs": 0, "one": 0, "several": 0, "none": 0, "solved": 0, "reached": 0},
        )
        sizes = [len(part) for part in outcome["parts"]]
        rates = rates_of(sum(sizes), tuple(task[3]))
        solved = rest_with_full_relations(rates, task[1], band) is not None
        entry["runs"] += 1
        entry["one"] += len(sizes) == 1
        entry["none"] += max(sizes) == 1
        entry["several"] += len(sizes) > 1 and max(sizes) > 1
        entry["solved"] += solved
        entry["reached"] += solved and len(sizes) == 1
    return read


def shared(results):
    """Whether the units of a part share their memory and their outside.

    Counts the runs in which the units of every part hold one last emission
    and one period at the opening of the stretch, and gives the widest
    difference, over the full conductance, between the relations of a unit
    outside a part with the units of that part.
    """
    runs = [outcome for _task, outcome in results if "error" not in outcome]
    return {
        "runs": len(runs),
        "same_memory": sum(bool(outcome["same_memory"]) for outcome in runs),
        "widest_unequal": max((outcome["unequal"] for outcome in runs), default=0.0),
        "unequal_above_1e-6": sum(outcome["unequal"] > 1e-6 for outcome in runs),
    }


def load(path):
    """The runs of a file written by ``main``."""
    return units.load(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out")
    parser.add_argument("--read")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--band", type=float)
    parser.add_argument("--rhythm", action="store_true")
    arguments = parser.parse_args()
    if arguments.read:
        results = load(arguments.read)
        print(json.dumps(units.regularities(results), indent=1))
        print(json.dumps(organization(results, arguments.band), indent=1))
        print(json.dumps(shared(results), indent=1))
        return
    with (
        ProcessPoolExecutor(arguments.workers) as pool,
        open(arguments.out, "w", encoding="utf-8") as lines,
    ):
        cell = functools.partial(_cell, band=arguments.band, rhythm=arguments.rhythm)
        for task, outcome in pool.map(cell, tasks(), chunksize=1):
            lines.write(json.dumps([task, outcome]) + "\n")
            lines.flush()


if __name__ == "__main__":
    main()
