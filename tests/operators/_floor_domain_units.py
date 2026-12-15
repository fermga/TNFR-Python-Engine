"""A domain of the rule of resonant relations as one unit, and its grid.

The chapter states the law of a domain as one unit and declares, before any
run, a grid on which that law is set against the exact model of the rule.
This module owns the reduction, the two reduced laws, the grid, the function
of a run and the reading of the regularities. Every run uses exact models:
no engine code runs.

A *part* is a domain or a unit alone. The reduced unit of a part adds the
sink conductances of its units and their inverse rates. Its form counts
every unit by its inverse rate, and its relation with another part is the
sum of the relations between their units.

The *bare* law takes that unit as a unit of the set: it emits at the level
of a unit alone and reads the weight of the angle between two reduced forms.
The *shaped* law gives a domain the state in which it rests alone. Its level
is the one at which a unit of its rate has the rhythm of that state, and its
units stand at the angles that they have in that state at the same reduced
form.

``python -m tests.operators._floor_domain_units --out runs.jsonl`` runs the
whole grid once. ``--read runs.jsonl`` prints the regularities from a file
of runs. The tests run a part of the grid.
"""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np

from tests.operators import _floor_emission_model as model
from tests.operators._floor_pressure_sweep import EVENTS_RATIO, MEDIA, start, weighted
from tests.operators._floor_resonant_relation_model import (
    GATE,
    ResonantRelationModel,
    rest_as_one,
    set_at_rest,
)
from tests.operators._floor_resonant_relation_sweep import domains, rates_of

SINK = model.RAISED - model.BOOST / EVENTS_RATIO
LEVEL = model.FLOOR - SINK
SPAN = model.RAISED - SINK

NAMES = ("complete12", "complete24")
FULL = (0.1, 0.3)
STEPS = (1.0, 0.1, 0.01)
KINDS = (
    ("step", 0.3),
    ("step", 0.6),
    ("draw", 0.15, 72),
    ("draw", 0.15, 73),
    ("draw", 0.3, 72),
    ("draw", 0.3, 73),
)
STARTS = (("none", 0), ("none", 1))
# Events per unit in a window, windows before the stretch and in it.
WINDOW, WINDOWS, AFTER = 100, 12, 3
RHYTHM, RELATION = 0.01, 0.05
# Longest pattern of emissions of two parts that counts as a kept ratio.
LONGEST = 24
SAME = 1e-12


def held_period(rate, relation, sink=1.0, ratio=EVENTS_RATIO):
    """Period of a unit related to a form that is held, at any level.

    ``rate`` is the rate at which the unit falls alone and ``relation`` the
    conductance of its relation. Its outflow falls from its level plus the
    rise of its whole conductance down to its level, at that conductance.
    """
    boost = ratio / (1.0 - ratio)
    whole = 1.0 + relation / sink
    return math.log(1.0 + whole * boost) / (whole * rate)


def first_order(ratio=EVENTS_RATIO):
    """Rise of the rhythm of a unit per relation over its sink conductance."""
    return 1.0 + ratio / math.log(1.0 - ratio)


def together(record, size):
    """The parts of ``size`` units: those that share every emission of ``record``.

    Two units belong to one part when they emitted at the same instants and
    at no other. A unit that shares all its emissions with no other is a
    part alone, and so is a unit that did not emit.
    """
    shared, parts = {}, []
    for unit in range(size):
        instants = tuple(
            place for place, (_clock, fired) in enumerate(record) if unit in fired
        )
        if instants:
            shared.setdefault(instants, []).append(unit)
        else:
            parts.append((unit,))
    return tuple(sorted(parts + [tuple(units) for units in shared.values()]))


def reduce(parts, intrinsic, state, between):
    """Sink conductances, rates, forms and relations of the parts as units."""
    intrinsic = np.asarray(intrinsic, float)
    state, between = np.asarray(state, float), np.asarray(between, float)
    slow = [1.0 / intrinsic[list(part)] for part in parts]
    sinks = np.array([float(len(part)) for part in parts])
    rate = np.array([1.0 / inverse.sum() for inverse in slow])
    forms = np.array(
        [
            rate[place] * float(inverse @ state[list(part)])
            for place, (part, inverse) in enumerate(zip(parts, slow))
        ]
    )
    size = len(parts)
    relations = np.zeros((size, size))
    for left in range(size):
        for right in range(left + 1, size):
            total = between[np.ix_(list(parts[left]), list(parts[right]))].sum()
            relations[left, right] = relations[right, left] = float(total)
    return sinks, rate, forms, relations


class Shape:
    """The state in which a domain rests alone, along one period.

    ``period`` is its period and ``level`` the level, for a sink conductance
    of one, at which a unit of its rate has that period alone. ``ahead``
    returns how far the angle of each of its units lies ahead of the angle
    of its reduced form, where that form passes ``form``. Units of one rate
    stand at the angle of their reduced form.
    """

    def __init__(self, period, level, mean, ahead):
        self.period, self.level = period, level
        # Tabulated from the emission backwards, so that the form grows.
        self._mean, self._ahead = mean[::-1].copy(), ahead[:, ::-1].copy()
        self._place = np.arange(len(self._mean), dtype=float)

    def ahead(self, form):
        place = float(np.interp(form - SINK, self._mean, self._place))
        low = min(int(place), len(self._mean) - 2)
        share = place - low
        return (1.0 - share) * self._ahead[:, low] + share * self._ahead[:, low + 1]


def shape_of(rates, full, gate=GATE, samples=129):
    """``Shape`` of a domain of ``rates`` on a complete medium, or ``None``.

    ``None`` when the solution of a set at rest finds no state in which
    those units rest in one domain alone. No model runs.
    """
    rates = np.asarray(rates, float)
    size = len(rates)
    medium = np.ones((size, size)) - np.eye(size)
    solved = rest_as_one(rates, full, medium, EVENTS_RATIO, gate)
    if solved is None:
        return None
    between = solved[0]
    period, heights, _angles, _opens = set_at_rest(rates, between, EVENTS_RATIO)
    stiff = np.eye(size) + np.diag(between.sum(axis=1)) - between
    values, vectors = np.linalg.eig(-rates[:, None] * stiff)
    modes = np.linalg.solve(vectors, (heights + model.BOOST).astype(complex))
    times = np.linspace(0.0, period, samples)
    along = (vectors @ (np.exp(np.outer(values, times)) * modes[:, None])).real
    inverse = 1.0 / rates
    mean = inverse @ along / inverse.sum()
    ahead = np.log(mean[None, :] / along) / math.log(SPAN / LEVEL)
    harmonic = size / inverse.sum()
    level = model.BOOST / math.expm1(harmonic * period)
    return Shape(period, level, mean, ahead)


class DomainUnitsModel(ResonantRelationModel):
    """Parts of a complete medium as units under the rule.

    ``parts`` holds the units of each part and ``intrinsic`` the rates of
    all units. ``relations`` holds the summed relations at the start. With
    ``shapes`` a part that has one emits at the level of its shape and reads
    the angles of its units on it: the shaped law. Without, every part is a
    unit of the set: the bare law. The goal of a relation is ``full`` times
    the sum of the weights of the pairs of units of its two parts.
    """

    def __init__(self, parts, intrinsic, *, full, step, relations, shapes=None):
        size = len(parts)
        support = nx.complete_graph(size)
        for left, right in support.edges:
            support[left][right]["weight"] = float(relations[left, right])
        intrinsic = np.asarray(intrinsic, float)
        super().__init__(
            support,
            full=full,
            step=step,
            sinks=[float(len(part)) for part in parts],
            intrinsic=[1.0 / (1.0 / intrinsic[list(part)]).sum() for part in parts],
            ratio=EVENTS_RATIO,
            record=False,
        )
        self.parts = tuple(parts)
        self.shapes = tuple(shapes) if shapes is not None else (None,) * size
        self.excess = np.array(
            [
                len(part) * (shape.level - LEVEL) if shape is not None else 0.0
                for part, shape in zip(self.parts, self.shapes)
            ]
        )

    def margin(self, state):
        """Outflow of every part above its own level of emission."""
        return super().margin(state) - self.excess

    def unit_angles(self, state):
        """Angles of the units of every part at the reduced forms ``state``."""
        turns = self.angles(state)
        return [
            (
                turns[place] + shape.ahead(state[place])
                if shape is not None
                else np.full(len(part), turns[place])
            )
            for place, (part, shape) in enumerate(zip(self.parts, self.shapes))
        ]

    def event(self, state):
        elapsed, targets, after = super(ResonantRelationModel, self).event(state)
        before = after.copy()
        before[list(targets)] -= model.BOOST
        turns = self.unit_angles(before)
        fired, pending, written = list(targets), list(targets), set()
        while pending:
            for pair in self.pairs:
                if pair in written or not (pair[0] in pending or pair[1] in pending):
                    continue
                gap = np.abs(turns[pair[0]][:, None] - turns[pair[1]][None, :]) % 1.0
                gap = np.minimum(gap, 1.0 - gap)
                goal = self.full * float(
                    np.clip(1.0 - gap / self.gate, 0.0, None).sum()
                )
                value = (1.0 - self.step) * self.between[pair] + self.step * goal
                self.between[pair] = self.between[pair[::-1]] = value
                written.add(pair)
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
        return elapsed, tuple(sorted(fired)), after


def _note(record, clock, elapsed, targets):
    """Add an event to ``record``; one at the same instant joins the last."""
    if record and elapsed < SAME:
        joined = tuple(sorted(set(record[-1][1]) | set(targets)))
        record[-1] = (record[-1][0], joined)
    else:
        record.append((clock, tuple(targets)))


def emissions(record, parts):
    """Times at which each part emitted as one, and whether it always did."""
    times, whole = [[] for _ in parts], [True] * len(parts)
    for clock, fired in record:
        fired = set(fired)
        for place, part in enumerate(parts):
            inside = fired.intersection(part)
            if len(inside) == len(part):
                times[place].append(clock)
            elif inside:
                whole[place] = False
    return times, whole


def rhythm(times):
    """Emissions per unit of time between the first and the last of them."""
    if len(times) < 2:
        return None
    return (len(times) - 1) / (times[-1] - times[0])


def kept_ratio(first, second, longest=LONGEST):
    """Whole numbers that two parts keep between their emissions, or ``None``.

    ``first`` and ``second`` hold the times of their emissions. They keep a
    ratio when the order of those emissions, with the joint ones, repeats
    with a period of at most ``longest`` of them over at least three
    periods. The ratio counts the emissions of each in one period.
    """
    if not first or not second:
        return None
    early, late = set(first), set(second)
    order = [
        (clock in early) + 2 * (clock in late) for clock in sorted(early.union(late))
    ]
    for period in range(1, longest + 1):
        if len(order) < 3 * period:
            return None
        if all(order[at] == order[at + period] for at in range(len(order) - period)):
            cycle = order[:period]
            return (
                sum(kind in (1, 3) for kind in cycle),
                sum(kind in (2, 3) for kind in cycle),
            )
    return None


def formed(held, size):
    """Domains of the last window and the first window that holds each for good.

    ``held`` lists the resonant pairs of every window. A domain is held for
    good from a window when every later window has it with the same units.
    """
    present = [{tuple(part) for part in domains(pairs, size)} for pairs in held]
    found = sorted(present[-1])
    first = []
    for part in found:
        window = len(present)
        while window > 0 and part in present[window - 1]:
            window -= 1
        first.append(window)
    return [list(part) for part in found], first


def exact(medium, full, step, kind, begin):
    """The exact run: its organization, and a recorded stretch after it."""
    relation, seed = begin
    graph = MEDIA[medium]()
    size = graph.number_of_nodes()
    intrinsic = rates_of(size, kind)
    system = ResonantRelationModel(
        weighted(graph, full if relation == "full" else 0.0),
        full=full,
        step=step,
        intrinsic=intrinsic,
        ratio=EVENTS_RATIO,
        record=False,
    )
    state, held, last, clock = start(size, seed), [], [], 0.0
    for window in range(WINDOWS):
        for _ in range(WINDOW * size):
            elapsed, targets, state = system.event(state)
            if window == WINDOWS - 1:
                clock += elapsed
                _note(last, clock, elapsed, targets)
        held.append(sorted(system.close_window()[0]))
    parts = together(last, size)
    opening = (state.copy(), system.between.copy())
    record, total, clock, after = [], np.zeros((size, size)), 0.0, []
    excess = [[] for _ in parts]
    for _ in range(AFTER):
        for _ in range(WINDOW * size):
            before = system.between.copy()
            elapsed, targets, state = system.event(state)
            clock += elapsed
            total += before * elapsed
            _note(record, clock, elapsed, targets)
            form = state.copy()
            form[list(targets)] -= model.BOOST
            outflow = (form - SINK) + before.sum(axis=1) * form - before @ form
            for place, part in enumerate(parts):
                if len(part) > 1 and set(part) <= set(targets):
                    spare = outflow[list(part)].sum() - len(part) * LEVEL
                    excess[place].append(float(spare))
        after.append(sorted(system.close_window()[0]))
    return {
        "intrinsic": intrinsic,
        "parts": parts,
        "held": held,
        "viable": held[-1] == held[-2],
        "kept": all(pairs == held[-1] for pairs in after),
        "opening": opening,
        "record": record,
        "relations": total / clock,
        "elapsed": clock,
        "excess": [float(np.mean(found)) if found else None for found in excess],
    }


def reduced(parts, intrinsic, opening, *, full, step, horizon, shapes=None):
    """A reduced run from the exact state ``opening`` over ``horizon``.

    Returns the record of its events and the mean of its relations in time.
    """
    _sinks, _rate, forms, relations = reduce(parts, intrinsic, *opening)
    system = DomainUnitsModel(
        parts, intrinsic, full=full, step=step, relations=relations, shapes=shapes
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
        _note(record, clock, elapsed, targets)
    return record, total / horizon


def _reading(times, relations, parts, full, pairs=None):
    """Rhythms, relations over their full conductance and kept ratios.

    ``pairs`` counts the pairs of the medium between every two parts when it
    is not complete. Two parts with none read a relation of zero.
    """
    size = len(parts)

    def over(left, right):
        if pairs is None:
            return float(relations[left, right]) / (
                full * len(parts[left]) * len(parts[right])
            )
        if pairs[left][right] > 0:
            return float(relations[left, right]) / (full * pairs[left][right])
        return 0.0

    return {
        "rhythm": [rhythm(found) for found in times],
        "relation": [
            [over(left, right) for right in range(size)] for left in range(size)
        ],
        "ratio": [
            [left, right, *kept]
            for left in range(size)
            for right in range(left + 1, size)
            for kept in [kept_ratio(times[left], times[right])]
            if kept is not None
        ],
    }


def run(medium, full, step, kind, begin):
    """One run of the grid: the exact stretch and its two reduced runs."""
    found = exact(medium, full, step, kind, begin)
    parts, intrinsic = found["parts"], found["intrinsic"]
    times, whole = emissions(found["record"], parts)
    several = len(parts) > 1 and any(len(part) > 1 for part in parts)
    held, first = formed(found["held"], len(intrinsic))
    outcome = {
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
    }
    if not several:
        return outcome
    summed = reduce(parts, intrinsic, found["opening"][0], found["relations"])[3]
    outcome["exact"] = _reading(times, summed, parts, full)
    outcome["exact"]["excess"] = [
        None if spare is None else spare / (len(part) * LEVEL)
        for part, spare in zip(parts, found["excess"])
    ]
    shapes = [
        shape_of(intrinsic[list(part)], full) if len(part) > 1 else None
        for part in parts
    ]
    outcome["alone"] = [
        (
            float(intrinsic[part[0]])
            if len(part) == 1
            else (None if shape is None else 1.0 / shape.period)
        )
        for part, shape in zip(parts, shapes)
    ]
    outcome["harmonic"] = [
        float(len(part) / (1.0 / intrinsic[list(part)]).sum()) for part in parts
    ]
    units = tuple((place,) for place in range(len(parts)))
    laws = {"bare": None}
    if all(shape is not None for part, shape in zip(parts, shapes) if len(part) > 1):
        laws["shaped"] = shapes
    for name, given in laws.items():
        try:
            record, relations = reduced(
                parts,
                intrinsic,
                found["opening"],
                full=full,
                step=step,
                horizon=found["elapsed"],
                shapes=given,
            )
            outcome[name] = _reading(
                emissions(record, units)[0], relations, parts, full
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


def _cell(task):
    try:
        return task, run(*task)
    except Exception as error:  # a run that breaks is recorded and not repeated
        return task, {"error": repr(error)}


def judged(outcome, law):
    """What the regularities read in one run in scope for one reduced law.

    Returns the largest error of a rhythm, whether the kept ratios are those
    of the exact run, and the largest difference of a relation over its full
    conductance. ``None`` when the law has no run there.
    """
    given, exact_ = outcome.get(law), outcome["exact"]
    if given is None or "error" in given:
        return None
    rhythms = [
        abs(mine / theirs - 1.0) if mine is not None and theirs else math.inf
        for mine, theirs in zip(given["rhythm"], exact_["rhythm"])
    ]
    size = len(outcome["parts"])
    relations = [
        abs(given["relation"][left][right] - exact_["relation"][left][right])
        for left in range(size)
        for right in range(left + 1, size)
    ]
    same = sorted(map(tuple, given["ratio"])) == sorted(map(tuple, exact_["ratio"]))
    return max(rhythms), same, max(relations)


def regularities(results):
    """The declared regularities over ``results``, a list of task and outcome."""
    runs = [(task, outcome) for task, outcome in results if "error" not in outcome]
    scope = [(task, outcome) for task, outcome in runs if outcome["scope"]]
    read = {
        "runs": len(results),
        "broken": len(results) - len(runs),
        "viable": sum(outcome["viable"] for _task, outcome in runs),
        "several": sum("exact" in outcome for _task, outcome in runs),
        "not_whole": sum(
            "exact" in outcome and outcome["viable"] and not outcome["whole"]
            for _task, outcome in runs
        ),
        "not_kept": sum(
            "exact" in outcome
            and outcome["viable"]
            and outcome["whole"]
            and not outcome["kept"]
            for _task, outcome in runs
        ),
        "scope": len(scope),
    }
    for law in ("bare", "shaped"):
        found = [
            (task, outcome, judged(outcome, law))
            for task, outcome in scope
            if judged(outcome, law) is not None
        ]
        errors = sorted(verdict[0] for _task, _outcome, verdict in found)
        read[law] = {
            "runs": len(found),
            "rhythms": sum(verdict[0] <= RHYTHM for _t, _o, verdict in found),
            "ratios": sum(verdict[1] for _t, _o, verdict in found),
            "relations": sum(verdict[2] <= RELATION for _t, _o, verdict in found),
            "all": sum(
                verdict[0] <= RHYTHM and verdict[1] and verdict[2] <= RELATION
                for _t, _o, verdict in found
            ),
            "median_error": errors[len(errors) // 2] if errors else None,
            "largest_error": errors[-1] if errors else None,
            "by_step": {
                str(step): [
                    sum(task[2] == step for task, _o, _v in found),
                    sum(
                        task[2] == step and verdict[0] <= RHYTHM
                        for task, _o, verdict in found
                    ),
                ]
                for step in STEPS
            },
        }
    pairs = kept = known = faster = free = free_faster = 0
    ratios, rises = {}, {str(step): [] for step in STEPS}
    for task, outcome in scope:
        size = len(outcome["parts"])
        pairs += size * (size - 1) // 2
        kept += len(outcome["exact"]["ratio"])
        bound = set()
        for left, right, first, second in outcome["exact"]["ratio"]:
            name = f"{max(first, second)}:{min(first, second)}"
            ratios[name] = ratios.get(name, 0) + 1
            bound.update((left, right))
        for place, part in enumerate(outcome["parts"]):
            alone, mine = outcome["alone"][place], outcome["exact"]["rhythm"][place]
            if alone is None or mine is None:
                continue
            known += 1
            faster += mine >= alone
            if place in bound:
                continue
            free += 1
            free_faster += mine >= alone
            ratio = -math.expm1(-outcome["harmonic"][place] / alone)
            outside = task[1] * sum(
                outcome["exact"]["relation"][place][other]
                * len(outcome["parts"][other])
                for other in range(size)
                if other != place
            )
            rises.setdefault(str(task[2]), []).append(
                (mine / alone - 1.0, first_order(ratio) * outside, len(part))
            )
    read["pairs"], read["pairs_with_ratio"], read["ratios"] = pairs, kept, ratios
    read["parts_with_rhythm_alone"], read["faster_than_alone"] = known, faster
    read["free_parts"], read["free_faster"] = free, free_faster
    read["rise_against_estimate"] = {
        step: (
            None
            if not found
            else {
                "parts": len(found),
                "median_rise": sorted(rise for rise, _e, _s in found)[len(found) // 2],
                "median_estimate": sorted(e for _r, e, _s in found)[len(found) // 2],
                "within_half": sum(
                    0.5 * estimate <= rise <= 1.5 * estimate
                    for rise, estimate, _size in found
                ),
            }
        )
        for step, found in rises.items()
    }
    sizes = [
        sorted(len(part) for part in outcome["parts"] if len(part) > 1)
        for _task, outcome in scope
    ]
    read["equal_sizes"] = sum(len(found) > len(set(found)) for found in sizes)
    order = {"larger_first": 0, "together": 0, "smaller_first": 0}
    for _task, outcome in runs:
        found = list(zip(map(len, outcome["domains"]), outcome["formed"]))
        for at, (size, window) in enumerate(found):
            for other, later in found[at + 1 :]:
                if size == other:
                    continue
                first, second = (window, later) if size > other else (later, window)
                name = (
                    "together"
                    if first == second
                    else ("larger_first" if first < second else "smaller_first")
                )
                order[name] += 1
    read["order"] = order
    return read


def load(path):
    """The runs of a file written by ``main``."""
    with open(path, encoding="utf-8") as lines:
        return [tuple(json.loads(line)) for line in lines if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out")
    parser.add_argument("--read")
    parser.add_argument("--workers", type=int, default=6)
    arguments = parser.parse_args()
    if arguments.read:
        print(json.dumps(regularities(load(arguments.read)), indent=1))
        return
    with (
        ProcessPoolExecutor(arguments.workers) as pool,
        open(arguments.out, "w", encoding="utf-8") as lines,
    ):
        for task, outcome in pool.map(_cell, tasks(), chunksize=1):
            lines.write(json.dumps([task, outcome]) + "\n")
            lines.flush()


if __name__ == "__main__":
    main()
