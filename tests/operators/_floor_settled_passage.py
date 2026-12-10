"""The passage of a difference through a settled medium, in its periods.

A settled medium is prepared in the state that the law of a settled medium
gives it. A *twin* is the same medium with the forms of one part moved after
that part has emitted. Set against the medium, event by event, the twin
tells when the instant of an emission of every other part first moves, and
by how much. The same difference is carried by the passage of the law, to
first order, and a small difference carried through many cycles tells
whether it dies.

Two parts are *related* when a pair of the medium between them holds a
relation, and the parts joined by such pairs form a *related set*. The flow
joins the forms of a related set at once. Between two related sets nothing
passes but at an emission: an emission of a part steps the rates of the
units that have a pair with it, at its instant. ``reached`` follows that
rule over the instants of a medium and tells from which instant each part
can differ.

The module owns the closed forms of two units that hold no relation, the
twin, the spread, the growth of a small difference and the declared reading
of the passages of the settled runs of the reading of the lags. Exact
models only: no engine code runs.

``python -m tests.operators._floor_settled_passage --states times.jsonl
--out runs.jsonl`` reads the settled runs of the reading of the lags once.
``--read runs.jsonl`` prints the regularities.
"""

import argparse
import copy
import json
import math
import statistics
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from tests.operators import _floor_difference_passage as carried
from tests.operators import _floor_domain_units as units
from tests.operators import _floor_rate_exchange as rates
from tests.operators import _floor_unit_times as times

RISE = times.RISE
GATE = times.GATE
MOST = times.MOST
# Share of their height above the sink by which the forms of a part fall.
MOVED = 1e-3
# An instant that moves by less than this share of a period has not moved.
STILL = 1e-12
# Cycles through which a twin is followed.
FOLLOWED = 4
# The passage gives the move of an instant within this share of it and of
# the largest move of the twin, and within this share of a period for the
# moves that the twin does not make.
WITHIN, SECOND, NOTHING = 0.02, 2e-3, 1e-9
# Cycles over which a small difference is carried, and those left out first.
CARRIED, SKIPPED = 160, 60
# The medium has left its state when a gap moves by this share of a period.
DRIFT = 1e-7
# Seed of the direction of a small difference.
DIRECTION = 5
# A passage between two parts that hold no relation takes this share of a
# period or more, and one less it at most.
LEAST = GATE


def delays(count, rise=RISE):
    """Delays of the emissions of two units alone after one is delayed.

    Two units take turns and hold no relation. The emission of one is
    delayed by one. Returns the delays of that emission and of the
    ``count - 1`` that follow, which alternate between the two units: each
    gap answers the one before it by the reciprocal of the rise, with the
    other sign.
    """
    return np.cumsum((-1.0 / rise) ** np.arange(count))


def shrinking(size, rise=RISE):
    """Factor by which a difference of gaps shrinks in a period, units alone.

    ``size`` units of a complete medium take turns and hold no relation. A
    difference of their gaps shrinks by the reciprocal of the rise at each
    emission.
    """
    return rise**-size


def turned(order, gaps, first):
    """The cycle of a settled medium read from the part of place ``first``."""
    order = [list(part) for part in order]
    gaps = [float(gap) for gap in gaps]
    return order[first:] + order[:first], gaps[first:] + gaps[:first]


def opened(pairs, order, gaps, low, full, step, first=0, model=None):
    """A settled medium just after the emission of its part ``first``.

    Returns the exact model, its forms and the parts in their order of
    emission from that part on.
    """
    order, gaps = turned(order, gaps, first)
    system, state = times.prepared(gaps, pairs, order, low, full, step, model=model)
    _elapsed, fired, state = system.event(state)
    if sorted(fired) != sorted(order[0]):
        raise ValueError("the prepared medium does not open with that part")
    return system, state, order


def lowered(system, state, part, share=MOVED):
    """The move of the forms of ``part`` toward the sink by ``share``."""
    move = np.zeros(len(state))
    move[list(part)] = -share * (np.asarray(state, float)[list(part)] - system.sink)
    return move


def instants(system, state, count):
    """The next ``count`` instants of a model: its clock and its emitters."""
    found, clock = [], 0.0
    while len(found) <= count:
        elapsed, fired, state = system.event(state)
        clock += elapsed
        units._note(found, clock, elapsed, fired)
    return found[:count]


def related_sets(system, order):
    """The related set of every part, and the parts that share a pair.

    Returns for each part of ``order`` the number of its related set, and
    the couples of parts that have a pair of the medium between them.
    """
    place = {}
    for index, part in enumerate(order):
        for unit in part:
            place[unit] = index
    group = list(range(len(order)))

    def root(index):
        while group[index] != index:
            index = group[index]
        return index

    shared = set()
    for left, right in system.pairs:
        first, second = place[left], place[right]
        if first == second:
            continue
        shared.add((min(first, second), max(first, second)))
        if system.between[left, right] > times.NONE * system.scale((left, right)):
            group[root(first)] = root(second)
    return [root(index) for index in range(len(order))], sorted(shared)


def reached(found, order, groups, shared, period):
    """The instant from which each part can differ, in periods.

    The forms of the first part of ``order`` are moved at the instant zero.
    Its related set differs from then on. At an emission of a part that
    differs, every related set that has a pair with it differs from that
    instant on. ``found`` holds the instants that follow, with their
    emitters. A part that nothing reaches over them is given none.
    """
    index = {tuple(sorted(part)): place for place, part in enumerate(order)}
    since = {place: 0.0 for place in range(len(order)) if groups[place] == groups[0]}
    beside = {place: set() for place in range(len(order))}
    for first, second in shared:
        beside[first].add(second)
        beside[second].add(first)
    for clock, fired in found:
        emitter = index[tuple(sorted(fired))]
        if emitter not in since or since[emitter] >= clock / period:
            continue
        for other in beside[emitter]:
            if other in since:
                continue
            for place in range(len(order)):
                if groups[place] == groups[other] and place not in since:
                    since[place] = clock / period
    return [since.get(place) for place in range(len(order))]


def twin(system, state, order, cycles=FOLLOWED, share=MOVED):
    """A medium and its twin over ``cycles`` cycles, event by event.

    The twin starts with the forms of the first part of ``order`` lowered.
    Returns the instants of the medium, the move of each of them in the
    twin, the same move as the passage of the law carries it to first
    order, and whether the twin emits in the order of the medium. The
    model given is left as it is.
    """
    count = cycles * len(order)
    move = lowered(system, state, order[0], share)
    other = copy.deepcopy(system)
    passing = carried.Passage(copy.deepcopy(system))
    found = instants(copy.deepcopy(system), np.array(state, dtype=float), count)
    again = instants(other, np.array(state, dtype=float) + move, count)
    same = [fired for _clock, fired in found] == [fired for _clock, fired in again]
    moved = [second[0] - first[0] for first, second in zip(found, again)]
    difference = passing.difference()
    difference.forms = move.copy()
    told, forms, events = [], np.array(state, dtype=float), []
    while len(events) <= count:
        elapsed, fired, forms = passing.event(forms, [difference])
        if events and elapsed < units.SAME:
            told[-1] = difference.clock
            continue
        events.append(fired)
        told.append(difference.clock)
    return found, moved, told[:count], same


def passages(system, state, order, period, cycles=FOLLOWED, share=MOVED):
    """What a difference placed in the first part of ``order`` does to the others.

    ``period`` is that of the medium.

    For every other part: whether it stands in the related set of the first
    part, the instant from which it can differ and the instant of its first
    emission that moves, both in periods since the difference, and the size
    of that move over the move of the next emission of the first part.
    ``early`` counts the emissions that move before they can and ``late``
    the parts whose first emission after they can does not move. ``given``
    tells whether the passage of the law gives every move of the twin.
    """
    groups, shared = related_sets(system, order)
    found, moved, told, same = twin(system, state, order, cycles, share)
    read = {"same order": bool(same), "passages": [], "early": 0, "late": 0}
    if not same:
        return read
    since = reached(found, order, groups, shared, period)
    index = {tuple(sorted(part)): place for place, part in enumerate(order)}
    emissions = {place: [] for place in range(len(order))}
    for (clock, fired), move in zip(found, moved):
        emissions[index[tuple(sorted(fired))]].append((clock / period, move / period))
    own = next(move for _clock, move in emissions[0])
    given, largest = True, max(abs(move) for move in moved)
    for move, said in zip(moved, told):
        if abs(move) <= STILL * period:
            given = given and abs(said) <= NOTHING * period
        else:
            allowed = WITHIN * abs(move) + SECOND * largest
            given = given and abs(said - move) <= allowed
    read["given"] = bool(given)
    read["own"] = float(own)
    couples = set(shared)
    for place in range(1, len(order)):
        first = next(
            (clock for clock, move in emissions[place] if abs(move) > STILL), None
        )
        entry = {
            "part": place,
            "related": groups[place] == groups[0],
            "pair": (0, place) in couples,
            "since": since[place],
            "first": first,
        }
        if since[place] is not None:
            can = [item for item in emissions[place] if item[0] > since[place]]
            before = [item for item in emissions[place] if item[0] <= since[place]]
            read["early"] += sum(abs(move) > STILL for _clock, move in before)
            if can:
                entry["size"] = float(abs(can[0][1] / own))
                read["late"] += abs(can[0][1]) <= STILL
        else:
            read["early"] += sum(abs(move) > STILL for _clock, move in emissions[place])
        read["passages"].append(entry)
    return read


def growth(system, state, count, cycles=CARRIED, skipped=SKIPPED, seed=DIRECTION):
    """Growth of a small difference over one period of a settled medium.

    A difference of the forms, drawn once, is carried by the passage of the
    law through ``cycles`` cycles of ``count`` instants and brought to a
    norm of one after every event. Returns the mean of the logarithm of its
    growth over a cycle and the cycles read. The medium is read while it
    stays in its state: until its emitters stop repeating or a gap moves by
    ``DRIFT`` of a period, which a state that the law does not hold does by
    itself. The first ``skipped`` cycles are left out, or the first third
    of those read when they are fewer.
    """
    passing = carried.Passage(system)
    difference = passing.difference()
    difference.forms = np.random.default_rng(seed).uniform(-1.0, 1.0, len(state))
    difference.rescale()
    difference.growth = 0.0
    forms, events, clocks, marks = np.array(state, dtype=float), [], [0.0], []
    first = None
    while len(events) < cycles * count:
        elapsed, fired, forms = passing.event(forms, [difference])
        difference.rescale()
        if events and elapsed < units.SAME:
            continue
        if len(events) >= count and fired != events[len(events) - count]:
            break
        events.append(fired)
        clocks.append(clocks[-1] + elapsed)
        if len(events) % count:
            continue
        gaps = np.diff(clocks[-count - 1 :])
        if first is None:
            first = gaps
        elif np.abs(gaps - first).max() > DRIFT * first.sum():
            break
        marks.append(difference.growth)
    made = len(marks)
    if made < 1.5 * skipped:
        skipped = made // 3
    if made - skipped < 3:
        return None, made
    return (marks[-1] - marks[skipped]) / (made - 1 - skipped), made


def read(task, outcome):
    """The passages and the growth of one settled run of the reading of the lags.

    ``outcome`` is what that reading stored for the run: its order, its
    gaps, the rates of its units after their emissions and the other
    solutions of its equations. The forms of every part are moved in turn.
    """
    medium, full, step, kind, _seed = task
    model, size = rates.model_of(medium, full, step, tuple(kind))
    pairs = [list(pair) for pair in model.pairs]
    order, gaps = outcome["order"], outcome["gaps"]
    low = np.asarray(outcome["low"], float)
    system, state, turn = opened(pairs, order, gaps, low, full, step)
    groups, shared = related_sets(system, turn)
    found = {
        "parts": len(order),
        "sets": len(set(groups)),
        "shared": len(shared),
        "moved": [],
    }
    found["growth"], found["cycles"] = growth(copy.deepcopy(system), state, len(order))
    whole = float(np.sum(gaps))
    for first in range(len(order)):
        system, state, turn = opened(pairs, order, gaps, low, full, step, first)
        found["moved"].append(passages(system, state, turn, whole))
    found["others"] = []
    for entry in outcome["others"]:
        if not entry["admitted"]:
            continue
        guess = np.asarray(entry["shares"], float) * entry["period"] * whole
        solved, left = times.settled(pairs, order, low, full, gaps=guess)
        other = {"miss": left, "held": entry["held"], "returns": entry["returns"]}
        other["ends"] = entry["ends"]
        if left <= times.AT_LEVEL:
            try:
                system, state, turn = opened(pairs, order, solved, low, full, step)
            except ValueError:
                other["growth"], other["cycles"] = None, 0
            else:
                other["growth"], other["cycles"] = growth(system, state, len(order))
        found["others"].append(other)
    return found


def tasks(path):
    """The settled runs of the reading of the lags, with what it stored."""
    return [
        (task, outcome)
        for task, outcome in times.load(path)
        if outcome.get("kind") == "settled"
    ]


def _cell(job):
    task, outcome = job
    try:
        return task, read(task, outcome)
    except Exception as error:  # a run that breaks is recorded and not repeated
        return task, {"error": repr(error)}


def _share(count, total, bar=1.0):
    return [int(count), int(total), bool(total and count >= bar * total)]


def regularities(results):
    """The declared regularities of the passages over ``results``."""
    runs = [(task, outcome) for task, outcome in results if "error" not in outcome]
    found = {"runs": len(results), "broken": len(results) - len(runs)}
    count, tables = Counter(), {}
    hops, soon, sizes, dying, growing = [], [], [], [], []
    for task, outcome in runs:
        apart = outcome["sets"] == outcome["parts"]
        names = (task[0], f"kappa {task[1]}", f"share {task[2]}")
        count["runs with no relation between two parts"] += apart
        on_time = given = same = True
        least = True
        for moved in outcome["moved"]:
            count["parts moved"] += 1
            same = same and moved["same order"]
            if not moved["same order"]:
                count["twins that change the order"] += 1
                continue
            on_time = on_time and not moved["early"]
            count["parts that move after they can"] += moved["late"]
            given = given and moved["given"]
            for entry in moved["passages"]:
                count["passages"] += 1
                if entry["since"] is None or entry["first"] is None:
                    count["passages that do not arrive"] += 1
                    continue
                took = entry["first"] - entry["since"]
                if entry["related"]:
                    soon.append(took)
                    continue
                if apart:
                    hops.append(took)
                    least = least and took >= LEAST - 1e-6
                    if entry["pair"] and "size" in entry:
                        sizes.append(entry["size"])
                else:
                    count["passages between related sets"] += 1
                    count["of them under a quarter"] += took < LEAST - 1e-6
        count["runs read"] += 1
        count["on time"] += on_time
        count["given by the passage"] += given
        count["twins in order"] += same
        if apart:
            count["least time kept"] += least
        value = outcome["growth"]
        dies = value is not None and value < 0.0
        count["a difference dies"] += dies
        if value is not None:
            dying.append(value)
        for name in names:
            table = tables.setdefault(name, Counter())
            table["runs"] += 1
            table["no relation between two parts"] += apart
            table["a difference dies"] += dies
        for other in outcome["others"]:
            count["other admitted solutions"] += 1
            if other.get("growth") is None:
                count["others with no growth read"] += 1
                continue
            grows = other["growth"] > 0.0
            count["others where a difference grows"] += grows
            growing.append(other["growth"])
            if not grows:
                count["others where it dies"] += 1
                count["of them held through 300 cycles"] += bool(other["held"])
    found["U1 no emission moves before its part can differ"] = _share(
        count["on time"], count["runs read"]
    )
    found["U2 a passage with no relation takes a quarter of a period or more"] = _share(
        count["least time kept"], count["runs with no relation between two parts"]
    )
    found["U3 a small difference dies in a settled run"] = _share(
        count["a difference dies"], count["runs read"]
    )
    read_others = (
        count["other admitted solutions"] - count["others with no growth read"]
    )
    found["U4 a small difference grows at the other admitted solutions"] = _share(
        count["others where a difference grows"], read_others, MOST
    )
    found["runs whose twins keep the order"] = [
        count["twins in order"],
        count["runs read"],
    ]
    found["runs in which the passage gives every move of the twins"] = [
        count["given by the passage"],
        count["runs read"],
    ]
    for name in (
        "parts moved",
        "twins that change the order",
        "passages",
        "passages that do not arrive",
        "parts that move after they can",
        "passages between related sets",
        "of them under a quarter",
        "other admitted solutions",
        "others with no growth read",
        "others where it dies",
        "of them held through 300 cycles",
    ):
        found[name] = count[name]
    if hops:
        found["periods of a passage with no relation"] = [
            min(hops),
            statistics.median(hops),
            max(hops),
        ]
    if soon:
        found["periods of a passage inside a related set"] = [
            min(soon),
            statistics.median(soon),
            max(soon),
        ]
    if sizes:
        found["share of a move that passes to a part with a pair"] = [
            min(sizes),
            statistics.median(sizes),
            max(sizes),
        ]
    if dying:
        factors = [math.exp(value) for value in dying]
        found["factor of a small difference over a period"] = [
            min(factors),
            statistics.median(factors),
            max(factors),
        ]
    if growing:
        factors = [math.exp(value) for value in growing]
        found["factor at the other admitted solutions"] = [
            min(factors),
            statistics.median(factors),
            max(factors),
        ]
    found["by"] = {name: dict(table) for name, table in sorted(tables.items())}
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--states")
    parser.add_argument("--out")
    parser.add_argument("--read")
    parser.add_argument("--workers", type=int, default=6)
    arguments = parser.parse_args()
    if arguments.read:
        found = regularities(times.load(arguments.read))
        print(json.dumps(found, indent=1, default=lambda value: value.item()))
        return
    with (
        ProcessPoolExecutor(arguments.workers) as pool,
        open(arguments.out, "w", encoding="utf-8") as lines,
    ):
        for task, outcome in pool.map(_cell, tasks(arguments.states), chunksize=1):
            lines.write(json.dumps([task, outcome]) + "\n")
            lines.flush()


if __name__ == "__main__":
    main()
