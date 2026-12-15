"""The answers of a medium to one push on a rate, over the instants at which it falls.

A push on the rate of a unit comes from outside the law, so nothing in the
medium fixes the instant of its period at which it falls. This module
prepares one medium, carries it for a part of its period through the
emissions that fall in it, pushes the rate of one unit there, and reads the
state in which the medium rests. The answers of one medium to one push are
then a function on the circle of its period.

The answer of a settled medium is read where no instant of reading enters:
the cut at rest, and for every unit the whole steps between its rate just
after its own emission at rest and that rate before the push. The answer of
a torus of equal units that emits as one is the whole turns that go around
the pushed unit.

The module owns the carrying of a medium to an instant of its period, the
answer of a medium at rest, the changes and the shares of the answers along
a grid of instants, the grids that a finer grid holds, and the declared
reading. Exact models only: no engine code runs.

``python -m tests.operators._floor_push_instants --states moves.jsonl --out
runs.jsonl`` makes the declared reading once, on the settled runs that the
reading of the moves stored. ``--read runs.jsonl`` prints its regularities.
"""

import argparse
import json
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from tests.operators import _floor_domain_units as units
from tests.operators import _floor_rate_pushes as pushes
from tests.operators import _floor_settled_passage as passing
from tests.operators import _floor_unit_times as times
from tests.operators import _floor_windings as wind
from tests.operators._floor_emission_model import FLOOR

RISE = pushes.RISE
# The conductances of the torus of equal units of the declared reading.
FULL = (0.04, 0.125, 0.175, 0.225)
SHARES = (1.0, 0.1)
# Steps of the push of a rate of a settled run.
STEPS = (8, -8, 1, -1)
# A push of this many steps up is read on the finest grid in the refined runs.
LARGE = 8
# The instants of a period at which every push is read, and the nested grids
# of the refined cases, the last of which is the finest.
INSTANTS = 12
GRIDS = (12, 24, 48, 96)
# One settled run in this many is read on the finest grid.
REFINED = 5
# Instants in a round for each part of the medium, and the rounds at the most.
WAIT, MORE = 200, 8
# The share of the most frequent answer on a grid is read when it lies this
# close to its share on the finest grid.
CLOSE = 0.1
# The grids whose changes are set against each other, and the ratio of
# their changes up to which the changes are taken as a few instants that
# both grids resolve.
COARSE, FINE = 24, 96
FEW = 1.25
MOVING = ("moving",)


def ahead(system, state):
    """Time to the next emission of the medium, with nothing committed."""
    level = system.sinks * (FLOOR - system.sink)
    total = system.between.sum(axis=1)
    first = system._margin(state, total, level).min()
    if not first > 1e-12:
        return 0.0
    time, _forms = system._time(state, total, level, first)
    return time


def flowed(system, state, time):
    """The forms after ``time`` of the flow of the medium, with no emission."""
    modes = system.inverse @ (np.asarray(state, float) - system.fixed)
    forms = (system.vectors @ (modes * np.exp(system.values * time))).real
    system.clock += time
    return forms + system.fixed


def carried(system, state, time):
    """The medium carried for ``time`` through the emissions that fall in it.

    Returns the forms at the end and the instants of emission passed. With a
    time of nothing the medium and its forms are left as they are.
    """
    left, passed = float(time), 0
    while left > 0.0:
        wait = ahead(system, state)
        if wait > left:
            state = flowed(system, state, left)
            break
        elapsed, _fired, state = system.event(state)
        left -= elapsed
        passed += 1
    return state, passed


def at_rest(system, state, parts, wait=WAIT, more=MORE):
    """Follow a medium until it rests, in rounds of ``wait`` instants a part.

    The medium rests when the second half of a round shows one emission of
    all, or parts that emit in turn with every interval within ``NEARLY`` of
    one period. Returns what ``stretch`` finds of that half, whether the
    medium rests, the rate of every unit just after its last emission, and
    the time followed.
    """
    size = len(system.nodes)
    instants, clock = [], 0.0
    late = np.full(size, np.nan)
    rested, found = False, None
    for _ in range(more):
        del instants[:]
        for _ in range(wait * parts):
            elapsed, fired, state = system.event(state)
            clock += elapsed
            units._note(instants, clock, elapsed, fired)
            late[list(fired)] = np.asarray(system.intrinsic, float)[list(fired)]
        found = times.stretch(instants[len(instants) // 2 :], size)
        rested = found["kind"] == "one" or (
            "gaps" in found and found["width"] <= wind.NEARLY
        )
        if rested:
            break
    return found, rested, late, clock


def read_one(full, share, ratio, instant, unit=pushes.UNIT):
    """One unit of the torus of equal units pushed to ``ratio`` at an instant.

    The torus emits as one under the exchange on the pairs. ``instant`` is
    the part of its period that has gone by since its last emission when
    the push falls. Returns what ``answered`` reads of the push, with the
    whole turns around the unit and their two bounds.
    """
    system, state, faces, one = pushes.model_as_one(full, share, "pairs")
    period = ahead(system, state)
    state, passed = carried(system, state, period * instant)
    pushes.push_rate(system, unit, ratio)
    read = pushes.answered(system, state, faces, unit)
    lower, upper = pushes.edges(full)
    return {
        "one": bool(one and not passed),
        "turns": pushes.whole_turns(read),
        "less": read["less"],
        "kind": read["kind"],
        "within": bool(lower < ratio < upper),
        "bounds": list(pushes.turns_of(ratio, full)),
        "last": read["last"],
    }


def read_settled(pairs, order, gaps, low, full, write, unit, steps, instant):
    """A settled medium with one rate pushed by ``steps`` at an instant.

    The medium is prepared just after the emission of its first part and
    carried for the part ``instant`` of its period. Returns the cut at
    rest, the whole steps of the rate of every unit after its emission
    against that rate before the push, the largest distance of those steps
    from whole numbers, whether the medium rests, the period at rest over
    the period before, and the periods followed.
    """
    low = np.asarray(low, float)
    system, state, _turned = passing.opened(pairs, order, gaps, low, full, write, 0)
    period = float(np.sum(gaps))
    state, passed = carried(system, state, period * instant)
    if steps:
        pushes.push_rate(system, unit, RISE**steps)
    found, rested, late, clock = at_rest(system, state, len(order))
    moved = np.log(late / low) / math.log(RISE)
    whole = np.rint(moved)
    after = None
    if "gaps" in found:
        after = float(np.sum(found["gaps"])) / period
    elif found["kind"] == "one":
        after = float(np.mean(1.0 / np.asarray(found["rhythm"], float))) / period
    return {
        "groups": sorted(sorted(int(unit) for unit in part) for part in found["parts"]),
        "steps": [int(value) for value in whole],
        "apart": float(np.abs(moved - whole).max()),
        "rested": bool(rested),
        "kind": found["kind"],
        "after": after,
        "passed": passed,
        "periods": clock / period,
    }


def answer(read):
    """The answer of a settled medium: its cut and the steps of its rates at rest.

    A medium that does not rest within the rounds followed gives one answer
    of its own, whatever it does.
    """
    if not read["rested"]:
        return MOVING
    return (
        tuple(tuple(part) for part in read["groups"]),
        tuple(read["steps"]),
    )


def followed(pairs, order, gaps, low, full, write, unit, steps, instant, count):
    """The first instants of emission of a settled medium after a push at an instant.

    Returns ``count`` instants, each the time since the push over the period
    before it and the units that emit.
    """
    low = np.asarray(low, float)
    system, state, _turned = passing.opened(pairs, order, gaps, low, full, write, 0)
    period = float(np.sum(gaps))
    state, _passed = carried(system, state, period * instant)
    pushes.push_rate(system, unit, RISE**steps)
    found, clock = [], 0.0
    for _ in range(count):
        elapsed, fired, state = system.event(state)
        clock += elapsed
        found.append((clock / period, tuple(fired)))
    return found


def shared(first, second):
    """Instants of emission that two runs share from their start: the same emitters."""
    for place, (one, two) in enumerate(zip(first, second)):
        if one[1] != two[1]:
            return place
    return min(len(first), len(second))


def growth(first, second, cycle):
    """How the difference between two runs grows while they share their emitters.

    The difference is the largest distance between an interval of one run
    and that of the other over ``cycle`` instants in a row, which leaves out
    the time by which one run stands behind the other. Returns the ratio of
    that difference from each stretch of ``cycle`` instants to the next.
    """
    count = shared(first, second)
    one = np.diff([clock for clock, _fired in first[:count]])
    two = np.diff([clock for clock, _fired in second[:count]])
    apart = np.abs(two - one)
    marks = [
        float(apart[place : place + cycle].max())
        for place in range(0, len(apart) - cycle + 1, cycle)
    ]
    return [
        later / earlier for earlier, later in zip(marks, marks[1:]) if earlier > 0.0
    ]


def changes(line):
    """Couples of neighbours on the circle of a grid whose answers differ."""
    count = len(line)
    if count < 2:
        return 0
    return sum(line[place] != line[(place + 1) % count] for place in range(count))


def shares(line):
    """The share of the instants of a grid that gives each answer."""
    count = len(line)
    return {found: seen / count for found, seen in Counter(line).items()}


def nested(line, count):
    """The grid of ``count`` evenly spread instants that a finer grid holds."""
    every, left = divmod(len(line), count)
    if left or not every:
        raise ValueError("the grid does not hold one of that many instants")
    return list(line[::every])


def exponent(coarse, fine, ratio):
    """The power of the fineness of a grid with which its changes grow.

    ``coarse`` and ``fine`` are the changes on two grids, the second
    ``ratio`` times as fine. Nothing where the coarse grid has no change.
    """
    if not coarse or not fine:
        return None
    return math.log(fine / coarse) / math.log(ratio)


def told(estimate, differing, count):
    """The bounds of a frequency read on a grid with one change in a stretch.

    Where every stretch between two neighbours of a grid of ``count``
    instants holds one change at the most, the frequency of an answer lies
    within half a stretch of its share for each of the ``differing``
    couples of neighbours that it shares with another answer.
    """
    slack = differing / (2.0 * count)
    return max(0.0, estimate - slack), min(1.0, estimate + slack)


def tasks(path=None, conductances=FULL):
    """The declared reading: the torus of equal units, and the settled runs at ``path``.

    The first part pushes one unit of the torus of equal units to each
    ratio of the grid of the pushes, at each of ``INSTANTS`` instants. The
    second pushes, in each settled run stored at ``path``, the first unit
    of its first part by each of ``STEPS`` at each of ``INSTANTS`` instants,
    and in one run in ``REFINED`` the push of ``LARGE`` steps at each
    instant of the finest grid.
    """
    found = [
        ("one", [full, share, ratio, part, INSTANTS], None)
        for full in conductances
        for share in SHARES
        for ratio in pushes.grid(full)
        for part in range(INSTANTS)
    ]
    if path is None:
        return found
    place = 0
    for task, outcome in times.load(path):
        if outcome.get("kind") != "settled":
            continue
        state = [outcome[key] for key in ("pairs", "order", "gaps", "low")]
        unit = outcome["order"][0][0]
        for steps in STEPS:
            count = GRIDS[-1] if steps == LARGE and place % REFINED == 0 else INSTANTS
            for part in range(count):
                found.append(("settled", [*task, unit, steps, part, count], state))
        place += 1
    return found


def _cell(job):
    name, task, state = job
    try:
        if name == "one":
            full, share, ratio, part, count = task
            return [name, task], read_one(full, share, ratio, part / count)
        full, write, _kind, _seed, unit, steps, part, count = task
        return [name, task], read_settled(
            *state, full, write, unit, steps, part / count
        )
    except Exception as error:  # a case that breaks is recorded and not repeated
        return [name, task], {"error": repr(error)}


def lines(results):
    """The answers of every push along its instants, in their order.

    Returns, for the torus of equal units and for the settled runs, the
    pushes by their task without the instant, each with the reads of its
    instants in order. A push with an instant that broke is left out.
    """
    found = {"one": {}, "settled": {}}
    broken = set()
    for (name, task), read in results:
        key = (name, json.dumps(task[:-2]), task[-1])
        if "error" in read:
            broken.add(key)
            continue
        found[name].setdefault(key[1:], {})[task[-2]] = read
    kept = {"one": {}, "settled": {}}
    for name, cases in found.items():
        for key, cells in cases.items():
            if (name, *key) in broken or len(cells) != key[1]:
                continue
            kept[name][key] = [cells[part] for part in range(key[1])]
    return kept


def criteria(results):
    """The declared regularities over the results of the reading.

    Each gives the cases that agree, the cases read and whether it holds,
    or nothing where no case is read. The last gives the changes of the
    refined cases on the finer of its two grids and on the coarser.
    """
    read = lines(results)
    one = [[cell["turns"] for cell in cells] for cells in read["one"].values()]
    small, large, refined = [], [], []
    for (task, count), cells in read["settled"].items():
        steps = json.loads(task)[-1]
        line = [answer(cell) for cell in cells]
        coarse = nested(line, INSTANTS)
        if abs(steps) == 1:
            small.append(coarse)
        if steps == LARGE:
            large.append(coarse)
            if count == GRIDS[-1]:
                refined.append(line)
    close = 0
    for line in refined:
        top = Counter(line).most_common(1)[0][0]
        fine = shares(line)[top]
        close += abs(shares(nested(line, COARSE)).get(top, 0.0) - fine) <= CLOSE
    few = sum(changes(nested(line, COARSE)) for line in refined)
    many = sum(changes(nested(line, FINE)) for line in refined)
    counts = {
        "I1 as one, nine pushes in ten carry the same turns at every instant": (
            sum(None not in line and len(set(line)) == 1 for line in one),
            len(one),
            0.9,
        ),
        "I2 nine pushes of one step in ten meet one answer at every instant": (
            sum(len(set(line)) == 1 for line in small),
            len(small),
            0.9,
        ),
        "I3 half the pushes of eight steps up or more meet several answers": (
            sum(len(set(line)) > 1 for line in large),
            len(large),
            0.5,
        ),
        "I4 the share of the first answer is read on the coarse grid, nine in ten": (
            close,
            len(refined),
            0.9,
        ),
    }
    found = {
        name: [agree, cases, (agree >= bar * cases) if cases else None]
        for name, (agree, cases, bar) in counts.items()
    }
    found["I5 the changes of the refined cases are more on the finer grid"] = [
        many,
        few,
        (many > FEW * few) if few else None,
    ]
    return found


def regularities(results):
    """The declared regularities of the instants of a push, with what is recorded."""
    done = [(name, read) for name, read in results if "error" not in read]
    found = {"cases": len(results), "broken": len(results) - len(done)}
    found.update(criteria(results))
    read = lines(results)
    table = {}
    for (task, _count), cells in read["one"].items():
        full, share, _ratio = json.loads(task)
        row = table.setdefault(f"kappa {full}", Counter())
        turns = [cell["turns"] for cell in cells]
        row["pushes"] += 1
        row["beyond an edge"] += not cells[0]["within"]
        row["one answer"] += None not in turns and len(set(turns)) == 1
        row["emit as one before the push"] += all(cell["one"] for cell in cells)
        least, most = cells[0]["bounds"]
        if least != most:
            row["two bounds that differ"] += 1
            met = set(turns)
            row["the least at every instant"] += met == {least}
            row["the most at every instant"] += met == {most}
            row["the least and the most, by the instant"] += met == {least, most}
    found["the torus of equal units"] = {
        name: dict(row) for name, row in sorted(table.items())
    }
    table, grids, cases = {}, {}, []
    for (task, count), cells in read["settled"].items():
        steps = json.loads(task)[-1]
        line = [answer(cell) for cell in cells]
        coarse = nested(line, INSTANTS)
        row = table.setdefault(steps, Counter())
        row["pushes"] += 1
        row[f"answers {len(set(coarse))}"] += 1
        row["changes"] += changes(coarse)
        row["moving at some instant"] += MOVING in coarse
        row["instants not at whole steps"] += sum(
            cell["apart"] > 1e-6 for cell in cells if cell["rested"]
        )
        first = max(shares(coarse).values())
        row[f"first answer over {int(10 * first) / 10:.1f}"] += 1
        if steps == LARGE and count == GRIDS[-1]:
            top = Counter(line).most_common(1)[0][0]
            for grid in GRIDS:
                part = nested(line, grid)
                entry = grids.setdefault(grid, Counter())
                entry["changes"] += changes(part)
                entry["answers"] += len(set(part))
                entry["cases"] += 1
                entry["share of the first answer, in thousandths"] += round(
                    1000 * shares(part).get(top, 0.0)
                )
            ends = Counter(
                len(cell["groups"]) if cell["rested"] else 0 for cell in cells
            )
            cases.append(
                {
                    "case": json.loads(task)[:5],
                    "answers": len(set(line)),
                    "changes by grid": [changes(nested(line, grid)) for grid in GRIDS],
                    "share of the first answer by grid": [
                        round(shares(nested(line, grid)).get(top, 0.0), 3)
                        for grid in GRIDS
                    ],
                    "instants by the parts at rest, none for a medium that moves": {
                        str(parts): seen for parts, seen in sorted(ends.items())
                    },
                }
            )
    found["pushes of a settled run, by their steps"] = {
        str(steps): dict(sorted(table[steps].items())) for steps in sorted(table)
    }
    found["the refined cases, by their grid"] = {
        str(grid): dict(sorted(grids[grid].items())) for grid in sorted(grids)
    }
    found["the refined cases, one by one"] = cases
    few = grids.get(COARSE, Counter())["changes"]
    many = grids.get(FINE, Counter())["changes"]
    found["power of the grid with which the changes grow"] = exponent(
        few, many, FINE / COARSE
    )
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--states")
    parser.add_argument("--out")
    parser.add_argument("--read")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--full", type=float, nargs="*")
    arguments = parser.parse_args()
    if arguments.read:
        found = regularities(times.load(arguments.read))
        print(json.dumps(found, indent=1, default=lambda value: value.item()))
        return
    conductances = tuple(arguments.full) if arguments.full else FULL
    with (
        ProcessPoolExecutor(arguments.workers) as pool,
        open(arguments.out, "w", encoding="utf-8") as rows,
    ):
        jobs = tasks(arguments.states, conductances)
        for name, read in pool.map(_cell, jobs, chunksize=1):
            rows.write(json.dumps([name, read]) + "\n")
            rows.flush()


if __name__ == "__main__":
    main()
