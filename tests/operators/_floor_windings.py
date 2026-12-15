"""The windings of a settled medium: whole numbers that its lags hold.

In a settled medium every unit has a lag, the share of the period from the
emission of one unit to its own. Along a pair of the medium the *step* is
the difference of two lags brought between minus a half and a half. The
*winding* of a cycle of the medium is the sum of the steps around it: a
whole number, the times that the emission travels around the cycle in one
period, with its direction. A *face* is one of the smallest cycles of a
lattice, the four units around a square.

The module owns the winding of a cycle, the cycles and the faces of a ring
and of a torus, the run of a medium that is given as a graph, the push of a
part of a settled medium by a stated share, and the declared reading of the
windings. Exact models only: no engine code runs.

``python -m tests.operators._floor_windings --states times.jsonl --out
runs.jsonl`` makes the declared reading once. ``--read runs.jsonl`` prints
its regularities.
"""

import argparse
import json
import statistics
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np

from tests.operators import _floor_domain_units as units
from tests.operators import _floor_rate_exchange as rates
from tests.operators import _floor_settled_passage as passing
from tests.operators import _floor_unit_times as times
from tests.operators._floor_fast_model import FastRateExchangeModel
from tests.operators._floor_pressure_sweep import EVENTS_RATIO, start, weighted
from tests.operators._floor_resonant_relation_sweep import rates_of

GATE = times.GATE
# Two units stand half a period apart within this share of a period.
HALF = 1e-6
# The torus of the reading: its rows and its columns.
ROWS, COLUMNS = 6, 6
# Shares of their height above the sink by which the forms of a part fall
# in a push, and the cycles through which the medium is then followed.
PUSHES = (0.1, 0.25, 0.4)
WAIT, MORE = 400, 4
# A pushed medium has come to rest when its intervals lie within this share.
NEARLY = 1e-6


def step(first, second):
    """Step from one lag to another: their difference within half a period."""
    return (float(second) - float(first) + 0.5) % 1.0 - 0.5


def winding(lags, cycle):
    """Winding of the lags around a cycle of units, and its largest step.

    Returns the sum of the steps around ``cycle``, a whole number, and the
    size of the largest of them. A winding is not defined when two
    neighbours of the cycle stand half a period apart.
    """
    around = list(cycle) + [cycle[0]]
    steps = [step(lags[here], lags[there]) for here, there in zip(around, around[1:])]
    return int(round(sum(steps))), max(abs(value) for value in steps)


def ring(size):
    """The one cycle of a ring of ``size`` units."""
    return list(range(size))


def torus(rows=ROWS, columns=COLUMNS):
    """A torus of ``rows`` by ``columns`` units, with its cycles and its faces.

    The unit of row ``r`` and column ``c`` has the number ``r * columns + c``
    and a pair with its four neighbours. Returns the graph, the cycles along
    every row and every column, and the faces: the four units around each
    square, in one sense.
    """
    graph = nx.Graph()
    graph.add_nodes_from(range(rows * columns))

    def unit(row, column):
        return (row % rows) * columns + column % columns

    for row in range(rows):
        for column in range(columns):
            graph.add_edge(unit(row, column), unit(row, column + 1))
            graph.add_edge(unit(row, column), unit(row + 1, column))
    along = [[unit(row, column) for column in range(columns)] for row in range(rows)]
    across = [[unit(row, column) for row in range(rows)] for column in range(columns)]
    faces = [
        [
            unit(row, column),
            unit(row, column + 1),
            unit(row + 1, column + 1),
            unit(row + 1, column),
        ]
        for row in range(rows)
        for column in range(columns)
    ]
    return graph, along + across, faces


def model_on(graph, full, share, kind, model=None):
    """The law with the exchange on the pairs of a medium given as a graph."""
    size = graph.number_of_nodes()
    system = (model or FastRateExchangeModel)(
        weighted(graph, 0.0),
        full=full,
        step=share,
        intrinsic=rates_of(size, tuple(kind)),
        ratio=EVENTS_RATIO,
        record=False,
        band=GATE,
        rhythm=True,
        reading="pairs",
    )
    return system, size


def followed(system, state, size, count):
    """A stretch of ``count`` instants and the rates after its last ones."""
    instants, clock, held = [], 0.0, deque(maxlen=size + 1)
    for _ in range(count):
        elapsed, fired, state = system.event(state)
        clock += elapsed
        joins = bool(instants) and elapsed < units.SAME
        units._note(instants, clock, elapsed, fired)
        if joins:
            held.pop()
        held.append(system.intrinsic.copy())
    return instants, held, state


def run_on(graph, full, share, kind, seed, model=None):
    """One run on a medium given as a graph, read in the instants of its stretch.

    The run has the windows and the stretch of the declared grids. Returns
    what ``stretch`` of the reading of the lags finds, and for a settled
    run the rates of its units after their emissions.
    """
    system, size = model_on(graph, full, share, kind, model)
    state = start(size, seed)
    for _ in range(units.WINDOWS):
        for _ in range(units.WINDOW * size):
            _elapsed, _fired, state = system.event(state)
        system.close_window()
    refusals = system.refusals
    instants, held, state = followed(
        system, state, size, units.AFTER * units.WINDOW * size
    )
    found = times.stretch(instants, size)
    found["refusals"] = int(system.refusals - refusals)
    found["pairs"] = [list(pair) for pair in system.pairs]
    found["relations"] = [
        float(system.between[left, right]) for left, right in system.pairs
    ]
    if found["kind"] == "settled":
        count = len(found["order"])
        low = np.empty(size)
        for index, part in enumerate(found["order"]):
            low[part] = held[len(held) - count + index][part]
        found["low"] = low.tolist()
    return found


def windings(lags, cycles):
    """The winding of each cycle, and none where a step is half a period."""
    found = []
    for cycle in cycles:
        value, largest = winding(lags, cycle)
        found.append(None if largest > 0.5 - HALF else value)
    return found


def pushed(pairs, order, gaps, low, full, write, part, push, wait=WAIT, more=MORE):
    """A settled medium after the forms of one of its parts are pushed.

    The medium is prepared in its state, with ``write`` the share of the
    write. Just after its part of place ``part`` has emitted, the forms of
    that part are lowered by the share ``push`` of their height above the
    sink. The medium is then followed over ``wait`` cycles at a time, up to
    ``more`` times, until its parts emit in turn with intervals within
    ``NEARLY`` of one period. Returns what ``stretch`` finds of the last
    half of the last stretch, with the cycles followed.
    """
    size = len(low)
    system, state, turn = passing.opened(pairs, order, gaps, low, full, write, part)
    state = np.array(state, dtype=float) + passing.lowered(system, state, turn[0], push)
    cycles = 0
    for _ in range(more):
        instants, _held, state = followed(system, state, size, wait * len(order))
        cycles += wait
        found = times.stretch(instants[len(instants) // 2 :], size)
        if found["kind"] == "one" or ("gaps" in found and found["width"] <= NEARLY):
            break
    found["cycles"] = cycles
    return found


def boundaries(lags, cycle, held, full):
    """Pairs of a cycle between two parts, and those that hold no relation.

    ``held`` gives the relation of a pair of units, in either order.
    """
    around = list(cycle) + [cycle[0]]
    crossed = none = 0
    for here, there in zip(around, around[1:]):
        if abs(step(lags[here], lags[there])) <= times.SAME:
            continue
        crossed += 1
        none += held[(min(here, there), max(here, there))] <= times.NONE * full
    return crossed, none


def state_of(found, pairs, full, cycles, faces=()):
    """The windings of a settled state, and what carries those that wind.

    Returns the winding of every cycle and of every face, and for each of
    those that wind the pairs between two parts that it crosses and how
    many of them hold no relation. On a torus it also tells whether the
    windings of the faces between two neighbouring rows, and between two
    neighbouring columns, add up to the difference of the windings of the
    two.
    """
    lags = found["lags"]
    held = {
        (min(left, right), max(left, right)): relation
        for (left, right), relation in zip(pairs, found["relations"])
    }
    read = {
        "cycles": windings(lags, cycles),
        "faces": windings(lags, faces),
        "carried": [],
    }
    for cycle, value in zip(list(cycles) + list(faces), read["cycles"] + read["faces"]):
        if value:
            read["carried"].append([value, *boundaries(lags, cycle, held, full)])
    if faces and None not in read["cycles"] + read["faces"]:
        rows, columns = ROWS, COLUMNS
        along, across = read["cycles"][:rows], read["cycles"][rows:]
        grid = np.array(read["faces"]).reshape(rows, columns)
        read["adds up"] = bool(
            all(
                grid[row].sum() == along[row] - along[(row + 1) % rows]
                for row in range(rows)
            )
            and all(
                grid[:, column].sum() == across[(column + 1) % columns] - across[column]
                for column in range(columns)
            )
        )
    return read


def pushes(found, pairs, full, write, cycles, faces=(), sizes=PUSHES):
    """Every part of a settled state pushed by every size, and what is left.

    For each push: its size, the place of the part, whether the medium came
    to rest, the cycles followed, whether its cut is the one before, and
    whether the windings of the cycles and of the faces are those before.
    """
    order, gaps, low = found["order"], found["gaps"], np.asarray(found["low"], float)
    before = windings(found["lags"], list(cycles) + list(faces))
    cut = sorted(sorted(part) for part in order)
    read = []
    for part in range(len(order)):
        for size in sizes:
            after = pushed(pairs, order, gaps, low, full, write, part, size)
            entry = {
                "push": size,
                "part": part,
                "ends": after["kind"],
                "parts": len(after["parts"]),
                "cycles": after["cycles"],
                "rest": after["kind"] == "one" or "gaps" in after,
                "cut": sorted(after["parts"]) == cut,
            }
            if after["kind"] == "one":
                kept = [0] * len(before)
                entry["windings"] = kept == before
                entry["winds"] = False
            elif "lags" in after:
                kept = windings(after["lags"], list(cycles) + list(faces))
                entry["windings"] = kept == before
                entry["winds"] = any(kept)
                if entry["cut"]:
                    entry["apart"] = times.apart(after["lags"], found["lags"])
            read.append(entry)
    return read


def growth_of(found, pairs, full, write):
    """Growth of a small difference over a period of a settled state."""
    order, gaps, low = found["order"], found["gaps"], np.asarray(found["low"], float)
    system, state, _turn = passing.opened(pairs, order, gaps, low, full, write)
    return passing.growth(system, state, len(order))


def read_ring(task, outcome):
    """A settled ring of the reading of the lags: its winding and its pushes."""
    medium, full, write, kind, _seed = task
    model, size = rates.model_of(medium, full, write, tuple(kind))
    pairs = [list(pair) for pair in model.pairs]
    cycles = [ring(size)]
    read = state_of(outcome, pairs, full, cycles)
    read["parts"] = len(outcome["parts"])
    read["pushes"] = pushes(outcome, pairs, full, write, cycles)
    return read


def read_torus(full, write, kind, seed, sizes=(PUSHES[0], PUSHES[-1])):
    """One run of the torus: its kind, and for a settled one its windings.

    A settled run is set against the law of a settled medium, and it gives
    the growth of a small difference and the pushes of its parts by the
    smallest and the largest size.
    """
    graph, cycles, faces = torus()
    found = run_on(graph, full, write, kind, seed)
    read = {
        "kind": found["kind"],
        "parts": len(found["parts"]),
        "width": found["width"],
        "slack": found["slack"],
        "refusals": found["refusals"],
    }
    if found["kind"] != "settled":
        return read
    pairs = found["pairs"]
    low = np.asarray(found["low"], float)
    read.update(state_of(found, pairs, full, cycles, faces))
    law = times.held_by_the_law(found, pairs, low, full, found["relations"])
    read["miss"], read["relation miss"] = law["miss"], law["relation miss"]
    read["admitted"] = not law["notes"]
    read["growth"], _made = growth_of(found, pairs, full, write)
    read["pushes"] = pushes(found, pairs, full, write, cycles, faces, sizes)
    return read


# The cells of the torus: two conductances, two shares and the six kinds of
# rates of the grids, each from three of their starts.
FULL, SHARES, STARTS = (0.1, 0.3), (1.0, 0.1), (2, 3, 4)


def tasks(path):
    """The declared reading: the stored settled rings, then the torus."""
    rings = [
        ("ring", task, outcome)
        for task, outcome in times.load(path)
        if outcome.get("kind") == "settled" and task[0].startswith("ring")
    ]
    cells = [
        ("torus", (full, write, kind, seed), None)
        for full in FULL
        for write in SHARES
        for kind in units.KINDS
        for seed in STARTS
    ]
    return rings + cells


def _cell(job):
    medium, task, outcome = job
    try:
        if medium == "ring":
            return [medium, task], read_ring(task, outcome)
        return [medium, task], read_torus(*task)
    except Exception as error:  # a run that breaks is recorded and not repeated
        return [medium, task], {"error": repr(error)}


def _share(count, total, bar=1.0):
    return [int(count), int(total), bool(total and count >= bar * total)]


def _pushes(entries, count, name, winds):
    """Count the pushes of one settled state by their size."""
    for entry in entries:
        key = f"{name}, push {entry['push']}"
        count[f"{key}: pushes"] += 1
        count[f"{key}: at rest"] += entry["rest"]
        count[f"{key}: cut kept"] += entry["cut"]
        kept = entry.get("windings")
        if kept is not None:
            count[f"{key}: read"] += 1
            count[f"{key}: windings kept"] += kept
            if entry["cut"]:
                count[f"{key}: cut kept and read"] += 1
                count[f"{key}: cut and windings kept"] += kept
            if winds:
                count[f"{key}: of a state that winds"] += 1
                count[f"{key}: its windings kept"] += kept
            else:
                count[f"{key}: of a state that does not wind"] += 1
                count[f"{key}: a winding made"] += bool(entry.get("winds"))


def regularities(results):
    """The declared regularities of the windings over ``results``."""
    runs = [(job, outcome) for job, outcome in results if "error" not in outcome]
    found = {"runs": len(results), "broken": len(results) - len(runs)}
    count, kinds, faces_of, factors = Counter(), Counter(), Counter(), []
    carried_ok = carried_all = 0
    for (medium, task), outcome in runs:
        if medium == "ring":
            value = outcome["cycles"][0]
            count["rings"] += 1
            count["rings that wind"] += bool(value)
            winds = bool(value)
        else:
            kinds[outcome["kind"]] += 1
            if outcome["kind"] != "settled":
                continue
            count["settled runs of the torus"] += 1
            turning = [value for value in outcome["faces"] if value]
            winds = bool(turning) or any(outcome["cycles"])
            count["with a face that winds"] += bool(turning)
            count["with a row or a column that winds"] += any(outcome["cycles"])
            count["faces that wind"] += len(turning)
            faces_of[len(turning)] += 1
            if "adds up" in outcome:
                count["torus runs read for the sums"] += 1
                count["sums that hold"] += outcome["adds up"] and sum(turning) == 0
            count["torus runs that solve the law"] += (
                outcome["miss"] <= times.AT_LEVEL and outcome["admitted"]
            )
            count["torus runs whose relations hold the lag"] += (
                outcome["relation miss"] <= times.HELD
            )
            if outcome["growth"] is not None:
                count["torus runs where a difference dies"] += outcome["growth"] < 0.0
                factors.append(float(np.exp(outcome["growth"])))
        for value, crossed, none in outcome["carried"]:
            carried_all += 1
            carried_ok += crossed >= 3 and none >= max(0, 5 - crossed)
        _pushes(outcome["pushes"], count, medium, winds)
    found["kinds of the runs of the torus"] = dict(kinds)
    found["W1 a settled run of the torus holds a face that winds"] = _share(
        count["with a face that winds"], count["settled runs of the torus"], 0.0
    )
    found["W1 a settled run of the torus holds a face that winds"][2] = bool(
        count["with a face that winds"]
    )
    found["W2 the windings of the faces add up"] = _share(
        count["sums that hold"], count["torus runs read for the sums"]
    )
    found["W3 a winding crosses three boundaries and pairs with no relation"] = _share(
        carried_ok, carried_all
    )
    found["W4 a small difference dies in a settled run of the torus"] = _share(
        count["torus runs where a difference dies"],
        count["settled runs of the torus"],
    )
    for name in ("ring", "torus"):
        key = f"{name}, push {PUSHES[0]}"
        found[f"a push of a tenth keeps the windings of a {name} that winds"] = [
            count[f"{key}: its windings kept"],
            count[f"{key}: of a state that winds"],
        ]
    found["rings that wind"] = [count["rings that wind"], count["rings"]]
    found["faces that wind in a settled run of the torus"] = dict(
        sorted(faces_of.items())
    )
    for name in (
        "settled runs of the torus",
        "with a row or a column that winds",
        "faces that wind",
        "torus runs that solve the law",
        "torus runs whose relations hold the lag",
        "torus runs where a difference dies",
    ):
        found[name] = count[name]
    if factors:
        found["factor of a small difference over a period, torus"] = [
            min(factors),
            statistics.median(factors),
            max(factors),
        ]
    found["pushes"] = {
        key: value for key, value in sorted(count.items()) if ", push " in key
    }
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
        for job, outcome in pool.map(_cell, tasks(arguments.states), chunksize=1):
            lines.write(json.dumps([job, outcome]) + "\n")
            lines.flush()


if __name__ == "__main__":
    main()
