"""What a push on the rate of a unit carries: an edge and a count of turns.

A place that winds follows the rhythms around it, so what would change its
motion is what changes a rhythm. This module pushes the rate of one unit of
a medium at rest and reads the answer in turns.

With supplied rates a set holds a unit against a push on its rate up to an
edge. A torus of equal units that emits as one, with one unit at another
rate, has a state of rest as one between two ratios, which are solved from
that state with no model run: a slower unit is opened by its neighbours down
to the first, and the units next to a faster one are opened by it up to the
second. Beyond an edge the unit emits at its own rate, and the turns go
around it without end.

With the exchange on the pairs a turn around a unit moves as many steps of
its rate as it has pairs, against the push. So a push beyond an edge is
answered by a whole number of turns, between two numbers that are told
beforehand: the least that takes the rate back between the edges, and the
least that takes it back within one turn of the rhythm.

The module owns the edges of a push, the turns that a push can carry, the
torus of equal units that emits as one, the push of a rate, the following of
the answer, and the declared reading. Exact models only: no engine code
runs.

``python -m tests.operators._floor_rate_pushes --states moves.jsonl --out
runs.jsonl`` makes the declared reading once, on the settled runs that the
reading of the moves stored. ``--read runs.jsonl`` prints its regularities.
"""

import argparse
import functools
import json
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np

from tests.operators import _floor_domain_units as units
from tests.operators import _floor_settled_passage as passing
from tests.operators import _floor_turn_currents as currents
from tests.operators import _floor_unit_times as times
from tests.operators import _floor_windings as wind
from tests.operators._floor_pressure_sweep import EVENTS_RATIO, start, weighted
from tests.operators._floor_resonant_relation_model import set_at_rest

RISE = times.RISE
GATE = currents.GATE
# The unit of the torus of equal units whose rate is pushed, and its pairs.
UNIT, PAIRS = 14, 4
# The conductances of the declared grid of the torus of equal units.
FULL = (0.025, 0.075, 0.15, 0.2, 0.25)
SHARES = (1.0, 0.1)
# Ratios of the pushed rate to an edge, on either side of it, and far ones.
BESIDE = (0.94, 0.97, 1.03, 1.06)
FAR = (0.4, 0.5, 0.6, 2.0, 2.5, 3.0)
# Steps of the push of a rate of a settled run.
STEPS = (1, 2, 4, 8, -1, -2, -4, -8)
# Instants before the push, and emissions of the slowest unit after it.
BEFORE, AFTER = 80, 300
# A push of this many steps or more is taken as large.
LARGE = 4
# A unit gives a large push back when it does within one turn of steps.
SLACK = PAIRS


def rests_as_one(full, ratio, unit=UNIT):
    """Whether the torus of equal units with one unit at ``ratio`` rests as one.

    Solved from the state of rest of the set with a full relation on every
    pair: the units at their level open every other one, and every unit
    takes the period of the set under the gate. No model runs.
    """
    graph, _cycles, _faces = wind.torus()
    size = graph.number_of_nodes()
    rates = np.ones(size)
    rates[unit] = ratio
    between = full * nx.to_numpy_array(graph, nodelist=range(size))
    period, _heights, _angles, opens = set_at_rest(rates, between, EVENTS_RATIO)
    turn = math.log(units.SPAN / units.LEVEL)
    return bool(opens and np.all(rates * period >= (1.0 - GATE) * turn - 1e-12))


@functools.lru_cache(maxsize=None)
def edges(full, steps=40):
    """The two ratios between which the torus of equal units holds one unit.

    Between them the torus with one unit at that ratio of the rate of the
    others has a state of rest as one. Solved by halving, from a ratio of
    one, down to 0.3 and up to 3.
    """
    found = []
    for outside in (0.3, 3.0):
        inside = 1.0
        for _ in range(steps):
            middle = 0.5 * (inside + outside)
            if rests_as_one(full, middle):
                inside = middle
            else:
                outside = middle
        found.append(inside)
    return tuple(found)


def turns_of(ratio, full, pairs=PAIRS, rise=RISE):
    """The least and the most whole turns that a push to ``ratio`` can carry.

    A turn around a unit moves ``pairs`` steps of its rate against the
    push. The most is the least number that takes the rate back between
    the two edges, where the medium rests as one. The least is the least
    number that takes it back within one turn of the rate of the others,
    since a unit apart moves by one turn of steps within each period.
    """
    lower, upper = edges(full)
    turn = rise**pairs
    found = []
    for low, high in ((1.0 / turn, turn), (lower, upper)):
        count = 0
        while ratio * turn**count < low:
            count += 1
        while ratio * turn**-count > high:
            count += 1
        found.append(count)
    return tuple(found)


def model_as_one(full, share, law, rate=1.0):
    """The torus of equal units of one rate, brought to emit as one.

    Returns the model, its forms, the faces of the torus and whether every
    unit emitted at the last of ``BEFORE`` instants from equal forms.
    """
    graph, _cycles, faces = wind.torus()
    size = graph.number_of_nodes()
    options = {
        "full": full,
        "step": share,
        "intrinsic": np.full(size, float(rate)),
        "ratio": EVENTS_RATIO,
        "record": False,
        "band": GATE,
        "rhythm": True,
    }
    if law == "supplied":
        system = currents.CountedStageModel(weighted(graph, 0.0), **options)
    else:
        system = currents.FastRateExchangeModel(
            weighted(graph, 0.0), reading=law, **options
        )
    state, fired = np.full(size, float(start(size, 0)[0])), ()
    for _ in range(BEFORE):
        _elapsed, fired, state = system.event(state)
    return system, state, faces, len(fired) == size


def push_rate(system, unit, factor):
    """Multiply the rate of ``unit`` by ``factor``, as a push from outside the law."""
    system.intrinsic = np.array(system.intrinsic, dtype=float)
    system.intrinsic[unit] *= factor
    system.own = system.turn / (system.intrinsic * system.sinks)
    system.period[system.keeps] = system.own[system.keeps]
    system._solve()


def around(follower, whole, size):
    """Turns that have gone around every unit, as around a unit that emits less."""
    net = follower.whole - whole
    found = np.zeros(size)
    for place, (left, right) in enumerate(follower.pairs):
        found[right] += net[place]
        found[left] -= net[place]
    return found


def apart(first, second, rows=wind.ROWS, columns=wind.COLUMNS):
    """Units between two units of the torus, by the shorter way each way."""
    down = abs(first // columns - second // columns)
    along = abs(first % columns - second % columns)
    return min(down, rows - down) + min(along, columns - along)


def answered(system, state, faces, unit, emissions=AFTER, rest=None):
    """The answer of a medium to a push on the rate of ``unit``, in turns.

    The medium is followed in its stages while its slowest unit emits
    ``emissions`` times. With ``rest``, the cycles at a time, the times and
    the instants of a cycle, it is followed until it rests instead, as a
    push of the reading of the moves. Returns the emissions of each
    neighbour of the unit less its own, the turns that have gone around
    it, the largest miss over all the units of those turns against the
    steps of a rate, the largest stage, the steps that the rate of the
    unit has taken, the mean steps of the units by their distance from it
    and the sum of all, the rhythm of the unit and of a far one over their
    last emissions, the parts at the end, whether the medium rests, the
    periods followed and those to the last crossing of a pair, and
    whether the windings were followed.
    """
    size = len(system.nodes)
    follower = currents.Logged(system, faces)
    whole, counts = follower.whole.copy(), system.emitted.copy()
    exchanges = hasattr(system, "moved")
    moved = system.moved.copy() if exchanges else np.zeros(size)
    instants, emitted = [], [[] for _ in range(size)]
    clock, last, stage = 0.0, 0.0, 0.0

    def instant(state):
        nonlocal clock, last, stage
        before, since, held = follower.whole, system.last.copy(), system.period.copy()
        elapsed, fired, state = system.event(state)
        clock += elapsed
        follower.instant(system, elapsed)
        units._note(instants, clock, elapsed, fired)
        for other in fired:
            emitted[other].append(clock)
        stage = max(stage, float(((system.clock - since) / held).max()))
        if np.any(follower.whole != before):
            last = clock
        return state

    rested = None
    if rest is None:
        while (system.emitted - counts).min() < emissions:
            state = instant(state)
    else:
        wait, more, parts = rest
        for _ in range(more):
            del instants[:]
            for _ in range(wait * parts):
                state = instant(state)
            found = times.stretch(instants[len(instants) // 2 :], size)
            rested = found["kind"] == "one" or (
                "gaps" in found and found["width"] <= wind.NEARLY
            )
            if rested:
                break
    found = times.stretch(instants[len(instants) // 2 :], size)
    counts = system.emitted - counts
    turns = around(follower, whole, size)
    steps = (system.moved - moved) if exchanges else np.zeros(size)
    neighbours = sorted(
        {pair[0] + pair[1] - unit for pair in follower.pairs if unit in pair}
    )
    period = clock / float(np.mean(counts))
    rhythms = []
    for other in (unit, (unit + size // 2) % size):
        late = emitted[other][-40:]
        rhythms.append(
            (len(late) - 1) / (late[-1] - late[0]) if len(late) > 1 else None
        )
    spread = {}
    for other in range(size):
        spread.setdefault(apart(unit, other), []).append(float(steps[other]))
    return {
        "less": [int(counts[other] - counts[unit]) for other in neighbours],
        "turns": float(turns[unit]),
        "miss": float(np.abs(steps - turns).max()) if exchanges else None,
        "stage": stage,
        "steps": float(steps[unit]),
        "spread": {
            str(far): float(np.mean(values)) for far, values in sorted(spread.items())
        },
        "sum": float(steps.sum()),
        "rhythms": rhythms,
        "groups": sorted(sorted(part) for part in found["parts"]),
        "kind": found["kind"],
        "rested": rested,
        "periods": clock / period,
        "last": last / period,
        "missed": follower.missed,
        "carries": sum(follower.carries.values()),
    }


def read_edge(law, full, share, ratio, unit=UNIT):
    """One unit of the torus of equal units pushed to ``ratio`` under ``law``."""
    system, state, faces, one = model_as_one(full, share, law)
    push_rate(system, unit, ratio)
    read = answered(system, state, faces, unit)
    lower, upper = edges(full)
    read["one"] = one
    read["edges"] = [lower, upper]
    read["within"] = bool(lower < ratio < upper)
    read["bounds"] = list(turns_of(ratio, full))
    return read


def read_push(pairs, order, gaps, low, full, write, unit, steps):
    """A settled torus under the exchange on the pairs, with one rate pushed by steps."""
    _graph, _cycles, faces = wind.torus()
    low = np.asarray(low, float)
    system, state, _turn = passing.opened(pairs, order, gaps, low, full, write, 0)
    push_rate(system, unit, RISE**steps)
    read = answered(system, state, faces, unit, rest=(wind.WAIT, wind.MORE, len(order)))
    read["cut"] = read["groups"] == sorted(sorted(part) for part in order)
    read["before"] = 1.0 / float(np.sum(gaps))
    read["part"] = len(next(part for part in order if unit in part))
    return read


def grid(full):
    """The ratios of the declared grid at one conductance: beside each edge, and far."""
    beside = [edge * share for edge in edges(full) for share in BESIDE]
    return sorted(round(ratio, 6) for ratio in (*beside, *FAR))


def tasks(path=None, conductances=FULL):
    """The declared reading: the torus of equal units, and the settled runs at ``path``.

    The first part pushes one unit of the torus of equal units to each
    ratio of ``grid`` under supplied rates and under the exchange on the
    pairs. The second pushes, in each settled run stored at ``path``, the
    first unit of its first part and of its last part by each of ``STEPS``.
    """
    found = [
        ("edge", [law, full, share, ratio], None)
        for law in ("supplied", "pairs")
        for full in conductances
        for share in SHARES
        for ratio in grid(full)
    ]
    if path is None:
        return found
    for task, outcome in times.load(path):
        if outcome.get("kind") != "settled":
            continue
        state = [outcome[key] for key in ("pairs", "order", "gaps", "low")]
        for unit in sorted({outcome["order"][0][0], outcome["order"][-1][0]}):
            for steps in STEPS:
                found.append(("push", [*task, unit, steps], state))
    return found


def _cell(job):
    name, task, state = job
    try:
        if name == "edge":
            law, full, share, ratio = task
            return [name, task], read_edge(law, full, share, ratio)
        full, write, _kind, _seed, unit, steps = task
        return [name, task], read_push(*state, full, write, unit, steps)
    except Exception as error:  # a case that breaks is recorded and not repeated
        return [name, task], {"error": repr(error)}


def held(read):
    """Whether the unit emitted as often as each of its neighbours."""
    return not any(read["less"])


def whole_turns(read):
    """The turns around the unit when its neighbours all differ from it alike."""
    less = set(read["less"])
    return abs(less.pop()) if len(less) == 1 else None


def bounded(read):
    """Whether the turns around the unit are whole and between their two bounds."""
    turns = whole_turns(read)
    least, most = read["bounds"]
    return turns is not None and least <= turns <= most


def criteria(results):
    """The declared regularities over the results of the reading.

    Each gives the cases that agree, the cases read and whether it holds,
    or nothing where no case is read.
    """
    edge = [(task, read) for (name, task), read in results if name == "edge"]
    push = [(task, read) for (name, task), read in results if name == "push"]
    supplied = [read for task, read in edge if task[0] == "supplied"]
    pairs = [read for task, read in edge if task[0] == "pairs"]
    inside = [read for read in pairs if read["within"]]
    outside = [read for read in pairs if not read["within"]]
    exchanged = [*pairs, *(read for _task, read in push)]
    large = [(task, read) for task, read in push if abs(task[-1]) >= LARGE]
    counts = {
        "R1 with supplied rates a unit is held between the two edges and no further": (
            sum(held(read) == read["within"] for read in supplied),
            len(supplied),
        ),
        "R2 on the pairs a push between the two edges carries no turn": (
            sum(held(read) for read in inside),
            len(inside),
        ),
        "R3 nine pushes in ten beyond an edge carry whole turns between their bounds": (
            sum(bounded(read) for read in outside),
            len(outside),
        ),
        "R4 on the pairs the steps of every rate are the turns around its unit": (
            sum(
                read["miss"] <= PAIRS * (2.0 * read["stage"] + 1.0)
                and read["sum"] == 0.0
                for read in exchanged
            ),
            len(exchanged),
        ),
        "R5 nine large pushes in ten of a settled run are given back within one turn": (
            sum(abs(read["steps"] + task[-1]) <= SLACK for task, read in large),
            len(large),
        ),
    }
    found = {}
    for name, (agree, cases) in counts.items():
        holds = agree == cases if cases else None
        if name[:2] in ("R3", "R5") and cases:
            holds = 10 * agree >= 9 * cases
        found[name] = [agree, cases, holds]
    return found


def regularities(results):
    """The declared regularities of the pushes of a rate, with what is recorded."""
    done = [(name, read) for name, read in results if "error" not in read]
    found = {"cases": len(results), "broken": len(results) - len(done)}
    found.update(criteria(done))
    edge = [(task, read) for (name, task), read in done if name == "edge"]
    push = [(task, read) for (name, task), read in done if name == "push"]
    found["cases of the torus of equal units that emit as one before the push"] = [
        sum(read["one"] for _task, read in edge),
        len(edge),
    ]
    for law in ("supplied", "pairs"):
        table = {}
        for task, read in edge:
            if task[0] != law:
                continue
            row = table.setdefault(f"kappa {task[1]}", Counter())
            row["cases"] += 1
            row["between the edges"] += read["within"]
            row["held"] += held(read)
            row["held beyond an edge"] += held(read) and not read["within"]
            row["let go between the edges"] += (not held(read)) and read["within"]
        found[f"the torus of equal units, {law}"] = {
            name: dict(row) for name, row in sorted(table.items())
        }
    turns = Counter()
    for task, read in edge:
        if task[0] == "pairs" and not read["within"]:
            least, most = read["bounds"]
            turns[f"bounds {least} to {most}, found {whole_turns(read)}"] += 1
    found["turns of the pushes beyond an edge on the pairs"] = dict(
        sorted(turns.items())
    )
    table = {}
    for task, read in push:
        row = table.setdefault(task[-1], Counter())
        row["pushes"] += 1
        row["at rest"] += bool(read["rested"])
        row["cut kept"] += read["cut"]
        row["no step and no turn"] += read["steps"] == 0.0 and read["turns"] == 0.0
        row[f"steps given back {int(round(-read['steps'])):+d}"] += 1
    found["pushes of a settled run, by their steps"] = {
        str(steps): dict(sorted(table[steps].items())) for steps in sorted(table)
    }
    if push:
        last = sorted(read["last"] for _task, read in push)
        found["periods to the last crossing of a pair: median, most"] = [
            last[len(last) // 2],
            last[-1],
        ]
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
        open(arguments.out, "w", encoding="utf-8") as lines,
    ):
        jobs = tasks(arguments.states, conductances)
        for name, read in pool.map(_cell, jobs, chunksize=1):
            lines.write(json.dumps([name, read]) + "\n")
            lines.flush()


if __name__ == "__main__":
    main()
