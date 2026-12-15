"""What an emission passes on, and what bounds an influence in a settled medium.

Two runs of the law that differ by little make the same emissions in the same
order. The *move* of an emission is its instant in the second run less its
instant in the first. This module owns what the chapter on the bound derives
of those moves and the declared reading that follows them.

A unit that holds no relation emits when its own time since its last emission
reaches one turn, and the emissions of its pairs step its rate. The move of
its emission is then an average: of its own last move, and of the moves of
the emissions that its pairs made since, with weights that the rise fixes
(``weights``, ``averaged``). On a ring whose units hold no relation and emit
in turn, that average carries a difference downstream by ``drift`` steps in a
period and spreads it by ``spread`` steps squared (``ring_in_turn``,
``ring_factor``, ``row_moves``). Between two instants the flow passes a
difference of a form through relations by at most ``flow_bound``.

``carry`` opens a settled medium just after one of its parts has emitted,
lowers the form of each unit of that part in turn, to first order, and
follows the move of every emission. ``read`` makes of them the declared
reading of one settled run of the torus: the cone, the first shares inside a
related set, the average of the units that hold no relation, the common move
of the end, the time at which half of it arrives, and the weight of every
unit in the clock of the medium. Exact models only: no engine code runs.

``python -m tests.operators._floor_influence --states moves.jsonl --out
runs.jsonl`` reads the settled runs of the torus once, and ``--read
runs.jsonl`` prints the regularities.
"""

import argparse
import copy
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np

from tests.operators import _floor_difference_passage as carried
from tests.operators import _floor_domain_units as units
from tests.operators import _floor_settled_passage as passing
from tests.operators import _floor_unit_times as times

RISE = times.RISE
GATE = times.GATE
MOST = times.MOST
# Cycles through which a difference is followed.
CYCLES = 200
# A share of the lowering below this has not moved.
STILL = 1e-12
# The average gives a move within this share of the largest move.
EXACT = 1e-9
# The moves of the end are one when they agree within this share of the
# largest move, and a source leaves a common move when it is this share of it.
SETTLED, LEFT = 1e-2, 1e-2
# Relations between a unit and a part within which a first emission is read,
# and the counts of relations over which the first shares are set in order.
NEAR, RELATIONS = 3, (1, 2, 3, 4, 5)
# Share of the common move whose arrival is read, and the least couples of a
# count of parts between for its median to be read.
HALF, ENOUGH = 0.5, 20
# Shares of the lowering whose first passing is recorded.
SHARES = (1e-2, 1e-4, 1e-6)
# Share of the height by which the twin of the control lowers one form, and
# the cycles of events over which it is followed.
TWIN, FOLLOWED = 1e-4, 4


def weights(degree, rise=RISE):
    """The weights of the average of a unit that holds no relation.

    ``degree`` of its pairs emit between two of its emissions. Returns the
    weight of its own last move and those of the moves of its pairs, in the
    order in which they emitted. They add up to one.
    """
    own = rise**-degree
    others = [
        (rise - 1.0) * rise ** (rank - 1 - degree) for rank in range(1, degree + 1)
    ]
    return own, others


def averaged(own, others, rise=RISE):
    """The move of an emission of a unit that holds no relation.

    ``own`` is the move of its last emission and ``others`` the moves of the
    emissions that its pairs made since, in their order.
    """
    kept, shares = weights(len(others), rise)
    move = kept * np.asarray(own, float)
    for share, other in zip(shares, others):
        move = move + share * np.asarray(other, float)
    return move


def taken(pairs, rise=RISE):
    """Share of a difference of moves that a unit takes at one emission.

    The unit holds no relation and has ``pairs`` pairs with the emitters.
    """
    return 1.0 - rise**-pairs


def ring_in_turn(rise=RISE):
    """Drift and spread of a difference on a ring that emits in turn.

    The units hold no relation, and each emits after one of its two pairs
    and before the other. Returns the steps by which a difference is carried
    in a period, in the sense in which the emissions go around the ring, and
    the growth of its variance in a period, in steps squared.
    """
    return (rise - 1.0) ** 2 / rise, (rise - 1.0) * (rise + rise**-2)


def ring_factor(wave, rise=RISE):
    """Factor of a wave of moves over a period, on a ring that emits in turn.

    ``wave`` is the turn of the wave from a unit to the next, in radians.
    """
    kept, (early, late) = weights(2, rise)
    return (kept + early * np.exp(1j * wave)) / (1.0 - late * np.exp(-1j * wave))


def row_moves(size, periods, rise=RISE):
    """Moves along a row that emits in turn, after one emission moved by one.

    The units hold no relation. Each emits after the unit before it and
    before the unit after it, as around a ring that emits in turn, away from
    the place where the row would close. The emission of the unit in the
    middle is moved by one and no other. Returns the moves of the emissions
    of every unit in each of the ``periods`` rounds that follow.
    """
    moves = np.zeros(size)
    moves[size // 2] = 1.0
    rounds = []
    for _ in range(periods):
        fresh = np.zeros(size)
        for unit in range(size):
            # The unit after emitted first, in the round before; the unit
            # before emitted last, in this round.
            others = []
            if unit + 1 < size:
                others.append(moves[unit + 1])
            if unit:
                others.append(fresh[unit - 1])
            fresh[unit] = averaged(moves[unit], others, rise)
        moves = fresh
        rounds.append(moves.copy())
    return np.array(rounds)


def flow_bound(steps, time, most, least=0.0):
    """Most of a difference of a form that the flow passes through relations.

    ``steps`` relations separate two units, ``time`` passes with no
    emission, ``most`` is the largest rate times the conductances of the
    relations of one unit, and ``least`` the least rate times the whole
    conductance of one unit.
    """
    return (
        (most * time) ** steps / math.factorial(steps) * math.exp((most - least) * time)
    )


def carry(system, state, turn, period, cycles=CYCLES):
    """The moves of every emission after each unit of the first part is lowered.

    ``system`` and ``state`` are a settled medium just after the emission of
    the first part of ``turn``. The form of each unit of that part is lowered
    by a share of its height, to first order, and in a second difference
    raised by it. Returns the instants of the medium with their emitters, the
    time of every event in periods, its emitters, and for every event the
    moves of the differences in periods over the share: two columns for each
    unit of the part, lowered and raised. The model is advanced.
    """
    passage = carried.Passage(system)
    differences = []
    for unit in turn[0]:
        for sign in (-1.0, 1.0):
            difference = passage.difference()
            difference.forms[unit] = sign * (state[unit] - system.sink)
            differences.append(difference)
    forms, clock, found = np.array(state, dtype=float), 0.0, []
    whens, emitters, table = [], [], []
    while len(found) <= cycles * len(turn):
        elapsed, fired, forms = passage.event(forms, differences)
        clock += elapsed
        units._note(found, clock, elapsed, fired)
        whens.append(clock / period)
        emitters.append(tuple(fired))
        table.append([difference.clock / period for difference in differences])
    return found, np.array(whens), emitters, np.array(table)


def control(system, state, unit, period, told, count, share=TWIN):
    """Whether the first-order moves are those of a twin of the exact model.

    The twin has the form of ``unit`` lowered by ``share`` of its height and
    is followed over ``count`` events. ``told`` holds the first-order moves
    of the events, over the share. The rule is that of the reading of the
    passages.
    """
    one, two = copy.deepcopy(system), copy.deepcopy(system)
    first = np.array(state, dtype=float)
    second = first.copy()
    second[unit] -= share * (first[unit] - system.sink)
    gone, again, moved, same = 0.0, 0.0, [], True
    for _ in range(count):
        elapsed, fired, first = one.event(first)
        gone += elapsed
        elapsed, other, second = two.event(second)
        again += elapsed
        same = same and fired == other
        moved.append((again - gone) / period / share)
    if not same:
        return {"same order": False}
    said, moved = np.asarray(told[:count], float), np.array(moved)
    largest = float(np.abs(moved).max())
    allowed = np.where(
        np.abs(moved) <= passing.STILL / share,
        passing.NOTHING / share,
        passing.WITHIN * np.abs(moved) + passing.SECOND * largest,
    )
    return {
        "same order": True,
        "given": bool(np.all(np.abs(said - moved) <= allowed)),
        "miss": float(np.abs(said - moved).max() / largest) if largest else 0.0,
    }


def read(task, found, cycles=CYCLES):
    """The declared reading of one settled run of the torus.

    ``found`` holds its pairs, its order, its gaps and the rates of its units
    after their emissions. Every unit in turn is a source: the medium is
    opened just after its part has emitted and its form is lowered.
    """
    pairs = [tuple(pair) for pair in found["pairs"]]
    order, gaps = found["order"], found["gaps"]
    low = np.asarray(found["low"], float)
    full, write = task[0], task[1]
    size, period = len(low), float(np.sum(gaps))
    graph = nx.Graph()
    graph.add_nodes_from(range(size))
    graph.add_edges_from(pairs)
    steps = dict(nx.all_pairs_shortest_path_length(graph))
    beside = {unit: sorted(graph[unit]) for unit in range(size)}
    outcome = {
        "parts": len(order),
        "sizes": sorted((len(part) for part in order), reverse=True),
        "period": period,
        "early": 0,
        "emissions": 0,
        "sources": [],
        "couples": [],
        "firsts": [],
        "quarters": [],
    }
    average = {"units": 0, "read": 0, "worst": 0.0}
    for first in range(len(order)):
        system, state, turn = passing.opened(
            pairs, order, gaps, low, full, write, first
        )
        base = copy.deepcopy(system)
        groups, shared = passing.related_sets(system, turn)
        place = {unit: index for index, part in enumerate(turn) for unit in part}
        between = nx.Graph()
        between.add_nodes_from(range(len(turn)))
        between.add_edges_from(shared)
        apart = nx.single_source_shortest_path_length(between, 0)
        held = nx.Graph()
        held.add_nodes_from(range(size))
        for left, right in pairs:
            if system.between[left, right] > times.NONE * system.scale((left, right)):
                held.add_edge(left, right)
        alone = [unit for unit in range(size) if not held.degree(unit)]
        if first == 0:
            outcome["sets"] = len(set(groups))
            outcome["relations"] = held.number_of_edges()
            outcome["alone"] = len(alone)
        instants, whens, emitters, table = carry(system, state, turn, period, cycles)
        since = passing.reached(instants, turn, groups, shared, period)
        fires = defaultdict(list)
        for event, fired in enumerate(emitters):
            for unit in fired:
                fires[unit].append(event)
        # The average of the units that hold no relation, on every difference.
        if first == 0:
            scale = float(np.abs(table).max())
            last, counted = {}, {unit: [] for unit in range(size)}
            lone = set(alone)
            for event, fired in enumerate(emitters):
                for unit in fired:
                    if unit in lone and unit in last and counted[unit]:
                        told = averaged(last[unit], counted[unit])
                        miss = float(np.abs(told - table[event]).max() / scale)
                        average["worst"] = max(average["worst"], miss)
                        average["read"] += 1
                    last[unit] = table[event]
                    counted[unit] = []
                for unit in fired:
                    for other in beside[unit]:
                        if other not in fired:
                            counted[other].append(table[event])
            average["units"] = len(lone)
        for index, source in enumerate(turn[0]):
            lowered, raised = table[:, 2 * index], table[:, 2 * index + 1]
            largest = float(np.abs(lowered).max())
            ends = np.array([lowered[fires[unit][-1]] for unit in range(size)])
            common = float(np.median(ends))
            spread = float(ends.max() - ends.min())
            relations = nx.single_source_shortest_path_length(held, source)
            entry = {
                "unit": int(source),
                "part": len(turn[0]),
                "own": float(lowered[fires[source][0]]),
                "largest": largest,
                "common": common,
                "spread": spread,
                "odd": float(np.abs(lowered + raised).max() / largest),
            }
            if first == 0 and index == 0:
                entry["control"] = control(
                    base, state, source, period, lowered, FOLLOWED * len(turn)
                )
            outcome["sources"].append(entry)
            settled = spread <= SETTLED * largest and abs(common) >= LEFT * largest
            for unit in range(size):
                if unit == source:
                    continue
                series = lowered[fires[unit]]
                half = None
                if settled:
                    over = np.flatnonzero(series / common >= HALF)
                    half = (
                        float(whens[fires[unit][int(over[0])]]) if over.size else -1.0
                    )
                passed = []
                for share in SHARES:
                    over = np.flatnonzero(np.abs(series) > share)
                    passed.append(
                        float(whens[fires[unit][int(over[0])]]) if over.size else -1.0
                    )
                outcome["couples"].append(
                    [
                        steps[source][unit],
                        relations.get(unit, -1),
                        apart.get(place[unit], -1),
                        int(place[unit] == 0),
                        int(groups[place[unit]] == groups[0]),
                        float(series[0]),
                        half,
                        *passed,
                    ]
                )
            for part in range(len(turn)):
                events = fires[turn[part][0]]
                moves = lowered[events]
                can = since[part]
                before = [
                    move
                    for event, move in zip(events, moves)
                    if can is None or whens[event] <= can
                ]
                outcome["emissions"] += len(before)
                outcome["early"] += int(sum(abs(move) > STILL for move in before))
                if not part:
                    continue
                moving = np.flatnonzero(np.abs(moves) > STILL)
                arrival = float(whens[events[int(moving[0])]]) if moving.size else None
                if groups[part] == groups[0]:
                    near = min(relations.get(unit, size) for unit in turn[part])
                    outcome["firsts"].append([int(near), float(abs(moves[0]))])
                outcome["quarters"].append([apart.get(part, -1), arrival])
    outcome["average"] = average
    return outcome


def tasks(path):
    """The settled runs of the torus, with the state that their reading stored."""
    return [
        (task, outcome)
        for task, outcome in times.load(path)
        if outcome.get("kind") == "settled"
    ]


def _cell(job):
    task, found = job
    try:
        return task, read(task, found)
    except Exception as error:  # a run that breaks is recorded and not repeated
        return task, {"error": repr(error)}


def _share(count, total, bar=1.0):
    return [int(count), int(total), bool(total and count >= bar * total)]


def _median(values):
    return float(np.median(values)) if len(values) else None


def regularities(results):
    """The declared regularities of the reading, and what is recorded."""
    read_runs = [(task, outcome) for task, outcome in results if "error" not in outcome]
    found = {"runs": len(results), "broken": len(results) - len(read_runs)}
    cone = sum(not outcome["early"] for _task, outcome in read_runs)
    found["B1 the cone"] = _share(cone, len(read_runs))
    found["emissions before they can"] = int(
        sum(outcome["emissions"] for _task, outcome in read_runs)
    )
    firsts = [entry for _task, outcome in read_runs for entry in outcome["firsts"]]
    near = [share for relations, share in firsts if 0 < relations <= NEAR]
    found["B2 at the first instant"] = _share(
        sum(share > STILL for share in near), len(near), MOST
    )
    couples = [row for _task, outcome in read_runs for row in outcome["couples"]]
    medians = []
    for count in RELATIONS:
        shares = [
            abs(row[5]) for row in couples if row[1] == count and row[4] and not row[3]
        ]
        medians.append([count, len(shares), _median(shares)])
    found["first shares by relations"] = medians
    values = [entry[2] for entry in medians]
    found["B3 falls with the relations"] = bool(
        all(value is not None for value in values)
        and all(later < earlier for earlier, later in zip(values, values[1:]))
    )
    sources = [entry for _task, outcome in read_runs for entry in outcome["sources"]]
    one = sum(entry["spread"] <= SETTLED * entry["largest"] for entry in sources)
    found["B4 one common move"] = _share(one, len(sources), MOST)
    halves = []
    for count in (0, 1, 2, 3):
        times_ = [
            row[6]
            for row in couples
            if row[2] == count and row[6] is not None and row[6] >= 0
        ]
        halves.append([count, len(times_), _median(times_)])
    found["time to half by parts between"] = halves
    ordered = [entry[2] for entry in halves if entry[1] >= ENOUGH]
    found["B5 later with the parts between"] = bool(
        len(ordered) >= 3
        and all(later > earlier for earlier, later in zip(ordered, ordered[1:]))
    )
    exact = [outcome["average"] for _task, outcome in read_runs]
    found["B6 the average"] = _share(
        sum(entry["worst"] <= EXACT for entry in exact), len(exact)
    )
    found["units that hold no relation"] = int(sum(entry["units"] for entry in exact))
    found["emissions set against the average"] = int(
        sum(entry["read"] for entry in exact)
    )
    found["worst miss of the average"] = float(max(entry["worst"] for entry in exact))
    bare = [
        outcome for _task, outcome in read_runs if outcome["sets"] == outcome["parts"]
    ]
    kept, least, read_quarters = 0, None, 0
    for outcome in bare:
        fine = True
        for parts, arrival in outcome["quarters"]:
            if parts < 1 or arrival is None:
                continue
            read_quarters += 1
            margin = arrival - 1.0 - parts * GATE
            least = margin if least is None else min(least, margin)
            fine = fine and margin >= -1e-9
        kept += fine
    found["B7 four parts in a period"] = _share(kept, len(bare))
    found["arrivals read for the quarters"] = read_quarters
    found["least margin over the quarters"] = least
    # Recorded with no criterion.
    found["runs none of whose parts is related"] = len(bare)
    found["parts"] = dict(
        sorted(Counter(outcome["parts"] for _t, outcome in read_runs).items())
    )
    found["first instant by relations"] = [
        [
            count,
            sum(1 for relations, _share_ in firsts if relations == count),
            sum(
                1 for relations, share in firsts if relations == count and share > STILL
            ),
        ]
        for count in sorted({relations for relations, _share_ in firsts})
    ]
    steps_table = []
    for count in sorted({row[0] for row in couples}):
        times_ = [
            row[6]
            for row in couples
            if row[0] == count and row[6] is not None and row[6] >= 0
        ]
        steps_table.append([count, len(times_), _median(times_)])
    found["time to half by steps"] = steps_table
    passed = {}
    for place, share in enumerate(SHARES, start=7):
        by_steps, by_parts = [], []
        for count in sorted({row[0] for row in couples}):
            chosen = [row[place] for row in couples if row[0] == count]
            arrived = [value for value in chosen if value >= 0]
            by_steps.append([count, len(chosen), len(arrived), _median(arrived)])
        for count in (0, 1, 2, 3):
            chosen = [row[place] for row in couples if row[2] == count]
            arrived = [value for value in chosen if value >= 0]
            by_parts.append([count, len(chosen), len(arrived), _median(arrived)])
        passed[repr(share)] = {"by steps": by_steps, "by parts between": by_parts}
    found["first passing of a share of the lowering"] = passed
    found["couples with a common move"] = int(
        sum(row[6] is not None for row in couples)
    )
    found["couples where half does not arrive"] = int(
        sum(row[6] is not None and row[6] < 0 for row in couples)
    )
    found["sources that leave a common move"] = int(
        sum(
            entry["spread"] <= SETTLED * entry["largest"]
            and abs(entry["common"]) >= LEFT * entry["largest"]
            for entry in sources
        )
    )
    most = np.array([entry["largest"] for entry in sources])
    found["largest move over the lowering"] = [
        float(np.median(most)),
        float(most.max()),
    ]
    odd = np.array([entry["odd"] for entry in sources])
    found["odd miss of the sign"] = [
        float(np.median(odd)),
        float(np.quantile(odd, 0.9)),
        float(odd.max()),
    ]
    controls = [entry["control"] for entry in sources if "control" in entry]
    found["twins in the same order"] = _share(
        sum(entry["same order"] for entry in controls), len(controls)
    )
    found["twins that the passage gives"] = _share(
        sum(entry.get("given", False) for entry in controls),
        sum(entry["same order"] for entry in controls),
    )
    largest, nine, negative, totals, slow = [], [], [], [], 0
    for _task, outcome in read_runs:
        entries = outcome["sources"]
        if any(entry["spread"] > SETTLED * entry["largest"] for entry in entries):
            slow += 1
            continue
        weight = np.array([-entry["common"] for entry in entries])
        ranked = np.sort(np.abs(weight))[::-1]
        whole = float(np.abs(weight).sum())
        nine.append(int(np.searchsorted(np.cumsum(ranked), MOST * whole) + 1))
        largest.append(float(weight.max()))
        negative.append(int((weight < -1e-6).sum()))
        totals.append(float(weight.sum()))
    found["runs with a source that is not settled"] = slow
    if largest:
        found["largest weight of a run"] = [
            min(largest),
            float(np.median(largest)),
            max(largest),
        ]
        found["units that hold nine tenths of the weight"] = dict(
            sorted(Counter(nine).items())
        )
        found["negative weights of a run"] = [
            min(negative),
            float(np.median(negative)),
            max(negative),
        ]
        found["sum of the weights of a run"] = [
            min(totals),
            float(np.median(totals)),
            max(totals),
        ]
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
