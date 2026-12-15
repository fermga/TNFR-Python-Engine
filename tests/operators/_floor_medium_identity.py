"""What a medium fixes whatever its start: edges, reaches and the reading.

A unit beside a faster set has two edges, read on the ratio of its rate to
the rhythm of the set. Above the *hold* edge it emits as one with the set
once it does; above the *capture* edge it comes to do so from any start.
Between the two the start decides. The hold edge is solved from the state
in which the unit rests with the units that open it, and the capture edge
from runs of a pair of the exact model.

On a medium these edges give every unit a *reach*: the fastest unit that
can open it through a chain of units that it holds. A unit that no faster
unit reaches leads in every organization, and the units that it captures
through chains that nothing faster reaches follow it in every organization.
The module calls those units *fixed* and every other unit *free*.

The declared reading runs every cell of the two grids from six starts that
no earlier reading used and sets the units that the derivation fixes
against those that keep one rhythm from every start. Exact models only: no
engine code runs.
"""

import argparse
import json
import math
import statistics
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np

from tests.operators import _floor_difference_passage as passage
from tests.operators import _floor_domain_units as units
from tests.operators import _floor_sparse_media as sparse
from tests.operators import _floor_stage_units as stage
from tests.operators._floor_pressure_sweep import EVENTS_RATIO, MEDIA, weighted
from tests.operators._floor_resonant_relation_model import set_at_rest
from tests.operators._floor_resonant_relation_sweep import rates_of

GATE = passage.GATE
# A unit takes the period of a set only from this share of its own period.
BAND = 1.0 - GATE
# Two rhythms are one within this share.
SAME = 0.01
# What the edges give of slack to a reach and take from a capture.
SLACK = 0.01
# A rhythm stands above the rate of the fastest unit that reaches it by this.
ABOVE = 0.02
# The starts of the declared reading. The earlier readings used 0 and 1.
STARTS = (2, 3, 4, 5, 6, 7)
MOST = 0.9
# Smallest ratio of rates at which a unit apart from a faster one comes to
# emit as one with it from four starts, on a pair of the exact model, by
# full conductance and share. Read to 0.01.
CAPTURE = {
    (0.1, 1.0): 0.91,
    (0.1, 0.1): 0.95,
    (0.1, 0.01): 0.96,
    (0.3, 1.0): 0.85,
    (0.3, 0.1): 0.90,
    (0.3, 0.01): 0.90,
}


def wave_edge(relation):
    """Ratio of rate to rhythm down to which a wave opens a unit, at zeroth order.

    ``relation`` is the sum of the relations of the unit with the units that
    rise before it. The row of a unit that rises with every unit related to
    it rises by one boost at each instant and falls at the rate of the unit,
    so before an instant it stands at ``X / (exp(x) - 1)`` for a ratio ``x``,
    and the wave opens it when that is within ``X`` times ``relation`` of
    its level, ``X / (e - 1)``.
    """
    return math.log(1.0 + 1.0 / (1.0 / (math.e - 1.0) + relation))


def hold_edge(full, count, band=GATE):
    """The wave edge for ``count`` full relations, and the band of the gate."""
    edge = wave_edge(full * count)
    return edge if band is None else max(1.0 - band, edge)


def rest_edge(full, count, band=GATE, steps=40):
    """Smallest rate at which a unit rests as one with ``count`` units of rate one.

    Solved from the state of rest of the set, in which the unit holds one
    full relation with each of the others. Returns that rate and the period
    of the set there. No model runs.
    """
    size = count + 1
    between = np.zeros((size, size))
    between[:count, count] = between[count, :count] = full
    turn = math.log(units.SPAN / units.LEVEL)

    def rests(rate):
        period, _heights, _angles, opens = set_at_rest(
            np.array([1.0] * count + [rate]), between, EVENTS_RATIO
        )
        held = band is None or rate * period >= (1.0 - band) * turn
        return opens and held, period

    low, high = 0.3, 1.0
    for _ in range(steps):
        middle = 0.5 * (low + high)
        if rests(middle)[0]:
            high = middle
        else:
            low = middle
    return high, rests(high)[1]


def pair(full, step, ratio, lag=None, events=6000, last=600):
    """Where a pair of the exact model ends: as one or not, and its rhythms.

    A unit of rate one and a unit of rate ``ratio`` on one pair. With no
    ``lag`` both start at the top of a rise with a full relation. With one,
    they start with no relation and the slower one that share down its
    fall. Read over the ``last`` events of ``events``.
    """
    graph = nx.Graph()
    graph.add_edge(0, 1)
    system = stage.StageRelationModel(
        weighted(graph, full if lag is None else 0.0),
        full=full,
        step=step,
        intrinsic=np.array([1.0, ratio]),
        ratio=EVENTS_RATIO,
        record=False,
        band=GATE,
        rhythm=True,
    )
    top = units.SINK + units.SPAN
    low = (
        top
        if lag is None
        else units.SINK + units.SPAN ** (1.0 - lag) * (units.LEVEL**lag)
    )
    state, clock = np.array([top, low]), 0.0
    times, joint, alone = [[], []], 0, 0
    for place in range(events):
        elapsed, fired, state = system.event(state)
        clock += elapsed
        if place >= events - last:
            for unit in fired:
                times[unit].append(clock)
            joint += len(fired) == 2
            alone += len(fired) == 1
    return joint > 0 and alone == 0, [units.rhythm(found) for found in times]


def closure(rates, neighbors, leader, threshold):
    """Units that join the set of ``leader``, one at a time.

    A unit no faster than the leader joins when the ratio of its rate to
    that of the leader reaches ``threshold(count)``, with ``count`` its
    neighbors already in the set.
    """
    inside = {leader}
    grew = True
    while grew:
        grew = False
        for unit in range(len(rates)):
            if unit in inside or rates[unit] > rates[leader]:
                continue
            count = sum(other in inside for other in neighbors[unit])
            if count and rates[unit] >= threshold(count) * rates[leader]:
                inside.add(unit)
                grew = True
    return inside


def derived(rates, neighbors, full, step, slack=SLACK):
    """What the edges give for a medium: the reach of every unit and the fixed ones.

    Returns for every unit the rate of the fastest unit that reaches it, and
    a mapping from every fixed unit to the unit that it follows in every
    organization, itself when it leads.
    """
    size = len(rates)
    reach = [
        closure(rates, neighbors, lead, lambda count: hold_edge(full, count) - slack)
        for lead in range(size)
    ]
    fastest = np.array(
        [
            max(rates[lead] for lead in range(size) if unit in reach[lead])
            for unit in range(size)
        ]
    )
    fixed = {}
    edge = CAPTURE[(full, step)] + slack
    for lead in range(size):
        if fastest[lead] > rates[lead]:
            continue
        for unit in closure(rates, neighbors, lead, lambda count: edge):
            # Nothing faster than this leader reaches the unit.
            if fastest[unit] <= rates[lead] and (
                unit not in fixed or rates[fixed[unit]] < rates[lead]
            ):
                fixed[unit] = lead
    return fastest, fixed


def of_cell(medium, full, step, kind):
    """Rates, neighbors and what is derived for one cell of the grids."""
    graph = MEDIA[medium]()
    size = graph.number_of_nodes()
    neighbors = [sorted(graph.neighbors(unit)) for unit in range(size)]
    rates = rates_of(size, tuple(kind))
    fastest, fixed = derived(rates, neighbors, full, step)
    return rates, neighbors, fastest, fixed


def run(medium, full, step, kind, seed):
    """One run of a cell from the start ``seed``: its parts and its rhythms.

    The run is carried to the opening of its stretch as in its grid. Over
    the stretch it records the rhythm of every unit, the mean relation of
    every pair of the medium and whether every part emits as one.
    """
    system, state, parts = passage.opening(medium, full, step, kind, ("none", seed))
    size = len(state)
    events = units.AFTER * units.WINDOW * size
    times, joined = [[] for _ in range(size)], []
    total, clock = np.zeros((size, size)), 0.0
    for _ in range(events):
        before = system.between.copy()
        elapsed, fired, state = system.event(state)
        clock += elapsed
        total += before * elapsed
        for unit in fired:
            times[unit].append(clock)
        units._note(joined, clock, elapsed, fired)
    _times, whole = units.emissions(joined, parts)
    return {
        "parts": [list(part) for part in parts],
        "whole": all(whole),
        "rhythm": [units.rhythm(found) for found in times],
        "emissions": [len(found) for found in times],
        "relations": [float(total[pair[0], pair[1]] / clock) for pair in system.pairs],
        "span": clock,
    }


def tasks(starts=STARTS):
    """The runs of the declared reading: every cell of the two grids, six starts."""
    cells = [
        task[:4]
        for task in units.tasks(units.NAMES + sparse.NAMES)
        if task[4] == units.STARTS[0]
    ]
    return [(*cell, seed) for cell in cells for seed in starts]


def _cell(task):
    try:
        return task, run(*task)
    except Exception as error:  # a run that breaks is recorded and not repeated
        return task, {"error": repr(error)}


def spread(rhythms):
    """Largest rhythm of a unit over its smallest across runs, less one."""
    table = np.asarray(rhythms, float)
    return table.max(axis=0) / table.min(axis=0) - 1.0


def organizations(rhythms, same=SAME):
    """Runs of one cell grouped by organization: equal rhythms for every unit."""
    groups = []
    for place, rhythm in enumerate(rhythms):
        for group in groups:
            first = np.asarray(rhythms[group[0]], float)
            if np.abs(np.asarray(rhythm, float) / first - 1.0).max() <= same:
                group.append(place)
                break
        else:
            groups.append([place])
    return groups


def _share(count, total, bar=MOST):
    return [int(count), int(total), bool(total and count >= bar * total)]


def regularities(results):
    """The declared regularities over ``results``, a list of task and outcome."""
    runs = [(task, outcome) for task, outcome in results if "error" not in outcome]
    read = {"runs": len(results), "broken": len(results) - len(runs)}
    cells = {}
    for task, outcome in runs:
        cells.setdefault(json.dumps(list(task[:4])), []).append(outcome)
    count = Counter()
    bounds = Counter()
    tables = {}
    several, modal, shares, largest_over, lowest = [], [], [], 0.0, math.inf
    relations_fixed = Counter()
    for key, outcomes in cells.items():
        medium, full, step, kind = json.loads(key)
        rates, _neighbors, fastest, fixed = of_cell(medium, full, step, kind)
        rhythms = np.array([outcome["rhythm"] for outcome in outcomes], float)
        moved = spread(rhythms) > SAME
        groups = organizations(rhythms)
        several.append(len(groups))
        modal.append(max(len(group) for group in groups) / len(outcomes))
        shares.append(1.0 - moved.mean())
        where = "complete" if medium in units.NAMES else "few pairs"
        for name in (where, f"kappa {full}", f"share {step}", medium):
            table = tables.setdefault(name, Counter())
            table["cells"] += 1
            table["one organization"] += len(groups) == 1
            table["units"] += len(rates)
            table["units that keep one rhythm"] += int((~moved).sum())
            table["units called fixed"] += len(fixed)
        for unit in range(len(rates)):
            called = "fixed" if unit in fixed else "free"
            count[called, "moved" if moved[unit] else "same"] += 1
        over = rhythms / fastest[None, :]
        under = rhythms / rates[None, :]
        largest_over, lowest = max(largest_over, over.max()), min(lowest, under.min())
        bounds["units and runs"] += over.size
        bounds["within the reach"] += int((over <= 1.0 + ABOVE).sum())
        bounds["not below 0.95 of the own rate"] += int((under >= 0.95).sum())
        for unit, lead in fixed.items():
            bounds["fixed units and runs"] += len(outcomes)
            near = np.abs(rhythms[:, unit] / rates[lead] - 1.0) <= ABOVE
            bounds["fixed at the rate of the leader"] += int(near.sum())
        held = np.array([outcome["relations"] for outcome in outcomes], float)
        if held.size:
            apart = held.max(axis=0) - held.min(axis=0)
            relations_fixed["pairs"] += held.shape[1]
            relations_fixed["within 0.05 of the full conductance"] += int(
                (apart <= 0.05 * full).sum()
            )
    fixed_all = count["fixed", "same"] + count["fixed", "moved"]
    moved_all = count["fixed", "moved"] + count["free", "moved"]
    free_all = count["free", "same"] + count["free", "moved"]
    read["cells"] = len(cells)
    read["cells with one organization"] = _share(
        sum(found == 1 for found in several), len(cells)
    )
    read["organizations of a cell"] = dict(sorted(Counter(several).items()))
    read["share of the starts in the most frequent organization, median"] = (
        statistics.median(modal) if modal else None
    )
    read["share of the units of a cell that keep one rhythm, median"] = (
        statistics.median(shares) if shares else None
    )
    read["M1 the reach bounds every rhythm"] = _share(
        bounds["within the reach"], bounds["units and runs"], 0.99
    )
    read["largest rhythm over the reach"] = largest_over
    read["M2 the units called fixed keep one rhythm"] = _share(
        count["fixed", "same"], fixed_all
    )
    read["M3 the units that move are called free"] = _share(
        count["free", "moved"], moved_all
    )
    read["units called free that move"] = [count["free", "moved"], free_all]
    read["units called fixed"] = [fixed_all, fixed_all + free_all]
    read["units that keep one rhythm"] = [
        count["fixed", "same"] + count["free", "same"],
        fixed_all + free_all,
    ]
    read["rhythms not below 0.95 of the own rate"] = [
        bounds["not below 0.95 of the own rate"],
        bounds["units and runs"],
    ]
    read["lowest rhythm over the own rate"] = lowest
    read["fixed units at the rate of their leader"] = [
        bounds["fixed at the rate of the leader"],
        bounds["fixed units and runs"],
    ]
    read["relations of the medium within 0.05 across the starts"] = [
        relations_fixed["within 0.05 of the full conductance"],
        relations_fixed["pairs"],
    ]
    read["by"] = {name: dict(table) for name, table in sorted(tables.items())}
    return read


def load(path):
    with open(path, encoding="utf-8") as lines:
        return [tuple(json.loads(line)) for line in lines]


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
