"""The nearness that the law writes on a medium in which every pair can relate.

The write gives a relation the weight of two numbers of its units, the
distance of their stages on a circle and the ratio of their periods. In a
settled medium in which every pair can relate, two units are then related
exactly when their lags stand less than the reach of the weight apart on
the circle of the period. The graph of such relations is that of closeness
on one circle, and the steps between two units along it are bounded by the
reach alone, whatever the number of units.

The module owns the graph of closeness on a circle, the steps between units
along a graph of relations with its pieces, the bounds on those steps, the
complete medium under a stated law and reach, the reading of its relations
at the end of a run, and the declared reading. Exact models only: no engine
code runs.

``python -m tests.operators._floor_nearness --out runs.jsonl`` makes the
declared reading once. ``--read runs.jsonl`` prints its regularities.
"""

import argparse
import json
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, shortest_path

from tests.operators import _floor_domain_units as units
from tests.operators import _floor_turn_currents as currents
from tests.operators import _floor_unit_times as times
from tests.operators._floor_fast_model import FastRateExchangeModel
from tests.operators._floor_pressure_sweep import EVENTS_RATIO, start, weighted
from tests.operators._floor_resonant_relation_sweep import rates_of

# The reach of the weight of the write, in turns: the registered quarter.
REACH = 0.25
# The band of the gate of a period, as in the earlier readings.
BAND = currents.GATE
# A pair holds a relation above this share of the full conductance.
HELD = 1e-6
# The declared grid.
SIZES = (12, 24, 48)
LARGE = ((72, (8, 9)), (96, (8, 9)))
FULL = (0.1, 0.3)
SHARES = (1.0, 0.1)
KINDS = (("step", 0.3), ("draw", 0.15, 73), ("draw", 0.3, 72))
SEEDS = (8, 9)
NARROW = 0.125
# Windows of a run and instants of emission of a window for each unit, for
# the runs that are carried toward rest and for the short runs of the large
# media.
LONG, SHORT = (8, 100), (2, 50)


def apart(first, second):
    """Distance of two lags on the circle of the period, in turns."""
    gap = np.abs(np.asarray(first, float) - np.asarray(second, float)) % 1.0
    return np.minimum(gap, 1.0 - gap)


def closeness(lags, reach=REACH):
    """Which units stand less than ``reach`` apart on the circle of their lags.

    Returns a square array that is true for two units that are related, and
    false on its diagonal.
    """
    lags = np.asarray(lags, float)
    near = apart(lags[:, None], lags[None, :]) < reach
    np.fill_diagonal(near, False)
    return near


def steps(near):
    """Steps between every two units along the pairs of ``near``.

    The count of the fewest related pairs from one unit to another, and
    infinity between two units of two pieces.
    """
    return shortest_path(csr_matrix(np.asarray(near, bool)), unweighted=True)


def pieces(near):
    """The pieces of a graph of relations: for each unit, the number of its piece."""
    count, labels = connected_components(csr_matrix(np.asarray(near, bool)), False)
    return count, labels


def bound(reach=REACH):
    """The most steps between two units of one piece of a circle of lags.

    They are fewer than ``2 / reach - 1``.
    """
    return math.ceil(2.0 / reach - 1.0) - 1


def bound_around(reach=REACH):
    """The most steps in a piece that goes around the circle.

    They are fewer than ``1 / reach + 1``.
    """
    return math.ceil(1.0 / reach + 1.0) - 1


def around(lags, reach=REACH):
    """Whether lags leave no stretch of the circle of the reach or more empty."""
    points = np.sort(np.asarray(lags, float) % 1.0)
    if points.size < 2:
        return False
    gaps = np.diff(np.concatenate([points, [points[0] + 1.0]]))
    return bool((gaps < reach).all())


def shape(near):
    """What a graph of relations holds of nearness.

    Returns its pieces, the units of the largest, the most steps between two
    units of one piece, their mean over the couples of units of one piece,
    and the share of those couples within each count of steps, from one on.
    A graph with no couple in one piece gives no steps.
    """
    near = np.asarray(near, bool)
    count, labels = pieces(near)
    found = steps(near)
    joined = np.isfinite(found) & ~np.eye(len(near), dtype=bool)
    sizes = Counter(labels.tolist())
    read = {
        "pieces": int(count),
        "largest": int(max(sizes.values())),
        "most": 0,
        "mean": None,
        "within": [],
    }
    if joined.any():
        values = found[joined]
        most = int(values.max())
        read["most"] = most
        read["mean"] = float(values.mean())
        read["within"] = [
            float((values <= reached).mean()) for reached in range(1, most + 1)
        ]
    return read


def model(size, full, share, kind, law, reach=REACH):
    """A complete medium of ``size`` units under a stated law and reach.

    ``law`` is ``pairs`` for the exchange of capacity on the pairs of the
    medium, and ``supplied`` for rates that no rule moves.
    """
    graph = nx.complete_graph(size)
    options = {
        "full": full,
        "step": share,
        "intrinsic": rates_of(size, tuple(kind)),
        "ratio": EVENTS_RATIO,
        "record": False,
        "band": BAND,
        "rhythm": True,
        "gate": reach,
    }
    if law == "supplied":
        return currents.CountedStageModel(weighted(graph, 0.0), **options)
    return FastRateExchangeModel(weighted(graph, 0.0), reading=law, **options)


def held(system, floor=HELD):
    """The pairs of a model that hold a relation, as a square array."""
    near = np.asarray(system.between, float) > floor * system.full
    np.fill_diagonal(near, False)
    return near


def resonating(pairs, size):
    """The pairs that resonated at every reading of a window, as a square array."""
    near = np.zeros((size, size), dtype=bool)
    for left, right in pairs:
        near[left, right] = near[right, left] = True
    return near


def run(size, full, share, kind, law, reach, seed, windows, window):
    """One run of a complete medium, read in the relations that it ends with.

    The run takes ``windows`` windows of ``window`` instants of emission
    for each unit. Returns the kind of its last half window, its parts and
    its rhythms, the shape of the graph of the relations that it holds and
    of the pairs that resonated through the last window, and its refusals.
    A settled run also gives its lags, the pairs on which a held relation
    and the closeness of the lags disagree, and whether its lags go around
    the circle.
    """
    system = model(size, full, share, kind, law, reach)
    state = start(size, seed)
    instants, clock, resonant = [], 0.0, ()
    for _ in range(windows):
        del instants[:]
        for _ in range(window * size):
            elapsed, fired, state = system.event(state)
            clock += elapsed
            units._note(instants, clock, elapsed, fired)
        resonant, _moved = system.close_window()
    found = times.stretch(instants[len(instants) // 2 :], size)
    near = held(system)
    rhythm = np.asarray(found["rhythm"], float)
    read = {
        "kind": found["kind"],
        "parts": len(found["parts"]),
        "rhythms": int(len(set(np.round(rhythm / rhythm.max(), 3).tolist()))),
        "held": shape(near),
        "resonant": shape(resonating(resonant, size)),
        "refusals": int(system.refusals),
    }
    if found["kind"] in ("settled", "one"):
        lags = np.asarray(found.get("lags", np.zeros(size)), float)
        circle = closeness(lags, reach)
        read["lags"] = lags.tolist()
        read["differ"] = int((circle != near).sum() // 2)
        read["around"] = around(lags, reach)
    return read


def tasks():
    """The declared reading, in four parts.

    Complete media of the sizes of ``SIZES`` under the exchange on the
    pairs at the registered reach, carried toward rest. The large media of
    ``LARGE`` under the same law, in short runs. The sizes of ``SIZES``
    with supplied rates. And those sizes under the exchange at the narrow
    reach.
    """
    found = []
    for size in SIZES:
        for full in FULL:
            for share in SHARES:
                for kind in KINDS:
                    for seed in SEEDS:
                        found.append(
                            [
                                "rest",
                                size,
                                full,
                                share,
                                kind,
                                "pairs",
                                REACH,
                                seed,
                                *LONG,
                            ]
                        )
    for size, seeds in LARGE:
        for full in FULL:
            for kind in (KINDS[0], KINDS[2]):
                for seed in seeds:
                    found.append(
                        ["large", size, full, 1.0, kind, "pairs", REACH, seed, *SHORT]
                    )
    for size in SIZES:
        for full in FULL:
            for kind in KINDS:
                for seed in SEEDS:
                    found.append(
                        [
                            "supplied",
                            size,
                            full,
                            1.0,
                            kind,
                            "supplied",
                            REACH,
                            seed,
                            *LONG,
                        ]
                    )
                    found.append(
                        ["narrow", size, full, 1.0, kind, "pairs", NARROW, seed, *LONG]
                    )
    return found


def _cell(task):
    try:
        return task, run(*task[1:])
    except Exception as error:  # a case that breaks is recorded and not repeated
        return task, {"error": repr(error)}


def criteria(results):
    """The declared regularities over the results of the reading.

    Each gives the cases that agree, the cases read and whether it holds,
    or nothing where no case is read.
    """
    done = [(task, read) for task, read in results if "error" not in read]
    settled = [(task, read) for task, read in done if "differ" in read]
    supplied = [read for task, read in done if task[0] == "supplied"]
    large = [read for task, read in done if task[0] == "large"]
    counts = {
        "D1 at rest two units are related when their lags stand within the reach": (
            sum(read["differ"] == 0 for _task, read in settled),
            len(settled),
            1.0,
        ),
        "D2 no two units of a piece stand further apart than the bound of the reach": (
            sum(
                max(read["held"]["most"], read["resonant"]["most"]) <= bound(task[6])
                for task, read in done
            ),
            len(done),
            1.0,
        ),
        "D3 with supplied rates, in nine runs in ten every piece is within one step": (
            sum(
                max(read["held"]["most"], read["resonant"]["most"]) <= 1
                for read in supplied
            ),
            len(supplied),
            0.9,
        ),
        "D4 in the large media no two units of a piece stand beyond the bound": (
            sum(
                max(read["held"]["most"], read["resonant"]["most"]) <= bound(REACH)
                for read in large
            ),
            len(large),
            1.0,
        ),
    }
    return {
        name: [agree, cases, (agree >= bar * cases) if cases else None]
        for name, (agree, cases, bar) in counts.items()
    }


def regularities(results):
    """The declared regularities of the nearness, with what is recorded."""
    done = [(task, read) for task, read in results if "error" not in read]
    found = {"cases": len(results), "broken": len(results) - len(done)}
    found.update(criteria(results))
    table = {}
    for task, read in done:
        part, size = task[0], task[1]
        row = table.setdefault(f"{part}, {size} units", Counter())
        row["runs"] += 1
        row[f"kind {read['kind']}"] += 1
        row["parts"] += read["parts"]
        row["several rhythms"] += read["rhythms"] > 1
        row["runs with refusals"] += read["refusals"] > 0
        for name in ("held", "resonant"):
            row[f"{name}: pieces"] += read[name]["pieces"]
            row[f"{name}: most steps {read[name]['most']}"] += 1
            within = read[name]["within"]
            if within:
                row[f"{name}: runs with steps"] += 1
                row[f"{name}: couples within one step, in thousandths"] += round(
                    1000 * within[0]
                )
                row[f"{name}: mean steps, in thousandths"] += round(
                    1000 * read[name]["mean"]
                )
        if "around" in read:
            row["settled: lags that go around the circle"] += read["around"]
            row["settled: pairs that disagree"] += read["differ"]
    found["by part and size"] = {
        name: dict(sorted(row.items())) for name, row in table.items()
    }
    most = {}
    for task, read in done:
        key = f"{task[0]}, reach {task[6]}"
        most[key] = max(
            most.get(key, 0), read["held"]["most"], read["resonant"]["most"]
        )
    found["the most steps found, by part and reach"] = most
    found["the bounds of the reaches"] = {
        str(reach): [bound(reach), bound_around(reach)] for reach in (REACH, NARROW)
    }
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out")
    parser.add_argument("--read")
    parser.add_argument("--workers", type=int, default=6)
    arguments = parser.parse_args()
    if arguments.read:
        found = regularities(times.load(arguments.read))
        print(json.dumps(found, indent=1, default=lambda value: value.item()))
        return
    jobs = sorted(tasks(), key=lambda task: -task[1])
    with (
        ProcessPoolExecutor(arguments.workers) as pool,
        open(arguments.out, "w", encoding="utf-8") as rows,
    ):
        for task, read in pool.map(_cell, jobs, chunksize=1):
            rows.write(json.dumps([task, read]) + "\n")
            rows.flush()


if __name__ == "__main__":
    main()
