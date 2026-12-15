"""The numbers that the floor rule set receives by hand.

The law of the set reads four numbers that nothing derives: the rise of the
exchange of capacity and the quarter turn of the weight and of the gate,
which are configured values of the engine, the full conductance of a
relation and the share of a step. The sink ratio follows from the identity
of capacity and rhythm. This module owns the functions that the record
proves of each number, gathered from their owners, the three tolerances of a
rate that they set, the lag at which the forms of two units stop moving
together, the model of the law with each number as an option, and the
declared reading in which each number is moved alone.

Research evidence for the floor rule set; the set is not canonical. No engine
code runs here. ``python -m tests.operators._floor_supplied_numbers --out
runs.jsonl`` runs the declared table once, and ``--read runs.jsonl`` reads
its regularities.
"""

import argparse
import json
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np

from tests.operators import _floor_medium_identity as identity
from tests.operators import _floor_nearness as near
from tests.operators import _floor_part_units as pu
from tests.operators import _floor_rate_exchange as rates
from tests.operators._floor_fast_model import FastRateExchangeModel
from tests.operators._floor_pressure_sweep import EVENTS_RATIO, start
from tests.operators._floor_proportions import ProportionExchangeModel

RISE, QUARTER = rates.RISE, near.REACH
STEP = math.log(RISE)

# The point of the declared readings of the record that the table moves from:
# the registered rise and quarter turn, the lower of the two full
# conductances and a share of one.
BASE = {"power": 1.0, "quarter": QUARTER, "full": 0.1, "share": 1.0}
# The values that each number takes alone. The rise is moved as a power of
# the registered one, and the quarter turn of the weight and that of the gate
# together, as the set ties them.
MOVES = {
    "power": (0.25, 0.5, 2.0, 4.0),
    "full": (0.03, 0.3, 1.0),
    "quarter": (0.125, 0.2105, 0.375, 0.5),
    "share": (0.1, 0.01),
}
MEDIA = ("complete12", "complete24", "ring24", "torus36", "random20")
KINDS = pu.FEW_KINDS
STARTS = (2, 3)
# A pair: the cells and the powers of the rise at which its ends are counted,
# the start ratios of a cell and the two lags of the slower unit.
PAIR_CELLS = ((0.1, 1.0), (0.1, 0.1), (0.3, 1.0), (0.3, 0.1))
PAIR_POWERS = (0.5, 1.0, 2.0, 4.0)
PAIR_RATIOS, PAIR_LAGS = 30, (0.4, 0.8)
PAIR_EVENTS, PAIR_LAST = 4000, 600
# Shares of the runs of a criterion.
MOST = 0.9
# Rounding allowed to a rhythm that stands at the geometric mean of the rates.
EXACT = 1e-9

_GRAPHS = dict(pu.MEDIA)
_GRAPHS["complete24"] = lambda: nx.complete_graph(24)


def step(power=1.0):
    """The logarithm of the rise at a power of the registered one."""
    return power * STEP


def wave_window(relations):
    """Share of its cycle over which a wave can open a unit.

    ``relations`` is the sum of the relations of the unit with the units
    that open it. By the second statement of Proposition 48 a unit is
    opened only in the last ``ln(1 + (e - 1) S)`` of its own cycle.
    """
    return math.log1p((math.e - 1.0) * relations)


def relations_at(edge):
    """Sum of relations at which the wave holds a unit down to a ratio ``edge``."""
    return 1.0 / math.expm1(edge) - 1.0 / (math.e - 1.0)


def tolerances(power=1.0, quarter=QUARTER, relations=BASE["full"]):
    """The three shares by which a rate may fall short of a rhythm and be held.

    The exchange holds two units with no relation at one rhythm while their
    rates stand within one step, the wave holds a unit with its relations
    down to the wave edge, and the gate lets a unit take a period down to
    one less the quarter turn of its own.
    """
    return {
        "exchange": 1.0 - RISE**-power,
        "wave": 1.0 - identity.wave_edge(relations),
        "gate": quarter,
    }


def lag_alone(ratio, rise=RISE):
    """Lag of two units that take turns with no relation, first to second.

    ``ratio`` is the rate of the first after its emission over that of the
    second after its own: the seventh statement of Proposition 50.
    """
    return (ratio * rise - 1.0) / ((rise - 1.0) * (1.0 + ratio))


def apart_window(rise=RISE, quarter=QUARTER):
    """Ratios of two units that the exchange holds apart with no relation.

    Two units of a pair that take turns with no relation stand at the lag of
    ``lag_alone``. They are written no relation exactly when that lag is
    more than the quarter turn from a whole turn, which is when the ratio of
    their rates after emission lies between the two numbers returned.
    """
    low = (1.0 + quarter * (rise - 1.0)) / (1.0 + (1.0 - quarter) * (rise - 1.0))
    return low, 1.0 / low


def overlap(lag):
    """Covariance over a cycle of the forms of two equal units alone, a lag apart.

    The form of a unit alone stands above its sink by its height after an
    emission times ``exp(-t)``, with ``t`` its own time since that emission,
    at the sink ratio that the identity of capacity and rhythm fixes. The
    covariance is in units of that height squared.
    """
    mean = 1.0 - math.exp(-1.0)
    return mean * (math.exp(-lag) + math.exp(lag - 1.0)) / 2.0 - mean**2


def overlap_reach():
    """The lag at which the forms of two equal units alone stop moving together."""
    return 0.5 - math.acosh(2.0 * math.sinh(0.5))


def point_of(**moved):
    """The base point with some numbers moved."""
    point = dict(BASE)
    point.update(moved)
    return point


def units_at(graph, intrinsic, point, *, model=ProportionExchangeModel, sinks=None):
    """The law of the set on a medium, at a point of its four numbers."""
    support = graph.copy()
    nx.set_edge_attributes(support, 0.0, "weight")
    options = {
        "full": point["full"],
        "step": point["share"],
        "intrinsic": np.asarray(intrinsic, float),
        "ratio": EVENTS_RATIO,
        "record": False,
        "band": point["quarter"],
        "gate": point["quarter"],
        "rhythm": True,
        "reading": "pairs",
        "exchange": RISE ** point["power"],
    }
    if sinks is not None:
        options["sinks"] = np.asarray(sinks, float)
    return model(support, **options)


def run(name, kind, seed, point):
    """One run of a declared medium at a point, with what its last stretch shows."""
    graph = _GRAPHS[name]()
    size = graph.number_of_nodes()
    system = units_at(graph, pu.wind.rates_of(size, tuple(kind)), point)
    state = start(size, seed)
    began = np.array(system.intrinsic, dtype=float)
    for _ in range(pu.units.WINDOWS):
        for _ in range(pu.units.WINDOW * size):
            _elapsed, _fired, state = system.event(state)
        system.close_window()
    refusals = system.refusals
    instants, _held, state = pu.wind.followed(
        system, state, size, pu.units.AFTER * pu.units.WINDOW * size
    )
    found = pu.times.stretch(instants, size)
    rhythm = np.array(found["rhythm"], dtype=float)
    ordered = np.sort(rhythm)
    parts = [list(part) for part in found["parts"]]
    place = {unit: index for index, part in enumerate(parts) for unit in part}
    least = 1e-9 * point["full"]
    related = [
        (int(left), int(right))
        for left, right in system.pairs
        if system.between[left, right] > least
    ]
    mean = float(np.exp(np.log(began).mean()))
    out = {
        "kind": found["kind"],
        "parts": len(parts),
        "sizes": sorted(len(part) for part in parts),
        "rhythms": 1 + int((np.diff(ordered) > 1e-6 * ordered[:-1]).sum()),
        "rhythm over mean": float(rhythm.mean() / mean),
        "fastest over mean": float(began.max() / mean),
        "product moved": float(np.log(system.intrinsic).mean() - math.log(mean)),
        "width": found["width"],
        "slack": found["slack"],
        "refusals": int(system.refusals - refusals),
        "related pairs": len(related),
        "related pairs across parts": sum(
            1 for left, right in related if place[left] != place[right]
        ),
        "pairs": len(system.pairs),
        "state": {
            "forms": np.asarray(state, float).tolist(),
            "rates": np.asarray(system.intrinsic, float).tolist(),
            "relations": [
                float(system.between[left, right]) for left, right in system.pairs
            ],
            "since": (system.clock - np.asarray(system.last, float)).tolist(),
            "period": np.asarray(system.period, float).tolist(),
        },
    }
    if "lags" in found and len(parts) > 1:
        out["order"] = [list(part) for part in found["order"]]
        out["gaps"] = [float(gap) for gap in found["gaps"]]
    return out


def pair_ends(full, share, ratio, lag, power):
    """Whether two units on one pair end emitting as one, at a power of the rise.

    A unit of rate one and a unit of rate ``ratio`` start with no relation,
    the slower one a share ``lag`` down its fall, as in the pair of the
    chapter on the rates.
    """
    graph = nx.Graph()
    graph.add_edge(0, 1)
    system = units_at(
        graph,
        [1.0, ratio],
        {"power": power, "quarter": QUARTER, "full": full, "share": share},
        model=FastRateExchangeModel,
    )
    top = pu.units.SINK + pu.units.SPAN
    low = pu.units.SINK + pu.units.SPAN ** (1.0 - lag) * (pu.units.LEVEL**lag)
    state, clock = np.array([top, low]), 0.0
    joint = alone = 0
    times, after = [[], []], [1.0, float(ratio)]
    for place in range(PAIR_EVENTS):
        elapsed, fired, state = system.event(state)
        clock += elapsed
        for unit in fired:
            times[unit].append(clock)
            after[unit] = float(system.intrinsic[unit])
        if place >= PAIR_EVENTS - PAIR_LAST:
            joint += len(fired) == 2
            alone += len(fired) == 1
    rates_now = np.asarray(system.intrinsic, float)
    periods = [found[-1] - found[-2] for found in times]
    behind = ((times[1][-1] - times[0][-1]) / periods[0]) % 1.0
    return {
        "as one": bool(joint > 0 and alone == 0),
        "ratio at the end": float(rates_now.min() / rates_now.max()),
        "ratio after emissions": after[0] / after[1],
        "lag": float(behind),
        "periods": [float(period) for period in periods],
        "relation": float(system.between[0, 1]) / full,
    }


def pair_ratios(power, count=PAIR_RATIOS, shift=0.25):
    """Start ratios spread evenly, in logarithm, over two steps of the rise.

    Two units that exchange with each other only move the ratio of their
    rates by two steps at a time, so the ratios of one such stretch hold
    every remainder once.
    """
    width = 2.0 * step(power)
    return [math.exp(-width * (place + shift) / count) for place in range(count)]


def held_apart(found, power, quarter=QUARTER):
    """Whether a pair that ends apart is held by the exchange with no relation.

    It then holds no relation and one rhythm, at the lag of ``lag_alone``,
    with the ratio of its rates after emission inside ``apart_window``.
    """
    low, high = apart_window(RISE**power, quarter)
    ratio = found["ratio after emissions"]
    told = lag_alone(ratio, RISE**power)
    return bool(
        found["relation"] <= 1e-9
        and abs(found["periods"][0] / found["periods"][1] - 1.0) <= 1e-9
        and low < ratio < high
        and abs(found["lag"] - told) <= 1e-6
    )


def tasks(starts=STARTS):
    """The declared table: the media at the base point and at each move, then the pairs."""
    points = [dict(BASE)]
    for key, values in MOVES.items():
        points += [point_of(**{key: value}) for value in values]
    out = [
        ("medium", name, list(kind), seed, point)
        for point in points
        for name in MEDIA
        for kind in KINDS
        for seed in starts
    ]
    for full, share in PAIR_CELLS:
        for power in PAIR_POWERS:
            for ratio in pair_ratios(power):
                for lag in PAIR_LAGS:
                    out.append(("pair", full, share, ratio, lag, power))
    return out


def _cell(task):
    try:
        if task[0] == "medium":
            _kind, name, kind, seed, point = task
            return task, run(name, kind, seed, point)
        _kind, full, share, ratio, lag, power = task
        return task, pair_ends(full, share, ratio, lag, power)
    except Exception as error:  # recorded, not repeated
        return task, {"error": repr(error)}


def moved_of(point):
    """Which number a point moves from the base, and to what, or ``None``."""
    moved = [key for key in BASE if point[key] != BASE[key]]
    if not moved:
        return None
    if len(moved) > 1:
        raise ValueError("a point of the table moves one number")
    return moved[0], point[moved[0]]


def _mean_parts(rows):
    return float(np.mean([found["parts"] for found in rows])) if rows else float("nan")


def _least(values):
    values = list(values)
    return min(values) if values else float("nan")


def _most(values):
    values = list(values)
    return max(values) if values else float("nan")


def _as_one(rows):
    return sum(1 for found in rows if found["kind"] == "one")


def regularities(results):
    """The declared reading of the table."""
    media = [(task, found) for task, found in results if task[0] == "medium"]
    pairs = [(task, found) for task, found in results if task[0] == "pair"]
    failed = [task for task, found in results if "error" in found]
    cells = {}
    for task, found in media:
        if "error" in found:
            continue
        cells.setdefault(moved_of(task[4]), []).append((task, found))
    base = [found for _task, found in cells.get(None, [])]

    def rows(key, value):
        return [found for _task, found in cells.get((key, value), [])]

    out = {"runs": len(results), "failed": len(failed)}
    table = {}
    for moved, items in cells.items():
        found = [row for _task, row in items]
        label = "base" if moved is None else f"{moved[0]} {moved[1]}"
        kinds = Counter(row["kind"] for row in found)
        table[label] = {
            "runs": len(found),
            "one": kinds.get("one", 0),
            "settled": kinds.get("settled", 0),
            "moving": kinds.get("moving", 0),
            "mean parts": _mean_parts(found),
            "most parts": _most(row["parts"] for row in found),
            "several rhythms": sum(1 for row in found if row["rhythms"] > 1),
        }
    out["cells"] = table

    fine = [rows("power", value) for value in (0.25, 0.5)]
    coarse = [rows("power", value) for value in (2.0, 4.0)]
    out["N1 the step orders the cut"] = {
        "as one, finer and coarser": [
            [_as_one(found) for found in fine],
            [_as_one(found) for found in coarse],
        ],
        "mean parts, finer, base and coarser": [
            [_mean_parts(found) for found in fine],
            _mean_parts(base),
            [_mean_parts(found) for found in coarse],
        ],
        "holds": bool(
            _most(_mean_parts(found) for found in fine) < _mean_parts(base)
            and _mean_parts(base) < _least(_mean_parts(found) for found in coarse)
            and _least(_as_one(found) for found in fine)
            > _most(_as_one(found) for found in coarse)
        ),
    }
    weak, strong = rows("full", 0.03), rows("full", 0.3)
    out["N2 the conductance orders the cut"] = {
        "mean parts at 0.03, 0.1, 0.3 and 1": [
            _mean_parts(weak),
            _mean_parts(base),
            _mean_parts(strong),
            _mean_parts(rows("full", 1.0)),
        ],
        "as one at 0.03, 0.1, 0.3 and 1": [
            _as_one(weak),
            _as_one(base),
            _as_one(strong),
            _as_one(rows("full", 1.0)),
        ],
        "holds": bool(
            _mean_parts(weak) > _mean_parts(base) > _mean_parts(strong)
            and _as_one(weak) <= _as_one(base) <= _as_one(strong)
        ),
    }
    short = [rows("quarter", value) for value in (0.125, 0.2105)]
    long = [rows("quarter", value) for value in (0.375, 0.5)]
    out["N3 the reach orders the cut"] = {
        "mean parts, shorter, base and longer": [
            [_mean_parts(found) for found in short],
            _mean_parts(base),
            [_mean_parts(found) for found in long],
        ],
        "as one, shorter, base and longer": [
            [_as_one(found) for found in short],
            _as_one(base),
            [_as_one(found) for found in long],
        ],
        "holds": bool(
            _least(_mean_parts(found) for found in short)
            > _most(_mean_parts(found) for found in long)
            and _most(_as_one(found) for found in short)
            <= _least(_as_one(found) for found in long)
        ),
    }
    same = total = 0
    by_start = {
        (task[1], tuple(task[2]), task[3]): found for task, found in cells.get(None, [])
    }
    for value in MOVES["share"]:
        for task, found in cells.get(("share", value), []):
            beside = by_start.get((task[1], tuple(task[2]), task[3]))
            if beside is None:
                continue
            total += 1
            same += (found["kind"] == "one") == (beside["kind"] == "one")
    out["N4 the share does not decide whether a medium is one"] = {
        "runs with the answer of the base": [same, total],
        "mean parts at 1, 0.1 and 0.01": [
            _mean_parts(base),
            _mean_parts(rows("share", 0.1)),
            _mean_parts(rows("share", 0.01)),
        ],
        "holds": bool(total and same >= MOST * total),
    }
    rested = [
        found
        for items in cells.values()
        for _task, found in items
        if found["kind"] != "moving"
    ]
    above = sum(1 for found in rested if found["rhythm over mean"] >= 1.0 - EXACT)
    one = sum(1 for found in rested if found["rhythms"] == 1)
    out["N5 one rhythm, at the mean of the rates or above"] = {
        "runs that rest": len(rested),
        "with one rhythm": one,
        "with a rhythm at the mean or above": above,
        "largest rhythm over the mean": _most(
            found["rhythm over mean"] for found in rested
        ),
        "holds": bool(rested and one == len(rested) and above == len(rested)),
    }
    shares, apart = {}, {}
    for task, found in pairs:
        if "error" in found:
            continue
        key = (task[1], task[2], task[5])
        entry = shares.setdefault(key, [0, 0])
        entry[0] += bool(found["as one"])
        entry[1] += 1
        if not found["as one"]:
            held = apart.setdefault(task[5], [0, 0])
            held[0] += held_apart(found, task[5])
            held[1] += 1
    read, falls, fine = {}, bool(shares), bool(shares)
    for full, share in PAIR_CELLS:
        row = [
            shares[(full, share, power)][0] / shares[(full, share, power)][1]
            for power in PAIR_POWERS
            if (full, share, power) in shares
        ]
        read[f"{full}, {share}"] = row
        falls = (
            falls
            and len(row) == len(PAIR_POWERS)
            and all(later <= earlier + 1e-12 for earlier, later in zip(row, row[1:]))
        )
        fine = fine and bool(row) and row[0] == 1.0
    out["N6 a coarser step leaves fewer pairs as one"] = {
        "share of the pairs that end as one, at each power": read,
        "every pair as one at half the step": bool(fine),
        "holds": bool(falls and fine),
    }
    registered = apart.get(1.0, [0, 0])
    out["N7 a pair that stays apart is held by the exchange"] = {
        "pairs apart and held with no relation, at each power": {
            str(power): apart.get(power, [0, 0]) for power in PAIR_POWERS
        },
        "holds": bool(registered[1] and registered[0] >= MOST * registered[1]),
    }
    return out


def load(path):
    with open(path) as handle:
        return [tuple(json.loads(line)) for line in handle]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out")
    parser.add_argument("--read")
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--starts", type=int, nargs="*", default=list(STARTS))
    options = parser.parse_args()
    if options.out:
        jobs = tasks(tuple(options.starts))
        # The longest runs first, so that the pool ends on short ones.
        slow = {
            "torus36": 0,
            "complete24": 1,
            "ring24": 2,
            "random20": 3,
            "complete12": 4,
        }
        jobs.sort(key=lambda task: slow[task[1]] if task[0] == "medium" else len(slow))
        with ProcessPoolExecutor(max_workers=options.workers) as pool:
            with open(options.out, "w") as handle:
                for task, found in pool.map(_cell, jobs, chunksize=1):
                    handle.write(json.dumps([task, found]) + "\n")
                    handle.flush()
    if options.read:
        print(json.dumps(regularities(load(options.read)), indent=2))


if __name__ == "__main__":
    main()
