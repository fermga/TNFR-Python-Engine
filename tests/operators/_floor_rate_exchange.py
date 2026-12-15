"""Rates as a state of the law: the exchange of capacity with the memory.

At each emission a unit that has a pair of the medium with an emitter, and
did not emit at that instant, multiplies its rate by the registered rise of
Expansion, and the emitter divides its own by it. Units that emit together
exchange nothing. The law is otherwise that of the memory, the gate of
Mutation and the write of relations. A unit that holds its own period holds
that of a unit alone at its present rate.

The exchange has two readings. On the pairs of the medium every pair with
one emitter exchanges one step, whatever relation it holds. On the relations
the step of a pair is the share of its full conductance that it held before
the instant, so two units that hold no relation exchange nothing.

The module owns the model, the bounds that the gate and the product of the
rates give for the rhythm reached, and the declared reading of the two grids
from six starts. Exact models only: no engine code runs.
"""

import argparse
import json
import math
import statistics
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np

from tests.operators import _floor_domain_units as units
from tests.operators import _floor_medium_identity as identity
from tests.operators import _floor_stage_units as stage
from tests.operators._floor_pressure_sweep import EVENTS_RATIO, MEDIA, start, weighted
from tests.operators._floor_resonant_relation_sweep import rates_of
from tnfr.constants.canonical import VAL_SCALE_FACTOR

# The registered rise of Expansion. The emitter lowers by its reciprocal.
RISE = VAL_SCALE_FACTOR
GATE = identity.GATE
BAND = identity.BAND
SAME = identity.SAME
MOST = identity.MOST
ABOVE = identity.ABOVE
# A rhythm stands no lower than this share of the rate of its unit.
BELOW = 0.95
READINGS = ("pairs", "relations")


class RateExchangeModel(stage.StageRelationModel):
    """The law with the memory and an exchange of capacity at its emissions.

    ``exchange`` is the rise of a rate. With the ``reading`` on pairs every
    pair of the medium with one emitter exchanges one step. On relations the
    step of a pair is the share of its full conductance that it held before
    the instant.

    ``emitted`` counts the emissions of every unit, ``moved`` the steps that
    its rate has taken, and ``steps`` those of every pair. ``keeps`` marks
    the units that hold their own period: before their second emission and
    after a refusal. Their period is that of a unit alone at their present
    rate, where a period that a unit took stays until its next emission.
    """

    def __init__(self, support, *, exchange=RISE, reading="pairs", **options):
        super().__init__(support, **options)
        if reading not in READINGS:
            raise ValueError(f"unknown reading {reading!r}")
        if not exchange > 1.0:
            raise ValueError("the rise of an exchange is greater than one")
        size = len(self.nodes)
        self.intrinsic = np.array(self.intrinsic, dtype=float)
        self.exchange, self.reading = float(exchange), reading
        self.emitted = np.zeros(size, dtype=int)
        self.moved = np.zeros(size)
        self.steps = 0.0
        self.keeps = self.period == self.own

    def event(self, state):
        held, last = self.between.copy(), self.last.copy()
        elapsed, fired, after = super().event(state)
        inside = set(fired)
        self.emitted[list(fired)] += 1
        for unit in fired:
            if self.clock > last[unit]:
                kept = self.clock - last[unit]
                took = self.band is None or kept >= (1.0 - self.band) * self.own[unit]
                self.keeps[unit] = not took
        change = np.zeros(len(self.nodes))
        for left, right in self.pairs:
            if (left in inside) == (right in inside):
                continue
            share = 1.0
            if self.reading == "relations":
                share = held[left, right] / self.scale((left, right))
            if share <= 0.0:
                continue
            emitter, other = (left, right) if left in inside else (right, left)
            change[other] += share
            change[emitter] -= share
            self.steps += share
        if change.any():
            self.intrinsic = self.intrinsic * self.exchange**change
            self.moved += change
            self.own = self.turn / (self.intrinsic * self.sinks)
            self.period[self.keeps] = self.own[self.keeps]
            self._rewire()
        return elapsed, fired, after


def geometric(rates):
    """Geometric mean of ``rates``, which the exchange keeps."""
    return float(np.exp(np.mean(np.log(np.asarray(rates, float)))))


def lattice(first, second, rise=RISE):
    """Ratios that two rates can reach by exchanges with each other.

    One step multiplies one rate by the rise and divides the other by it, so
    the ratio of the two moves by the square of the rise. Returns the ratio
    of the slower to the faster nearest to one, and that ratio one step
    further from it.
    """
    step = 2.0 * math.log(rise)
    apart = abs(math.log(first / second))
    near = abs(apart - step * round(apart / step))
    return math.exp(-near), math.exp(near - step)


def least_conductance(rise=RISE):
    """Sum of relations from which the hold edge is one step of a rate wide.

    Below it the two ratios that a pair reaches nearest to one can both lie
    outside the edge at which the wave opens the slower unit.
    """
    return 1.0 / (math.exp(1.0 / rise) - 1.0) - 1.0 / (math.e - 1.0)


def band(size, full, degree):
    """Bounds of the rhythm of a medium that emits as one, over the mean.

    The mean is the geometric mean of the rates, which the exchange keeps.
    Every unit that takes the period of the set has a rate of the hold edge
    times its rhythm or more. The two tolerances are readings of the runs
    without the exchange: no unit emits below ``BELOW`` of its own rate or
    above ``1 + ABOVE`` of the fastest rate.
    """
    edge = identity.hold_edge(full, degree)
    share = (size - 1.0) / size
    return BELOW, (1.0 + ABOVE) ** (1.0 / size) * edge**-share


def pair(full, step, ratio, lag, events=4000, last=600, reading="pairs"):
    """Where a pair of the exact model ends under the exchange.

    A unit of rate one and a unit of rate ``ratio`` start with no relation,
    the slower one a share ``lag`` down its fall. Returns whether the two
    emit as one over the ``last`` events, the steps exchanged over them,
    their rhythms and their rates at the end.
    """
    graph = nx.Graph()
    graph.add_edge(0, 1)
    system = RateExchangeModel(
        weighted(graph, 0.0),
        full=full,
        step=step,
        intrinsic=np.array([1.0, ratio]),
        ratio=EVENTS_RATIO,
        record=False,
        band=GATE,
        rhythm=True,
        reading=reading,
    )
    top = units.SINK + units.SPAN
    low = units.SINK + units.SPAN ** (1.0 - lag) * (units.LEVEL**lag)
    state, clock = np.array([top, low]), 0.0
    times, joint, alone, at = [[], []], 0, 0, 0.0
    for place in range(events):
        if place == events - last:
            at = system.steps
        elapsed, fired, state = system.event(state)
        clock += elapsed
        if place >= events - last:
            for unit in fired:
                times[unit].append(clock)
            joint += len(fired) == 2
            alone += len(fired) == 1
    return {
        "as one": joint > 0 and alone == 0,
        "steps": system.steps - at,
        "rhythm": [units.rhythm(found) for found in times],
        "rates": system.intrinsic.tolist(),
    }


def model_of(medium, full, step, kind, reading="pairs", model=None):
    """The model of one cell of the grids with the exchange, and its size.

    ``model`` is the class of the model, ``RateExchangeModel`` when none is
    given. The fast model returns the same numbers.
    """
    graph = MEDIA[medium]()
    size = graph.number_of_nodes()
    system = (model or RateExchangeModel)(
        weighted(graph, 0.0),
        full=full,
        step=step,
        intrinsic=rates_of(size, tuple(kind)),
        ratio=EVENTS_RATIO,
        record=False,
        band=GATE,
        rhythm=True,
        reading=reading,
    )
    return system, size


def run(medium, full, step, kind, seed, reading="pairs", model=None):
    """One run of a cell from the start ``seed`` with the exchange.

    The run is carried through the windows of its grid to the opening of
    its stretch. Over the stretch it records the rhythm of every unit, the
    mean relation of every pair of the medium, the range of every rate and
    whether every part emits as one. ``steps`` are those of the exchange in
    each window before the stretch and then over the stretch. ``model`` is
    the class of the model, as in ``model_of``.
    """
    system, size = model_of(medium, full, step, kind, reading, model)
    first = system.intrinsic.copy()
    state, last, clock, steps = start(size, seed), [], 0.0, []
    for window in range(units.WINDOWS):
        at = system.steps
        for _ in range(units.WINDOW * size):
            elapsed, targets, state = system.event(state)
            if window == units.WINDOWS - 1:
                clock += elapsed
                units._note(last, clock, elapsed, targets)
        system.close_window()
        steps.append(system.steps - at)
    parts = units.together(last, size)
    opening = system.intrinsic.copy()
    low, high = opening.copy(), opening.copy()
    times, joined = [[] for _ in range(size)], []
    total, clock, at = np.zeros((size, size)), 0.0, system.steps
    for _ in range(units.AFTER * units.WINDOW * size):
        before = system.between.copy()
        elapsed, fired, state = system.event(state)
        clock += elapsed
        total += before * elapsed
        for unit in fired:
            times[unit].append(clock)
        units._note(joined, clock, elapsed, fired)
        np.minimum(low, system.intrinsic, out=low)
        np.maximum(high, system.intrinsic, out=high)
    steps.append(system.steps - at)
    _times, whole = units.emissions(joined, parts)
    counts = system.emitted
    kept = [
        float(
            sum(counts[other] - counts[unit] for other in system.related[unit])
            - system.moved[unit]
        )
        for unit in range(size)
    ]
    return {
        "parts": [list(part) for part in parts],
        "whole": all(whole),
        "rhythm": [units.rhythm(found) for found in times],
        "emissions": [len(found) for found in times],
        "relations": [float(total[pair[0], pair[1]] / clock) for pair in system.pairs],
        "span": clock,
        "steps": [float(count) for count in steps],
        "rates": {
            "first": first.tolist(),
            "opening": opening.tolist(),
            "low": low.tolist(),
            "high": high.tolist(),
            "last": system.intrinsic.tolist(),
        },
        "counting": float(np.abs(kept).max()) if reading == "pairs" else None,
        "refusals": int(system.refusals),
    }


def tasks(readings=READINGS):
    """The runs of the declared reading, the reading on pairs first.

    Every cell of the two grids from the six starts of the reading without
    the exchange, under each of the two readings.
    """
    return [(*task, reading) for reading in readings for task in identity.tasks()]


def _cell(task):
    try:
        return task, run(*task)
    except Exception as error:  # a run that breaks is recorded and not repeated
        return task, {"error": repr(error)}


def _fast_cell(task):
    # The fast model imports this module, so it is imported at the call.
    from tests.operators._floor_fast_model import FastRateExchangeModel

    try:
        return task, run(*task, model=FastRateExchangeModel)
    except Exception as error:  # a run that breaks is recorded and not repeated
        return task, {"error": repr(error)}


def _share(count, total, bar=MOST):
    return [int(count), int(total), bool(total and count >= bar * total)]


def regularities(results, reading="pairs", control=None):
    """The declared regularities of one reading over ``results``.

    ``control`` holds the runs of the same cells without the exchange. With
    it the cells in which every unit keeps one rhythm are set side by side.
    """
    chosen = [
        (task, outcome)
        for task, outcome in results
        if (task[5] if len(task) > 5 else "pairs") == reading
    ]
    runs = [(task, outcome) for task, outcome in chosen if "error" not in outcome]
    read = {"reading": reading, "runs": len(chosen), "broken": len(chosen) - len(runs)}
    cells = {}
    for task, outcome in runs:
        cells.setdefault(json.dumps(list(task[:4])), []).append(outcome)
    without = {}
    for task, outcome in control or ():
        if "error" not in outcome:
            without.setdefault(json.dumps(list(task[:4])), []).append(outcome)
    count, tables, across, over, extremes, counting = Counter(), {}, [], [], [], 0.0
    several, modal = [], []
    for key, outcomes in cells.items():
        medium, full, step, kind = json.loads(key)
        graph = MEDIA[medium]()
        size = graph.number_of_nodes()
        degree = max(dict(graph.degree()).values())
        low, high = band(size, full, degree)
        rhythms = np.array([outcome["rhythm"] for outcome in outcomes], float)
        mean = geometric(outcomes[0]["rates"]["first"])
        moved = identity.spread(rhythms) > SAME
        groups = identity.organizations(rhythms)
        several.append(len(groups))
        modal.append(max(len(group) for group in groups) / len(outcomes))
        common = np.median(rhythms, axis=1)
        across.append(float(common.max() / common.min() - 1.0))
        where = "complete" if medium in units.NAMES else "few pairs"
        names = (where, f"kappa {full}", f"share {step}", medium, f"rates {kind[0]}")
        for name in names:
            table = tables.setdefault(name, Counter())
            table["cells"] += 1
            table["every unit keeps one rhythm"] += not moved.any()
            table["runs"] += len(outcomes)
        count["cells"] += 1
        count["every unit keeps one rhythm"] += not moved.any()
        if key in without:
            before = np.array([outcome["rhythm"] for outcome in without[key]], float)
            kept = not (identity.spread(before) > SAME).any()
            count["cells with a control"] += 1
            count[f"control {kept}, exchange {not moved.any()}"] += 1
        for place, outcome in enumerate(outcomes):
            one = rhythms[place].max() / rhythms[place].min() - 1.0 <= SAME
            stopped = outcome["steps"][-1] == 0.0
            rates = outcome["rates"]
            count["runs"] += 1
            count["one rhythm"] += one
            count["stopped"] += stopped
            count["stopped before the last window"] += outcome["steps"][-2] == 0.0
            count["whole"] += bool(outcome["whole"])
            count["no refusal"] += outcome["refusals"] == 0
            for name in names:
                tables[name]["one rhythm"] += one
                tables[name]["stopped"] += stopped
            ratio = float(common[place] / mean)
            if stopped:
                as_one = len(outcome["parts"]) == 1 and bool(outcome["whole"])
                count["stopped and as one"] += as_one
                count["as one inside the band"] += as_one and low <= ratio <= high
            if one:
                over.append(ratio)
            last = np.asarray(rates["last"], float)
            extremes.append(float(np.max(rates["high"]) / np.min(rates["low"])))
            count["product kept"] += abs(geometric(last) / mean - 1.0) <= 1e-9
            if outcome["counting"] is not None:
                counting = max(counting, outcome["counting"])
    read["cells"] = count["cells"]
    read["N1 one rhythm in a run"] = _share(count["one rhythm"], count["runs"])
    read["N2 every unit keeps one rhythm from every start"] = _share(
        count["every unit keeps one rhythm"], count["cells"]
    )
    read["N3 a medium that emits as one stands in the band"] = _share(
        count["as one inside the band"], count["stopped and as one"], 1.0
    )
    read["N4 a run whose exchange has stopped emits as one"] = _share(
        count["stopped and as one"], count["stopped"], 1.0
    )
    read["runs whose exchange has stopped"] = [count["stopped"], count["runs"]]
    read["runs with no step in the last window before the stretch"] = [
        count["stopped before the last window"],
        count["runs"],
    ]
    read["runs whose parts emit as one"] = [count["whole"], count["runs"]]
    read["runs with no refusal"] = [count["no refusal"], count["runs"]]
    read["runs that keep the product of the rates"] = [
        count["product kept"],
        count["runs"],
    ]
    read["largest miss of the counting identity, in steps"] = counting
    read["organizations of a cell"] = dict(sorted(Counter(several).items()))
    read["cells whose most frequent organization holds five starts or more"] = [
        sum(share >= 5.0 / 6.0 - 1e-12 for share in modal),
        count["cells"],
    ]
    if over:
        read["rhythm over the mean of the rates"] = [
            min(over),
            statistics.median(over),
            max(over),
        ]
    if across:
        read["spread of the rhythm across the starts of a cell"] = [
            statistics.median(across),
            max(across),
        ]
        read["cells whose rhythm lies within 0.01 across the starts"] = [
            sum(value <= SAME for value in across),
            len(across),
        ]
    if extremes:
        read["largest rate over the smallest in the stretch"] = [
            statistics.median(extremes),
            max(extremes),
        ]
    if count["cells with a control"]:
        read["against the control"] = {
            name: count[name]
            for name in (
                "cells with a control",
                "control True, exchange True",
                "control True, exchange False",
                "control False, exchange True",
                "control False, exchange False",
            )
        }
    read["by"] = {name: dict(table) for name, table in sorted(tables.items())}
    return read


def load(path):
    with open(path, encoding="utf-8") as lines:
        return [tuple(json.loads(line)) for line in lines]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out")
    parser.add_argument("--read")
    parser.add_argument("--control")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--fast", action="store_true")
    arguments = parser.parse_args()
    if arguments.read:
        results = load(arguments.read)
        control = load(arguments.control) if arguments.control else None
        found = [
            regularities(results, "pairs", control),
            regularities(results, "relations", control),
        ]
        print(json.dumps(found, indent=1, default=lambda value: value.item()))
        return
    with (
        ProcessPoolExecutor(arguments.workers) as pool,
        open(arguments.out, "w", encoding="utf-8") as lines,
    ):
        cell = _fast_cell if arguments.fast else _cell
        for task, outcome in pool.map(cell, tasks(), chunksize=1):
            lines.write(json.dumps([task, outcome]) + "\n")
            lines.flush()


if __name__ == "__main__":
    main()
