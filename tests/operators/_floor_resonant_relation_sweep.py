"""The declared sweep of relations that follow resonance.

The chapter declares what an organization is under the rule, a grid of
media, rates, starts and perturbations, and a criterion for each
regularity, before any run. This module owns that grid, the function of a
run and the reading of the regularities. Every run uses the exact model: no
engine code runs.

``python -m tests.operators._floor_resonant_relation_sweep --out runs.jsonl``
runs the whole grid once. ``--read runs.jsonl`` prints the regularities
from a file of runs. The tests run a part of the grid.
"""

import argparse
import copy
import json
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np

from tests.operators import _floor_emission_model as model
from tests.operators._floor_pressure_sweep import (
    EVENTS_RATIO,
    MEDIA,
    rates,
    start,
    weighted,
)
from tests.operators._floor_resonant_relation_model import ResonantRelationModel

NAMES = ("complete12", "complete24", "ring12", "random20")
FULL = (0.1, 0.3)
STEPS = (1.0, 0.3, 0.1)
STEPPING = (0.0, 0.1, 0.3, 0.6)
SPREADS = (0.05, 0.15, 0.3)
DRAWS = (72, 73)
KINDS = tuple(("step", fall) for fall in STEPPING) + tuple(
    ("draw", spread, draw) for spread in SPREADS for draw in DRAWS
)
STARTS = (("none", 0), ("none", 1), ("none", 2), ("full", 0))
# Events per unit in a window, windows in a run and after a perturbation.
WINDOW, WINDOWS, AFTER = 100, 6, 3
PERTURBATIONS = ("kick", "loss", "foreign")
KICK = 0.4
STEADY = 1e-6
QUARTER = 0.25


def rates_of(size, kind):
    """Rates of a set: stepping down by ``kind[1]`` in all, or drawn."""
    if kind[0] == "step":
        return np.linspace(1.0, 1.0 - kind[1], size)
    return rates(size, kind[1], kind[2])


def domains(pairs, size):
    """Connected parts of the resonant pairs with more than one unit."""
    graph = nx.Graph()
    graph.add_nodes_from(range(size))
    graph.add_edges_from(pairs)
    return sorted(
        sorted(part) for part in nx.connected_components(graph) if len(part) > 1
    )


def bands(parts, intrinsic):
    """Whether no unit outside a domain has a rate between two of its rates."""
    for part in parts:
        low = min(intrinsic[unit] for unit in part)
        high = max(intrinsic[unit] for unit in part)
        for unit, rate in enumerate(intrinsic):
            if unit not in part and low < rate < high:
                return False
    return True


def places(parts, intrinsic):
    """The domains as places in the order of rates, the fastest first."""
    order = sorted(range(len(intrinsic)), key=lambda unit: (-intrinsic[unit], unit))
    place = {unit: rank for rank, unit in enumerate(order)}
    return sorted(sorted(place[unit] for unit in part) for part in parts)


def _stretch(system, state, count):
    """Run ``count`` windows; return the state and the reading of each."""
    size, readings = len(system.nodes), []
    for _ in range(count):
        clock, emitted = 0.0, []
        for _ in range(WINDOW * size):
            elapsed, targets, state = system.event(state)
            clock += elapsed
            emitted.append(targets)
        pairs, moved = system.close_window()
        readings.append((pairs, moved, emitted, clock))
    return state, readings


def _outcome(system, state, before, last, intrinsic):
    """The organization of the last window and what the regularities read."""
    size = len(system.nodes)
    pairs, moved, emitted, clock = last
    parts = domains(pairs, size)
    label = {unit: place for place, part in enumerate(parts) for unit in part}
    turns = system.angles(state)

    def gap(left, right):
        return float(abs((turns[left] - turns[right] + 0.5) % 1.0 - 0.5))

    between = [
        gap(left, right)
        for left, right in system.pairs
        if label.get(left, -1 - left) != label.get(right, -1 - right)
    ]
    inside = [float(system.between[pair]) / system.full for pair in pairs]
    fastest = [max(float(intrinsic[unit]) for unit in part) for part in parts]
    return {
        "viable": sorted(before[0]) == sorted(pairs),
        "steady": bool(moved < STEADY * system.full),
        "moved": moved / system.full,
        "pairs": [list(pair) for pair in pairs],
        "domains": parts,
        "as_one": [
            all(set(part) <= set(units) for units in emitted if set(units) & set(part))
            for part in parts
        ],
        "counts": [sum(unit in units for units in emitted) for unit in range(size)],
        "elapsed": clock,
        "apart": min(between) if between else None,
        "inside": [min(inside), max(inside)] if inside else None,
        "slowdown": [
            1.0 - min(float(intrinsic[unit]) for unit in part) / fastest[place]
            for place, part in enumerate(parts)
        ],
        "widest": (
            max(
                abs(float(intrinsic[left] - intrinsic[right])) / fastest[label[left]]
                for left, right in pairs
            )
            if pairs
            else None
        ),
    }


def perturbed_unit(parts, intrinsic):
    """The slowest unit of the largest domain; ties go to the first unit."""
    largest = max(parts, key=lambda part: (len(part), -part[0]))
    return min(largest, key=lambda unit: (float(intrinsic[unit]), unit))


def _perturbed(system, state, last, name, intrinsic):
    """Apply one perturbation to the end of a run and read what follows."""
    size = len(system.nodes)
    other, form = copy.deepcopy(system), np.array(state, dtype=float)
    unit = perturbed_unit(domains(last[0], size), intrinsic)
    if name == "kick":
        form[unit] += KICK * model.BOOST
    elif name == "loss":
        other.between[unit, :] = other.between[:, unit] = 0.0
        other._rewire()
    else:
        resonant = set(last[0])
        foreign = [pair for pair in other.pairs if pair not in resonant]
        if not foreign:
            return None
        for pair in foreign:
            other.between[pair] = other.between[pair[::-1]] = other.full
        other._rewire()
    other.close_window()
    form, readings = _stretch(other, form, AFTER)
    after = _outcome(other, form, readings[-2], readings[-1], intrinsic)
    return {
        "unit": unit,
        "returns": sorted(readings[-1][0]) == sorted(last[0]),
        "viable": after["viable"],
        "domains": after["domains"],
    }


def run(medium, full, step, kind, begin, perturb=True):
    """One run of the grid, with its perturbed runs where they are declared."""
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
    state, readings = _stretch(system, start(size, seed), WINDOWS)
    outcome = _outcome(system, state, readings[-2], readings[-1], intrinsic)
    declared = relation == "none" and seed == 0
    if perturb and declared and outcome["viable"] and outcome["domains"]:
        outcome["perturbed"] = {
            name: _perturbed(system, state, readings[-1], name, intrinsic)
            for name in PERTURBATIONS
        }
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


def _key(arguments):
    medium, full, step, kind, begin = arguments
    return medium, full, step, tuple(kind), tuple(begin)


def regularities(results):
    """Read the declared regularities from ``results``.

    ``results`` holds pairs of the arguments of a run and its outcome.
    Returns counts for each regularity, by medium where it is declared so.
    """
    runs = {_key(arguments): outcome for arguments, outcome in results}
    broken = [key for key, outcome in runs.items() if "error" in outcome]
    runs = {key: outcome for key, outcome in runs.items() if "error" not in outcome}
    sizes = {name: MEDIA[name]().number_of_nodes() for name in NAMES}
    equal = ("step", 0.0)
    report = {"runs": len(runs), "broken": len(broken)}

    formed = {}
    for (medium, full, step, kind, begin), outcome in runs.items():
        if begin[0] == "none":
            formed.setdefault((medium, full, step, kind), []).append(outcome)
    whole = {cell: found for cell, found in formed.items() if len(found) == 3}
    without = [outcome for found in formed.values() for outcome in found]
    report["F"] = {
        "cells": len(whole),
        "held": sum(all(o["viable"] for o in found) for found in whole.values()),
        "runs": len(without),
        "viable": sum(o["viable"] for o in without),
        "steady": sum(o["steady"] for o in without),
        "as_one": sum(all(o["as_one"]) for o in without),
        "with_a_domain": sum(bool(o["domains"]) for o in without),
    }

    report["G"] = {}
    for medium in NAMES:
        unequal = [
            outcome
            for (name, _f, _s, kind, _b), outcome in runs.items()
            if name == medium and kind != equal
        ]
        everything = [o["domains"] == [list(range(sizes[medium]))] for o in unequal]
        nothing = [not o["domains"] for o in unequal]
        report["G"][medium] = {
            "runs": len(unequal),
            "one_domain_of_all": sum(everything),
            "no_domain": sum(nothing),
            "fails_by_everything": bool(unequal) and all(everything),
            "fails_by_nothing": bool(unequal) and all(nothing),
        }

    banded = [
        bands(outcome["domains"], rates_of(sizes[medium], kind))
        for (medium, _f, _s, kind, _b), outcome in runs.items()
        if medium.startswith("complete") and kind != equal and outcome["viable"]
    ]
    report["H1"] = {"runs": len(banded), "held": sum(banded)}

    by_rates, by_share = {}, {}
    for (medium, full, step, kind, begin), outcome in runs.items():
        by_rates.setdefault((medium, full, step, kind), {})[begin] = outcome
        by_share.setdefault((medium, full, kind, begin), {})[step] = outcome
    unequal_cells = {
        cell: found
        for cell, found in by_rates.items()
        if cell[3] != equal and len(found) == len(STARTS)
    }
    report["H2"] = {
        "cells": len(unequal_cells),
        "held": sum(
            len({json.dumps(o["domains"]) for o in found.values()}) == 1
            for found in unequal_cells.values()
        ),
        "held_without_relations": sum(
            len(
                {
                    json.dumps(o["domains"])
                    for begin, o in found.items()
                    if begin[0] == "none"
                }
            )
            == 1
            for found in unequal_cells.values()
        ),
    }
    shares = {
        cell: found for cell, found in by_share.items() if len(found) == len(STEPS)
    }
    same = {
        cell: len({json.dumps(o["domains"]) for o in found.values()}) == 1
        for cell, found in shares.items()
    }
    report["H3"] = {
        "cells": len(same),
        "held": sum(same.values()),
        "equal_cells": sum(cell[2] == equal for cell in same),
        "equal_held": sum(held for cell, held in same.items() if cell[2] == equal),
    }

    close = [
        outcome["widest"]
        for (_m, _f, _s, kind, _b), outcome in runs.items()
        if kind != equal and outcome["viable"] and outcome["pairs"]
    ]
    report["H4"] = {
        "runs": len(close),
        "held": sum(value < QUARTER for value in close),
        "widest": max(close) if close else None,
    }

    report["I"] = {}
    for name in PERTURBATIONS:
        found = [
            outcome["perturbed"][name]
            for outcome in runs.values()
            if outcome.get("perturbed") and outcome["perturbed"][name] is not None
        ]
        report["I"][name] = {
            "runs": len(found),
            "returned": sum(o["returns"] for o in found),
            "others_viable": sum(o["viable"] for o in found if not o["returns"]),
        }

    report["third"] = {}
    for medium in NAMES:
        cells = {}
        for (name, full, step, kind, begin), outcome in runs.items():
            if name == medium and kind != equal and begin == ("none", 0):
                found = places(outcome["domains"], rates_of(sizes[medium], kind))
                cells.setdefault((full, step), set()).add(json.dumps(found))
        report["third"][medium] = bool(cells) and all(
            len(found) == 1 for found in cells.values()
        )
    return report


def load(path):
    """The runs written to ``path``, one to a line."""
    with open(path, encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out")
    parser.add_argument("--read")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--media", nargs="*", default=NAMES)
    options = parser.parse_args()
    if options.read:
        print(json.dumps(regularities(load(options.read)), indent=1))
        return
    cells = tasks(tuple(options.media))
    with open(options.out, "w", encoding="utf-8") as sink:
        with ProcessPoolExecutor(options.jobs) as pool:
            for task, outcome in pool.map(_cell, cells, chunksize=1):
                print(json.dumps([list(task), outcome]), file=sink, flush=True)
    print(len(cells), "runs written to", options.out)


if __name__ == "__main__":
    main()
