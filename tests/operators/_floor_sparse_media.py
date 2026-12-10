"""The law of the floor rule set on media that are not complete.

On a ring or a regular medium of few pairs a unit can relate only to its
neighbors. This module owns what the law reads of such a medium: the pairs
between two parts, whether a split is equitable outward, whether every part
is joined by pairs of the medium, the terms that the boundary of a part
adds to its row, and the stepping that one domain holds, solved without a
run. It also owns the declared grid: the grid of domains on two rings and
two regular media, read without the gate of the grammar, with its reduced
law, and under that gate with Coherence after each emission.

Research evidence for the floor rule set; the set is not canonical. The
exact models run no engine code.
"""

import argparse
import functools
import json
import math
import statistics
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np

from tests.operators import _floor_domain_units as units
from tests.operators import _floor_gated_words as gate
from tests.operators import _floor_stage_units as stage
from tests.operators._floor_pressure_sweep import EVENTS_RATIO, MEDIA
from tests.operators._floor_resonant_relation_model import set_at_rest

GATE = 0.25
# The media of the declared grid: two rings, and two regular media of degree
# three, each at two sizes.
NAMES = ("ring12", "ring24", "random20", "random40")
TURN = math.log(units.SPAN / units.LEVEL)
# Nine runs in ten.
MOST = 0.9


def adjacency(graph):
    """One where two units of ``graph`` have a pair, in the order of its units."""
    return nx.to_numpy_array(graph, nodelist=sorted(graph.nodes), weight=None)


def pairs_between(parts, medium):
    """Number of pairs of ``medium`` between every two of ``parts``."""
    medium = np.asarray(medium, float)
    count = np.zeros((len(parts), len(parts)))
    for left, first in enumerate(parts):
        for right, second in enumerate(parts):
            if left != right:
                count[left, right] = medium[np.ix_(list(first), list(second))].sum()
    return count


def equitable_outward(parts, medium):
    """Whether the units of every part hold as many pairs with each other part."""
    medium = np.asarray(medium, float)
    return all(
        np.ptp(medium[np.ix_(list(first), list(second))].sum(axis=1)) == 0.0
        for first in parts
        for second in parts
        if first is not second
    )


def joined(parts, graph):
    """Whether the pairs of ``graph`` inside every part join its units."""
    return all(nx.is_connected(graph.subgraph(part)) for part in parts)


def boundary(parts, intrinsic, state, between):
    """What the row of every part holds beside that of a unit of the remesh.

    Returns, for every part, the sum of the outflows of its units less the
    outflow of the part as a unit of the remesh, computed from the two
    outflows, and the same difference by the terms of its boundary: the
    forms of its units against its content, weighted by their sink
    conductance and their relations with the outside, less the forms of the
    units outside against the contents of their parts, weighted by their
    relations with the part. Sink conductances are one.
    """
    intrinsic = np.asarray(intrinsic, float)
    state, between = np.asarray(state, float), np.asarray(between, float)
    sinks, _rate, forms, relations = units.reduce(parts, intrinsic, state, between)
    outflow = (state - units.SINK) + between.sum(axis=1) * state - between @ state
    whole = sinks * (forms - units.SINK) + relations.sum(axis=1) * forms
    whole -= relations @ forms
    direct = np.array([outflow[list(part)].sum() for part in parts]) - whole
    owner = {unit: place for place, part in enumerate(parts) for unit in part}
    terms = np.zeros(len(parts))
    for place, part in enumerate(parts):
        inside = list(part)
        outside = [unit for unit in range(len(state)) if unit not in part]
        for unit in inside:
            outward = 1.0 + between[unit, outside].sum()
            terms[place] += outward * (state[unit] - forms[place])
        for unit in outside:
            toward = between[unit, inside].sum()
            terms[place] -= toward * (state[unit] - forms[owner[unit]])
    return direct, terms


def rests_as_one(rates, medium, full, band=GATE):
    """Whether a set rests in one domain with full relations on ``medium``.

    The wave from the units at their level opens every unit, and with a
    ``band`` every unit takes the period of the set. No model runs.
    """
    rates = np.asarray(rates, float)
    period, _heights, _angles, opens = set_at_rest(
        rates, full * np.asarray(medium, float), EVENTS_RATIO
    )
    if not opens:
        return False
    return band is None or rates.min() * period >= (1.0 - band) * TURN


def largest_stepping(medium, full, band=GATE, steps=22):
    """Largest stepping of rates at which every unit of ``medium`` rests as one.

    The rates fall evenly from one, in the order of the units. Found by
    bisection with ``rests_as_one``.
    """
    size = len(medium)
    low, high = 0.0, 0.95
    for _ in range(steps):
        middle = 0.5 * (low + high)
        if rests_as_one(np.linspace(1.0, 1.0 - middle, size), medium, full, band):
            low = middle
        else:
            high = middle
    return low


def tasks():
    """The runs of the declared grid: the grid of domains on ``NAMES``."""
    return units.tasks(NAMES)


def _free(task):
    """One run without the gate of the grammar, with its reduced laws."""
    return stage._cell(task, band=GATE, rhythm=True)


def _gated(task, free):
    """One run under the gate with Coherence after each emission."""
    found, outcome = gate._cell(task, free=free, rest=True)
    if "error" not in outcome:
        graph = MEDIA[task[0]]()
        outcome["gated"]["joined"] = joined(outcome["gated"]["parts"], graph)
    return found, outcome


def _share(count, total):
    return [int(count), int(total), bool(total and count >= MOST * total)]


def regularities(free, gated=None):
    """The declared regularities over the two readings of the grid.

    ``free`` and ``gated`` list a task and its outcome. Each count comes
    with its total and with whether it reaches nine in ten.
    """
    runs = [(task, outcome) for task, outcome in free if "error" not in outcome]
    read = {"runs": len(runs), "errors": len(free) - len(runs)}
    formed = [o for _t, o in runs if any(len(part) > 1 for part in o["parts"])]
    close = [o for o in formed if o["slowest"] is not None]
    apart = [o for _t, o in runs if o.get("disparate", [0])[0]]
    scope = [o for _t, o in runs if o["scope"]]
    shaped = [(o, units.judged(o, "shaped")) for o in scope]
    shaped = [(o, found) for o, found in shaped if found is not None]
    read["N1 settles"] = _share(sum(o["refusals"][1] == 0 for _t, o in runs), len(runs))
    read["N2 close rates"] = _share(
        sum(o["slowest"] >= 1.0 - GATE - 1e-9 for o in close), len(close)
    )
    read["N3 disparate parts unrelated"] = _share(
        sum(o["disparate"][1] <= 0.01 for o in apart), len(apart)
    )
    read["N4 joined by the medium"] = [
        sum(o["joined"] for _t, o in runs),
        len(runs),
    ]
    read["N5 the shaped law gives the rhythms"] = _share(
        sum(found[0] <= units.RHYTHM for _o, found in shaped), len(shaped)
    )
    read["in scope, and with a shaped law"] = [len(scope), len(shaped)]
    read["the shaped law gives the ratios too"] = [
        sum(found[0] <= units.RHYTHM and found[1] for _o, found in shaped),
        len(shaped),
    ]
    errors = [found[0] for _o, found in shaped if math.isfinite(found[0])]
    read["median error of a rhythm"] = statistics.median(errors) if errors else None
    cells = {}
    for task, outcome in runs:
        sizes = [len(part) for part in outcome["parts"]]
        cell = cells.setdefault(f"{task[0]} {task[1]}", [0, 0, 0])
        cell[0] += 1
        cell[1] += len(sizes) == 1
        cell[2] += max(sizes) == 1
    read["N6 runs, in one part, with no part of several"] = cells
    read["N6 fails"] = sorted(
        name for name, (total, one, none) in cells.items() if total in (one, none)
    )
    read["sizes of the parts of several units"] = sorted(
        len(part) for _t, o in runs for part in o["parts"] if len(part) > 1
    )
    read["slowest unit of a part over its rhythm, least"] = {
        f"{name} {full}": min(
            (
                o["slowest"]
                for t, o in runs
                if t[0] == name and t[1] == full and o["slowest"] is not None
            ),
            default=None,
        )
        for name in NAMES
        for full in units.FULL
    }
    read["units of a part differ in their outside, most"] = max(
        (o["unequal"] for _t, o in runs), default=0.0
    )
    if gated is None:
        return read
    under = [(task, outcome) for task, outcome in gated if "error" not in outcome]
    found = [outcome["gated"] for _task, outcome in under]
    several = [o for o in found if any(len(part) > 1 for part in o["parts"])]
    read["gated runs"] = len(under)
    read["N7 no Dissonance without a handler"] = [
        sum(o["unhandled"] == 0 for o in found),
        len(found),
    ]
    read["N8 the gated law settles"] = _share(
        sum(o["refusals"][-1] == 0 for o in found), len(found)
    )
    read["N9 the same parts"] = _share(
        sum(outcome["same"] for _task, outcome in under), len(under)
    )
    read["gated: close rates"] = _share(
        sum(o["slowest"] >= 1.0 - GATE - 1e-9 for o in several if o["slowest"]),
        sum(bool(o["slowest"]) for o in several),
    )
    read["gated: disparate parts unrelated"] = _share(
        sum(o["disparate"][1] <= 0.01 for o in found if o["disparate"][0]),
        sum(bool(o["disparate"][0]) for o in found),
    )
    read["gated: joined by the medium"] = [sum(o["joined"] for o in found), len(found)]
    read["gated: breaks"] = sum(o["breaks"] for o in found)
    writes = np.array([o["writes"] for o in found])
    read["gated: relations raised, lowered, kept"] = [
        int(total) for total in writes.sum(axis=0)
    ]
    return read


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--free", help="write the reading without the gate here")
    parser.add_argument("--gated", help="write the reading under the gate here")
    parser.add_argument("--parts", help="the reading without the gate, for --gated")
    parser.add_argument("--read", nargs="+", help="read one or both readings")
    parser.add_argument("--workers", type=int, default=6)
    arguments = parser.parse_args()
    if arguments.read:
        loaded = [units.load(path) for path in arguments.read]
        print(json.dumps(regularities(*loaded), indent=1))
        return
    if arguments.free:
        cell, out = _free, arguments.free
    else:
        known = {
            json.dumps(task): outcome["parts"]
            for task, outcome in units.load(arguments.parts)
        }
        cell, out = functools.partial(_gated, free=known), arguments.gated
    with (
        ProcessPoolExecutor(arguments.workers) as pool,
        open(out, "w", encoding="utf-8") as lines,
    ):
        for task, outcome in pool.map(cell, tasks(), chunksize=1):
            lines.write(json.dumps([task, outcome]) + "\n")
            lines.flush()


if __name__ == "__main__":
    main()
