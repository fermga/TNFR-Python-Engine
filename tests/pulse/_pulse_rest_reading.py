"""The coherence and the words of media at rest: the runs of a declared reading.

Two open points of the refounded canon are read on one grid of runs of the
set as it stands, on the exact kernel of the engine and with its readers:

* whether the cut of a medium is where its coherence falls, the coherence
  being the share of its full relations that the medium holds
  (``theory/PULSE_FOUNDATIONS.md``, Proposition P4);
* what the registered grammar says of the words of a run with its
  occurrences named (Proposition P5 of the same chapter).

A run takes one of five media, one of two kinds of rates, a start, a full
conductance and a share of a step. It flows for the time of ``FORMATION``
windows and is then read over ``READ`` more. A window is a time of
``WINDOW``, about a hundred emissions of a unit, whose rate is close to one.

The stretch read has one of three kinds. It is *one* when every unit shares
every emission. It is *settled* when its parts, the sets of units that share
every emission, emit in turn: the emitters of its instants repeat with the
number of the parts, each part once in a cycle, and every interval between
two emissions of a unit is its mean within ``WIDTH``. It is *moving*
otherwise. A medium *rests* in the first two.

Two cuts are read from the relations alone and set beside the parts. The
first joins the two units of a pair that holds more than ``HALF`` of its
full conductance, and the second those of a pair that holds it whole,
within ``JOINED``. The words of a run are read from its start to its end,
in one history for every unit, and counted apart for the formation and for
the stretch read.

The criteria are those of ``theory/PULSE_REST.md``, which declares them
before the reserved starts are run. ``PILOT`` are the starts on which the
instrument was tried and ``RESERVED`` those of the reading.

``python -m tests.pulse._pulse_rest_reading --out runs.jsonl`` runs the
reserved grid once. ``--starts pilot`` runs the pilot starts, and ``--read
runs.jsonl`` prints the regularities of a file of runs.
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np

import tnfr.pulse as pulse
from tnfr.pulse import language, readers
from tnfr.pulse.kernel import PulseKernel

MEDIA = {
    "complete12": lambda: nx.complete_graph(12),
    "complete24": lambda: nx.complete_graph(24),
    "ring24": lambda: nx.cycle_graph(24),
    "torus36": lambda: nx.convert_node_labels_to_integers(
        nx.grid_2d_graph(6, 6, periodic=True), ordering="sorted"
    ),
    "random20": lambda: nx.random_regular_graph(3, 20, seed=5),
}
# Rates that step down by three tenths over the units, and rates drawn
# within fifteen hundredths of one.
KINDS = (("step", 0.3), ("draw", 0.15, 72))
FULL = (0.1, 0.3)
SHARES = (1.0, 0.1)
PILOT = (0, 1)
RESERVED = (8, 9, 10, 11)
# The time of a window, the windows of the formation and those read.
WINDOW, FORMATION, READ = 100.0, 12, 3
# The intervals of a unit of a settled stretch are their mean within this.
WIDTH = 1e-9
# The share of its full conductance at which the first cut is read: a pair
# joins its two units when it holds more.
HALF = 0.5
# A pair is whole when it holds its full conductance within this share: the
# second cut joins the two units of a whole pair.
JOINED = 1e-6
# A pair inside a part holds its full conductance within this share of it,
# and a pair between two parts the weight of their lag within this one.
WHOLE, LAGGED = 1e-9, 1e-6
# The coherence of a medium stands this close to the share of its full
# conductance that lies inside its parts.
NEAR = 0.1
# The share of the runs of a criterion that has to meet it.
MOST = 0.9


def forms_of(size, seed):
    """Forms between 0.02 and 0.98 of a boost above the floor."""
    spread = np.random.default_rng(seed).uniform(0.02, 0.98, size)
    return (pulse.FLOOR + pulse.BOOST * spread).tolist()


def rates_of(size, kind):
    """Rates of a set: stepping down by ``kind[1]`` in all, or drawn."""
    if kind[0] == "step":
        return np.linspace(1.0, 1.0 - kind[1], size).tolist()
    drawn = np.random.default_rng(kind[2]).uniform(-1.0, 1.0, size)
    return (1.0 + kind[1] * drawn).tolist()


def stretch_of(run):
    """The parts of a stretch, its kind and the width of its intervals."""
    parts = readers.parts_of(run)
    times = readers.emission_times(run)
    width = 0.0
    for emitted in times.values():
        spans = np.diff(emitted)
        if len(spans) > 1:
            width = max(width, float((spans.max() - spans.min()) / spans.mean()))
    fired = [tuple(sorted(one.emitters)) for one in run.record]
    count = len(parts)
    if count == 1:
        kind = "one"
    else:
        repeats = all(
            fired[place] == fired[place - count] for place in range(count, len(fired))
        )
        once = sorted(fired[:count]) == sorted(tuple(sorted(part)) for part in parts)
        kind = "settled" if repeats and once and width <= WIDTH else "moving"
    return parts, kind, width


def lags_between(run, parts, relations, full):
    """The pairs between two parts of a stretch at rest, read on their lag.

    The lag of two units is the time between their last emissions over the
    period that they share, on a circle, and the weight of a lag ``d`` is
    ``max(0, 1 - d / quarter)``. Returns the largest miss of a pair from the
    weight of its lag and the least lag of a pair, or two ``None`` when no
    pair joins two parts.
    """
    place = {unit: index for index, part in enumerate(parts) for unit in part}
    times = readers.emission_times(run)
    last = {unit: emitted[-1] for unit, emitted in times.items()}
    first = run.units[0]
    period = float(np.mean(np.diff(times[first])))
    worst = least = None
    for (left, right), value in relations.items():
        if place[left] == place[right]:
            continue
        apart = ((last[left] - last[right]) / period) % 1.0
        apart = min(apart, 1.0 - apart)
        weight = max(0.0, 1.0 - apart / pulse.QUARTER_TURN)
        miss = abs(value / full - weight)
        worst = miss if worst is None else max(worst, miss)
        least = apart if least is None else min(least, apart)
    return worst, least


def cut_of_relations(size, relations, full, above):
    """The sets of units joined by the pairs that hold more than ``above``."""
    held = nx.Graph()
    held.add_nodes_from(range(size))
    held.add_edges_from(
        pair for pair, value in relations.items() if value > above * full
    )
    return {frozenset(part) for part in nx.connected_components(held)}


def _tally(total, reading):
    for kind, count in reading.counts:
        entry = total.setdefault(kind, [0, 0, {}])
        entry[0] += count.asked
        entry[1] += count.admitted
        for rule, number in count.refused:
            entry[2][rule] = entry[2].get(rule, 0) + number


def run(name, kind, seed, full, share):
    """One run of the grid: its stretch, its coherence and its words."""
    graph = MEDIA[name]()
    size = graph.number_of_nodes()
    numbers = pulse.PulseNumbers(full=full, share=share)
    medium = pulse.prepare_medium(
        dict(enumerate(rates_of(size, kind))),
        dict(enumerate(forms_of(size, seed))),
        list(graph.edges),
        numbers,
    )
    kernel = PulseKernel.from_graph(
        medium.graph, pairs=medium.pairs, full=full, share=share, rise=numbers.rise
    )
    histories = {}
    words = {"formation": {}, "read": {}}
    counted = {"instants": 0, "refusals": 0, "breaks": 0}
    for _window in range(FORMATION):
        chunk = kernel.run(WINDOW)
        _tally(
            words["formation"],
            language.read_grammar(
                language.occurrences_of(chunk, full),
                decisions=False,
                histories=histories,
            ),
        )
        counted["instants"] += len(chunk.record)
        counted["refusals"] += chunk.refusals
        counted["breaks"] += chunk.breaks
    stretch = kernel.run(READ * WINDOW)
    _tally(
        words["read"],
        language.read_grammar(
            language.occurrences_of(stretch, full),
            decisions=False,
            histories=histories,
        ),
    )
    kernel.commit(medium.graph)

    parts, stretch_kind, width = stretch_of(stretch)
    coherence = readers.relational_coherence(
        medium.graph, medium.pairs, full, parts=parts
    )
    relations = dict(zip(medium.pairs, kernel.relations))
    place = {unit: index for index, part in enumerate(parts) for unit in part}
    inside = [
        value / full
        for (left, right), value in relations.items()
        if place[left] == place[right]
    ]
    between = [
        value / full
        for (left, right), value in relations.items()
        if place[left] != place[right]
    ]
    rests = stretch_kind in ("one", "settled")
    missed, closest = (
        lags_between(stretch, parts, relations, full)
        if rests and len(parts) > 1
        else (None, None)
    )
    cut = {frozenset(part) for part in parts}
    return {
        "size": size,
        "pairs": len(medium.pairs),
        "kind": stretch_kind,
        "parts": sorted(len(part) for part in parts),
        "width": width,
        "coherence": coherence.value,
        "inside": min(
            (share for share in coherence.inside if share is not None), default=None
        ),
        "lowest_inside": min(inside, default=None),
        "between": coherence.between,
        "highest_between": max(between, default=None),
        "above_half": sum(1 for share in between if share > HALF),
        "share_inside": len(inside) / len(relations),
        "half_cut_matches": cut_of_relations(size, relations, full, HALF) == cut,
        "whole_cut_matches": cut_of_relations(size, relations, full, 1.0 - JOINED)
        == cut,
        "lag_error": missed,
        "closest_parts": closest,
        "words": words,
        "instants": counted["instants"],
        "read_instants": len(stretch.record),
        "refusals": counted["refusals"] + stretch.refusals,
        "breaks": counted["breaks"] + stretch.breaks,
    }


def tasks(starts=RESERVED):
    """The grid: every medium, kind, start, full conductance and share."""
    return [
        (name, list(kind), seed, full, share)
        for name in MEDIA
        for kind in KINDS
        for seed in starts
        for full in FULL
        for share in SHARES
    ]


def _cell(task):
    began = time.time()
    name, kind, seed, full, share = task
    try:
        found = run(name, tuple(kind), seed, full, share)
    except Exception as failure:  # A run that fails is a run that is missing.
        found = {"error": f"{type(failure).__name__}: {failure}"}
    found["seconds"] = round(time.time() - began, 1)
    return task, found


def _most(count, total):
    """Whether most of ``total`` runs meet a criterion: none to read, none said."""
    return None if not total else count / total >= MOST


def _every(count, total):
    """Whether every one of ``total`` runs meets a criterion."""
    return None if not total else count == total


def regularities(results):
    """The criteria of the reading and its counts, from a list of runs."""
    failed = [task for task, found in results if "error" in found]
    runs = [found for _task, found in results if "error" not in found]
    resting = [found for found in runs if found["kind"] in ("one", "settled")]
    in_parts = [found for found in runs if found["kind"] == "settled"]
    moving = [found for found in runs if found["kind"] == "moving"]

    whole = [
        found
        for found in resting
        if found["lowest_inside"] is None or found["lowest_inside"] >= 1.0 - WHOLE
    ]
    lagged = [
        found
        for found in in_parts
        if found["lag_error"] is None or found["lag_error"] <= LAGGED
    ]
    falls = [
        found
        for found in in_parts
        if found["highest_between"] is not None and found["highest_between"] < HALF
    ]
    halved = [found for found in resting if found["half_cut_matches"]]
    recovered = [found for found in resting if found["whole_cut_matches"]]
    near = [
        found
        for found in in_parts
        if abs(found["coherence"] - found["share_inside"]) <= NEAR
    ]

    def admitted(found, stretches, kinds):
        return all(
            found["words"][stretch].get(kind, [0, 0, {}])[0]
            == found["words"][stretch].get(kind, [0, 0, {}])[1]
            for stretch in stretches
            for kind in kinds
        )

    both = ("formation", "read")
    plain = [
        found
        for found in runs
        if admitted(found, both, ("emission", "take", "settle", "fall"))
    ]
    quiet = [found for found in resting if admitted(found, ("read",), language.KINDS)]
    executed = [found for found in runs if admitted(found, both, language.EXECUTED)]
    broken = [0, 0]
    for found in runs:
        for stretch in both:
            asked, passed, _refused = found["words"][stretch].get("break", [0, 0, {}])
            broken[0] += passed
            broken[1] += asked

    counts = {}
    for found in runs:
        for stretch in both:
            name = stretch
            if stretch == "read":
                name = "read, moving" if found["kind"] == "moving" else "read, at rest"
            for kind, (asked, passed, refused) in found["words"][stretch].items():
                entry = counts.setdefault(name, {}).setdefault(kind, [0, 0, {}])
                entry[0] += asked
                entry[1] += passed
                for rule, number in refused.items():
                    entry[2][rule] = entry[2].get(rule, 0) + number

    criteria = {
        "K1 inside a part every pair is full": _every(len(whole), len(resting)),
        "K1 between parts a pair holds the weight of its lag": _every(
            len(lagged), len(in_parts)
        ),
        "K2 between parts no pair holds a half": _most(len(falls), len(in_parts)),
        "K3 the whole pairs give the cut": _most(len(recovered), len(resting)),
        "K4 the coherence is the share inside the parts": _most(
            len(near), len(in_parts)
        ),
        "L1 no rule refuses an Emission, a taken period, a Coherence or a Silence": (
            _every(len(plain), len(runs))
        ),
        "L2 at rest the grammar refuses nothing": _every(len(quiet), len(resting)),
        "L3 the grammar refuses no executed stage": _most(len(executed), len(runs)),
        "L4 a break is admitted": _most(broken[0], broken[1]),
    }
    return {
        "runs": len(results),
        "missing": len(failed),
        "kinds": {
            "one": len(runs) - len(in_parts) - len(moving),
            "settled": len(in_parts),
            "moving": len(moving),
        },
        "criteria": criteria,
        "shares": {
            "K1 whole": [len(whole), len(resting)],
            "K1 lagged": [len(lagged), len(in_parts)],
            "K2": [len(falls), len(in_parts)],
            "K3": [len(recovered), len(resting)],
            "K4": [len(near), len(in_parts)],
            "L1": [len(plain), len(runs)],
            "L2": [len(quiet), len(resting)],
            "L3": [len(executed), len(runs)],
            "L4": broken,
            "the pairs above a half give the cut": [len(halved), len(resting)],
        },
        "between": {
            "settled highest": max(
                (found["highest_between"] for found in in_parts), default=None
            ),
            "settled none at all": sum(
                1 for found in in_parts if found["highest_between"] == 0.0
            ),
            "settled closest parts": min(
                (
                    found["closest_parts"]
                    for found in in_parts
                    if found["closest_parts"] is not None
                ),
                default=None,
            ),
            "settled pairs above a half": sum(
                found["above_half"] for found in in_parts
            ),
            "moving highest": max(
                (
                    found["highest_between"]
                    for found in moving
                    if found["highest_between"] is not None
                ),
                default=None,
            ),
            "moving lowest inside": min(
                (
                    found["lowest_inside"]
                    for found in moving
                    if found["lowest_inside"] is not None
                ),
                default=None,
            ),
        },
        "coherence": {
            "settled": sorted(round(found["coherence"], 4) for found in in_parts),
            "largest miss of the share inside": max(
                (abs(found["coherence"] - found["share_inside"]) for found in in_parts),
                default=None,
            ),
        },
        "words": counts,
        "breaks": sum(found["breaks"] for found in runs),
        "seconds": round(sum(found["seconds"] for _task, found in results), 1),
    }


def load(path):
    with open(path, encoding="utf-8") as lines:
        return [tuple(json.loads(line)) for line in lines if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", help="run the grid once and write its runs")
    parser.add_argument("--read", help="print the regularities of a file of runs")
    parser.add_argument("--starts", choices=("reserved", "pilot"), default="reserved")
    parser.add_argument("--workers", type=int, default=6)
    arguments = parser.parse_args()
    if arguments.read:
        print(json.dumps(regularities(load(arguments.read)), indent=1))
        return
    if not arguments.out:
        parser.error("give --out to run the grid, or --read to read a file of runs")
    todo = tasks(RESERVED if arguments.starts == "reserved" else PILOT)
    with (
        ProcessPoolExecutor(max_workers=arguments.workers) as pool,
        open(arguments.out, "w", encoding="utf-8") as out,
    ):
        for task, found in pool.map(_cell, todo):
            out.write(json.dumps([task, found]) + "\n")
            out.flush()
    print(json.dumps(regularities(load(arguments.out)), indent=1))


if __name__ == "__main__":
    main()
