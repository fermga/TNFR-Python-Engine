"""Whether one tolerance can stand for three: the runs of a declared reading.

The law of the set reads three numbers that are each a tolerance of a rate
(``theory/FLOOR_NUMBERS.md``, Proposition 64): the rise ``g`` of the
exchange, which holds two units with no relation within one step, ``1 -
1/g``; the full conductance ``kappa``, through the wave, which holds a unit
beside one that opens it down to ``x_H(kappa)``; and the quarter turn ``q``,
through the gate, which lets a unit take a period down to ``1 - q`` of its
own. On the *line* of one tolerance ``tau`` the three are one:

    q = tau,    g = 1 / (1 - tau),    kappa = S(1 - tau),

with ``S(y) = 1 / (exp(y) - 1) - 1 / (e - 1)`` the sum of relations at which
the wave holds as far as ``y``. This module runs the set as it stands on
that line, on the exact kernel of the engine, and reads whether the declared
media still come to rest and are cut, and what the tolerance orders. Beside
the line it runs the registered rise and quarter turn at the two full
conductances of the earlier readings, from the same starts.

A run takes one of five media, one of two kinds of rates, a start, a point
of the numbers and a share of a step. It flows for the time of
``FORMATION`` windows and is then read over ``READ`` more. The media, the
kinds of rates, the forms of a start and the kinds of a stretch are those
of ``tests/pulse/_pulse_rest_reading.py``.

The criteria are those of ``theory/PULSE_TOLERANCE.md``, which declares them
before the reserved starts are run. ``PILOT`` are the starts on which the
instrument was tried and ``RESERVED`` those of the reading.

``python -m tests.pulse._pulse_tolerance_reading --out runs.jsonl`` runs
the reserved grid once. ``--starts pilot`` runs the pilot starts, and
``--read runs.jsonl`` prints the regularities of a file of runs.
"""

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import tnfr.pulse as pulse
from tests.pulse import _pulse_rest_reading as rest
from tnfr.pulse import readers
from tnfr.pulse.kernel import PulseKernel

MEDIA = tuple(rest.MEDIA)
KINDS = rest.KINDS
PILOT = (0, 1)
RESERVED = (4, 5, 6, 7)
# The time of a window, the windows of the formation and those read.
WINDOW, FORMATION, READ = rest.WINDOW, 24, rest.READ
# The tolerance of one step of the registered rise.
REGISTERED_STEP = 1.0 - 1.0 / pulse.REGISTERED_RISE
# The tolerances of the line that are read. The second is that of the
# registered rise, and the sixth is the registered quarter turn.
TOLERANCES = (0.05, REGISTERED_STEP, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.5)
# The full conductances at which the registered point is run beside the line.
BASES = (0.1, 0.3)
# The share at which a relation forgets between two writes what a form falls
# in one cycle: the candidate tie of the share of a step.
TIED_SHARE = 1.0 - 1.0 / math.e
SHARES = (1.0, TIED_SHARE)
# Two rhythms are one within this share of them.
ONE_RHYTHM = 1e-6
# A relation is held from this share of its full conductance, and whole
# within this share of it.
HELD, WHOLE = 1e-9, 1e-6
# A number that a proof gives is met within this share of it.
EXACT = 1e-9
# The share of the runs of a criterion that has to meet it.
MOST = 0.9
# The mean number of parts may rise by this much, and the mean coherence
# fall by this much, from a tolerance of the line to the next.
PARTS_SLACK, COHERENCE_SLACK = 0.25, 0.02
# From this tolerance on the runs of the line are expected at rest, and up
# to this one no run is expected to emit as one.
REST_FROM, APART_TO = 0.3, 0.2
# At the registered quarter turn the line is set beside the registered
# point at this full conductance: runs at rest may be fewer by this share
# of the runs, and the mean number of parts may differ by this much.
BESIDE, REST_MARGIN, PARTS_MARGIN = 0.3, 0.1, 1.0
# The media of few pairs for a unit, which are expected at rest along the
# line, and those in which every pair can relate, which are expected to
# move at the tolerances of the middle of it.
FEW = ("ring24", "torus36", "random20")
EVERY = ("complete12", "complete24")
MIDDLE = (0.15, 0.2)


def relations_at(edge):
    """The sum of relations at which the wave holds a unit as far as ``edge``."""
    return 1.0 / (math.exp(edge) - 1.0) - 1.0 / (math.e - 1.0)


def wave_edge(total):
    """The share of a rhythm down to which a wave of relations ``total`` holds."""
    return math.log(1.0 + 1.0 / (1.0 / (math.e - 1.0) + total))


def point_of(tolerance):
    """The numbers of the set on the line of one tolerance."""
    if not 0.0 < tolerance < 1.0:
        raise ValueError("a tolerance lies between zero and one")
    return {
        "quarter": tolerance,
        "rise": 1.0 / (1.0 - tolerance),
        "full": relations_at(1.0 - tolerance),
    }


def registered(full):
    """The registered rise and quarter turn, at a full conductance."""
    return {
        "quarter": pulse.QUARTER_TURN,
        "rise": pulse.REGISTERED_RISE,
        "full": full,
    }


def tolerances_of(point, openers=1):
    """The tolerances of the exchange, of the wave and of the gate at a point."""
    return (
        1.0 - 1.0 / point["rise"],
        1.0 - wave_edge(openers * point["full"]),
        point["quarter"],
    )


def hold_edge(point, openers=1):
    """The share of a rhythm down to which a unit stays with ``openers`` units."""
    return max(1.0 - point["quarter"], wave_edge(openers * point["full"]))


def apart_edge(point):
    """The ratio above which two units that take turns are written no relation."""
    reach, more = point["quarter"], point["rise"] - 1.0
    return (1.0 + reach * more) / (1.0 + (1.0 - reach) * more)


def label_of(tolerance):
    return f"line {tolerance:.4f}"


def points():
    """The points of the grid: those of the line, then the registered ones."""
    listed = [(label_of(value), point_of(value)) for value in TOLERANCES]
    listed += [(f"registered {full}", registered(full)) for full in BASES]
    return listed


def rates_around(stretch, rates, rise):
    """The rate of every unit just before and just after its last emission.

    The exchange moves a rate at the instants of the pairs of its unit, so a
    rate read at the end of a run carries the place of that end in a cycle.
    The steps that a unit took after its last emission of the stretch are
    undone here, which gives its rate after that emission, and then those
    of the instant of that emission, which gives the rate at which the
    gate read its own period. A unit with no emission in the stretch has
    neither.
    """
    last = {}
    for place, instant in enumerate(stretch.record):
        for unit in instant.emitters:
            last[unit] = place
    later = dict.fromkeys(stretch.units, 0.0)
    own = dict.fromkeys(stretch.units, 0.0)
    for place, instant in enumerate(stretch.record):
        for unit, steps in instant.steps:
            if unit not in last:
                continue
            if place > last[unit]:
                later[unit] += steps
            elif place == last[unit]:
                own[unit] += steps
    before, after = [], []
    for unit, rate in zip(stretch.units, rates):
        if unit not in last:
            before.append(None)
            after.append(None)
            continue
        after.append(rate / rise ** later[unit])
        before.append(after[-1] / rise ** own[unit])
    return before, after


def run(name, kind, seed, point, share):
    """One run of the grid, with what its last stretch shows."""
    graph = rest.MEDIA[name]()
    size = graph.number_of_nodes()
    pairs = [tuple(sorted(pair)) for pair in graph.edges]
    began = rest.rates_of(size, kind)
    kernel = PulseKernel(
        forms=rest.forms_of(size, seed),
        rates=began,
        pairs=pairs,
        full=point["full"],
        share=share,
        rise=point["rise"],
        gate=point["quarter"],
    )
    counted = {"instants": 0, "refusals": 0, "breaks": 0, "exchanges": 0}
    for _window in range(FORMATION):
        chunk = kernel.run(WINDOW)
        counted["instants"] += len(chunk.record)
        counted["refusals"] += chunk.refusals
        counted["breaks"] += chunk.breaks
        counted["exchanges"] += len(chunk.exchanges)
    stretch = kernel.run(READ * WINDOW)

    parts, stretch_kind, width = rest.stretch_of(stretch)
    place = {unit: index for index, part in enumerate(parts) for unit in part}
    paces = readers.structural_frequencies(stretch)
    rhythms = [value for value in paces.values() if value is not None]
    mean = math.exp(float(np.mean(np.log(began))))
    kept = math.exp(float(np.mean(np.log(kernel.rates)))) / mean
    full = point["full"]
    relations = dict(zip(pairs, kernel.relations))
    held = {
        pair: value / full for pair, value in relations.items() if value > HELD * full
    }
    between = [pair for pair in pairs if place[pair[0]] != place[pair[1]]]
    before, after = rates_around(stretch, kernel.rates, point["rise"])
    # The rate at which the gate read the period of a unit, over the rhythm
    # that the unit keeps.
    gated = [
        before[unit] / paces[unit]
        for unit in range(size)
        if before[unit] is not None and paces[unit]
    ]
    # The whole steps that the exchange left on every unit since the start.
    steps = [
        math.log(after[unit] / began[unit]) / math.log(point["rise"])
        for unit in range(size)
        if after[unit] is not None
    ]
    return {
        "size": size,
        "pairs": len(pairs),
        "kind": stretch_kind,
        "parts": sorted(len(part) for part in parts),
        "width": width,
        "rhythms": [min(rhythms), max(rhythms)] if rhythms else None,
        "silent": size - len(rhythms),
        "mean": mean,
        "spread": 1.0 - min(began) / max(began),
        "kept": kept,
        "coherence": sum(relations.values()) / (full * len(pairs)),
        "held": len(held),
        "whole": sum(1 for value in held.values() if value >= 1.0 - WHOLE),
        "held_between": sum(1 for pair in between if pair in held),
        "pairs_between": len(between),
        "gated": min(gated) if gated else None,
        "steps": [min(steps), max(steps)] if steps else None,
        "instants": counted["instants"],
        "read_instants": len(stretch.record),
        "refusals": counted["refusals"] + stretch.refusals,
        "read_refusals": stretch.refusals,
        "breaks": counted["breaks"] + stretch.breaks,
        "exchanges": counted["exchanges"] + len(stretch.exchanges),
    }


def tasks(starts=RESERVED):
    """The grid: every point, share, medium, kind of rates and start."""
    return [
        (name, list(kind), seed, label, point, share)
        for label, point in points()
        for share in SHARES
        for name in MEDIA
        for kind in KINDS
        for seed in starts
    ]


def _cell(task):
    began = time.time()
    name, kind, seed, label, point, share = task
    try:
        found = run(name, tuple(kind), seed, point, share)
    except Exception as failure:  # A run that fails is a run that is missing.
        found = {"error": f"{type(failure).__name__}: {failure}"}
    found["seconds"] = round(time.time() - began, 1)
    return list(task), found


def _most(count, total):
    """Whether most of ``total`` runs meet a criterion: none to read, none said."""
    return None if not total else count / total >= MOST


def _rests(found):
    return found["kind"] in ("one", "settled")


def _cells(results):
    """The runs of every point and share, in the order of the grid."""
    cells = {}
    for task, found in results:
        if "error" in found:
            continue
        _name, _kind, _seed, label, _point, share = task
        cells.setdefault((label, round(share, 6)), []).append((task, found))
    return cells


def summary_of(items):
    """What the runs of one point and share show together."""
    found = [one for _task, one in items]
    rested = [one for one in found if _rests(one)]
    ratios = [one["rhythms"][1] / one["mean"] for one in rested if one["rhythms"]]
    return {
        "runs": len(found),
        "one": sum(1 for one in found if one["kind"] == "one"),
        "settled": sum(1 for one in found if one["kind"] == "settled"),
        "moving": sum(1 for one in found if one["kind"] == "moving"),
        "parts": float(np.mean([len(one["parts"]) for one in found])),
        "alone": float(
            np.mean(
                [
                    sum(1 for size in one["parts"] if size == 1) / one["size"]
                    for one in found
                ]
            )
        ),
        "coherence": float(np.mean([one["coherence"] for one in found])),
        "rhythm_over_mean": [min(ratios), max(ratios)] if ratios else None,
    }


def regularities(results):
    """The criteria of the declared reading and what is recorded with them."""
    results = list(results)
    missing = sum(1 for _task, found in results if "error" in found)
    cells = _cells(results)
    shares = [round(share, 6) for share in SHARES]
    table = {
        f"{label} | {share}": summary_of(items)
        for (label, share), items in cells.items()
    }

    # The two controls: what the gate and the exchange prove. The gate
    # bounds a run at rest in which it refused nothing over the stretch,
    # and whether a run at rest holds a refusal is a criterion of its own.
    gate_runs = gate_held = 0
    worst_gate = None
    at_rest = refused = 0
    kept_runs = kept_held = 0
    for (_label, _share), items in cells.items():
        for task, found in items:
            kept_runs += 1
            kept_held += abs(found["kept"] - 1.0) <= EXACT
            if not _rests(found):
                continue
            at_rest += 1
            if found.get("read_refusals", 0):
                refused += 1
                continue
            if found["gated"] is None:
                continue
            edge = 1.0 - task[4]["quarter"]
            margin = found["gated"] / edge - 1.0
            gate_runs += 1
            gate_held += margin >= -EXACT
            worst_gate = margin if worst_gate is None else min(worst_gate, margin)

    line = [label_of(value) for value in TOLERANCES]
    order = {}
    ends = {}
    rest_from = {}
    rhythm_runs = rhythm_held = 0
    beside = {}
    for share in shares:
        rows = [table.get(f"{label} | {share}") for label in line]
        if any(row is None for row in rows):
            continue
        parts = [row["parts"] for row in rows]
        coherence = [row["coherence"] for row in rows]
        order[str(share)] = {
            "parts": parts,
            "coherence": coherence,
            "holds": all(
                later <= earlier + PARTS_SLACK
                for earlier, later in zip(parts, parts[1:])
            )
            and all(
                later >= earlier - COHERENCE_SLACK
                for earlier, later in zip(coherence, coherence[1:])
            )
            and parts[-1] < parts[0]
            and coherence[-1] > coherence[0],
        }
        low = [row for value, row in zip(TOLERANCES, rows) if value <= APART_TO + 1e-12]
        ends[str(share)] = {
            "one_at_the_end": rows[-1]["one"],
            "runs_at_the_end": rows[-1]["runs"],
            "one_below": sum(row["one"] for row in low),
            "runs_below": sum(row["runs"] for row in low),
            "holds": rows[-1]["one"] == rows[-1]["runs"]
            and sum(row["one"] for row in low) == 0,
        }
        high = [
            row for value, row in zip(TOLERANCES, rows) if value >= REST_FROM - 1e-12
        ]
        rested = sum(row["one"] + row["settled"] for row in high)
        total = sum(row["runs"] for row in high)
        rest_from[str(share)] = {
            "rest": rested,
            "runs": total,
            "holds": _most(rested, total),
        }
        quarter = table.get(f"{label_of(pulse.QUARTER_TURN)} | {share}")
        base = table.get(f"registered {BESIDE} | {share}")
        if quarter and base:
            rest_line = quarter["one"] + quarter["settled"]
            rest_base = base["one"] + base["settled"]
            beside[str(share)] = {
                "rest": [rest_line, rest_base],
                "parts": [quarter["parts"], base["parts"]],
                "holds": rest_line >= rest_base - REST_MARGIN * base["runs"]
                and abs(quarter["parts"] - base["parts"]) <= PARTS_MARGIN,
            }
    for (_label, _share), items in cells.items():
        for _task, found in items:
            if not _rests(found) or not found["rhythms"]:
                continue
            low, high = found["rhythms"]
            rhythm_runs += 1
            rhythm_held += high / low - 1.0 <= ONE_RHYTHM and low >= found["mean"] * (
                1.0 - EXACT
            )

    # The share of a step: the same kind and the same parts as at a share of one.
    same = compared = 0
    first, second = shares
    for (label, share), items in cells.items():
        if share != first:
            continue
        tied = {
            (task[0], tuple(task[1]), task[2]): found
            for task, found in cells.get((label, second), [])
        }
        for task, found in items:
            other = tied.get((task[0], tuple(task[1]), task[2]))
            if other is None:
                continue
            compared += 1
            same += found["kind"] == other["kind"] and found["parts"] == other["parts"]

    # The media of few pairs along the line, and those of every pair in
    # the middle of it.
    few = {"rest": 0, "runs": 0}
    middle = {"moving": 0, "runs": 0}
    middle_labels = {label_of(value) for value in MIDDLE}
    for (label, _share), items in cells.items():
        if label not in line:
            continue
        for task, found in items:
            if task[0] in FEW:
                few["runs"] += 1
                few["rest"] += _rests(found)
            elif task[0] in EVERY and label in middle_labels:
                middle["runs"] += 1
                middle["moving"] += found["kind"] == "moving"
    few["holds"] = _most(few["rest"], few["runs"])
    middle["holds"] = _most(middle["moving"], middle["runs"])

    by_medium = {}
    for (label, share), items in cells.items():
        for name in MEDIA:
            chosen = [found for task, found in items if task[0] == name]
            if chosen:
                by_medium[f"{label} | {share} | {name}"] = {
                    "parts": float(np.mean([len(one["parts"]) for one in chosen])),
                    "kinds": "".join(one["kind"][0] for one in chosen),
                }
    return {
        "runs": len(results),
        "missing": missing,
        "C1": {
            "runs": gate_runs,
            "held": gate_held,
            "worst": worst_gate,
            "holds": gate_runs > 0 and gate_held == gate_runs,
        },
        "C2": {
            "runs": kept_runs,
            "held": kept_held,
            "holds": kept_runs > 0 and kept_held == kept_runs,
        },
        "T1": order,
        "T2": ends,
        "T3": rest_from,
        "T4": {
            "runs": rhythm_runs,
            "held": rhythm_held,
            "holds": rhythm_runs > 0 and rhythm_held == rhythm_runs,
        },
        "T5": beside,
        "T6": few,
        "T7": middle,
        "T8": {
            "rest": at_rest,
            "refused": refused,
            "holds": at_rest > 0 and refused == 0,
        },
        "share": {"compared": compared, "same": same},
        "table": table,
        "by_medium": by_medium,
    }


def load(path):
    with open(path, encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", help="run the grid once and write its runs")
    parser.add_argument("--read", help="print the regularities of a file of runs")
    parser.add_argument("--starts", choices=("reserved", "pilot"), default="reserved")
    parser.add_argument("--workers", type=int, default=8)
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
