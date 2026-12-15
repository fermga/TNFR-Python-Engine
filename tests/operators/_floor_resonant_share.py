"""The share of a step of the rule of resonant relations, on a pair.

At a small share a relation is its full conductance times the mean of the
weights that it reads. ``mean_weight`` measures that mean on a pair whose
relation is held, with a share of zero, and ``averaged_states`` reads from
it the states of the averaged law: the relations that equal the full
conductance times the mean weight that they give. No rule runs there.

The chapter declares a sweep of the rule on a pair over the share, with
what the averaged law expects, before any of its runs. This module owns
that grid and the function of a run. Every run uses the exact model: no
engine code runs.

``python -m tests.operators._floor_resonant_share --out runs.jsonl`` runs
the whole grid of the pair once, and with ``--support`` that of the
support. The tests run a part of each.
"""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np

from tests.operators import _floor_emission_model as model
from tests.operators import _floor_resonant_relation_sweep as sweep
from tests.operators._floor_pressure_sweep import EVENTS_RATIO, MEDIA, start, weighted
from tests.operators._floor_resonant_relation_model import ResonantRelationModel

SINK = model.RAISED - model.BOOST / EVENTS_RATIO
SPAN = model.RAISED - SINK
# Held relations at which the mean weight is measured, as shares of the full
# conductance.
SHARES = (0.02, 0.05, 0.08, 0.11, 0.14, 0.17, 0.2, 0.23, 0.26, 0.29, 0.32, 0.36)
SHARES += (0.4, 0.45, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
# The declared grid: for each full conductance two slowdowns below the edge of
# the drifting state, three between it and the edge of the state of rest, and
# one beyond.
SLOWDOWNS = {
    0.1: (0.02, 0.03, 0.045, 0.055, 0.06, 0.08),
    0.3: (0.04, 0.07, 0.09, 0.10, 0.11, 0.14),
}
STEPS = (1.0, 0.3, 0.1, 0.03, 0.01)
# Angle of the slower unit behind the faster one at the start, without a
# relation, and a start together at the full relation.
STARTS = (0.1, 0.3, 0.5, 0.7, 0.9, "together")
LAST = 2000


def at(angle):
    """Form of a unit at ``angle`` of its free fall, whose turn is one."""
    return SINK + SPAN * math.exp(-angle)


def _pair(relation, slower, full=1.0, step=0.0):
    support = nx.path_graph(2)
    support[0][1]["weight"] = relation
    return ResonantRelationModel(
        support,
        full=full,
        step=step,
        intrinsic=(1.0, 1.0 - slower),
        ratio=EVENTS_RATIO,
        record=False,
    )


def mean_weight(slower, relation, begin=0.5, skip=800, events=4000):
    """Mean weight that the rule would read on a pair with a held relation.

    The slower unit starts ``begin`` of a turn behind the faster one. Returns
    the mean weight over ``events`` events after ``skip`` and the share of
    those events in which both units emit.
    """
    system = _pair(relation, slower)
    state = np.array((model.RAISED, at(begin)))
    for _ in range(skip):
        _elapsed, _targets, state = system.event(state)
    system.close_window()
    joint = 0
    for _ in range(events):
        _elapsed, targets, state = system.event(state)
        joint += len(targets) == 2
    return float(system.mean_weights()[0, 1]), joint / events


def averaged_states(slower, full, shares=SHARES, **options):
    """States of the averaged law of a pair, as shares of ``full``.

    For each held relation of ``shares`` the pair either emits together at
    every event or drifts. Returns the relation of the drifting state, where
    the mean weight read while drifting falls below the share that is held,
    and the relation of the state of rest, where the weight read together
    does. Either is ``None`` when the grid shows no such crossing.
    """
    drifting, together = [], []
    for share in shares:
        weight, joint = mean_weight(slower, share * full, **options)
        (together if joint > 0.999 else drifting).append((share, weight - share))

    def crossing(gains):
        for (low, above), (high, below) in zip(gains, gains[1:]):
            if above > 0.0 >= below:
                return low + (high - low) * above / (above - below)
        return None

    rest = crossing(together)
    if rest is None and together and together[-1][1] >= 0.0:
        rest = together[-1][0]
    return crossing(drifting), rest


def run(full, slower, step, begin):
    """One run of the declared grid: a pair under the rule.

    Returns whether both units emit at every one of the last ``LAST``
    events, with the mean, the least and the largest relation and the mean
    weight read over them, as shares of ``full``.
    """
    if begin == "together":
        system, state = _pair(full, slower, full, step), (model.RAISED, model.RAISED)
    else:
        system, state = _pair(0.0, slower, full, step), (model.RAISED, at(begin))
    state = np.array(state, dtype=float)
    for _ in range(int(300 / step) + 3000 - LAST):
        _elapsed, _targets, state = system.event(state)
    system.close_window()
    joint, relations = 0, []
    for _ in range(LAST):
        _elapsed, targets, state = system.event(state)
        joint += len(targets) == 2
        relations.append(float(system.between[0, 1]) / full)
    return {
        "together": joint == LAST,
        "joint": joint / LAST,
        "relation": float(np.mean(relations)),
        "least": min(relations),
        "largest": max(relations),
        "weight": float(system.mean_weights()[0, 1]),
    }


# The declared grid on a support: a complete medium of twelve units at the
# middle and the wide spreads of the first sweep, at two slow shares.
SUPPORT_KINDS = (("step", 0.3), ("step", 0.6), ("draw", 0.15, 72), ("draw", 0.3, 72))
SUPPORT_STEPS = (0.03, 0.01)
SUPPORT_WINDOWS = 12


def support_run(medium, full, step, kind, begin, windows=SUPPORT_WINDOWS):
    """One run of the rule on a medium at a slow share, read as an average.

    The run lasts ``windows`` windows of the first sweep. Its organization
    is that of the last one, as there. The relations are averaged over that
    window and then held, and the weights that the rule would read on them
    are measured over two more windows. ``gap`` is the largest difference,
    over the pairs of the medium and as a share of ``full``, between a mean
    relation and ``full`` times the mean weight read with the means held.
    ``background`` is the mean relation of the pairs that do not resonate.
    """
    relation, seed = begin
    graph = MEDIA[medium]()
    size = graph.number_of_nodes()
    intrinsic = sweep.rates_of(size, kind)
    system = ResonantRelationModel(
        weighted(graph, full if relation == "full" else 0.0),
        full=full,
        step=step,
        intrinsic=intrinsic,
        ratio=EVENTS_RATIO,
        record=False,
    )
    state, readings = sweep._stretch(system, start(size, seed), windows - 1)
    clock, emitted, mean = 0.0, [], np.zeros((size, size))
    for _ in range(sweep.WINDOW * size):
        elapsed, targets, state = system.event(state)
        clock += elapsed
        emitted.append(targets)
        mean += system.between
    mean /= len(emitted)
    last = (*system.close_window(), emitted, clock)
    outcome = sweep._outcome(system, state, readings[-1], last, intrinsic)

    held = ResonantRelationModel(
        weighted(graph, 0.0),
        full=full,
        step=0.0,
        intrinsic=intrinsic,
        ratio=EVENTS_RATIO,
        record=False,
    )
    held.between[:] = mean
    held._rewire()
    form, _readings = sweep._stretch(held, state, 1)
    for _ in range(2 * sweep.WINDOW * size):
        _elapsed, _targets, form = held.event(form)
    read = held.mean_weights()
    resonant = {tuple(pair) for pair in outcome["pairs"]}
    others = [pair for pair in system.pairs if pair not in resonant]
    outcome["gap"] = max(
        abs(float(read[pair]) - float(mean[pair]) / full) for pair in system.pairs
    )
    outcome["background"] = (
        float(np.mean([mean[pair] for pair in others])) / full if others else None
    )
    outcome["positive"] = (
        min(float(mean[pair]) for pair in others) / full if others else None
    )
    return outcome


def support_tasks():
    """The runs of the declared grid on a support."""
    return [
        ("complete12", full, step, kind, begin)
        for full in sweep.FULL
        for step in SUPPORT_STEPS
        for kind in SUPPORT_KINDS
        for begin in sweep.STARTS
    ]


def tasks():
    """The runs of the declared grid."""
    return [
        (full, slower, step, begin)
        for full, slowdowns in SLOWDOWNS.items()
        for slower in slowdowns
        for step in STEPS
        for begin in STARTS
    ]


def _cell(task):
    return task, (support_run if isinstance(task[0], str) else run)(*task)


def load(path):
    """The runs written to ``path``, one to a line."""
    with open(path, encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--support", action="store_true")
    options = parser.parse_args()
    cells = sorted(support_tasks() if options.support else tasks(), key=lambda t: t[2])
    with open(options.out, "w", encoding="utf-8") as sink:
        with ProcessPoolExecutor(options.jobs) as pool:
            for task, outcome in pool.map(_cell, cells, chunksize=1):
                print(json.dumps([list(task), outcome]), file=sink, flush=True)
    print(len(cells), "runs written to", options.out)


if __name__ == "__main__":
    main()
