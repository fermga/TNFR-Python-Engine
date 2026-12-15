"""The declared sweep under the floor on pressure.

The chapter declares a grid of sink ratios, couplings, supports and starts,
with a criterion for each regularity, before any run. This module owns that
grid and the function of each cell. Every cell runs on the exact models: no
engine code runs.

``python -m tests.operators._floor_pressure_sweep --out results.json`` runs
the whole grid once and prints its outcome. The tests run a part of it.
"""

import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np

from tests.operators import _floor_emission_model as model
from tests.operators._floor_cycle_model import CycleModel
from tests.operators._floor_pressure_assembly_model import PressureAssemblyModel
from tests.operators._floor_pressure_model import PressureFloorModel
from tnfr.constants.canonical import COHERENCE_RETENTION

RATIOS = (0.2, 0.35, 0.5, 0.65, 0.8)
# The sink ratios at which a unit alone emits at its own capacity: counted
# in events per unit time, and as an angular rate in radians.
EVENTS_RATIO = 1.0 - math.exp(-1.0)
RADIANS_RATIO = 1.0 - math.exp(-2.0 * math.pi)
DERIVED_RATIOS = (EVENTS_RATIO, RADIANS_RATIO)
COUPLINGS = (0.05, 0.1, 0.3, 0.9)
SEEDS = (0, 1, 2)
TOLERANCE_COUPLINGS = (0.1, 0.3, 0.5, 0.9)
LOCK_RATIOS = (0.35, 0.5, 0.65)
LOCK_COUPLINGS = (0.1, 0.3, 0.9)
LOCK_MULTIPLES = (1.5, 2.5, 4.0)
CREATED = (0.05, 0.3)
SPREADS = (0.02, 0.05, 0.15)
DRAWS = (72, 73)
GATE = 0.25

SUPPORTS = {
    "pair": lambda: nx.path_graph(2),
    "path8": lambda: nx.path_graph(8),
    "ring12": lambda: nx.cycle_graph(12),
    "ring30": lambda: nx.cycle_graph(30),
    "star5": lambda: nx.star_graph(4),
    "star9": lambda: nx.star_graph(8),
    "complete8": lambda: nx.complete_graph(8),
    "random20": lambda: nx.random_regular_graph(3, 20, seed=5),
    "tree20": lambda: nx.random_labeled_tree(20, seed=3),
    "torus36": lambda: nx.grid_2d_graph(6, 6, periodic=True),
}
MEDIA = {
    "complete12": lambda: nx.complete_graph(12),
    "complete24": lambda: nx.complete_graph(24),
    "ring12": lambda: nx.cycle_graph(12),
    "ring24": lambda: nx.cycle_graph(24),
    "random20": lambda: nx.random_regular_graph(3, 20, seed=5),
    "random40": lambda: nx.random_regular_graph(3, 40, seed=5),
}
UNEQUAL_MEDIA = ("complete12", "ring12", "random20")
UNEQUAL_SUPPORTS = {
    "ring12": (lambda: nx.cycle_graph(12), np.array([1.0] * 6 + [0.55] * 6)),
    "path8": (lambda: nx.path_graph(8), np.linspace(1.0, 0.44, 8)),
}


def weighted(support, coupling):
    """A copy of ``support`` whose relations carry ``coupling``."""
    graph = support.copy()
    nx.set_edge_attributes(graph, coupling, "weight")
    return graph


def start(size, seed):
    """Forms between 0.02 and 0.98 of a boost above the floor."""
    spread = np.random.default_rng(seed).uniform(0.02, 0.98, size)
    return model.FLOOR + model.BOOST * spread


def rates(size, spread, draw):
    """Rates spread uniformly by ``spread`` around one."""
    return 1.0 + spread * np.random.default_rng(draw).uniform(-1.0, 1.0, size)


def window(coupling):
    """Difference inside which an emission opens the other unit of a pair."""
    return coupling * model.BOOST / (1.0 + 2.0 * coupling)


def estimate(ratio, coupling):
    """Closed estimate of the slowdown that a pair holds."""
    kept = 1.0 - (1.0 - ratio) ** (1.0 + 2.0 * coupling)
    turn = math.log(1.0 / (1.0 - ratio))
    return ratio / (1.0 - ratio) * coupling / (1.0 + 2.0 * coupling) * kept / turn


def _system(graph, ratio, cycle, intrinsic=None):
    if cycle:
        return CycleModel(
            graph, keep=COHERENCE_RETENTION, ratio=ratio, intrinsic=intrinsic
        )
    return PressureFloorModel(graph, ratio=ratio, intrinsic=intrinsic)


def one_emission(ratio, coupling, support, seed, cycle=False):
    """Events before ten consecutive common emissions, or ``None``.

    The horizon is 200 events per unit.
    """
    graph = weighted(SUPPORTS[support](), coupling)
    size = graph.number_of_nodes()
    system = _system(graph, ratio, cycle)
    state, streak = start(size, seed), 0
    for count in range(1, 200 * size + 1):
        _elapsed, targets, state = system.event(state)
        streak = streak + 1 if len(targets) == size else 0
        if streak == 10:
            return count
    return None


def _holds(ratio, coupling, slowdown, cycle):
    """Whether a pair started together emits together, and its last forms."""
    graph = weighted(nx.path_graph(2), coupling)
    system = _system(graph, ratio, cycle, intrinsic=(1.0, 1.0 - slowdown))
    state, joint = np.array((model.RAISED, model.RAISED)), []
    for _ in range(400):
        _elapsed, targets, state = system.event(state)
        joint.append(len(targets) == 2)
    return all(joint[-60:]), state


def tolerance(ratio, coupling, cycle=False):
    """Largest slowdown that a pair holds, and the difference at that edge.

    The slowdown is found by bisection to ``1e-4``. The difference is that
    of a joint emission before its rise, as a share of the window. Under the
    cycle the Coherence of the pair has contracted it by a known factor,
    which is divided out.
    """
    low, high = 0.0, 0.95
    for _ in range(14):
        middle = 0.5 * (low + high)
        if _holds(ratio, coupling, middle, cycle)[0]:
            low = middle
        else:
            high = middle
    _held, state = _holds(ratio, coupling, low, cycle)
    apart = float(state[1] - state[0])
    if cycle:
        keep = COHERENCE_RETENTION
        apart /= (keep * (1.0 + 2.0 * coupling) - coupling) / (1.0 + coupling)
    return low, apart / window(coupling)


def _period(entries, longest):
    """Shortest period of ``entries``, at most ``longest``, or ``None``."""
    for period in range(1, longest + 1):
        if all(
            entries[place] == entries[place + period]
            for place in range(len(entries) - period)
        ):
            return period
    return None


def _emitters(system, state, events):
    state, record = np.array(state, dtype=float), []
    for _ in range(events):
        _elapsed, targets, state = system.event(state)
        record.append(targets)
    return record


def locked_pair(ratio, coupling, multiple, edge):
    """Period and emission counts of a pair beyond its tolerance ``edge``.

    Returns ``None`` when the slowdown is 0.9 or more. Otherwise the
    slowdown, the period in events or ``None``, and over one period the
    emissions of the faster unit, of the slower one and the joint ones.
    """
    slowdown = multiple * edge
    if slowdown >= 0.9:
        return None
    graph = weighted(nx.path_graph(2), coupling)
    system = _system(graph, ratio, False, intrinsic=(1.0, 1.0 - slowdown))
    record = _emitters(system, (model.RAISED, model.RAISED), 4000)
    period = _period(record[-1200:], 400)
    if period is None:
        return slowdown, None, None
    block = record[-period:]
    counts = (
        sum(0 in units for units in block),
        sum(1 in units for units in block),
        sum(len(units) == 2 for units in block),
    )
    return slowdown, period, counts


def locked_support(ratio, coupling, name):
    """Period, domains and emission counts of a support of unequal units.

    A domain is a set of units that emit in the same events of a period.
    """
    make, intrinsic = UNEQUAL_SUPPORTS[name]
    graph = weighted(make(), coupling)
    size = graph.number_of_nodes()
    system = _system(graph, ratio, False, intrinsic=intrinsic)
    record = _emitters(system, start(size, 0), 8000)
    period = _period(record[-2400:], 800)
    if period is None:
        return None, None
    block = record[-period:]
    marks = {}
    for unit in range(size):
        key = tuple(unit in units for units in block)
        marks.setdefault(key, []).append(unit)
    domains = sorted(marks.values())
    return period, [
        (units, sum(units[0] in emitted for emitted in block)) for units in domains
    ]


def _support_of(system):
    return nx.from_numpy_array((system.between > 0.0).astype(int))


def _angles(system, state):
    heights = (np.asarray(state) - system.sink) / (model.RAISED - system.sink)
    return (np.log(1.0 / heights) / system.turn) % 1.0


def created_pieces(ratio, relation, medium, seed):
    """Pieces that Coupling creates among equal units on ``medium``.

    Returns their sizes, whether every piece emits as one in each of its
    last five emissions, whether the pairs of the medium between two pieces
    stand more than a quarter turn apart or together, the number of
    distinct angles of the pieces and the pairs refused.
    """
    graph = MEDIA[medium]()
    size = graph.number_of_nodes()
    system = PressureAssemblyModel(graph, relation=relation, ratio=ratio)
    record, state = system.run(start(size, seed), 150 * size)
    pieces = [sorted(piece) for piece in nx.connected_components(_support_of(system))]
    as_one = True
    for piece in pieces:
        own = [
            units for _clock, units, _made, _kept in record if set(units) & set(piece)
        ]
        as_one = as_one and all(set(piece) <= set(units) for units in own[-5:])
    label = {unit: place for place, piece in enumerate(pieces) for unit in piece}
    turns = _angles(system, state)

    def gap(left, right):
        return abs((turns[left] - turns[right] + 0.5) % 1.0 - 0.5)

    index = {node: place for place, node in enumerate(graph)}
    between = [
        gap(index[left], index[right])
        for left, right in graph.edges
        if label[index[left]] != label[index[right]]
    ]
    apart = all(value > GATE or value < 1e-9 for value in between)
    stands = sorted(float(turns[piece[0]]) for piece in pieces)
    distinct = sum(
        1
        for place, value in enumerate(stands)
        if place == 0 or value - stands[place - 1] > 1e-9
    )
    return (
        sorted(len(piece) for piece in pieces),
        as_one,
        apart,
        distinct,
        system.refused,
    )


def created_tree(ratio, relation, medium, spread, draw):
    """Whether unequal rates complete one tree, and whether it emits as one."""
    graph = MEDIA[medium]()
    size = graph.number_of_nodes()
    system = PressureAssemblyModel(
        graph, relation=relation, ratio=ratio, intrinsic=rates(size, spread, draw)
    )
    record, _state = system.run(start(size, 0), 300 * size)
    support = _support_of(system)
    together = all(len(units) == size for _c, units, _m, _k in record[-10:])
    return nx.is_tree(support), nx.number_connected_components(support), together


def _cell(task):
    kind, arguments = task
    function = {
        "A": one_emission,
        "E": one_emission,
        "B": tolerance,
        "D1": created_pieces,
        "D2": created_tree,
        "Cs": locked_support,
    }[kind]
    return kind, arguments, function(*arguments)


def tasks(parts, ratios=None):
    """The cells of the declared grid for the regularities in ``parts``.

    With ``ratios`` every regularity runs at those sink ratios instead, on
    the rest of its declared grid.
    """
    every = RATIOS if ratios is None else tuple(ratios)
    cycled = RATIOS[1:] if ratios is None else tuple(ratios)
    some = LOCK_RATIOS if ratios is None else tuple(ratios)
    cells = []
    if "A" in parts:
        cells += [
            ("A", (ratio, coupling, support, seed, False))
            for ratio in every
            for coupling in COUPLINGS
            for support in SUPPORTS
            for seed in SEEDS
        ]
    if "E" in parts:
        cells += [
            ("E", (ratio, coupling, support, seed, True))
            for ratio in cycled
            for coupling in COUPLINGS
            for support in SUPPORTS
            for seed in SEEDS
        ]
    if "B" in parts:
        cells += [
            ("B", (ratio, coupling, cycle))
            for cycle in (False, True)
            for ratio in (cycled if cycle else every)
            for coupling in TOLERANCE_COUPLINGS
        ]
    if "C" in parts:
        cells += [
            ("Cs", (ratio, coupling, name))
            for ratio in some
            for coupling in LOCK_COUPLINGS
            for name in UNEQUAL_SUPPORTS
        ]
    if "D" in parts:
        cells += [
            ("D1", (ratio, relation, medium, seed))
            for ratio in some
            for relation in CREATED
            for medium in MEDIA
            for seed in SEEDS
        ]
        cells += [
            ("D2", (ratio, relation, medium, spread, draw))
            for ratio in some
            for relation in CREATED
            for medium in UNEQUAL_MEDIA
            for spread in SPREADS
            for draw in DRAWS
        ]
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--parts", default="ABCDE")
    parser.add_argument("--derived", action="store_true")
    options = parser.parse_args()
    cells = tasks(options.parts, DERIVED_RATIOS if options.derived else None)
    results = []
    with open(options.out, "w", encoding="utf-8") as sink:
        with ProcessPoolExecutor(options.jobs) as pool:
            for kind, arguments, outcome in pool.map(_cell, cells, chunksize=2):
                results.append([kind, list(arguments), outcome])
                print(json.dumps(results[-1]), file=sink, flush=True)
        if "C" in options.parts and not options.derived:
            for entry in _locked_pairs(results):
                results.append(entry)
                print(json.dumps(entry), file=sink, flush=True)
    print(len(results), "cells written to", options.out)


def _locked_pairs(results):
    """The pairs of regularity C, from the tolerances already found."""
    edges = {
        (arguments[0], arguments[1]): outcome[0]
        for kind, arguments, outcome in results
        if kind == "B" and not arguments[2]
    }
    for ratio in LOCK_RATIOS:
        for coupling in LOCK_COUPLINGS:
            edge = edges.get((ratio, coupling))
            if edge is None:
                edge = tolerance(ratio, coupling)[0]
            for multiple in LOCK_MULTIPLES:
                outcome = locked_pair(ratio, coupling, multiple, edge)
                yield ["Cp", [ratio, coupling, multiple], outcome]


if __name__ == "__main__":
    main()
