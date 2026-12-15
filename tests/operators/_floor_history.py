"""The history of a medium: units made at the Expansions of the exchange.

Under the exchange of capacity a unit executes Expansion at an instant at
which one of its pairs emits and it does not. In a *history* it then makes a
unit: a copy of itself, in phase with it, with its form, its rate and its
memory, and with a pair to it. Three rules say which other pairs the new unit
has. Under ``mother`` it has none: the founding example of Expansion, and
what the registered derived member and the Coupling of a birth give. Under
``copy`` it also has a pair with every unit that its maker has a pair with.
Under ``insert`` it takes over the pairs of its maker with the emitters of
the instant, which its maker loses.

This module owns the counts of what a history writes (``cycles``,
``least_farthest``, ``chain_farthest``), the exact model that grows
(``History``), the starts, the reading of one history (``grow``) and the
declared reading of the histories. Exact models only: no engine code runs.

``python -m tests.operators._floor_history --out runs.jsonl`` runs the
declared histories once, and ``--read runs.jsonl`` prints the regularities.
"""

import argparse
import json
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np

from tests.operators import _floor_emission_model as model
from tests.operators import _floor_rate_exchange as rates
from tests.operators._floor_fast_model import FastRateExchangeModel
from tests.operators._floor_pressure_sweep import EVENTS_RATIO, start

RISE = rates.RISE
GATE = rates.GATE
MOST = rates.MOST
RULES = ("mother", "copy", "insert")
ORDERS = ("post", "pre")
FULL = (0.1, 0.3)
SHARES = (1.0, 0.1)
# The starts: two units with no relation, the second at these angles of its
# fall when the first has just emitted, and a ring and a torus of twelve
# equal units from seeds.
ANGLES = (0.4, 0.6)
RING, TORUS, SEEDS = 12, (3, 4), (2, 3)
# A history is followed up to this many units, by its rule, or over this many
# turns of a unit alone. It has ended when every unit emits at this many
# instants in a row, and an ended history is followed over that many more.
UNITS = {"mother": 512, "copy": 128, "insert": 512}
TURNS, ENDED, AFTER = 60.0, 12, 40
# Counts of units at which the shape of a history is read.
MARKS = (16, 32, 64, 128, 256, 512)
# A relation above this share of the full conductance is held.
HELD = 1e-9
# The deepest generation of a forest stays under this many times the natural
# logarithm of its units, where a chain has one generation for each unit.
LOG = 4.0


def cycles(units, pairs, pieces=1):
    """Independent cycles of a medium of ``units`` units in ``pieces`` pieces."""
    return pairs - units + pieces


def least_farthest(units, most):
    """Least steps to the farthest unit when no unit has more than ``most`` pairs."""
    if most < 3:
        return (units - 1) / 2.0
    return math.log(units / 3.0) / math.log(most - 1.0)


def chain_farthest(units, first_units, first_pairs):
    """Least steps to the farthest unit after insertions on ``first_pairs`` pairs."""
    return (units - first_units) / (2.0 * first_pairs)


def pair_start(angle):
    """Two units with one pair: the first has just emitted, the second fell ``angle``."""
    sink = model.RAISED - model.BOOST / EVENTS_RATIO
    span = model.RAISED - sink
    forms = np.array([sink + span, sink + span * math.exp(-angle)])
    return [(0, 1)], forms


def ring_start(size, seed):
    """A ring of ``size`` equal units from the forms of ``seed``."""
    pairs = [(unit, (unit + 1) % size) for unit in range(size)]
    return [tuple(sorted(pair)) for pair in pairs], start(size, seed)


def torus_start(rows, columns, seed):
    """A torus of ``rows`` by ``columns`` equal units from the forms of ``seed``."""
    pairs = set()
    for row in range(rows):
        for column in range(columns):
            unit = row * columns + column
            beside = row * columns + (column + 1) % columns
            below = ((row + 1) % rows) * columns + column
            pairs.add(tuple(sorted((unit, beside))))
            pairs.add(tuple(sorted((unit, below))))
    return sorted(pairs), start(rows * columns, seed)


class History:
    """A medium under the law whose units are made at its Expansions.

    ``pairs`` and ``forms`` give the first medium, of equal units with no
    relation. ``rule`` says which pairs a new unit has and ``order`` whether
    it takes the rate of its maker after the rise of the Expansion (``post``)
    or before it (``pre``). ``mother`` gives the maker of every unit that was
    made, ``births`` the clock, the maker, the emitters and the new unit of
    every birth, and ``clock`` the time of the law.
    """

    def __init__(self, pairs, forms, *, full, share, rule, order="post"):
        if rule not in RULES:
            raise ValueError(f"unknown rule {rule!r}")
        if order not in ORDERS:
            raise ValueError(f"unknown order {order!r}")
        self.full, self.share, self.rule, self.order = full, share, rule, order
        self.pairs = {tuple(sorted(pair)) for pair in pairs}
        size = len(forms)
        self.first = (size, len(self.pairs))
        self.system = self._model(
            np.zeros((size, size)), np.ones(size), np.full(size, np.nan), None
        )
        self.state = np.array(forms, dtype=float)
        self.mother, self.births, self.clock = {}, [], 0.0

    def _model(self, between, intrinsic, last, period):
        size = len(intrinsic)
        graph = nx.Graph()
        graph.add_nodes_from(range(size))
        for left, right in sorted(self.pairs):
            graph.add_edge(left, right, weight=float(between[left, right]))
        return FastRateExchangeModel(
            graph,
            full=self.full,
            step=self.share,
            intrinsic=np.array(intrinsic, dtype=float),
            ratio=EVENTS_RATIO,
            record=False,
            band=GATE,
            rhythm=True,
            reading="pairs",
            last=np.array(last, dtype=float),
            period=None if period is None else np.array(period, dtype=float),
        )

    def beside(self, unit):
        """The units that ``unit`` has a pair with."""
        return sorted(
            right if left == unit else left
            for left, right in self.pairs
            if unit in (left, right)
        )

    def depth(self, unit):
        """Generations between ``unit`` and a unit of the first medium."""
        count = 0
        while unit in self.mother:
            unit, count = self.mother[unit], count + 1
        return count

    def event(self, births=True):
        """One instant of the law, and the units that it makes.

        Returns the time to the instant, its emitters and the new units.
        """
        system = self.system
        before = system.intrinsic.copy()
        elapsed, fired, self.state = system.event(self.state)
        self.clock += elapsed
        if not births:
            return elapsed, fired, ()
        inside = set(fired)
        makers = {}
        for left, right in sorted(self.pairs):
            if (left in inside) == (right in inside):
                continue
            emitter, other = (left, right) if left in inside else (right, left)
            makers.setdefault(other, []).append(emitter)
        if not makers:
            return elapsed, fired, ()
        return elapsed, fired, self._make(makers, before)

    def _make(self, makers, before):
        system = self.system
        size = len(system.nodes)
        total = size + len(makers)
        between = np.zeros((total, total))
        between[:size, :size] = system.between
        intrinsic, state = list(system.intrinsic), list(self.state)
        last, period = list(system.last), list(system.period)
        keeps, emitted = list(system.keeps), list(system.emitted)
        pairs, made = set(self.pairs), []
        for place, maker in enumerate(sorted(makers)):
            child = size + place
            rate = system.intrinsic[maker] if self.order == "post" else before[maker]
            intrinsic.append(rate)
            state.append(self.state[maker])
            last.append(system.last[maker])
            period.append(system.period[maker])
            keeps.append(system.keeps[maker])
            emitted.append(system.emitted[maker])
            if self.rule == "copy":
                for other in self.beside(maker):
                    pairs.add(tuple(sorted((child, other))))
            elif self.rule == "insert":
                for emitter in makers[maker]:
                    pairs.discard(tuple(sorted((maker, emitter))))
                    pairs.add(tuple(sorted((child, emitter))))
                    held = between[maker, emitter]
                    between[child, emitter] = between[emitter, child] = held
                    between[maker, emitter] = between[emitter, maker] = 0.0
            pairs.add((maker, child))
            self.mother[child] = maker
            self.births.append((self.clock, maker, tuple(makers[maker]), child))
            made.append(child)
        self.pairs = pairs
        fresh = self._model(between, intrinsic, last, period)
        fresh.clock = system.clock
        fresh.keeps = np.array(keeps, dtype=bool)
        fresh.period[fresh.keeps] = fresh.own[fresh.keeps]
        fresh.emitted = np.array(emitted, dtype=int)
        fresh.refusals, fresh.breaks = system.refusals, system.breaks
        self.system, self.state = fresh, np.array(state, dtype=float)
        return tuple(made)

    def medium(self):
        """The medium as a graph of its units and its pairs."""
        graph = nx.Graph()
        graph.add_nodes_from(range(len(self.system.nodes)))
        graph.add_edges_from(self.pairs)
        return graph

    def shape(self):
        """Counts of the medium as it stands."""
        graph = self.medium()
        size = graph.number_of_nodes()
        pieces = nx.number_connected_components(graph)
        farthest = max(
            nx.diameter(graph.subgraph(part)) for part in nx.connected_components(graph)
        )
        system = self.system
        held = sum(
            1
            for left, right in self.pairs
            if system.between[left, right] > HELD * self.full
        )
        born = [pair for pair in self.pairs if self.mother.get(pair[1]) == pair[0]]
        kept = sum(
            1 for left, right in born if system.between[left, right] > HELD * self.full
        )
        depths = [self.depth(unit) for unit in range(size)]
        return {
            "units": size,
            "pairs": len(self.pairs),
            "cycles": cycles(size, len(self.pairs), pieces),
            "farthest": int(farthest),
            "degree": int(max(degree for _unit, degree in graph.degree)),
            "deepest": int(max(depths)),
            "generation": float(np.mean(depths)),
            "relations": int(held),
            "born pairs": [int(kept), len(born)],
            "clock": float(self.clock),
        }


def grow(history, units=None, turns=TURNS, marks=MARKS):
    """Follow ``history`` until it holds ``units`` units, ends or runs out.

    ``units`` is that of the rule of the history when it is not given.

    Returns how it stopped, its shape at the start, at every mark that it
    passes and at the end, the births by the generation of their maker, and
    for an ended history whether it made a unit over the instants that
    follow.
    """
    units = UNITS[history.rule] if units is None else units
    read = {"start": history.shape(), "marks": []}
    pending = [mark for mark in marks if read["start"]["units"] < mark <= units]
    whole, kind = 0, "turns"
    while history.clock < turns:
        _elapsed, fired, _made = history.event()
        size = len(history.system.nodes)
        while pending and size >= pending[0]:
            read["marks"].append([pending.pop(0), history.shape()])
        if size >= units:
            kind = "units"
            break
        whole = whole + 1 if len(fired) == size else 0
        if whole >= ENDED:
            kind = "ended"
            break
    read["kind"] = kind
    read["end"] = history.shape()
    by_depth = Counter(history.depth(maker) for _clock, maker, _e, _c in history.births)
    read["makers"] = {str(depth): count for depth, count in sorted(by_depth.items())}
    read["births"] = len(history.births)
    read["last birth"] = float(history.births[-1][0]) if history.births else None
    if kind == "ended":
        size, later, apart = len(history.system.nodes), 0, 0
        for _ in range(AFTER):
            _elapsed, fired, made = history.event()
            later += len(made)
            apart += len(fired) != size
        read["after"] = {"made": later, "instants apart": apart}
    return read


def run(rule, full, share, order, medium):
    """One declared history, from a pair, a ring or a torus.

    ``medium`` is ``("pair", angle)``, ``("ring", seed)`` or ``("torus", seed)``.
    """
    if medium[0] == "pair":
        pairs, forms = pair_start(medium[1])
    elif medium[0] == "ring":
        pairs, forms = ring_start(RING, medium[1])
    else:
        pairs, forms = torus_start(*TORUS, medium[1])
    history = History(pairs, forms, full=full, share=share, rule=rule, order=order)
    return grow(history)


def tasks(angles=ANGLES, seeds=SEEDS):
    """The declared histories."""
    media = (
        [("pair", angle) for angle in angles]
        + [("ring", seed) for seed in seeds]
        + [("torus", seed) for seed in seeds]
    )
    return [
        (rule, full, share, order, medium)
        for rule in RULES
        for full in FULL
        for share in SHARES
        for order in ORDERS
        for medium in media
    ]


def _cell(task):
    try:
        return task, run(*task)
    except Exception as error:  # a run that breaks is recorded and not repeated
        return task, {"error": repr(error)}


def _share(count, total, bar=1.0):
    return [int(count), int(total), bool(total and count >= bar * total)]


def regularities(results):
    """The declared regularities of the reading, and what is recorded."""
    read = [(task, found) for task, found in results if "error" not in found]
    found = {"histories": len(results), "broken": len(results) - len(read)}
    by_rule = {rule: [item for item in read if item[0][0] == rule] for rule in RULES}

    def shapes(item):
        return [shape for _count, shape in item[1]["marks"]] + [item[1]["end"]]

    kept = [
        item
        for rule in ("mother", "insert")
        for item in by_rule[rule]
        if all(shape["cycles"] == item[1]["start"]["cycles"] for shape in shapes(item))
    ]
    found["H1 no cycle is written"] = _share(
        len(kept), len(by_rule["mother"]) + len(by_rule["insert"])
    )
    ended = [item for item in read if item[1]["kind"] == "ended"]
    found["H2 an ended history stays ended"] = _share(
        sum(
            not item[1]["after"]["made"] and not item[1]["after"]["instants apart"]
            for item in ended
        ),
        len(ended),
    )
    forest = [(item, shape) for item in by_rule["mother"] for shape in shapes(item)]
    found["H3 the steps of a forest"] = _share(
        sum(
            shape["farthest"] <= item[1]["start"]["farthest"] + 2 * shape["deepest"]
            for item, shape in forest
        ),
        len(forest),
    )
    found["H4 no chain under the rule of the mother"] = _share(
        sum(
            all(
                shape["deepest"] <= LOG * math.log(shape["units"])
                for shape in shapes(item)
            )
            for item in by_rule["mother"]
        ),
        len(by_rule["mother"]),
    )
    chains = [item for item in by_rule["insert"] if item[1]["births"]]
    found["H5 inserted: in proportion"] = _share(
        sum(
            all(
                shape["farthest"]
                >= chain_farthest(
                    shape["units"],
                    item[1]["start"]["units"],
                    item[1]["start"]["pairs"],
                )
                and shape["degree"] <= max(item[1]["start"]["degree"], 2)
                for shape in shapes(item)
            )
            for item in chains
        ),
        len(chains),
    )
    found["H6 copied: within the first steps"] = _share(
        sum(
            all(
                shape["farthest"] <= max(item[1]["start"]["farthest"], 2)
                for shape in shapes(item)
            )
            for item in by_rule["copy"]
        ),
        len(by_rule["copy"]),
    )
    # Recorded with no criterion.
    table = {}
    for rule in RULES:
        for share in SHARES:
            for order in ORDERS:
                chosen = [
                    item[1]
                    for item in by_rule[rule]
                    if item[0][2] == share and item[0][3] == order
                ]
                table[f"{rule} share {share} {order}"] = {
                    "kinds": dict(
                        sorted(Counter(one["kind"] for one in chosen).items())
                    ),
                    "units": sorted(one["end"]["units"] for one in chosen),
                    "farthest": sorted(one["end"]["farthest"] for one in chosen),
                    "deepest": sorted(one["end"]["deepest"] for one in chosen),
                    "degree": sorted(one["end"]["degree"] for one in chosen),
                }
    found["by rule, share and order"] = table
    found["histories that make no unit"] = sum(not item[1]["births"] for item in read)
    found["ended"] = len(ended)
    found["units of the ended"] = sorted(item[1]["end"]["units"] for item in ended)
    born = [item[1]["end"]["born pairs"] for item in by_rule["mother"]]
    found["pairs of a maker and its unit that hold a relation"] = [
        int(sum(one[0] for one in born)),
        int(sum(one[1] for one in born)),
    ]
    full = [item for item in by_rule["mother"] if item[1]["kind"] == "units"]
    found["histories of the mother that reach their units"] = len(full)
    deep, mean = [], []
    for item in full:
        marks = dict(item[1]["marks"])
        last = max(marks)
        deep.append(
            [marks[32]["deepest"], marks[128]["deepest"], marks[last]["deepest"]]
        )
        mean.append(
            [
                round(marks[count]["generation"], 2)
                for count in MARKS
                if count in marks and count >= 32
            ]
        )
    found["deepest generation at 32, 128 and 512 units"] = sorted(deep)
    found["mean generation from 32 units on"] = sorted(mean)
    held = [
        item for item in by_rule["mother"] if item[0][2] == 1.0 and item[1]["births"]
    ]
    found["deepest generation at a share of one"] = dict(
        sorted(Counter(item[1]["end"]["deepest"] for item in held).items())
    )
    return found


def load(path):
    with open(path, encoding="utf-8") as lines:
        return [json.loads(line) for line in lines]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out")
    parser.add_argument("--read")
    parser.add_argument("--workers", type=int, default=6)
    arguments = parser.parse_args()
    if arguments.read:
        found = regularities(load(arguments.read))
        print(json.dumps(found, indent=1, default=lambda value: value.item()))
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
