"""What the propositions of the floor rule set share: models for the survey.

The exchange of capacity on the pairs of a medium counts the emissions of
the pairs of a unit by their sum. The *share reading* divides each step by
the number of pairs of the unit that takes it. This module owns the model of
that reading, the own time that a unit lives between two of its emissions,
the units of a settled medium that take turns with no relation, with the
first order of their law, and the graph of a write that relates two units
within a reach on each of several circles.

Research evidence for the floor rule set; the set is not canonical. No engine
code runs here, and the module declares no reading.
"""

import networkx as nx
import numpy as np

from tests.operators import _floor_rate_exchange as rates
from tests.operators._floor_pressure_sweep import EVENTS_RATIO
from tests.operators._floor_proportions import ProportionExchangeModel

RISE, GATE = rates.RISE, rates.GATE


class ShareExchangeModel(ProportionExchangeModel):
    """The exchange in which a unit counts a pair as one over its pairs.

    At an instant a unit that does not emit rises by the rise to the share
    of its pairs that emit, and an emitter lowers by the rise to the share
    of its pairs that do not.
    """

    def __init__(self, support, **options):
        super().__init__(support, **options)
        ends = np.zeros(len(self.nodes))
        np.add.at(ends, self._left, 1.0)
        np.add.at(ends, self._right, 1.0)
        self.ends = ends

    def _after(self, held, last, fired):
        emitters = list(fired)
        self.emitted[emitters] += 1
        for unit in emitters:
            if self.clock > last[unit]:
                kept = self.clock - last[unit]
                took = self.band is None or kept >= (1.0 - self.band) * self.own[unit]
                self.keeps[unit] = not took
        inside = np.zeros(len(self.nodes), dtype=bool)
        inside[emitters] = True
        chosen = np.flatnonzero(inside[self._left] != inside[self._right])
        if not chosen.size:
            return
        left, right = self._left[chosen], self._right[chosen]
        emits = inside[left]
        riser, emitter = np.where(emits, right, left), np.where(emits, left, right)
        change = np.zeros(len(self.nodes))
        np.add.at(change, riser, 1.0 / self.ends[riser])
        np.subtract.at(change, emitter, 1.0 / self.ends[emitter])
        self.steps += float(chosen.size)
        self.intrinsic = self.intrinsic * self.exchange**change
        self.moved += change
        self.own = self.turn / (self.intrinsic * self.sinks)
        self.period[self.keeps] = self.own[self.keeps]


def units_on(graph, intrinsic, *, model=ProportionExchangeModel, full=0.1, **options):
    """The law with the exchange on the pairs of a medium, at supplied rates."""
    support = graph.copy()
    nx.set_edge_attributes(support, 0.0, "weight")
    settings = {
        "full": full,
        "step": 1.0,
        "intrinsic": np.asarray(intrinsic, float),
        "ratio": EVENTS_RATIO,
        "record": False,
        "band": GATE,
        "rhythm": True,
        "reading": "pairs",
    }
    settings.update(options)
    return model(support, **settings)


def lived(system, state, count):
    """The own time that each unit lived between two of its emissions.

    The own time of a unit advances at its rate, in the unit in which a unit
    alone lives one between two emissions. Returns one couple of a unit and
    an own time for each emission after the first of its unit over ``count``
    instants, the most that the logarithm of a rate moved at one instant,
    and the forms at the end.
    """
    size = len(system.nodes)
    since, seen = np.zeros(size), np.zeros(size, dtype=bool)
    found, most = [], 0.0
    for _ in range(count):
        pace = 1.0 / np.array(system.own, dtype=float)
        before = np.log(np.array(system.intrinsic, dtype=float))
        elapsed, fired, state = system.event(state)
        since += pace * elapsed
        for unit in fired:
            if seen[unit]:
                found.append((int(unit), float(since[unit])))
            seen[unit], since[unit] = True, 0.0
        after = np.log(np.array(system.intrinsic, dtype=float))
        most = max(most, float(np.abs(after - before).max()))
    return found, most, state


def turns(after, rise):
    """Gaps and period of units that take turns with no relation.

    ``after`` holds the rates of the units after their emissions, in the
    order of emission, on a medium in which every pair can relate. The gap
    of a unit is the time from its emission to that of the next one: the
    seventh statement of Proposition 50.
    """
    after = np.asarray(after, float)
    count = len(after)
    following = np.roll(after, -1)
    gaps = (rise / following - 1.0 / after) / (rise**count - 1.0)
    return gaps, float(gaps.sum())


def ahead(gaps):
    """For each unit, the shares of a period by which the others stand ahead.

    The share for another unit is the part of the period during which it
    has emitted since the unit did. Returns their sum for each unit.
    """
    gaps = np.asarray(gaps, float)
    count, period = len(gaps), float(gaps.sum())
    sums = np.zeros(count)
    for unit in range(count):
        waited = 0.0
        for step in range(1, count):
            waited += gaps[(unit + step - 1) % count]
            sums[unit] += 1.0 - waited / period
    return sums


def written(points, reach):
    """The relations of a write that reads circles, as a graph.

    ``points`` holds for each unit its place on each circle, in turns. Two
    units are related exactly when they stand less than ``reach`` apart on
    every circle.
    """
    points = np.asarray(points, float)
    if points.ndim == 1:
        points = points[:, None]
    apart = np.abs(points[:, None, :] - points[None, :, :]) % 1.0
    apart = np.minimum(apart, 1.0 - apart).max(axis=2)
    graph = nx.Graph()
    graph.add_nodes_from(range(len(points)))
    left, right = np.nonzero(np.triu(apart < reach, 1))
    graph.add_edges_from(zip(left.tolist(), right.tolist()))
    return graph


def reached(graph, unit, steps):
    """The units within a number of steps of a unit, itself included."""
    return len(nx.single_source_shortest_path_length(graph, unit, cutoff=steps))
