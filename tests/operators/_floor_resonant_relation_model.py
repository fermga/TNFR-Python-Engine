"""Exact model of relations that follow the resonance of their two units.

The set runs under the floor on pressure. After the emissions of an instant
every relation with a unit that emitted is rewritten once. It moves by the
share ``step`` toward ``full`` times the weight of the angle between its two
units, read on their forms before any rise of that instant. The weight is
the registered phase affinity above its value at the bound of U3, over its
range inside that bound: one at equal angles, and zero from a quarter turn.
A unit that the rewritten relations bring to its level emits in a further
wave of the same instant. No engine code runs.

A pair resonates at a reading when its weight is positive. ``close_window``
returns the pairs that were read since its last call and resonated at every
reading, which is the organization of that stretch of events.

``resting_relation`` and ``largest_slowdown`` solve the state in which a
pair emits together at every emission with a relation at rest. They use the
linear flow of the pair alone and run no model. ``set_at_rest`` solves the
state in which a set with held relations emits as one, in the same way.
``rest_as_one`` and ``largest_stepping`` solve with it the state in which
every unit of a medium rests in one domain under the rule, and
``two_bands`` the slowdown between two bands of equal units that one domain
holds. ``reduced_pair`` is the model of two such bands as two units.
"""

import math

import networkx as nx
import numpy as np

from tests.operators._floor_emission_model import BOOST, FLOOR, RAISED, RATIO
from tests.operators._floor_pressure_model import PressureFloorModel

GATE = 0.25


def weight(apart, gate=GATE):
    """Weight of resonance of two units ``apart`` of a turn from each other.

    The registered affinity of two phases is one minus their difference
    over a half turn. At the bound of U3 it is ``1 - 2 gate``. The weight is
    that affinity above the bound, over what it can gain inside it.
    """
    affinity = 1.0 - 2.0 * apart
    return max(0.0, (affinity - (1.0 - 2.0 * gate)) / (2.0 * gate))


class ResonantRelationModel(PressureFloorModel):
    """The floor on pressure with conductances rewritten at emissions.

    The edges of ``support`` are the pairs that can be related, with their
    weights as the conductances at the start. ``full`` is the conductance of
    two units at equal angles. ``relations`` records the conductances after
    each event, unless ``record`` is off.
    """

    def __init__(self, support, *, full, step=1.0, gate=GATE, record=True, **options):
        super().__init__(support, **options)
        self.full, self.step, self.gate = full, step, gate
        self.pairs = tuple(
            (left, right)
            for left, others in enumerate(self.related)
            for right in others
            if left < right
        )
        self.record, self.relations = record, []
        self._open()

    def _open(self):
        """Start a window of readings at the present conductances."""
        size = len(self.nodes)
        self._read = np.zeros((size, size), dtype=int)
        self._heard = np.zeros((size, size), dtype=int)
        self._weights = np.zeros((size, size))
        self._low, self._high = self.between.copy(), self.between.copy()

    def mean_weights(self):
        """Mean weight read by every pair since the window opened.

        Zero for a pair that was not read. With a share of zero the relations
        are held, and this is the weight that the rule would read on them.
        """
        return np.divide(
            self._weights,
            self._read,
            out=np.zeros_like(self._weights),
            where=self._read > 0,
        )

    def close_window(self):
        """Resonant pairs and the widest move of a relation since the last call.

        A pair is resonant when it was read and its weight was positive at
        every reading. The move of a relation is the range of its values.
        """
        pairs = tuple(
            pair
            for pair in self.pairs
            if self._read[pair] and self._heard[pair] == self._read[pair]
        )
        moved = float((self._high - self._low).max())
        self._open()
        return pairs, moved

    def angles(self, state):
        """Angle of every form on the free fall of a unit alone, in turns."""
        return np.log((RAISED - self.sink) / (np.asarray(state) - self.sink)) / (
            self.turn
        )

    def _rewire(self):
        """Capacities and modes of the flow on the present conductances."""
        size = len(self.nodes)
        total = self.sinks + self.between.sum(axis=1)
        self.rate = self.intrinsic * total
        self._pull = self.between / total[:, None] - np.eye(size)
        self.fixed = np.linalg.solve(self._pull, -self.sink * self.sinks / total)
        self._prepare()

    def event(self, state):
        elapsed, targets, after = super().event(state)
        before = after.copy()
        before[list(targets)] -= BOOST
        turns = self.angles(before)
        fired, pending, written = list(targets), list(targets), set()
        while pending:
            for pair in self.pairs:
                if pair in written or not (pair[0] in pending or pair[1] in pending):
                    continue
                gap = abs(turns[pair[0]] - turns[pair[1]]) % 1.0
                goal = self.full * weight(min(gap, 1.0 - gap), self.gate)
                value = (1.0 - self.step) * self.between[pair] + self.step * goal
                self.between[pair] = self.between[pair[::-1]] = value
                written.add(pair)
                self._read[pair] += 1
                self._heard[pair] += goal > 0.0
                self._weights[pair] += goal / self.full
            self._rewire()
            pending = []
            while True:
                opened = [
                    int(unit)
                    for unit in np.nonzero(self.margin(after) <= 1e-9)[0]
                    if unit not in fired
                ]
                if not opened:
                    break
                after[opened] += BOOST
                fired += opened
                pending += opened
        np.minimum(self._low, self.between, out=self._low)
        np.maximum(self._high, self.between, out=self._high)
        if self.record:
            self.relations.append(self.between.copy())
        return elapsed, tuple(sorted(fired)), after


def locked_pair(slower, relation, ratio=RATIO):
    """Difference and angle of a pair that emits together at every emission.

    Rates one and ``1 - slower``, unit sink conductances and a held
    ``relation``. Returns the difference of the two forms at a joint
    emission, the angle between the two units there, and whether that
    difference fits the window in which one emission opens the other.
    """
    sink = RAISED - BOOST / ratio
    height, slow = FLOOR - sink, 1.0 - slower
    matrix = -np.array(
        [[1.0 + relation, -relation], [-slow * relation, slow * (1.0 + relation)]]
    )
    values, vectors = np.linalg.eig(matrix)
    inverse = np.linalg.inv(vectors)

    def following(apart):
        fast = height + relation * apart + BOOST
        modes = inverse @ np.array([fast, fast + apart])
        early, late = 0.0, 40.0
        for _ in range(60):
            middle = 0.5 * (early + late)
            low, high = (vectors @ (np.exp(values * middle) * modes)).real
            if low + relation * (low - high) > height:
                early = middle
            else:
                late = middle
        low, high = (vectors @ (np.exp(values * late) * modes)).real
        return float(high - low)

    apart = 0.01 * BOOST
    for _ in range(400):
        following_apart = following(apart)
        if abs(following_apart - apart) < 1e-14:
            break
        apart = following_apart
    low = height + relation * apart
    turn = math.log((RAISED - sink) / height)
    angle = math.log((low + apart) / low) / turn
    fits = apart <= relation * BOOST / (1.0 + 2.0 * relation) + 1e-12
    return apart, angle, fits


def _gain(slower, relation, full, ratio, gate):
    """What the rewriting adds to a held ``relation`` of a locked pair.

    ``None`` when the pair does not emit together at that relation.
    """
    _apart, angle, fits = locked_pair(slower, relation, ratio)
    return full * weight(angle, gate) - relation if fits else None


def resting_relation(slower, full, ratio=RATIO, gate=GATE, grid=120):
    """Conductance at which the relation of a locked pair rests, or ``None``.

    The largest relation, at most ``full``, that the rewriting leaves
    unchanged while the pair emits together: the one that a relation started
    at ``full`` comes down to. The rewriting lowers a relation above it, so
    it is located by scanning down from ``full`` to the first relation that
    the rewriting no longer lowers, and then by bisection.
    """
    above = full
    gain = _gain(slower, above, full, ratio, gate)
    if gain is None:
        return None
    if gain >= 0.0:
        return full
    for relation in np.linspace(full, 0.0, grid + 1)[1:-1]:
        relation = float(relation)
        gain = _gain(slower, relation, full, ratio, gate)
        if gain is None:
            # The pair holds together down to a relation between the two.
            low, high = relation, above
            for _ in range(40):
                middle = 0.5 * (low + high)
                if _gain(slower, middle, full, ratio, gate) is None:
                    low = middle
                else:
                    high = middle
            relation, gain = high, _gain(slower, high, full, ratio, gate)
            if gain is None or gain < 0.0:
                return None
        if gain >= 0.0:
            low, high = relation, above
            for _ in range(40):
                middle = 0.5 * (low + high)
                if _gain(slower, middle, full, ratio, gate) >= 0.0:
                    low = middle
                else:
                    high = middle
            return 0.5 * (low + high)
        above = relation
    return None


def largest_slowdown(full, ratio=RATIO, gate=GATE):
    """Largest slowdown at which the relation of a pair has a state of rest."""
    early, late = 0.0, 0.5
    for _ in range(17):
        middle = 0.5 * (early + late)
        if resting_relation(middle, full, ratio, gate) is None:
            late = middle
        else:
            early = middle
    return early


def set_at_rest(intrinsic, between, ratio=RATIO):
    """Period and forms of a set that emits as one with held relations.

    ``between`` holds the conductances inside the set, whose units have unit
    sink conductances and the rates ``intrinsic``. The state is the fixed
    point of the linear flow over one period followed by the rise of every
    unit, with the period at which the first unit reaches its level. Returns
    that period, the heights of the forms above the sink before the
    emission, the angle of each, and whether the units at their level open
    every other one. No model runs.
    """
    sink = RAISED - BOOST / ratio
    level, turn = FLOOR - sink, math.log((RAISED - sink) / (FLOOR - sink))
    between = np.asarray(between, float)
    size = len(between)
    stiff = np.eye(size) + np.diag(between.sum(axis=1)) - between
    values, vectors = np.linalg.eig(-np.asarray(intrinsic, float)[:, None] * stiff)
    inverse = np.linalg.inv(vectors)

    def before(period):
        flow = ((vectors * np.exp(values * period)) @ inverse).real
        return np.linalg.solve(np.eye(size) - flow, np.full(size, BOOST)) - BOOST

    early, late = 1e-3, 1e3
    for _ in range(120):
        middle = math.sqrt(early * late)
        if (stiff @ before(middle) - level).min() > 0.0:
            early = middle
        else:
            late = middle
    heights = before(late)
    margin, fired = stiff @ heights - level, []
    while True:
        opened = [
            unit for unit in range(size) if unit not in fired and margin[unit] <= 1e-9
        ]
        if not opened:
            break
        fired += opened
        margin = margin - BOOST * between[:, opened].sum(axis=1)
    angles = np.log((RAISED - sink) / heights) / turn
    return late, heights, angles, len(fired) == size


def rest_as_one(intrinsic, full, medium, ratio=RATIO, gate=GATE, rounds=4000):
    """State of rest in which every unit emits at every emission, or ``None``.

    ``medium`` holds one where two units can be related and zero elsewhere.
    From the full conductance on every pair of the medium, each round solves
    the set at rest with its relations held and then rewrites every relation
    to ``full`` times the weight of its angle. Returns the relations, the
    period and the angles when a round leaves the relations unchanged, and
    ``None`` when a round finds a unit that the others do not open. A state
    of rest that these rounds do not reach is not found. No model runs.
    """
    medium = np.asarray(medium, float)
    between = full * medium
    for _ in range(rounds):
        period, _heights, angles, opens = set_at_rest(intrinsic, between, ratio)
        if not opens:
            return None
        gap = np.abs(angles[:, None] - angles[None, :]) % 1.0
        gap = np.minimum(gap, 1.0 - gap)
        goal = full * np.clip(1.0 - gap / gate, 0.0, None) * medium
        if np.abs(goal - between).max() < 1e-12:
            return between, period, angles
        between = goal
    return None


def largest_stepping(medium, full, ratio=RATIO, gate=GATE, steps=12):
    """Largest stepping of rates at which every unit rests in one domain.

    The rates fall evenly from one to one minus the stepping, in the order
    of the units of ``medium``. Found by bisection with ``rest_as_one``.
    """
    size = len(medium)
    low, high = 0.0, 0.95
    for _ in range(steps):
        middle = 0.5 * (low + high)
        rates = np.linspace(1.0, 1.0 - middle, size)
        if rest_as_one(rates, full, medium, ratio, gate) is None:
            high = middle
        else:
            low = middle
    return low


def two_bands(first, second, full, ratio=RATIO, gate=GATE, steps=12):
    """Largest slowdown of a slower band with both bands at rest in one domain.

    ``first`` units of rate one and ``second`` units of rate one minus the
    slowdown, on a complete medium. Found by bisection with ``rest_as_one``.
    """
    size = first + second
    medium = np.ones((size, size)) - np.eye(size)
    low, high = 0.0, 0.99
    for _ in range(steps):
        middle = 0.5 * (low + high)
        rates = np.array([1.0] * first + [1.0 - middle] * second)
        if rest_as_one(rates, full, medium, ratio, gate) is None:
            high = middle
        else:
            low = middle
    return low


def reduced_pair(first, second, rates, *, full, step, ratio=RATIO, relation=0.0):
    """Two bands of equal units as two units of the same law.

    A band of ``first`` units of rate ``rates[0]`` and one of ``second``
    units of rate ``rates[1]``, every unit of one related to every unit of
    the other. The two units have the sink conductances ``first`` and
    ``second``, the rates of the bands over those numbers, and one relation
    that follows the rule with ``first * second * full``. ``relation`` is
    the sum of the relations between the bands at the start.
    """
    pair = nx.path_graph(2)
    pair[0][1]["weight"] = relation
    return ResonantRelationModel(
        pair,
        full=first * second * full,
        step=step,
        sinks=(first, second),
        intrinsic=(rates[0] / first, rates[1] / second),
        ratio=ratio,
        record=False,
    )
