"""Exact arithmetic model of Emission at a local floor on a small graph.

Every unit has one held sink. Between events the forms follow the linear
form row, solved here in closed form from the eigenvectors of its generator.
When a form reaches its floor it rises by the boost. No engine code runs:
the model is the independent side of the comparisons with the research law.

The event search assumes that a form at its floor is still falling, which
holds when ``coupling * degree * ratio < 1 - ratio`` for every unit, with
``ratio`` the boost over the distance from the raised form to the sink.

With a positive ``mix`` every unit related to an emitter, and not itself
emitting at that time, receives: it moves by that fraction toward the mean
of the raised forms of its emitting neighbors.

``ratio`` moves the sink: it is the boost over the distance from the raised
form to the sink. ``intrinsic`` gives every unit the capacity of the set, its
intrinsic rate times its total conductance, in place of ``capacity``.

``window`` is a share of a turn. The angle of a unit is the share of its
free fall from the raised form to the floor that its form has covered. A
receiver whose angle lies within the window of that of its emitters, which
is zero, takes their raised form: a mix of one. The others keep ``mix``.

``exchange`` is a rise of capacity. At each event every unit related to an
emitter, and not itself emitting, multiplies its capacity by it once per
emitter, and the emitter multiplies its own by ``lowering`` once per such
unit. ``lowering`` is the reciprocal of the rise unless given. ``rate``
holds the capacities.
"""

import numpy as np

SINK, FLOOR, BOOST = -0.6, -0.1, 0.5
RAISED = FLOOR + BOOST
RATIO = BOOST / (RAISED - SINK)


class FloorEmissionModel:
    """Units on ``graph`` joined by ``coupling``; unit conductance to a sink."""

    def __init__(
        self,
        graph,
        coupling,
        capacity=None,
        mix=0.0,
        ratio=RATIO,
        intrinsic=None,
        window=None,
        exchange=None,
        lowering=None,
    ):
        self.nodes = tuple(graph)
        size = len(self.nodes)
        index = {node: place for place, node in enumerate(self.nodes)}
        self.mix = mix
        self.window = window
        self.exchange = exchange
        self.lowering = lowering
        if exchange is not None and lowering is None:
            self.lowering = 1.0 / exchange
        self.adopters = ()
        self.related = tuple(
            tuple(sorted(index[other] for other in graph[node])) for node in self.nodes
        )
        between = np.zeros((size, size))
        for left, right in graph.edges:
            between[index[left], index[right]] = coupling
            between[index[right], index[left]] = coupling
        rate = np.ones(size) if capacity is None else np.asarray(capacity, float)
        total = 1.0 + between.sum(axis=1)
        if intrinsic is not None:
            rate = np.asarray(intrinsic, float) * total
        self.sink = RAISED - BOOST / ratio
        self.turn = float(np.log((RAISED - self.sink) / (FLOOR - self.sink)))
        self.rate = np.array(rate, dtype=float)
        self._pull = between / total[:, None] - np.eye(size)
        self.fixed = np.linalg.solve(self._pull, -self.sink / total)
        self._prepare()
        self.admissible = bool(np.all(between.sum(axis=1) * ratio < 1.0 - ratio))

    def _prepare(self):
        """Modes of the flow at the present capacities."""
        self.values, self.vectors = np.linalg.eig(self.rate[:, None] * self._pull)
        self.inverse = np.linalg.inv(self.vectors)

    def flow(self, state, time):
        modes = self.inverse @ (state - self.fixed)
        return (self.vectors @ (modes * np.exp(self.values * time))).real + self.fixed

    def angle(self, form):
        """Share of the free fall from the raised form covered at ``form``."""
        return np.log((RAISED - self.sink) / (form - self.sink)) / self.turn

    def inside(self, form):
        """Whether ``form`` lies within the window of a unit that just rose."""
        angle = float(self.angle(form))
        return min(angle, 1.0 - angle) <= self.window

    def event(self, state):
        """Advance to the first floor crossing; raise every unit at its floor."""
        late = 0.02
        while self.flow(state, late).min() > FLOOR:
            late *= 2.0
            if late > 1e6:
                raise RuntimeError("no unit reaches its floor")
        early = 0.0
        for _ in range(44):
            middle = 0.5 * (early + late)
            if self.flow(state, middle).min() > FLOOR:
                early = middle
            else:
                late = middle
        after = self.flow(state, late)
        targets = tuple(int(unit) for unit in np.nonzero(after <= FLOOR + 1e-9)[0])
        after[list(targets)] += BOOST
        self.receivers = ()
        self.adopters = ()
        if self.mix or self.window is not None:
            raised = after.copy()
            receivers, adopters = [], []
            for unit, related in enumerate(self.related):
                sources = [other for other in related if other in targets]
                if not sources or unit in targets:
                    continue
                mix = self.mix
                if self.window is not None and self.inside(raised[unit]):
                    mix = 1.0
                    adopters.append(unit)
                if mix:
                    mean = float(np.mean(raised[sources]))
                    after[unit] = (1.0 - mix) * raised[unit] + mix * mean
                    receivers.append(unit)
            self.receivers = tuple(receivers)
            self.adopters = tuple(adopters)
        if self.exchange is not None:
            for unit, related in enumerate(self.related):
                sources = [other for other in related if other in targets]
                if not sources or unit in targets:
                    continue
                self.rate[unit] *= self.exchange ** len(sources)
                self.rate[sources] *= self.lowering
            self._prepare()
        return late, targets, after

    def run(self, state, events):
        state = np.array(state, dtype=float)
        clock, record = 0.0, []
        for _ in range(events):
            elapsed, targets, state = self.event(state)
            clock += elapsed
            record.append((clock, targets))
        return record, state

    def trace(self, state, events):
        """Like ``run``, with the receivers and the forms after each event."""
        state = np.array(state, dtype=float)
        clock, record = 0.0, []
        for _ in range(events):
            elapsed, targets, state = self.event(state)
            clock += elapsed
            record.append((clock, targets, self.receivers, state.copy()))
        return record

    def follow(self, state, events):
        """Like ``run``, with the units that took the emitted form each time."""
        state = np.array(state, dtype=float)
        clock, record = 0.0, []
        for _ in range(events):
            elapsed, targets, state = self.event(state)
            clock += elapsed
            record.append((clock, targets, self.adopters))
        return record, state


def firing_phases(record, size, reference=0):
    """Period of the reference unit and the firing lag of each unit in it.

    Returns ``(period, jitter, lags, counts)`` from the recorded events:
    ``lags[i]`` is the time from the last firing of unit ``i`` to the last
    firing of the reference, over the period, in ``[0, 1)``.
    """
    times = {unit: [] for unit in range(size)}
    for clock, targets in record:
        for unit in targets:
            times[unit].append(clock)
    counts = tuple(len(times[unit]) for unit in range(size))
    spans = np.diff(times[reference][-6:])
    period = float(spans.mean())
    last = times[reference][-1]
    lags = tuple(
        float(((last - max(t for t in times[unit] if t <= last)) / period) % 1.0)
        for unit in range(size)
    )
    return period, float(spans.std()), lags, counts
