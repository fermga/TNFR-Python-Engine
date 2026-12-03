"""Exact model of the set when a floor on pressure opens Emission.

A unit emits when its outflow falls to the value that it has at the floor of
a unit alone. The outflow of a unit is its sink conductance times its height
above the sink, plus the conductance-weighted excess of its form over the
forms of its relations. It is minus the pressure of the unit times its total
conductance, and the unit falls at its intrinsic rate times it. Without
relations the rule is the floor on form. An emission lowers the outflow of
every unit related to the emitter and can open its emission at once.

No engine code runs: this is the independent side of the comparisons.
"""

import numpy as np

from tests.operators._floor_emission_model import BOOST, FLOOR, RAISED
from tests.operators._floor_group_model import WeightedFloorModel


class PressureFloorModel(WeightedFloorModel):
    """The set with Emission at a floor of the outflow of a unit.

    ``share`` is the weight of the relations in that floor. At one the floor
    reads the whole outflow of the unit, at zero its form alone, and the
    flow keeps every relation in both cases.

    ``rise`` is the step of an exchange of capacity. At each event a unit
    related to units that emitted, and which did not emit at that instant,
    multiplies its capacity by it once for each of them, and each of them
    divides its own by it. ``exchanged`` counts those steps.
    """

    def __init__(self, support, *, share=1.0, rise=None, **options):
        super().__init__(support, **options)
        self.share, self.rise, self.exchanged = share, rise, 0

    def outflow(self, state):
        """Sink term plus the weighted excess of each form over its relations."""
        state = np.asarray(state, float)
        excess = self.between.sum(axis=1) * state - self.between @ state
        return self.sinks * (state - self.sink) + self.share * excess

    def margin(self, state):
        """Outflow of every unit above its level of emission."""
        return self.outflow(state) - self.sinks * (FLOOR - self.sink)

    def event(self, state):
        """Advance to the first unit at its level; raise it and those it opens."""
        state = np.array(state, dtype=float)
        late = 0.0
        if self.margin(state).min() > 1e-12:
            late = 0.02
            while self.margin(self.flow(state, late)).min() > 0.0:
                late *= 2.0
                if late > 1e6:
                    raise RuntimeError("no unit reaches its level")
            early = 0.0
            for _ in range(60):
                middle = 0.5 * (early + late)
                if self.margin(self.flow(state, middle)).min() > 0.0:
                    early = middle
                else:
                    late = middle
            state = self.flow(state, late)
        fired = []
        while True:
            opened = [
                int(unit)
                for unit in np.nonzero(self.margin(state) <= 1e-9)[0]
                if unit not in fired
            ]
            if not opened:
                break
            state[opened] += BOOST
            fired += opened
        self.receivers = self.adopters = ()
        if self.rise is not None:
            for unit, related in enumerate(self.related):
                sources = [other for other in related if other in fired]
                if sources and unit not in fired:
                    self.rate[unit] *= self.rise ** len(sources)
                    self.rate[sources] /= self.rise
                    self.exchanged += len(sources)
            self._prepare()
        return late, tuple(sorted(fired)), state


class OccurrenceModel(PressureFloorModel):
    """The floor on pressure with Coherence and Dissonance at each emission.

    A unit related to an emitter that did not emit moves its form by a write
    of pressure, with its neighbors held: toward the mean of its neighbors
    by the factor ``keep`` when it lies within ``gate`` of an emitter and
    ``coherence`` is on, and away from it by the reciprocal factor when it
    lies outside and ``dissonance`` is on. ``log`` records the units and
    the operator of each event.
    """

    def __init__(
        self, support, *, keep, gate=0.25, coherence=True, dissonance=True, **options
    ):
        super().__init__(support, **options)
        self.keep, self.gate = keep, gate
        self.coherence, self.dissonance = coherence, dissonance
        self.log = []

    def event(self, state):
        elapsed, targets, after = super().event(state)
        heights = (after - self.sink) / (model_span(self))
        turns = (np.log(1.0 / heights) / self.turn) % 1.0
        total = self.sinks + self.between.sum(axis=1)
        rest = (self.sinks * self.sink + self.between @ after) / total
        moves = {}
        for unit, related in enumerate(self.related):
            emitters = [other for other in related if other in targets]
            if unit in targets or not emitters:
                continue
            apart = np.abs((turns[emitters] - turns[unit] + 0.5) % 1.0 - 0.5).min()
            if apart <= self.gate and self.coherence:
                moves[unit] = ("IL", self.keep)
            elif apart > self.gate and self.dissonance:
                moves[unit] = ("OZ", 1.0 / self.keep)
        for unit, (_name, factor) in moves.items():
            after[unit] = rest[unit] + factor * (after[unit] - rest[unit])
        self.log.append((targets, {unit: name for unit, (name, _f) in moves.items()}))
        return elapsed, targets, after


def model_span(system):
    """Height of the raised form above the sink of ``system``."""
    return RAISED - system.sink
