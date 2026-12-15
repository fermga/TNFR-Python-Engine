"""Exact model of the cycle of Emission, Coherence and Dissonance.

Under a floor on pressure every unit that emits then moves by the write of
Coherence: toward the conductance-weighted mean form of its neighbors, its
sink included, by the factor ``keep``. A unit related to an emitter that did
not emit, and which stands outside the gate of every emitter among its
relations, asks for Dissonance, which moves it away from that mean by the
reciprocal factor. All units of one stage move against the forms that their
neighbors had before it.

The model keeps its own account of the two rules of the registered grammar
that decide such a request. A unit needs a Coherence among its last
``window`` operators, and it holds at most ``capacity`` Dissonances that no
Coherence of its own has discharged. A refused unit keeps its form.

Angles are read on the cycle that a unit alone runs, from ``keep`` times
its raised height down to its floor. A Dissonance raises its unit, which
lowers the outflow of the units related to it: one that it brings to its
level emits in the next event, at the same instant.

No engine code runs: this is the independent side of the comparisons.
"""

import numpy as np

from tests.operators._floor_emission_model import FLOOR, RAISED
from tests.operators._floor_pressure_model import PressureFloorModel


class CycleModel(PressureFloorModel):
    """The floor on pressure with Coherence after each Emission and Dissonance.

    ``dissonance`` switches the requests of Dissonance, ``u4a`` and ``u2``
    the two rules that decide them. ``history`` holds the operators of each
    unit, ``debt`` its Dissonances not yet discharged, and ``log`` one entry
    per event: the units that emitted, those that executed Dissonance and
    those refused, each with the rules that refused it.
    """

    def __init__(
        self,
        support,
        *,
        keep,
        gate=0.25,
        dissonance=True,
        u4a=True,
        u2=True,
        capacity=2,
        window=6,
        **options,
    ):
        super().__init__(support, **options)
        self.keep, self.gate, self.dissonance = keep, gate, dissonance
        self.u4a, self.u2, self.capacity, self.context = u4a, u2, capacity, window
        size = len(self.nodes)
        self.history = [[] for _unit in range(size)]
        self.debt = [0] * size
        self.log = []

    def angles(self, state):
        """Angle of every form on the cycle of a unit alone."""
        top = self.keep * (RAISED - self.sink)
        turn = np.log(top / (FLOOR - self.sink))
        return np.log(top / (np.asarray(state, float) - self.sink)) / turn

    def rest(self, state):
        """Conductance-weighted mean form of the neighbors of every unit."""
        total = self.sinks + self.between.sum(axis=1)
        return (self.sinks * self.sink + self.between @ state) / total

    def event(self, state):
        elapsed, targets, raised = super().event(state)
        emitted = list(targets)
        settled = raised.copy()
        settled[emitted] = self.rest(raised)[emitted] + self.keep * (
            raised[emitted] - self.rest(raised)[emitted]
        )
        for unit in emitted:
            self.history[unit] += ["AL", "IL"]
            self.debt[unit] = max(0, self.debt[unit] - 1)

        dissonant, refused = [], []
        if self.dissonance:
            turns = self.angles(settled)
            for unit, related in enumerate(self.related):
                emitters = [other for other in related if other in targets]
                if unit in targets or not emitters:
                    continue
                apart = np.abs((turns[emitters] - turns[unit] + 0.5) % 1.0 - 0.5)
                if apart.min() <= self.gate:
                    continue
                rules = []
                if self.u4a and "IL" not in self.history[unit][-self.context :]:
                    rules.append("U4a")
                if self.u2 and self.debt[unit] >= self.capacity:
                    rules.append("U2")
                if rules:
                    refused.append((unit, tuple(rules)))
                else:
                    dissonant.append(unit)
            moved = settled.copy()
            moved[dissonant] = (
                self.rest(settled)[dissonant]
                + (settled[dissonant] - self.rest(settled)[dissonant]) / self.keep
            )
            for unit in dissonant:
                self.history[unit].append("OZ")
                self.debt[unit] += 1
            settled = moved
        self.log.append((targets, tuple(dissonant), tuple(refused)))
        return elapsed, targets, settled

    def run(self, state, events):
        """Return ``[(clock, emitters, dissonant, refused)]`` and the final forms."""
        state = np.array(state, dtype=float)
        clock, record = 0.0, []
        for _ in range(events):
            elapsed, targets, state = self.event(state)
            clock += elapsed
            record.append((clock, *self.log[-1]))
        return record, state
