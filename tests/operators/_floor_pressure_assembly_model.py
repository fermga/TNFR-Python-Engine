"""Exact model of relations created at emissions under a floor on pressure.

The rule of creation is that of ``AssemblyModel``. When units reach their
levels, each of them becomes related to every possible partner inside the
window of its angle that no chain of relations joins to it and that the
registered admission accepts. Here a unit emits when its outflow, and not
its form, falls to the level of a unit alone. The creation therefore reads
the forms before any rise, and it changes the outflows of its two units.
The units that stand at their levels on the new support then emit, together
with those that their emission opens. A creation can lift its emitter above
its level: no unit then emits at that instant and the flow goes on.

``exchange`` is the rise of an exchange of capacity. At each event a unit
related to units that emitted, and which did not emit at that instant,
multiplies its intrinsic rate by it once for each of them, and each of them
divides its own by it.

No engine code runs: this is the independent side of the comparisons.
"""

import numpy as np

from tests.operators._floor_assembly_model import AssemblyModel
from tests.operators._floor_emission_model import BOOST, FLOOR


class PressureAssemblyModel(AssemblyModel):
    """Units on a medium whose emissions open at a floor of their outflow.

    ``share`` is the weight of the relations in that floor, as in
    ``PressureFloorModel``. ``stalled`` counts the creations after which no
    unit stood at its level, and ``exchanged`` the steps of the exchange.
    """

    def __init__(self, medium, *, share=1.0, **options):
        options.setdefault("hold", False)
        super().__init__(medium, **options)
        if self.hold or self.mix:
            raise ValueError("the model runs creation without holding or Reception")
        self.share, self.stalled, self.exchanged = share, 0, 0

    def margin(self, state):
        """Outflow of every unit above its level of emission."""
        state = np.asarray(state, float)
        excess = self.between.sum(axis=1) * state - self.between @ state
        return (state - FLOOR) + self.share * excess

    def _reach(self, state):
        """Advance by the flow to the first unit at its level."""
        if self.margin(state).min() <= 1e-12:
            return 0.0, state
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
        return late, self.flow(state, late)

    def _create(self, state):
        """Relate the units at their levels to their admissible partners."""
        targets = tuple(int(unit) for unit in np.nonzero(self.margin(state) <= 1e-9)[0])
        created = []
        label = self.components()
        for emitter in targets:
            for partner in self.possible[emitter]:
                if partner in targets or label[partner] == label[emitter]:
                    continue
                if self.apart(state[emitter], state[partner]) > self.window:
                    continue
                if not self.admits(emitter, partner, state):
                    self.refused += 1
                    continue
                self.between[emitter, partner] = self.relation
                self.between[partner, emitter] = self.relation
                created.append((emitter, partner))
                old = label[partner]
                label = [label[emitter] if value == old else value for value in label]
        if created:
            self._prepare()
        return created

    def event(self, state):
        """Advance to the next emission, creating relations on the way."""
        state = np.array(state, dtype=float)
        elapsed, created, fired = 0.0, [], []
        while not fired:
            late, state = self._reach(state)
            elapsed += late
            made = self._create(state)
            created += made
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
            if not fired:
                if not made:
                    raise RuntimeError("a unit at its level did not emit")
                self.stalled += 1
        if self.exchange is not None:
            steps = 0
            for unit in range(len(self.nodes)):
                sources = [
                    emitter for emitter in fired if self.between[unit, emitter] > 0
                ]
                if sources and unit not in fired:
                    self.intrinsic[unit] *= self.exchange ** len(sources)
                    self.intrinsic[sources] /= self.exchange
                    steps += len(sources)
            if steps:
                self.exchanged += steps
                self._prepare()
        self.created, self.takers = tuple(created), ()
        return elapsed, tuple(sorted(fired)), state
