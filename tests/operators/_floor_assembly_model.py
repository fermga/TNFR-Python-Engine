"""Exact model of floor emission in which emissions create relations.

Units start without relations on a declared medium of possible partners.
When a unit emits, every possible partner that lies inside the window of
its angle, and that no chain of relations yet joins to it, becomes related
to it by a declared conductance. This is the admission of the registered
Coupling: two units inside a quarter turn that belong to different
components, with every relation they already have inside the quarter turn
as well. With ``two_way``, the registered default, that is asked of the
emitter, of its partner and of the units already related to the emitter;
without it, of the emitter alone. A related unit inside the window then
takes the emitted form, and one outside it moves by ``mix`` toward it.
Coupling comes first, so a new relation acts at the event that creates it. No
engine code runs.

The capacity of a unit is its intrinsic rate times its total conductance,
its sink included, so it follows the relations of the unit.

With ``hold`` off a related unit never takes the emitted form. ``exchange``
is a rise of capacity: at each emission every related unit that did not
emit multiplies its intrinsic rate by it and the emitter divides its own
by it once for each such unit.
"""

import numpy as np

from tests.operators._floor_emission_model import BOOST, FLOOR, RAISED, RATIO


class AssemblyModel:
    """Units on a medium; ``relation`` is the conductance of a created relation."""

    def __init__(
        self,
        medium,
        *,
        relation,
        intrinsic=1.0,
        window=0.25,
        mix=0.0,
        ratio=RATIO,
        hold=True,
        exchange=None,
        two_way=True,
    ):
        self.nodes = tuple(medium)
        size = len(self.nodes)
        index = {node: place for place, node in enumerate(self.nodes)}
        self.possible = tuple(
            tuple(sorted(index[other] for other in medium[node])) for node in self.nodes
        )
        self.relation, self.window, self.mix = relation, window, mix
        self.hold, self.exchange, self.two_way = hold, exchange, two_way
        self.refused = 0
        self.intrinsic = np.broadcast_to(np.asarray(intrinsic, float), (size,)).copy()
        self.sink = RAISED - BOOST / ratio
        self.turn = float(np.log((RAISED - self.sink) / (FLOOR - self.sink)))
        self.between = np.zeros((size, size))
        self.created = ()
        self.takers = ()
        self._prepare()

    def _prepare(self):
        """Modes of the flow on the present relations."""
        size = len(self.nodes)
        total = 1.0 + self.between.sum(axis=1)
        pull = self.between / total[:, None] - np.eye(size)
        self.fixed = np.linalg.solve(pull, -self.sink / total)
        rate = self.intrinsic * total
        self.values, self.vectors = np.linalg.eig(rate[:, None] * pull)
        self.inverse = np.linalg.inv(self.vectors)

    def flow(self, state, time):
        modes = self.inverse @ (state - self.fixed)
        return (self.vectors @ (modes * np.exp(self.values * time))).real + self.fixed

    def inside(self, form):
        """Whether ``form`` lies within the window of a unit that just rose."""
        angle = float(np.log((RAISED - self.sink) / (form - self.sink)) / self.turn)
        return abs(angle - round(angle)) <= self.window

    def apart(self, first, second):
        """Share of a turn between the angles of two forms."""
        span = RAISED - self.sink
        gap = float(np.log((second - self.sink) / (first - self.sink)) / self.turn)
        gap = abs(gap) % 1.0
        return min(gap, 1.0 - gap) if span > 0.0 else gap

    def bounded(self, unit, forms):
        """Whether every relation of ``unit`` lies inside the window."""
        return all(
            self.apart(forms[unit], forms[other]) <= self.window
            for other in np.nonzero(self.between[unit] > 0.0)[0]
        )

    def admits(self, emitter, partner, forms):
        """The registered admission of a relation between two close units."""
        if not self.bounded(emitter, forms):
            return False
        if not self.two_way:
            return True
        related = np.nonzero(self.between[emitter] > 0.0)[0]
        return self.bounded(partner, forms) and all(
            self.bounded(int(other), forms) for other in related
        )

    def components(self):
        """Label of the component of each unit under the present relations."""
        size = len(self.nodes)
        label = list(range(size))
        for start in range(size):
            if label[start] != start:
                continue
            pending = [start]
            while pending:
                unit = pending.pop()
                for other in np.nonzero(self.between[unit] > 0.0)[0]:
                    if label[other] != start and other != start:
                        label[other] = start
                        pending.append(int(other))
        return label

    def event(self, state):
        """Advance to the next emission, create relations and then hold."""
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
        raised = after.copy()

        # Coupling comes first: a new relation acts at the event that creates it.
        created = []
        label = self.components()
        for emitter in targets:
            for partner in self.possible[emitter]:
                if partner in targets or label[partner] == label[emitter]:
                    continue
                if not self.inside(raised[partner]):
                    continue
                if not self.admits(emitter, partner, raised):
                    self.refused += 1
                    continue
                self.between[emitter, partner] = self.relation
                self.between[partner, emitter] = self.relation
                created.append((emitter, partner))
                old = label[partner]
                label = [label[emitter] if value == old else value for value in label]

        takers = []
        for unit in range(len(self.nodes)):
            if unit in targets:
                continue
            sources = [
                emitter for emitter in targets if self.between[unit, emitter] > 0
            ]
            if not sources:
                continue
            mix = self.mix
            if self.hold and self.inside(raised[unit]):
                mix = 1.0
                takers.append(unit)
            if mix:
                mean = float(np.mean(raised[sources]))
                after[unit] = (1.0 - mix) * raised[unit] + mix * mean
            if self.exchange is not None:
                self.intrinsic[unit] *= self.exchange ** len(sources)
                self.intrinsic[sources] /= self.exchange
        self.created, self.takers = tuple(created), tuple(takers)
        if created or self.exchange is not None:
            self._prepare()
        return late, targets, after

    def run(self, state, events):
        """Return ``[(clock, emitters, created, takers)]`` and the final forms."""
        state = np.array(state, dtype=float)
        clock, record = 0.0, []
        for _ in range(events):
            elapsed, targets, state = self.event(state)
            clock += elapsed
            record.append((clock, targets, self.created, self.takers))
        return record, state
