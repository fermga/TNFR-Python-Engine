"""Exact model of floor emission with an echo of form sampled by the clock.

Every ``interval`` of the clock each unit records its form. At every
``every``-th sample, once nine samples exist, the echo replaces each form
``x`` by ``(1 - alpha)^2 x + alpha (1 - alpha) x_4 + alpha x_8``, where
``x_4`` and ``x_8`` are its own forms four and eight samples before the
newest one. The newest sample is taken before the echo, as in the general
runtime of the engine. No engine code runs.
"""

from collections import deque

import numpy as np

from tests.operators._floor_emission_model import FLOOR, FloorEmissionModel


class EchoModel(FloorEmissionModel):
    """Floor emission with clock samples of form and an echo of them."""

    def __init__(
        self, graph, coupling, *, interval, every=4, alpha=0.5, offset=0.0, **options
    ):
        super().__init__(graph, coupling, **options)
        self.interval, self.every, self.alpha = interval, every, alpha
        self.samples = deque(maxlen=9)
        self.clock = 0.0
        self.next_sample = offset + interval
        self.count = 0

    def sample(self, state):
        """Record the forms and, when due, return their echo."""
        self.samples.append(state.copy())
        self.count += 1
        if self.every and self.count % self.every == 0 and len(self.samples) == 9:
            kept = (1.0 - self.alpha) ** 2
            near = self.alpha * (1.0 - self.alpha)
            return kept * state + near * self.samples[4] + self.alpha * self.samples[0]
        return state

    def advance(self, state, horizon, kick=None):
        """Run to ``horizon``; ``kick`` is ``(time, unit, amount)``, applied once.

        Returns the emission record ``[(time, units)]`` and the final forms.
        """
        state = np.array(state, dtype=float)
        record = []
        while self.clock < horizon:
            wait = self.next_sample - self.clock
            if kick is not None and self.clock <= kick[0] < self.clock + wait:
                gap = kick[0] - self.clock
                if self.flow(state, gap).min() > FLOOR:
                    state = self.flow(state, gap)
                    state[kick[1]] += kick[2]
                    self.clock, kick = kick[0], None
                    continue
            if self.flow(state, wait).min() > FLOOR:
                state = self.sample(self.flow(state, wait))
                self.clock = self.next_sample
                self.next_sample += self.interval
            else:
                elapsed, targets, state = self.event(state)
                self.clock += elapsed
                record.append((self.clock, targets))
        return record, state
