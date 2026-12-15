"""Numerical model of floor emission with conductances that follow a law.

Units fall toward one held sink each and rise by the boost at their floor,
as in the exact model. Here every conductance of a declared potential
support also moves: it relaxes toward a gain times the form difference of
its two units. Forms and conductances advance together by classical RK4
with a located floor crossing. No engine code runs.

Two rows are available. In the mean row the pull on a unit is its capacity
times the conductance-weighted neighbor mean minus its form, as in the
default pressure. In the sum row the same pull is multiplied by the total
conductance of the unit, sink included, so the pull of the sink does not
depend on the relations of the unit.
"""

import math

import numpy as np

from tests.operators._floor_emission_model import BOOST, FLOOR, RAISED, RATIO, SINK

TOLERANCE = 1e-11


def ring(size):
    """Potential support of a ring: one relation between cyclic neighbors."""
    support = np.zeros((size, size))
    for unit in range(size):
        support[unit, (unit + 1) % size] = support[(unit + 1) % size, unit] = 1.0
    return support


def complete(size):
    return np.ones((size, size)) - np.eye(size)


def rotation(size, winding, coupling):
    """Forms of an approximate rotation: unit i fired winding * i / size ago."""
    rate = 1.0 / (1.0 + 2.0 * coupling)
    period = math.log(1.0 / (1.0 - RATIO)) / rate
    span = RAISED - SINK
    return np.array(
        [
            SINK + span * math.exp(-rate * period * ((winding * unit / size) % 1.0))
            for unit in range(size)
        ]
    )


class ConductanceModel:
    """Forms and conductances on a potential support.

    ``rate`` is the relaxation rate of a conductance and ``gain`` its target
    per unit of form difference. A zero rate holds the conductances. With a
    positive ``mix`` a unit that did not fire moves by that fraction toward
    the mean raised form of the firing units it has a positive conductance
    with. With a ``window``, a share of a turn, such a unit takes that mean
    when its angle lies within the window of a unit that just rose, and
    ``taken`` records those units by event. ``intrinsic`` gives every unit
    a rate of its own. ``share`` is the weight of the relations in the
    floor of a unit: at zero the floor reads its form, at one its whole
    outflow, and a unit that an emission brings to its floor emits at the
    same instant. ``ratio`` moves the sink, as in the exact model.
    """

    def __init__(
        self,
        support,
        *,
        rate,
        gain,
        row="mean",
        step=0.02,
        mix=0.0,
        window=None,
        intrinsic=None,
        share=0.0,
        ratio=RATIO,
    ):
        if row not in ("mean", "sum"):
            raise ValueError("row must be 'mean' or 'sum'")
        self.support = np.asarray(support, dtype=float)
        self.size = self.support.shape[0]
        self.rate, self.gain, self.row, self.step = rate, gain, row, step
        self.mix = mix
        self.window = window
        self.intrinsic = None if intrinsic is None else np.asarray(intrinsic, float)
        self.taken = []
        self.share = share
        self.ratio = ratio
        self.sink = RAISED - BOOST / ratio

    def margin(self, forms, conductance):
        """Distance of every unit from its floor, in the reading declared."""
        if not self.share:
            return forms - FLOOR
        excess = conductance.sum(axis=1) * forms - conductance @ forms
        return forms - FLOOR + self.share * excess

    def rates(self, forms, conductance):
        total = 1.0 + conductance.sum(axis=1)
        pull = (self.sink + conductance @ forms) / total - forms
        if self.row == "sum":
            pull = pull * total
        if self.intrinsic is not None:
            pull = pull * self.intrinsic
        difference = np.abs(forms[:, None] - forms[None, :])
        change = self.rate * (self.gain * difference - conductance) * self.support
        return pull, change

    def advance(self, forms, conductance, length):
        a1, b1 = self.rates(forms, conductance)
        a2, b2 = self.rates(forms + 0.5 * length * a1, conductance + 0.5 * length * b1)
        a3, b3 = self.rates(forms + 0.5 * length * a2, conductance + 0.5 * length * b2)
        a4, b4 = self.rates(forms + length * a3, conductance + length * b3)
        return (
            forms + length * (a1 + 2.0 * a2 + 2.0 * a3 + a4) / 6.0,
            conductance + length * (b1 + 2.0 * b2 + 2.0 * b3 + b4) / 6.0,
        )

    def run(self, forms, conductance, horizon, cut=None):
        """Advance for ``horizon``; ``cut`` is ``(time, i, j)`` for one loss.

        Returns the emission record ``[(time, units)]`` and the final forms
        and conductances. The loss sets one conductance to zero once and
        leaves the pair in the potential support.
        """
        forms = np.array(forms, dtype=float)
        conductance = np.array(conductance, dtype=float)
        clock, record = 0.0, []
        while clock < horizon:
            if cut is not None and clock >= cut[0]:
                conductance[cut[1], cut[2]] = conductance[cut[2], cut[1]] = 0.0
                cut = None
            firing = np.nonzero(self.margin(forms, conductance) <= TOLERANCE)[0]
            if firing.size:
                forms[firing] += BOOST
                while self.share:
                    opened = np.setdiff1d(
                        np.nonzero(self.margin(forms, conductance) <= TOLERANCE)[0],
                        firing,
                    )
                    if not opened.size:
                        break
                    forms[opened] += BOOST
                    firing = np.union1d(firing, opened)
                if self.mix or self.window is not None:
                    raised = forms.copy()
                    fired = np.zeros(self.size, dtype=bool)
                    fired[firing] = True
                    takers = []
                    for unit in np.nonzero(~fired)[0]:
                        sources = fired & (conductance[unit] > 0.0)
                        if not sources.any():
                            continue
                        mix = self.mix
                        if self.window is not None:
                            angle = math.log(
                                (RAISED - self.sink) / (raised[unit] - self.sink)
                            ) / math.log(1.0 / (1.0 - self.ratio))
                            if abs(angle - round(angle)) <= self.window:
                                mix = 1.0
                                takers.append(int(unit))
                        if mix:
                            mean = raised[sources].mean()
                            forms[unit] = (1.0 - mix) * raised[unit] + mix * mean
                    if takers:
                        self.taken.append((clock, tuple(takers)))
                record.append((clock, tuple(int(unit) for unit in firing)))
                continue
            length = min(self.step, horizon - clock)
            if cut is not None:
                length = min(length, max(cut[0] - clock, 1e-12))
            trial, moved = self.advance(forms, conductance, length)
            if self.margin(trial, moved).min() < -TOLERANCE:
                early, late = 0.0, length
                for _ in range(60):
                    length = 0.5 * (early + late)
                    trial, moved = self.advance(forms, conductance, length)
                    distance = self.margin(trial, moved).min()
                    if distance > TOLERANCE:
                        early = length
                    elif distance < -TOLERANCE:
                        late = length
                    else:
                        break
            forms, conductance, clock = trial, moved, clock + length
        return record, forms, conductance


def settled(record, size, since):
    """Firing counts and lags from the emissions at or after ``since``.

    Returns ``(counts, lags)``. ``lags[i]`` is the time from the last firing
    of unit ``i`` to the last firing of unit 0, over the last period of unit
    0, in ``[0, 1)``. ``lags`` is ``None`` when a unit fired fewer than four
    times.
    """
    times = {unit: [] for unit in range(size)}
    for clock, units in record:
        if clock >= since:
            for unit in units:
                times[unit].append(clock)
    counts = [len(times[unit]) for unit in range(size)]
    if min(counts) < 4:
        return counts, None
    period = float(np.mean(np.diff(times[0][-5:])))
    last = times[0][-1]
    lags = [
        float(((last - max(t for t in times[unit] if t <= last)) / period) % 1.0)
        for unit in range(size)
    ]
    return counts, lags


def alternation(coupling, ratio=RATIO):
    """Half period, lead and mean form difference of a pair in alternation.

    Solves the derived equation for ``tau``, the half period times the sink
    rate. Returns ``(tau, lead / boost, mean difference / boost)``.
    """

    def residual(tau):
        decay = math.exp(-(1.0 + 2.0 * coupling) * tau)
        tail = ratio * decay / (2.0 * (1.0 + decay))
        return (1.0 - ratio + tail) - (1.0 - ratio / 2.0 + tail) * math.exp(-tau)

    early, late = 1e-9, 60.0
    for _ in range(200):
        middle = 0.5 * (early + late)
        if residual(middle) < 0.0:
            early = middle
        else:
            late = middle
    decay = math.exp(-(1.0 + 2.0 * coupling) * late)
    lead = 1.0 / (1.0 + decay)
    mean = (1.0 - decay) / ((1.0 + decay) * (1.0 + 2.0 * coupling) * late)
    return late, lead, mean


def slow_fixed_point(gain, degree=1):
    """Conductance at which a relation of an alternating regular graph rests.

    Solves ``q = gain * boost * mean(degree * q)``, the slow limit of the law
    for two clusters in alternation whose units have ``degree`` relations.
    """
    early, late = 0.0, gain * BOOST
    for _ in range(200):
        middle = 0.5 * (early + late)
        if gain * BOOST * alternation(degree * middle)[2] > middle:
            early = middle
        else:
            late = middle
    return late
