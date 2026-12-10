"""The exact models of the stage rule and of the exchange, in less time.

The models of ``_floor_stage_units`` and ``_floor_rate_exchange`` find the
time of an instant by sixty halvings of an interval and flow the whole
medium at each of them, read the pairs of the medium one by one, and solve
the modes of the flow after every wave of an instant. The classes of this
module run the same law and return the same numbers:

* the halvings far from the instant are flowed together, once, and each is
  decided by the side of the instant on which it lies; only the halvings
  close to it flow the medium one by one, with the arithmetic of the parent;
* the pairs of a wave are rewritten together, each by the arithmetic of
  the parent;
* the modes are solved once at the end of an instant, and only when a
  relation or a rate has moved since they were last solved.

A halving is far when the margin of the first unit at its level is clear of
zero there: ``CLEAR`` is a thousand times the rounding of a flow, which
moves that margin by about ``1e-16``. When a far halving does not have the
sign of its side, every halving of the instant flows the medium as in the
parent. ``search="halving"`` does so at every instant. No engine code runs.
"""

import numpy as np

from tests.operators import _floor_rate_exchange as rates
from tests.operators import _floor_stage_units as stage
from tests.operators._floor_emission_model import BOOST, FLOOR

SEARCHES = ("replay", "halving")
# A margin this far from zero keeps its sign under the rounding of a flow.
CLEAR = 1e-13
# The times at which the parent first looks for a unit at its level.
DOUBLES = 0.02 * 2.0 ** np.arange(8.0)


class FastStageModel(stage.StageRelationModel):
    """``StageRelationModel`` with the same numbers in less time.

    ``search`` is ``"replay"`` or ``"halving"``, and ``flows`` counts the
    flows of the medium that the searches evaluate. The conductance of a
    pair at one stage is read once, when the model is built, and the sink
    conductances are held. A reader of ``words`` and the exchange of the
    floor on pressure are not served.
    """

    def __init__(self, support, *, search="replay", **options):
        super().__init__(support, **options)
        if search not in SEARCHES:
            raise ValueError(f"unknown search {search!r}")
        if self.words is not None:
            raise ValueError("the fast model serves no reader of words")
        if self.rise is not None:
            raise ValueError("the fast model serves no rise of the pressure floor")
        self.search, self.flows = search, 0
        self._left = np.array([pair[0] for pair in self.pairs], dtype=int)
        self._right = np.array([pair[1] for pair in self.pairs], dtype=int)
        self._scale = np.array([self.scale(pair) for pair in self.pairs], dtype=float)
        self._solved = None

    def _margin(self, state, total, level):
        """``margin`` of the parent, on the row sums ``total`` of the relations."""
        excess = total * state - self.between @ state
        return self.sinks * (state - self.sink) + self.share * excess - level

    def _weight(self, apart):
        """``weight`` of the parent on an array of distances."""
        gain = ((1.0 - 2.0 * apart) - (1.0 - 2.0 * self.gate)) / (2.0 * self.gate)
        return np.where(gain > 0.0, gain, 0.0)

    def _close(self, lowest, above, height, late, depth):
        """An interval around the crossing whose ends are clear of zero.

        ``lowest`` gives the lowest margin at a time up to the rounding of
        a flow. ``above`` and ``late`` hold the crossing between them, with
        the margin ``height`` above zero at the first and ``depth`` at the
        second. The crossing is found by false position with the weight of
        a retained end halved. On a side where no clear margin is found the
        interval reaches the end of the search, so that every halving of
        that side flows the medium.
        """
        left, right, up, down = above, late, height, depth
        lift, drop, point, side = height, depth, late, 0
        for _ in range(60):
            if not lift > drop:
                break
            point = left + (right - left) * (lift / (lift - drop))
            if not left < point < right:
                point = 0.5 * (left + right)
                if not left < point < right:
                    break
            value = lowest(point)
            if value > 0.0:
                left, up, lift = point, value, value
                if side > 0:
                    drop *= 0.5
                side = 1
            else:
                right, down, drop = point, value, value
                if side < 0:
                    lift *= 0.5
                side = -1
            if abs(value) < 0.125 * CLEAR:
                break
        slope = (up - down) / (right - left)
        reach = max(2.0 * CLEAR / slope, 16.0 * np.spacing(point))
        low, step = 0.0, reach
        while True:
            end = point - step
            if end <= above:
                if height >= CLEAR:
                    low = above
                break
            if lowest(end) >= CLEAR:
                low = end
                break
            step *= 4.0
        high, step = late, reach
        while True:
            end = point + step
            if end >= late:
                break
            if lowest(end) <= -CLEAR:
                high = end
                break
            step *= 4.0
        return low, high

    def _time(self, state, total, level, first):
        """Time to the first unit at its level, and the forms at that time."""
        modes = self.inverse @ (state - self.fixed)
        values, vectors, fixed = self.values, self.vectors, self.fixed
        between, sinks, sink, share = self.between, self.sinks, self.sink, self.share

        def forms(time):
            return (vectors @ (modes * np.exp(values * time))).real + fixed

        def lowest(time):
            self.flows += 1
            form = forms(time)
            excess = total * form - between @ form
            return (sinks * (form - sink) + share * excess - level).min()

        replay = self.search == "replay"
        late, above, height, depth = 0.02, 0.0, first, None
        if replay:
            # The margins as one product on the modes: the numbers of
            # ``lowest`` up to the rounding of a flow, at a part of its time.
            weights = share * (np.diag(total) - between)
            weights[np.diag_indices(len(total))] += sinks
            lead = (weights @ vectors) * modes
            rest = weights @ fixed - sinks * sink - level

            def near(time):
                return ((lead @ np.exp(values * time)).real + rest).min()

            def together(times):
                grid = np.exp(np.multiply.outer(values, np.asarray(times)))
                return ((lead @ grid).real + rest[:, None]).min(axis=0)

            found = together(DOUBLES)
            below = np.flatnonzero(found <= 0.0)
            count = int(below[0]) + 1 if below.size else len(DOUBLES)
            if np.all(np.abs(found[:count]) >= 0.5 * CLEAR):
                if count > 1:
                    above, height = float(DOUBLES[count - 2]), float(found[count - 2])
                late = float(DOUBLES[count - 1])
                if below.size:
                    depth = float(found[count - 1])
                else:
                    above, height, late = late, float(found[-1]), 2.0 * late
        while depth is None:
            value = lowest(late)
            if not value > 0.0:
                depth = value
                break
            above, height = late, value
            late *= 2.0
            if late > 1e6:
                raise RuntimeError("no unit reaches its level")
        early, done = 0.0, 0
        if replay:
            low, high = self._close(near, above, height, late, depth)
            times, start, end = [], early, late
            for _ in range(60):
                middle = 0.5 * (start + end)
                if not start < middle < end or low <= middle <= high:
                    break
                times.append(middle)
                if middle < low:
                    start = middle
                else:
                    end = middle
            if times:
                found, sides = together(times), np.asarray(times) < low
                if np.all(np.where(sides, found, -found) >= 0.5 * CLEAR):
                    early, late, done = start, end, len(times)
        for _ in range(60 - done):
            middle = 0.5 * (early + late)
            if middle <= early or middle >= late:
                # The halvings left would flow the medium at an end again.
                break
            if lowest(middle) > 0.0:
                early = middle
            else:
                late = middle
        return late, forms(late)

    def _write(self, turns, wave, written):
        """Rewrite once every relation with a unit of the wave."""
        chosen = np.flatnonzero(~written & (wave[self._left] | wave[self._right]))
        if not chosen.size:
            return
        left, right = self._left[chosen], self._right[chosen]
        gap = np.abs(turns[left] - turns[right]) % 1.0
        share = self._weight(np.minimum(gap, 1.0 - gap))
        if self.rhythm:
            first, second = self.period[left], self.period[right]
            short, long = np.minimum(first, second), np.maximum(first, second)
            share = share * self._weight(1.0 - short / long)
        goal = self._scale[chosen] * share
        value = (1.0 - self.step) * self.between[left, right] + self.step * goal
        self.between[left, right] = value
        self.between[right, left] = value
        written[chosen] = True
        self._read[left, right] += 1
        self._heard[left, right] += share > 0.0
        self._weights[left, right] += share

    def _after(self, held, last, fired):
        """What a subclass does when the instant has closed."""

    def _solve(self):
        """Solve the modes of the flow when a relation or a rate has moved."""
        if (
            self._solved is not None
            and np.array_equal(self._solved[0], self.between)
            and np.array_equal(self._solved[1], self.intrinsic)
        ):
            return
        self._rewire()
        self._solved = (self.between.copy(), np.array(self.intrinsic, dtype=float))

    def event(self, state):
        held, last = self.between.copy(), self.last.copy()
        state = np.array(state, dtype=float)
        level = self.sinks * (FLOOR - self.sink)
        total = self.between.sum(axis=1)
        elapsed = 0.0
        first = self._margin(state, total, level).min()
        if first > 1e-12:
            elapsed, state = self._time(state, total, level, first)
        fired = []
        while True:
            opened = [
                int(unit)
                for unit in np.nonzero(self._margin(state, total, level) <= 1e-9)[0]
                if unit not in fired
            ]
            if not opened:
                break
            state[opened] += BOOST
            fired += opened
        self.receivers = self.adopters = ()
        fired, after = sorted(fired), state
        self.clock += elapsed
        before = after.copy()
        before[fired] -= BOOST
        turns = self.stages(before)
        wave = np.zeros(len(self.nodes), dtype=bool)
        wave[fired] = True
        written = np.zeros(len(self.pairs), dtype=bool)
        emitted, pending = set(fired), bool(fired)
        while pending:
            self._write(turns, wave, written)
            total = self.between.sum(axis=1)
            wave[:] = False
            pending = False
            while True:
                opened = [
                    int(unit)
                    for unit in np.nonzero(self._margin(after, total, level) <= 1e-9)[0]
                    if unit not in emitted
                ]
                if not opened:
                    break
                after[opened] += BOOST
                fired += opened
                emitted.update(opened)
                wave[opened] = True
                pending = True
        for unit in fired:
            if self.clock > self.last[unit]:
                kept = self.clock - self.last[unit]
                if self.band is None or kept >= (1.0 - self.band) * self.own[unit]:
                    self.period[unit] = kept
                else:
                    self.refusals += 1
                    self.breaks += int(bool(self.period[unit] != self.own[unit]))
                    self.period[unit] = self.own[unit]
            self.last[unit] = self.clock
        np.minimum(self._low, self.between, out=self._low)
        np.maximum(self._high, self.between, out=self._high)
        if self.record:
            self.relations.append(self.between.copy())
        fired = tuple(sorted(fired))
        self._after(held, last, fired)
        self._solve()
        return elapsed, fired, after


class FastRateExchangeModel(FastStageModel, rates.RateExchangeModel):
    """``RateExchangeModel`` with the same numbers in less time."""

    def _after(self, held, last, fired):
        """The exchange of the instant, with the arithmetic of the parent."""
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
        share = np.ones(chosen.size)
        if self.reading == "relations":
            share = held[left, right] / self._scale[chosen]
            moves = ~(share <= 0.0)
            left, right, share = left[moves], right[moves], share[moves]
        emits = inside[left]
        change = np.zeros(len(self.nodes))
        np.add.at(change, np.where(emits, right, left), share)
        np.subtract.at(change, np.where(emits, left, right), share)
        for part in share.tolist():
            self.steps += part
        if change.any():
            self.intrinsic = self.intrinsic * self.exchange**change
            self.moved += change
            self.own = self.turn / (self.intrinsic * self.sinks)
            self.period[self.keeps] = self.own[self.keeps]
