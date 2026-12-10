"""The second resonance: the law when it reads periods in a whole proportion.

The write of a relation reads the stages and the periods of its two units,
each stage on the cycle of its own unit. Two units whose periods stand in a
whole proportion ``k`` hold one lag only on the circle of the quicker of
the two, which is the ``k``-th part of the cycle of the slower. The
*reading of proportions* counts the stage of the slower unit ``k`` times
and reads by how much ``k`` periods of the quicker miss the period of the
slower, in turns of that circle. At ``k = 1`` it is the write as it stands,
to the last digit.

The module owns the lags of a pair on a circle, the reading of a pair, the
exact models with supplied rates and with the exchange of capacity (as it
stands, or counted on the circle of the pair), the bound on the steps along
relations that read circles, the runs of the declared reading and its
regularities. Exact models only: no engine code runs.

``python -m tests.operators._floor_proportions --out runs.jsonl`` makes the
declared reading once. ``--read runs.jsonl`` prints its regularities.
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np

from tests.operators import _floor_nearness as near
from tests.operators import _floor_turn_currents as currents
from tests.operators import _floor_unit_times as times
from tests.operators._floor_fast_model import FastRateExchangeModel
from tests.operators._floor_pressure_sweep import EVENTS_RATIO, start, weighted

# The reach of the weight of the write, the band of the gate of a period and
# the share of the full conductance above which a pair holds a relation.
REACH, BAND, HELD = near.REACH, near.BAND, near.HELD
# Two emissions closer than this are one instant.
SAME = 1e-9
# The declared grid: the starts, the conductances and the shares of a step.
SEEDS = (5, 6)
FULL = (0.1, 0.3)
SHARES = (1.0, 0.1)
# The staircase: own periods of the slower of two units, and its instants.
STAIR = (1.50, 6.50, 0.01)
STAIR_INSTANTS = 800
# The stretches of the staircase that the criteria read, from a whole number,
# and the proportions at which a relation is expected to last.
ABOVE, BELOW = (0.01, 0.10), (0.01, 0.10)
LASTING = (2, 3)
# The towers: sets of rungs, the draws of each and the instants of a unit.
RUNGS = (
    (1, 2, 4),
    (1, 2, 4, 8),
    (1, 2, 4, 8, 16),
    (1, 3, 9),
    (1, 2, 6),
    (1, 3, 6),
    (2, 3, 6),
    (1, 2, 3),
    (1, 2, 3, 6),
    (1, 1, 2, 2),
)
DOUBLINGS = ((1, 2, 4), (1, 2, 4, 8))
JOINED = (2, 3, 6)
DRAWS = tuple(range(10, 20))
SLOWER = (0.01, 0.05)
TOWER_INSTANTS = 400
# The media in which every pair can relate: sizes, kinds of periods, windows.
SIZES = (12, 24, 48)
KINDS = (
    ("rungs", (1.0, 2.0, 4.0), 0.05),
    ("rungs", (1.0, 2.0, 3.0, 4.0, 6.0), 0.05),
    ("spread", 8.0),
)
WINDOWS, WINDOW = 4, 60
WRITES = ("proportion", "present")
# The exchange of capacity: own periods of the slower of two units, the laws,
# the sets of rungs under the counted exchange and the instants of a unit.
EXCHANGE = (1.1, 6.0, 0.1)
LAWS = ("stands", "write", "counted")
COUNTED = ((1, 2, 4), (1, 1, 2, 2), (1, 2, 3), (1, 2, 4, 8))
EXCHANGE_INSTANTS = 500
# How close a proportion stands to a whole number to be that number.
EXACT, CLOSE = 0.001, 0.01


def whole(short, long):
    """The whole number of periods ``short`` nearest to one period ``long``."""
    ratio = np.asarray(long, float) / np.asarray(short, float)
    return np.maximum(1.0, np.rint(ratio))


def miss(short, long):
    """Turns of the circle of a pair by which the quicker misses the slower.

    ``k`` periods of the quicker unit against one of the slower, counted in
    turns of the ``k``-th part of the slower period.
    """
    count = whole(short, long)
    return count * np.abs(
        1.0 - count * np.asarray(short, float) / np.asarray(long, float)
    )


def lags(first, second, shift, turn, emissions=24):
    """Lags of a pair on a circle of ``turn``, at the emissions of both units.

    One unit emits at the multiples of ``first`` and the other at ``shift``
    plus the multiples of ``second``. At an emission of one unit the lag is
    the time since the last emission of the other, counted with one sign
    for the two units and in turns of the circle. Returns the distinct
    lags. The arithmetic is that of the arguments, so fractions give exact
    lags.
    """
    found = set()
    for index in range(1, emissions + 1):
        since = (index * first - shift) % second
        found.add((since % turn) / turn)
        since = (shift + index * second) % first
        found.add(((-since) % turn) / turn)
    return sorted(found)


def read_pair(stages, periods, reach=REACH):
    """What the reading of proportions gives a pair.

    Returns the whole proportion of its periods, the distance of its two
    units on the circle of the pair, the turns by which the quicker misses
    the slower, and the weight of the write.
    """
    (one, two), (first, second) = stages, periods
    short, long = min(first, second), max(first, second)
    count = float(whole(short, long))
    left = count if first > second else 1.0
    right = count if second > first else 1.0
    gap = abs(left * one - right * two) % 1.0
    apart = min(gap, 1.0 - gap)
    missed = float(miss(short, long))
    weight = max(0.0, 1.0 - apart / reach) * max(0.0, 1.0 - missed / reach)
    return count, apart, missed, weight


def bound(reach=REACH, circles=1, rhythms=1):
    """The most steps between two units along relations that read circles.

    Two units are related when they stand less than ``reach`` apart on each
    of ``circles`` circles, and the units hold ``rhythms`` rhythms, each
    with circles of its own. No more than ``(1 / reach) ** circles`` units
    of one rhythm stand pairwise unrelated, and the units of a shortest
    path that are two steps apart or more are unrelated.
    """
    apart = rhythms * int(np.floor((1.0 / reach) ** circles + 1e-9))
    return 2 * apart - 1


class _Proportions:
    """The write of a model, reading the proportion of the periods of a pair."""

    def __init__(self, support, **options):
        super().__init__(support, **options)
        if not self.rhythm:
            raise ValueError("the reading of proportions reads the periods: rhythm")

    def _closed(self, chosen, count_left, count_right):
        """What a subclass keeps of the turns that the units of a pair close."""

    def _write(self, turns, wave, written):
        """Rewrite once every relation with a unit of the wave."""
        chosen = np.flatnonzero(~written & (wave[self._left] | wave[self._right]))
        if not chosen.size:
            return
        left, right = self._left[chosen], self._right[chosen]
        first, second = self.period[left], self.period[right]
        short, long = np.minimum(first, second), np.maximum(first, second)
        count = np.maximum(1.0, np.rint(long / short))
        count_left = np.where(first > second, count, 1.0)
        count_right = np.where(second > first, count, 1.0)
        gap = np.abs(count_left * turns[left] - count_right * turns[right]) % 1.0
        share = self._weight(np.minimum(gap, 1.0 - gap))
        share = share * self._weight(count * np.abs(1.0 - count * short / long))
        self._closed(chosen, count_left, count_right)
        goal = self._scale[chosen] * share
        value = (1.0 - self.step) * self.between[left, right] + self.step * goal
        self.between[left, right] = value
        self.between[right, left] = value
        written[chosen] = True
        self._read[left, right] += 1
        self._heard[left, right] += share > 0.0
        self._weights[left, right] += share


class ProportionStageModel(_Proportions, currents.CountedStageModel):
    """The law with the memory and supplied rates, reading proportions."""


class ProportionExchangeModel(_Proportions, FastRateExchangeModel):
    """The exchange of capacity on the pairs, with proportions read by the write.

    As it stands the exchange moves one step at a pair of which one unit
    emits. With ``counted`` it counts on the circle of the pair, as the write
    does: at each of its emissions the slower unit of a pair in the
    proportion ``k`` closes ``k`` turns of that circle and the quicker one.
    At an instant the unit that closes fewer turns rises by the difference
    of the two counts, and the other lowers by it. At ``k = 1`` that is the
    exchange as it stands.
    """

    def __init__(self, support, *, counted=False, **options):
        super().__init__(support, **options)
        if counted and self.reading != "pairs":
            raise ValueError("the counted exchange is that of the pairs of the medium")
        self.counted = counted
        self._turns = np.ones((len(self.pairs), 2))

    def _closed(self, chosen, count_left, count_right):
        self._turns[chosen, 0] = count_left
        self._turns[chosen, 1] = count_right

    def _after(self, held, last, fired):
        if not self.counted:
            super()._after(held, last, fired)
            return
        emitters = list(fired)
        self.emitted[emitters] += 1
        for unit in emitters:
            if self.clock > last[unit]:
                kept = self.clock - last[unit]
                took = self.band is None or kept >= (1.0 - self.band) * self.own[unit]
                self.keeps[unit] = not took
        inside = np.zeros(len(self.nodes), dtype=bool)
        inside[emitters] = True
        chosen = np.flatnonzero(inside[self._left] | inside[self._right])
        if not chosen.size:
            return
        left, right = self._left[chosen], self._right[chosen]
        closed_left = np.where(inside[left], self._turns[chosen, 0], 0.0)
        closed_right = np.where(inside[right], self._turns[chosen, 1], 0.0)
        change = np.zeros(len(self.nodes))
        np.add.at(change, left, closed_right - closed_left)
        np.add.at(change, right, closed_left - closed_right)
        self.steps += float(np.abs(closed_left - closed_right).sum())
        if change.any():
            self.intrinsic = self.intrinsic * self.exchange**change
            self.moved += change
            self.own = self.turn / (self.intrinsic * self.sinks)
            self.period[self.keeps] = self.own[self.keeps]


def _options(periods, full, share, reach):
    return {
        "full": full,
        "step": share,
        "intrinsic": 1.0 / np.asarray(periods, float),
        "ratio": EVENTS_RATIO,
        "record": False,
        "band": BAND,
        "rhythm": True,
        "gate": reach,
    }


def supplied(periods, full, share=1.0, reach=REACH, write="proportion"):
    """Units of the own periods ``periods`` that can all relate, rates supplied.

    ``write`` is ``proportion`` for the reading of proportions and
    ``present`` for the write as it stands.
    """
    support = weighted(nx.complete_graph(len(periods)), 0.0)
    options = _options(periods, full, share, reach)
    if write == "present":
        return currents.CountedStageModel(support, **options)
    return ProportionStageModel(support, **options)


def exchanged(periods, full, law, share=1.0, reach=REACH):
    """Units that can all relate under the exchange of capacity on the pairs.

    ``law`` is ``stands`` for the write and the exchange as they stand,
    ``write`` for the reading of proportions with the exchange as it
    stands, and ``counted`` for both on the circle of the pair.
    """
    support = weighted(nx.complete_graph(len(periods)), 0.0)
    options = _options(periods, full, share, reach)
    if law == "stands":
        return FastRateExchangeModel(support, reading="pairs", **options)
    return ProportionExchangeModel(
        support, reading="pairs", counted=law == "counted", **options
    )


def follow(system, state, instants):
    """Follow a model over ``instants`` instants of emission.

    Returns the times of emission of every unit, the lowest and the highest
    share of the full conductance that each pair held over the last half,
    the lowest and the highest rate of every unit there, and the state.
    """
    size = len(system.nodes)
    emitted = [[] for _ in range(size)]
    low, high = np.full((size, size), np.inf), np.zeros((size, size))
    slow, quick = np.full(size, np.inf), np.zeros(size)
    clock = 0.0
    for index in range(instants):
        elapsed, fired, state = system.event(state)
        clock += elapsed
        for unit in fired:
            emitted[unit].append(clock)
        if 2 * index >= instants:
            held = system.between / system.full
            np.minimum(low, held, out=low)
            np.maximum(high, held, out=high)
            rates = np.asarray(system.intrinsic, float)
            np.minimum(slow, rates, out=slow)
            np.maximum(quick, rates, out=quick)
    return emitted, low, high, slow, quick, state


def rhythms(emitted):
    """Mean period of every unit over the last half of its emissions.

    Returns the means and, for each unit, the spread of its periods over
    their mean. A unit with fewer than three periods there gives none.
    """
    mean, spread = [], []
    for instants in emitted:
        gaps = np.diff(np.asarray(instants[len(instants) // 2 :], float))
        if gaps.size < 3:
            raise ValueError("a unit emitted too few times to read its rhythm")
        mean.append(float(gaps.mean()))
        spread.append(float(gaps.std() / gaps.mean()))
    return np.asarray(mean), np.asarray(spread)


def graphs(low, high):
    """The pairs that held a relation at some instant, and throughout.

    Returns the shape of both graphs, as ``shape`` of the nearness gives it.
    """
    sometimes, always = np.asarray(high) > HELD, np.asarray(low) > HELD
    np.fill_diagonal(sometimes, False)
    np.fill_diagonal(always, False)
    return near.shape(sometimes), near.shape(always)


def stair(period, full, share, seed, instants=STAIR_INSTANTS):
    """Two units with supplied rates, the slower of the own period ``period``.

    Returns the proportion of their mean periods, the spread of the periods
    of each, the lowest and the highest share of the full conductance that
    they held over the last half, the share of the emissions of the slower
    that fall at an instant of the quicker, and the refusals.
    """
    system = supplied((1.0, period), full, share)
    emitted, low, high, _slow, _quick, _state = follow(system, start(2, seed), instants)
    mean, spread = rhythms(emitted)
    quick, slow = (np.asarray(part, float) for part in emitted)
    late = slow[len(slow) // 2 :]
    joint = np.mean([np.min(np.abs(quick - when)) < SAME for when in late])
    return {
        "proportion": float(mean[1] / mean[0]),
        "steady": float(spread[1]),
        "uneven": float(spread[0]),
        "low": float(low[0, 1]),
        "high": float(high[0, 1]),
        "joint": float(joint),
        "refusals": int(system.refusals),
    }


def tower_periods(rungs, draw):
    """Own periods of a set of rungs: the first exact, the others a little slower."""
    chance = np.random.default_rng([4100, draw, len(rungs), int(sum(rungs))])
    slower = chance.uniform(*SLOWER, len(rungs))
    slower[0] = 0.0
    return (np.asarray(rungs, float) * (1.0 + slower)).tolist()


def tower(rungs, draw, full, seed, law="supplied"):
    """A set of rungs, one unit for each, with supplied or exchanged rates.

    Returns its own periods, the rhythms of its units over the quickest,
    the largest spread of the periods of a unit, the lowest and the highest
    share that each pair held, the shape of the pairs related at some
    instant and throughout, the lowest and highest rates and the refusals.
    """
    periods = tower_periods(rungs, draw)
    size = len(periods)
    if law == "supplied":
        system = supplied(periods, full)
        instants = TOWER_INSTANTS * size
    else:
        system = exchanged(periods, full, law)
        instants = EXCHANGE_INSTANTS * size
    emitted, low, high, slow, quick, _state = follow(
        system, start(size, seed), instants
    )
    mean, spread = rhythms(emitted)
    sometimes, always = graphs(low, high)
    return {
        "periods": periods,
        "rhythms": (mean / mean.min()).tolist(),
        "steady": float(spread.max()),
        "low": low.tolist(),
        "high": high.tolist(),
        "sometimes": sometimes,
        "always": always,
        "rates": [slow.tolist(), quick.tolist()],
        "refusals": int(system.refusals),
    }


def wide_periods(size, kind, seed):
    """Own periods spread widely: around rungs, or drawn over a factor."""
    chance = np.random.default_rng(3100 + seed)
    if kind[0] == "rungs":
        periods = chance.choice(np.asarray(kind[1], float), size=size)
        periods[0] = kind[1][0]
        periods = periods * (1.0 + kind[2] * chance.uniform(-1.0, 1.0, size))
    else:
        periods = np.exp(chance.uniform(0.0, np.log(kind[1]), size))
        periods[0] = 1.0
    return periods.tolist()


def medium(size, kind, full, write, seed, windows=WINDOWS, window=WINDOW):
    """A medium in which every pair can relate, with widely spread rates.

    Returns the rhythms that its units hold over the last window, the shape
    of the graph of the relations that it ends with and of the pairs that
    resonated through that window, the whole proportions of the mean
    periods of those pairs, the units that emitted too little to be read
    and the refusals.
    """
    kind = tuple(tuple(part) if isinstance(part, list) else part for part in kind)
    system = supplied(wide_periods(size, kind, seed), full, write=write)
    state = start(size, seed)
    clock, resonant, emitted = 0.0, (), []
    for _ in range(windows):
        emitted = [[] for _ in range(size)]
        for _ in range(window * size):
            elapsed, fired, state = system.event(state)
            clock += elapsed
            for unit in fired:
                emitted[unit].append(clock)
        resonant, _moved = system.close_window()
    mean = np.array(
        [
            (part[-1] - part[0]) / (len(part) - 1) if len(part) > 2 else np.nan
            for part in emitted
        ]
    )
    known = ~np.isnan(mean)
    counted = Counter()
    for left, right in resonant:
        if known[left] and known[right]:
            ratio = max(mean[left], mean[right]) / min(mean[left], mean[right])
            counted[str(int(round(ratio)))] += 1
    return {
        "rhythms": len(set(np.round(mean[known] / mean[known].min(), 2).tolist())),
        "held": near.shape(near.held(system)),
        "resonant": near.shape(near.resonating(resonant, size)),
        "proportions": dict(counted),
        "silent": int((~known).sum()),
        "refusals": int(system.refusals),
    }


def exchange(period, full, law, seed, instants=2 * EXCHANGE_INSTANTS):
    """Two units under the exchange of capacity, from the own periods 1 and ``period``.

    Returns the proportion of their mean periods at the end, the spread of
    the periods of each, the lowest and the highest share of the full
    conductance that they held and the lowest and highest rates.
    """
    system = exchanged((1.0, period), full, law)
    emitted, low, high, slow, quick, _state = follow(system, start(2, seed), instants)
    mean, spread = rhythms(emitted)
    return {
        "proportion": float(mean.max() / mean.min()),
        "steady": float(spread.max()),
        "low": float(low[0, 1]),
        "high": float(high[0, 1]),
        "rates": [slow.tolist(), quick.tolist()],
        "refusals": int(system.refusals),
    }


def tasks(seeds=SEEDS, draws=DRAWS):
    """The declared reading, in five parts.

    The staircase of two units with supplied rates. The towers of rungs
    with supplied rates. The media in which every pair can relate, under
    the reading of proportions and under the write as it stands. Two units
    under the three laws of the exchange. And sets of rungs under the
    counted exchange.
    """
    found = []
    low, high, step = STAIR
    for period in np.round(np.arange(low, high + step / 2.0, step), 2).tolist():
        for full in FULL:
            for share in SHARES:
                for seed in seeds:
                    found.append(["stair", period, full, share, seed])
    for rungs in RUNGS:
        for draw in draws:
            for full in FULL:
                for seed in seeds:
                    found.append(["tower", list(rungs), draw, full, seed, "supplied"])
    for size in SIZES:
        for kind in KINDS:
            for full in FULL:
                for write in WRITES:
                    for seed in seeds:
                        found.append(["medium", size, list(kind), full, write, seed])
    low, high, step = EXCHANGE
    for period in np.round(np.arange(low, high + step / 2.0, step), 2).tolist():
        for full in FULL:
            for law in LAWS:
                for seed in seeds:
                    found.append(["exchange", period, full, law, seed])
    for rungs in COUNTED:
        for draw in draws:
            for seed in seeds:
                found.append(["tower", list(rungs), draw, FULL[0], seed, "counted"])
    return found


def ordered(jobs):
    """The jobs of a reading with the longest first: the media by their size."""
    order = {"medium": 0, "tower": 1, "exchange": 2, "stair": 3}
    return sorted(
        jobs,
        key=lambda task: (order[task[0]], -task[1] if task[0] == "medium" else 0),
    )


def _cell(task):
    run = {"stair": stair, "tower": tower, "medium": medium, "exchange": exchange}
    try:
        return task, run[task[0]](*task[1:])
    except Exception as error:  # a case that breaks is recorded and not repeated
        return task, {"error": repr(error)}


def held_whole(read, count):
    """Whether two units hold the whole proportion ``count`` with a steady slower."""
    return abs(read["proportion"] - count) < EXACT * count and read["steady"] < CLOSE


def off_rungs(read, rungs):
    """The largest distance of a rhythm from its rung, as a share of the rung."""
    rungs = np.asarray(rungs, float) / rungs[0]
    return float(np.abs(np.asarray(read["rhythms"]) / rungs - 1.0).max())


def criteria(results):
    """The declared regularities over the results of the reading.

    Each gives the cases that agree, the cases read and whether it holds,
    or nothing where no case is read.
    """
    done = [(task, read) for task, read in results if "error" not in read]
    stairs = [(task, read) for task, read in done if task[0] == "stair"]
    above = []
    for task, read in stairs:
        count = int(np.floor(task[1] + 1e-9))
        beyond = round(task[1] - count, 2)
        if task[2] == FULL[0] and task[3] == 1.0 and 2 <= count <= 6:
            if ABOVE[0] <= beyond <= ABOVE[1]:
                above.append((count, read))
    towers = [
        (task, read)
        for task, read in done
        if task[0] == "tower" and task[5] == "supplied" and task[3] == FULL[0]
    ]
    doublings = [(task, read) for task, read in towers if tuple(task[1]) in DOUBLINGS]
    joined = [read for task, read in towers if tuple(task[1]) == JOINED]
    most = {}
    for task, read in done:
        if task[0] == "medium":
            key = (task[4], task[1])
            steps = max(read["held"]["most"], read["resonant"]["most"])
            most[key] = max(most.get(key, 0), steps)
    grown = [
        most[(write, SIZES[-1])] - most[(write, SIZES[0])]
        for write in WRITES
        if (write, SIZES[0]) in most and (write, SIZES[-1]) in most
    ]
    levelled = [
        read
        for task, read in done
        if task[0] == "exchange" and task[3] in ("stands", "write")
    ]
    kept = [
        read for task, read in done if task[0] == "exchange" and task[3] == "counted"
    ]
    counts = {
        "P1 a slower unit a little above a whole multiple holds that proportion": (
            sum(held_whole(read, count) for count, read in above),
            len(above),
            0.9,
        ),
        "P2 at the proportions two and three they keep a relation and emit together": (
            sum(
                held_whole(read, count) and read["low"] > HELD and read["joint"] == 1.0
                for count, read in above
                if count in LASTING
            ),
            sum(count in LASTING for count, _read in above),
            0.9,
        ),
        "P3 a tower of doublings holds its rungs": (
            sum(off_rungs(read, task[1]) < CLOSE for task, read in doublings),
            len(doublings),
            0.9,
        ),
        "P4 two rhythms with no proportion are joined through a third": (
            sum(
                read["high"][0][1] <= HELD
                and read["high"][0][2] > HELD
                and read["high"][1][2] > HELD
                for read in joined
            ),
            len(joined),
            0.9,
        ),
        "P5 the most steps do not grow by more than one from 12 to 48 units": (
            sum(growth <= 1 for growth in grown),
            len(grown),
            1.0,
        ),
        "P6 as it stands the exchange brings two units to one rhythm": (
            sum(abs(read["proportion"] - 1.0) < EXACT for read in levelled),
            len(levelled),
            1.0,
        ),
        "P7 counted on the circle of the pair it keeps a whole proportion": (
            sum(
                abs(read["proportion"] - round(read["proportion"])) < CLOSE
                for read in kept
            ),
            len(kept),
            0.9,
        ),
    }
    return {
        name: [agree, cases, (agree >= bar * cases) if cases else None]
        for name, (agree, cases, bar) in counts.items()
    }


def _stretches(rows):
    """The stretches of own periods of a staircase that hold each proportion."""
    found = {}
    for period, read in sorted(rows):
        count = int(round(read["proportion"]))
        if count >= 2 and held_whole(read, count) and read["high"] > HELD:
            low, high, cases = found.get(count, (period, period, 0))
            found[count] = (min(low, period), max(high, period), cases + 1)
    return {str(count): list(span) for count, span in sorted(found.items())}


def regularities(results):
    """The declared regularities of the proportions, with what is recorded."""
    done = [(task, read) for task, read in results if "error" not in read]
    found = {"cases": len(results), "broken": len(results) - len(done)}
    found.update(criteria(results))
    stairs = {}
    for task, read in done:
        if task[0] == "stair":
            key = f"full {task[2]}, share {task[3]}, start {task[4]}"
            stairs.setdefault(key, []).append((task[1], read))
    found["staircase: stretches that hold each proportion (from, to, cases)"] = {
        key: _stretches(rows) for key, rows in sorted(stairs.items())
    }
    below, breath, lasting = Counter(), {}, Counter()
    for task, read in done:
        if task[0] != "stair" or task[3] != 1.0:
            continue
        count = int(round(task[1]))
        short = round(count - task[1], 2)
        if 2 <= count <= 6 and BELOW[0] <= short <= BELOW[1]:
            below[f"full {task[2]}: cases"] += 1
            below[f"full {task[2]}: hold the proportion"] += held_whole(read, count)
        if 2 <= count <= 6 and held_whole(read, count) and read["high"] > HELD:
            row = breath.setdefault(f"full {task[2]}, proportion {count}", [])
            row.append((read["low"], read["high"], read["uneven"]))
            lasting[f"full {task[2]}, proportion {count}: cases"] += 1
            lasting[f"full {task[2]}, proportion {count}: a relation throughout"] += (
                read["low"] > HELD
            )
    found["staircase: a slower unit a little below a whole multiple"] = dict(below)
    found["staircase: runs that hold a proportion with a relation throughout"] = dict(
        sorted(lasting.items())
    )
    found["staircase: lowest low, mean low, mean high, mean unevenness"] = {
        key: [
            float(min(row[0] for row in rows)),
            float(np.mean([row[0] for row in rows])),
            float(np.mean([row[1] for row in rows])),
            float(np.mean([row[2] for row in rows])),
        ]
        for key, rows in sorted(breath.items())
    }
    towers = {}
    for task, read in done:
        if task[0] != "tower":
            continue
        key = f"{task[5]}, full {task[3]}, rungs {tuple(task[1])}"
        row = towers.setdefault(key, Counter())
        row["runs"] += 1
        row["hold their rungs"] += off_rungs(read, task[1]) < CLOSE
        row[f"sometimes: most steps {read['sometimes']['most']}"] += 1
        row[f"always: most steps {read['always']['most']}"] += 1
        row["sometimes: one piece"] += read["sometimes"]["pieces"] == 1
        row["always: one piece"] += read["always"]["pieces"] == 1
        row["runs with refusals"] += read["refusals"] > 0
    found["towers"] = {key: dict(sorted(row.items())) for key, row in towers.items()}
    media = {}
    for task, read in done:
        if task[0] != "medium":
            continue
        key = f"{task[4]}, {task[1]} units"
        row = media.setdefault(key, Counter())
        row["runs"] += 1
        row["rhythms"] += read["rhythms"]
        row["silent units"] += read["silent"]
        for name in ("held", "resonant"):
            row[f"{name}: pieces"] += read[name]["pieces"]
            row[f"{name}: most steps {read[name]['most']}"] += 1
        for count, pairs in read["proportions"].items():
            row[f"resonant pairs in the proportion {count}"] += pairs
        steps = max(read["held"]["most"], read["resonant"]["most"])
        row["the most steps in either graph"] = max(
            row["the most steps in either graph"], steps
        )
    found["media"] = {key: dict(sorted(row.items())) for key, row in media.items()}
    exchanges = {}
    for task, read in done:
        if task[0] != "exchange":
            continue
        row = exchanges.setdefault(f"{task[3]}, full {task[2]}", Counter())
        row["runs"] += 1
        nearest = int(round(read["proportion"]))
        if abs(read["proportion"] - nearest) < CLOSE:
            row[f"end in the proportion {nearest}"] += 1
            row["end in a proportion of two or more"] += nearest >= 2
            row[f"proportion {nearest}: a relation throughout"] += read["low"] > HELD
        else:
            row["end in no whole proportion"] += 1
    found["exchange of two units"] = {
        key: dict(sorted(row.items())) for key, row in exchanges.items()
    }
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out")
    parser.add_argument("--read")
    parser.add_argument("--workers", type=int, default=6)
    arguments = parser.parse_args()
    if arguments.read:
        found = regularities(times.load(arguments.read))
        print(json.dumps(found, indent=1, default=lambda value: value.item()))
        return
    jobs = ordered(tasks())
    with (
        ProcessPoolExecutor(arguments.workers) as pool,
        open(arguments.out, "w", encoding="utf-8") as rows,
    ):
        for task, read in pool.map(_cell, jobs, chunksize=4):
            rows.write(json.dumps([task, read]) + "\n")
            rows.flush()


if __name__ == "__main__":
    main()
