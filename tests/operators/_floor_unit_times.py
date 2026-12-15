"""The law in the times of its units: a settled medium and the lags of its parts.

Under the exchange of capacity on the pairs of the medium a medium shares one
rhythm and its parts emit in turn. A medium is *settled* when its emitters
repeat with a cycle in which every unit emits once and every interval between
two emissions of a unit is one period. The *lag* of two units is the share of
that period between their emissions, and a *gap* the time between two
consecutive instants of the cycle.

The module owns the closed forms of units that take turns with no relation,
the law of a settled medium as equations for its gaps, what admits a solution
of them and the exact model prepared at one, the reading of a stretch of
instants, and the declared reading of the lags from several starts. The gaps
are solved from the cut, the order of emission, the rates of the units after
their emissions and the full conductance: no instant of a run enters. Exact
models only: no engine code runs.

``python -m tests.operators._floor_unit_times --out runs.jsonl`` runs the
declared table once. ``--read runs.jsonl`` prints its regularities.
"""

import argparse
import json
import math
import statistics
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np

from tests.operators import _floor_domain_units as units
from tests.operators import _floor_rate_exchange as rates
from tests.operators._floor_emission_model import BOOST
from tests.operators._floor_fast_model import FastRateExchangeModel
from tests.operators._floor_pressure_sweep import EVENTS_RATIO, start

RISE = rates.RISE
GATE = rates.GATE
MOST = rates.MOST
LEVEL = units.LEVEL
# Intervals of a unit within this share of each other are one period.
WIDTH = 1e-9
# The first unit of a part stands at its level within this share of it.
AT_LEVEL = 1e-9
# A relation holds what the lag of its units gives within this share.
HELD = 1e-6
# Lags within this share of a period are the same.
SAME = 1e-6
# A pair holds no relation below this share of its full conductance.
NONE = 1e-9
# Gaps within this share of a period have come back to those of a run.
NEAR = 1e-3
# Cycles through which the exact model is followed from a prepared state.
CYCLES = 300
# Guesses of the gaps beside the equal ones, and the seed that draws them.
GUESSES, DRAW = 8, 0

# The declared table: the runs of the reading of the rates, on the pairs of
# the medium, whose cut of several parts another start of the cell shares.
TABLE = (
    ("complete12", 0.1, 1.0, ("step", 0.3), (2, 3, 4, 5, 6, 7)),
    ("complete12", 0.1, 1.0, ("step", 0.6), (2, 3, 5, 6, 7)),
    ("complete12", 0.1, 1.0, ("draw", 0.3, 72), (2, 3, 4, 5, 6, 7)),
    ("complete12", 0.1, 1.0, ("draw", 0.3, 73), (2, 3, 4, 5, 6, 7)),
    ("complete12", 0.1, 0.1, ("step", 0.3), (2, 3, 4, 5, 6, 7)),
    ("complete12", 0.1, 0.1, ("step", 0.6), (2, 3, 4, 5, 6, 7)),
    ("complete12", 0.1, 0.1, ("draw", 0.3, 72), (2, 3, 4, 5, 6, 7)),
    ("complete12", 0.1, 0.1, ("draw", 0.3, 73), (2, 3, 4, 5, 6, 7)),
    ("complete12", 0.1, 0.01, ("step", 0.3), (3, 4, 5, 6, 7)),
    ("complete12", 0.1, 0.01, ("step", 0.6), (2, 3, 4, 5, 6, 7)),
    ("complete12", 0.1, 0.01, ("draw", 0.3, 72), (2, 3, 4, 5, 6, 7)),
    ("complete12", 0.1, 0.01, ("draw", 0.3, 73), (2, 3, 4, 5, 6, 7)),
    ("complete12", 0.3, 1.0, ("step", 0.3), (2, 3, 4, 5, 6, 7)),
    ("complete12", 0.3, 1.0, ("step", 0.6), (3, 4, 7)),
    ("complete12", 0.3, 1.0, ("draw", 0.3, 72), (3, 4, 6, 7)),
    ("complete12", 0.3, 1.0, ("draw", 0.3, 73), (3, 4, 5, 6)),
    ("complete12", 0.3, 0.1, ("step", 0.3), (2, 3, 4, 5, 6, 7)),
    ("complete12", 0.3, 0.1, ("step", 0.6), (2, 3, 6, 7)),
    ("complete12", 0.3, 0.1, ("draw", 0.3, 72), (2, 3, 4, 5, 6, 7)),
    ("complete12", 0.3, 0.1, ("draw", 0.3, 73), (2, 3, 5, 6, 7)),
    ("complete12", 0.3, 0.01, ("step", 0.3), (2, 3, 4, 5, 6, 7)),
    ("complete12", 0.3, 0.01, ("step", 0.6), (3, 5)),
    ("complete12", 0.3, 0.01, ("draw", 0.3, 72), (2, 3, 4, 5, 6, 7)),
    ("complete12", 0.3, 0.01, ("draw", 0.3, 73), (2, 3, 4, 5, 6, 7)),
    ("complete24", 0.1, 1.0, ("step", 0.3), (2, 4, 6, 7)),
    ("complete24", 0.1, 1.0, ("step", 0.6), (2, 4, 5, 6, 7)),
    ("complete24", 0.1, 1.0, ("draw", 0.3, 73), (2, 3, 4, 6, 7)),
    ("complete24", 0.1, 0.1, ("step", 0.3), (2, 3, 4, 5, 6, 7)),
    ("complete24", 0.1, 0.1, ("step", 0.6), (2, 3, 4, 5, 7)),
    ("complete24", 0.1, 0.1, ("draw", 0.3, 72), (2, 3, 4, 5, 6, 7)),
    ("complete24", 0.1, 0.1, ("draw", 0.3, 73), (2, 3, 4, 5, 6, 7)),
    ("complete24", 0.1, 0.01, ("step", 0.3), (2, 3, 4, 5, 6, 7)),
    ("complete24", 0.1, 0.01, ("step", 0.6), (2, 3, 4, 5, 6, 7)),
    ("complete24", 0.1, 0.01, ("draw", 0.3, 72), (2, 3, 4, 5, 6, 7)),
    ("complete24", 0.1, 0.01, ("draw", 0.3, 73), (2, 3, 4, 5, 6, 7)),
    ("complete24", 0.3, 1.0, ("step", 0.3), (3, 4, 5, 6, 7)),
    ("complete24", 0.3, 1.0, ("step", 0.6), (2, 3, 4, 6, 7)),
    ("complete24", 0.3, 1.0, ("draw", 0.3, 72), (2, 3, 4, 5, 6, 7)),
    ("complete24", 0.3, 1.0, ("draw", 0.3, 73), (2, 3, 4, 5, 6, 7)),
    ("complete24", 0.3, 0.1, ("step", 0.3), (2, 3, 4, 5, 6, 7)),
    ("complete24", 0.3, 0.1, ("step", 0.6), (2, 3, 4, 5, 6, 7)),
    ("complete24", 0.3, 0.1, ("draw", 0.3, 72), (2, 3, 4, 5, 6, 7)),
    ("complete24", 0.3, 0.1, ("draw", 0.3, 73), (2, 3, 4, 5, 6, 7)),
    ("complete24", 0.3, 0.01, ("step", 0.3), (2, 3, 4, 5, 6, 7)),
    ("complete24", 0.3, 0.01, ("step", 0.6), (2, 3, 4, 5, 6, 7)),
    ("complete24", 0.3, 0.01, ("draw", 0.3, 72), (2, 3, 4, 5, 6, 7)),
    ("complete24", 0.3, 0.01, ("draw", 0.3, 73), (2, 3, 4, 5, 6, 7)),
    ("ring12", 0.1, 1.0, ("step", 0.3), (2, 3, 4, 5, 6, 7)),
    ("ring12", 0.1, 1.0, ("draw", 0.15, 73), (2, 4, 5, 7)),
    ("ring12", 0.1, 1.0, ("draw", 0.3, 72), (2, 3, 5, 6, 7)),
    ("ring12", 0.1, 1.0, ("draw", 0.3, 73), (2, 3, 4, 5, 6, 7)),
    ("ring12", 0.1, 0.1, ("step", 0.3), (2, 3, 4, 5, 6, 7)),
    ("ring12", 0.1, 0.1, ("step", 0.6), (2, 3, 4, 5, 6, 7)),
    ("ring12", 0.1, 0.1, ("draw", 0.15, 73), (2, 3, 4)),
    ("ring12", 0.1, 0.1, ("draw", 0.3, 72), (3, 4, 6, 7)),
    ("ring12", 0.1, 0.1, ("draw", 0.3, 73), (2, 3, 4, 5, 7)),
    ("ring12", 0.1, 0.01, ("step", 0.3), (6, 7)),
    ("ring12", 0.1, 0.01, ("step", 0.6), (2, 3, 4, 5, 7)),
    ("ring12", 0.1, 0.01, ("draw", 0.15, 72), (4, 5, 6, 7)),
    ("ring12", 0.1, 0.01, ("draw", 0.15, 73), (2, 3, 4, 5, 6, 7)),
    ("ring12", 0.1, 0.01, ("draw", 0.3, 72), (2, 3, 4, 5, 6, 7)),
    ("ring12", 0.1, 0.01, ("draw", 0.3, 73), (2, 3, 4, 6, 7)),
    ("ring12", 0.3, 0.01, ("step", 0.3), (2, 3, 4, 5, 7)),
    ("ring12", 0.3, 0.01, ("draw", 0.15, 73), (2, 3, 5, 6, 7)),
    ("ring12", 0.3, 0.01, ("draw", 0.3, 73), (2, 3, 5, 6, 7)),
    ("ring24", 0.1, 1.0, ("step", 0.3), (2, 3, 4, 5, 6, 7)),
    ("ring24", 0.1, 1.0, ("step", 0.6), (2, 3, 4, 5, 6, 7)),
    ("ring24", 0.1, 1.0, ("draw", 0.15, 72), (3, 5)),
    ("ring24", 0.1, 1.0, ("draw", 0.15, 73), (2, 6)),
    ("ring24", 0.1, 1.0, ("draw", 0.3, 72), (2, 4, 5, 6)),
    ("ring24", 0.1, 1.0, ("draw", 0.3, 73), (2, 4, 5, 6)),
    ("ring24", 0.1, 0.1, ("step", 0.3), (3, 4, 5, 6)),
    ("ring24", 0.1, 0.1, ("draw", 0.15, 72), (3, 5)),
    ("ring24", 0.1, 0.1, ("draw", 0.15, 73), (2, 3, 4)),
    ("ring24", 0.1, 0.1, ("draw", 0.3, 72), (2, 3, 4, 5, 6)),
    ("ring24", 0.1, 0.01, ("step", 0.3), (3, 5)),
    ("ring24", 0.1, 0.01, ("step", 0.6), (4, 6, 7)),
    ("ring24", 0.1, 0.01, ("draw", 0.15, 72), (2, 3)),
    ("ring24", 0.1, 0.01, ("draw", 0.15, 73), (4, 5, 6)),
    ("ring24", 0.1, 0.01, ("draw", 0.3, 73), (2, 4, 6)),
    ("ring24", 0.3, 0.1, ("draw", 0.15, 73), (2, 3, 4, 5, 6, 7)),
    ("ring24", 0.3, 0.01, ("draw", 0.15, 73), (2, 4, 5)),
    ("ring24", 0.3, 0.01, ("draw", 0.3, 72), (3, 7)),
    ("random20", 0.1, 1.0, ("step", 0.3), (3, 4)),
    ("random20", 0.1, 1.0, ("step", 0.6), (2, 3)),
    ("random20", 0.1, 1.0, ("draw", 0.15, 73), (2, 3, 4, 6, 7)),
    ("random20", 0.1, 1.0, ("draw", 0.3, 72), (2, 3, 4, 6, 7)),
    ("random20", 0.1, 1.0, ("draw", 0.3, 73), (2, 3, 4, 5, 6, 7)),
    ("random20", 0.1, 0.1, ("step", 0.3), (2, 3, 7)),
    ("random20", 0.1, 0.1, ("step", 0.6), (2, 3, 6, 7)),
    ("random20", 0.1, 0.1, ("draw", 0.15, 72), (3, 5)),
    ("random20", 0.1, 0.1, ("draw", 0.15, 73), (2, 3, 4, 6, 7)),
    ("random20", 0.1, 0.1, ("draw", 0.3, 72), (2, 3, 4, 6, 7)),
    ("random20", 0.1, 0.1, ("draw", 0.3, 73), (2, 3, 4, 5, 6, 7)),
    ("random20", 0.1, 0.01, ("step", 0.3), (2, 3, 4, 5, 6, 7)),
    ("random20", 0.1, 0.01, ("step", 0.6), (2, 3, 4, 5, 6, 7)),
    ("random20", 0.1, 0.01, ("draw", 0.15, 72), (2, 3, 5, 6, 7)),
    ("random20", 0.1, 0.01, ("draw", 0.15, 73), (2, 3, 4, 5, 6, 7)),
    ("random20", 0.1, 0.01, ("draw", 0.3, 72), (2, 3, 4, 5, 6)),
    ("random20", 0.1, 0.01, ("draw", 0.3, 73), (2, 3, 4, 5, 6, 7)),
    ("random20", 0.3, 0.1, ("draw", 0.3, 72), (2, 3)),
    ("random20", 0.3, 0.1, ("draw", 0.3, 73), (2, 3, 4, 7)),
    ("random20", 0.3, 0.01, ("step", 0.3), (4, 7)),
    ("random20", 0.3, 0.01, ("step", 0.6), (2, 4, 5, 6, 7)),
    ("random20", 0.3, 0.01, ("draw", 0.15, 72), (2, 3, 4, 5, 6, 7)),
    ("random20", 0.3, 0.01, ("draw", 0.15, 73), (2, 3, 4, 6, 7)),
    ("random20", 0.3, 0.01, ("draw", 0.3, 72), (2, 3, 4, 6, 7)),
    ("random20", 0.3, 0.01, ("draw", 0.3, 73), (2, 3, 4, 5, 7)),
    ("random40", 0.1, 1.0, ("draw", 0.3, 72), (5, 6)),
    ("random40", 0.1, 0.1, ("step", 0.6), (3, 6, 7)),
    ("random40", 0.1, 0.1, ("draw", 0.15, 72), (2, 4)),
    ("random40", 0.1, 0.1, ("draw", 0.3, 72), (3, 5, 7)),
    ("random40", 0.1, 0.01, ("step", 0.6), (2, 3, 4, 5, 6, 7)),
    ("random40", 0.1, 0.01, ("draw", 0.15, 73), (2, 3, 5, 7)),
    ("random40", 0.1, 0.01, ("draw", 0.3, 73), (2, 4, 5, 6, 7)),
    ("random40", 0.3, 0.01, ("step", 0.6), (2, 4)),
    ("random40", 0.3, 0.01, ("draw", 0.15, 72), (2, 3, 4, 5)),
    ("random40", 0.3, 0.01, ("draw", 0.3, 72), (4, 5)),
)


def alternating(ratio, rise=RISE):
    """Lag and rhythm of two units that take turns and hold no relation.

    ``ratio`` is the rate of the first unit after its emission over that of
    the second after its own. Each unit is then alone, and emits when the
    time since its emission, at the rates that it held, makes one turn.
    Returns the share of the period from an emission of the first to the
    next of the second, and the rhythm of the two over the geometric mean of
    their rates. Both emit alone only for a ratio between the reciprocal of
    the rise and the rise.
    """
    lag = (ratio * rise - 1.0) / ((rise - 1.0) * (1.0 + ratio))
    rhythm = (rise + 1.0) * math.sqrt(ratio) / (math.sqrt(rise) * (1.0 + ratio))
    return lag, rhythm


def in_turn(low, rise=RISE):
    """Gaps of units of a complete medium that take turns with no relation.

    ``low`` holds the rate of each unit after its emission, in the order of
    emission. A unit rises one step at each emission of another, so its turn
    is the sum of the gaps of a cycle, each times a further power of the
    rise. Returns the gap that follows the emission of each unit. A gap that
    is not positive means that the units do not take turns in that order.
    """
    slow = 1.0 / np.asarray(low, float)
    return (rise * np.roll(slow, -1) - slow) / (rise ** len(slow) - 1.0)


def risen(pairs, parts, size):
    """Place of every unit in the cycle and the steps that it has risen.

    ``parts`` are in their order of emission. Row ``k`` of the steps holds,
    for the gap that follows the emission of part ``k``, the number of pairs
    of each unit whose other unit has emitted since the unit did.
    """
    count = len(parts)
    place = np.empty(size, dtype=int)
    for index, part in enumerate(parts):
        place[list(part)] = index
    steps = np.zeros((count, size))
    for left, right in pairs:
        if place[left] == place[right]:
            continue
        for unit, other in ((left, right), (right, left)):
            ahead = (place[other] - place[unit]) % count
            for after in range(ahead, count):
                steps[(place[unit] + after) % count, unit] += 1.0
    return place, steps


def _flow(rate, stiff, time):
    """Flow of the heights over ``time`` at the rates ``rate``."""
    root = np.sqrt(rate)
    values, vectors = np.linalg.eigh(root[:, None] * stiff * root[None, :])
    return (root[:, None] * vectors * np.exp(-values * time)) @ (
        vectors.T / root[None, :]
    )


def cycle(gaps, pairs, parts, low, full, rise=RISE):
    """A settled medium with the gaps ``gaps``, from its cut and its rates.

    Every unit takes the period, so a pair of the medium rests at ``full``
    times the weight of the lag of its two units, and a unit holds its rate
    after its emission, ``low``, times one step of the rise for each pair
    whose other unit has emitted since. The heights of the forms above the
    sink then return after one cycle of flows and rises, which fixes them.
    Returns the margin of every unit above its level just before each
    instant, the heights there, the relations and the lag of each part.
    """
    size, count = len(low), len(parts)
    gaps = np.asarray(gaps, float)
    lag = np.concatenate([[0.0], np.cumsum(gaps)[:-1]]) / gaps.sum()
    place, steps = risen(pairs, parts, size)
    between = np.zeros((size, size))
    for left, right in pairs:
        apart = abs(lag[place[left]] - lag[place[right]]) % 1.0
        weight = max(0.0, 1.0 - min(apart, 1.0 - apart) / GATE)
        between[left, right] = between[right, left] = full * weight
    stiff = np.eye(size) + np.diag(between.sum(axis=1)) - between
    low = np.asarray(low, float)
    flows = [
        _flow(low * rise ** steps[index], stiff, gaps[index]) for index in range(count)
    ]
    # The heights after the first instant return after one cycle.
    carry, add = np.eye(size), np.zeros(size)
    for index in range(count):
        carry, add = flows[index] @ carry, flows[index] @ add
        add[list(parts[(index + 1) % count])] += BOOST
    after = np.linalg.solve(np.eye(size) - carry, add)
    margins, heights = np.empty((count, size)), np.empty((count, size))
    for index in range(count):
        target = (index + 1) % count
        heights[target] = flows[index] @ after
        margins[target] = stiff @ heights[target] - LEVEL
        after = heights[target].copy()
        after[list(parts[target])] += BOOST
    return margins, heights, between, lag


def miss(gaps, pairs, parts, low, full, rise=RISE):
    """Margin of the first unit of each part at its instant: zero when settled."""
    margins = cycle(gaps, pairs, parts, low, full, rise)[0]
    return np.array(
        [margins[index, list(part)].min() for index, part in enumerate(parts)]
    )


def settled(pairs, parts, low, full, rise=RISE, gaps=None, rounds=80):
    """Gaps at which every part of a settled medium reaches its level.

    One equation for each part and one gap for each: the first unit of the
    part stands at its level at its instant. Solved by steps of Newton from
    ``gaps``, equal gaps when none are given, with a step halved while it
    does not lower the largest miss. Returns the gaps and that miss over the
    level. The equations can have several solutions, and ``admitted`` tells
    which the law holds.
    """
    count = len(parts)
    if gaps is None:
        gaps = np.full(count, 1.0 / (count * float(np.mean(low))))
    gaps = np.array(gaps, dtype=float)
    value = miss(gaps, pairs, parts, low, full, rise)
    for _ in range(rounds):
        if np.abs(value).max() < 1e-13:
            break
        slope = np.empty((count, count))
        for index in range(count):
            moved = gaps.copy()
            width = 1e-7 * gaps[index]
            moved[index] += width
            slope[:, index] = (
                miss(moved, pairs, parts, low, full, rise) - value
            ) / width
        try:
            change = np.linalg.solve(slope, -value)
        except np.linalg.LinAlgError:
            break
        scale = 1.0
        for _ in range(30):
            trial = gaps + scale * change
            if np.all(trial > 0.0):
                found = miss(trial, pairs, parts, low, full, rise)
                if np.abs(found).max() < np.abs(value).max():
                    gaps, value = trial, found
                    break
            scale *= 0.5
        else:
            break
    return gaps, float(np.abs(value).max() / LEVEL)


def admitted(gaps, pairs, parts, low, full, rise=RISE, grid=24):
    """What keeps gaps that solve the equations from being a state of the law.

    The law holds a solution when the wave of every part opens the part and
    no other unit, no unit reaches its level between two instants, and every
    unit takes the period inside the band of the gate. Returns one note for
    each condition that fails, and none for an admitted solution.
    """
    size, count = len(low), len(parts)
    gaps = np.asarray(gaps, float)
    low = np.asarray(low, float)
    _margins, heights, between, _lag = cycle(gaps, pairs, parts, low, full, rise)
    stiff = np.eye(size) + np.diag(between.sum(axis=1)) - between
    _place, steps = risen(pairs, parts, size)
    period, notes = gaps.sum(), []
    for index, part in enumerate(parts):
        state, fired = heights[index].copy(), []
        while True:
            opened = [
                int(unit)
                for unit in np.nonzero(stiff @ state - LEVEL <= 1e-9)[0]
                if unit not in fired
            ]
            if not opened:
                break
            state[opened] += BOOST
            fired += opened
        if sorted(fired) != sorted(part):
            notes.append(f"the wave of part {index} opens {len(fired)} units")
        rate = low * rise ** steps[index]
        for share in np.linspace(0.0, 1.0, grid + 1)[:-1]:
            form = _flow(rate, stiff, share * gaps[index]) @ state
            if float((stiff @ form - LEVEL).min()) < -1e-9:
                notes.append(f"a unit reaches its level in gap {index}")
                break
        # A unit emits at the rate of the gap that precedes its instant.
        high = (low * rise ** steps[(index - 1) % count])[list(part)]
        if np.any(high * period < 1.0 - GATE):
            notes.append(f"part {index} refuses the period")
    return notes


def guesses(count, low, tries=GUESSES, seed=DRAW):
    """Gaps from which the equations are solved: equal ones and drawn ones."""
    whole = 1.0 / float(np.mean(low))
    yield np.full(count, whole / count)
    draw = np.random.default_rng(seed)
    for _ in range(tries):
        shares = draw.dirichlet(np.ones(count))
        yield whole * draw.uniform(0.7, 1.1) * shares


def prepared(gaps, pairs, parts, low, full, step, rise=RISE, model=None):
    """The exact model in the state of a solution, and its forms.

    The state is that of the instant at which the first part is about to
    emit: the relations and the rates of that gap, and for every unit the
    time of its last emission and the period of the medium.
    """
    size, count = len(low), len(parts)
    gaps = np.asarray(gaps, float)
    _margins, heights, between, _lag = cycle(gaps, pairs, parts, low, full, rise)
    _place, steps = risen(pairs, parts, size)
    period = float(gaps.sum())
    graph = nx.Graph()
    graph.add_nodes_from(range(size))
    for left, right in pairs:
        graph.add_edge(left, right, weight=float(between[left, right]))
    since = np.concatenate([[0.0], np.cumsum(gaps)[:-1]])
    last = np.empty(size)
    for index, part in enumerate(parts):
        last[list(part)] = since[index] - period
    system = (model or FastRateExchangeModel)(
        graph,
        full=full,
        step=step,
        intrinsic=np.asarray(low, float) * rise ** steps[count - 1],
        ratio=EVENTS_RATIO,
        record=False,
        band=GATE,
        rhythm=True,
        reading="pairs",
        last=last,
        period=np.full(size, period),
    )
    return system, heights[0] + units.SINK


def stretch(instants, size):
    """What the instants of a stretch show of a medium.

    ``instants`` holds a clock and the units that emitted at it. Returns the
    cut, the largest spread of the intervals of a unit over their mean, the
    rhythm of every unit, the largest range of the difference between the
    counts of two units, and the kind of the stretch: ``one`` when the medium
    emits as one, ``settled`` when its parts emit in turn with every
    interval one period, and ``moving`` otherwise. A stretch whose parts
    emit in turn, settled or not, also gives the parts in their order of
    emission, and from its last cycle the gaps that follow them and the lag
    of every unit behind the first unit.
    """
    parts = units.together(instants, size)
    count = len(parts)
    times = [[] for _ in range(size)]
    running = np.zeros(size, dtype=int)
    low = high = None
    for clock, fired in instants:
        for unit in fired:
            times[unit].append(clock)
        running[list(fired)] += 1
        ahead = running[:, None] - running[None, :]
        if low is None:
            low, high = ahead.copy(), ahead.copy()
        else:
            np.minimum(low, ahead, out=low)
            np.maximum(high, ahead, out=high)
    spans = [np.diff(found) for found in times]
    width = max(float((span.max() - span.min()) / span.mean()) for span in spans)
    found = {
        "parts": [list(part) for part in parts],
        "width": width,
        "rhythm": [units.rhythm(emitted) for emitted in times],
        "slack": int((high - low).max()),
    }
    fired = [emitters for _clock, emitters in instants]
    repeats = all(
        fired[place] == fired[place - count] for place in range(count, len(fired))
    )
    once = sorted(fired[:count]) == sorted(parts)
    if count == 1:
        found["kind"] = "one"
        return found
    found["kind"] = "settled" if repeats and once and width <= WIDTH else "moving"
    if repeats and once:
        last = instants[-count:]
        clocks = [clock for clock, _emitters in last]
        gaps = [clocks[index + 1] - clocks[index] for index in range(count - 1)]
        gaps.append(clocks[0] - instants[-count - 1][0])
        period = sum(gaps)
        where = np.empty(size)
        for clock, emitters in last:
            where[list(emitters)] = clock
        found["order"] = [list(emitters) for _clock, emitters in last]
        found["gaps"] = gaps
        found["lags"] = (((where - where[0]) / period) % 1.0).tolist()
    return found


def apart(first, second):
    """Largest distance between two sets of lags, as a share of a period."""
    gap = np.abs(np.asarray(first, float) - np.asarray(second, float)) % 1.0
    return float(np.minimum(gap, 1.0 - gap).max())


def held_by_the_law(found, pairs, low, full, relations):
    """A settled stretch set against the law of a settled medium.

    Returns the miss of the first unit of each part at its level, over the
    level, the notes of ``admitted``, and for the pairs between two parts
    their number, how many hold no relation, and the largest distance
    between a relation and ``full`` times the weight of its lag, over
    ``full``.
    """
    order, gaps = found["order"], np.asarray(found["gaps"], float)
    lags = np.asarray(found["lags"], float)
    count = none = 0
    worst, shares = 0.0, []
    for place, (left, right) in enumerate(pairs):
        gap = abs(lags[left] - lags[right]) % 1.0
        gap = min(gap, 1.0 - gap)
        if gap < SAME:
            continue
        weight = max(0.0, 1.0 - gap / GATE)
        count += 1
        none += relations[place] <= NONE * full
        worst = max(worst, float(abs(relations[place] - full * weight) / full))
        if weight > 0.0:
            shares.append(weight)
    return {
        "miss": float(np.abs(miss(gaps, pairs, order, low, full)).max() / LEVEL),
        "notes": admitted(gaps, pairs, order, low, full),
        "pairs between parts": count,
        "pairs with no relation": int(none),
        "relation miss": worst,
        "shares": shares,
    }


def follow(system, state, count, cycles=CYCLES):
    """Instants of the exact model over ``cycles`` cycles of ``count`` instants."""
    instants, clock = [], 0.0
    for _ in range(cycles * count):
        elapsed, fired, state = system.event(state)
        clock += elapsed
        units._note(instants, clock, elapsed, fired)
    return instants


def other_solutions(found, pairs, low, full, step, size):
    """The solutions of the law beside the one of a settled stretch.

    The equations are solved from every guess of ``guesses``. Each solution
    that differs from the stretch is recorded with the shares of its gaps,
    its period over that of the stretch and whether the law admits it. The
    exact model is prepared at each admitted one and followed. The solution
    is *held* when the model ends settled with the same cut and gaps, and the
    model *returns* when it ends with the cut and the gaps of the stretch.
    """
    order, gaps = found["order"], np.asarray(found["gaps"], float)
    theirs, seen, others = gaps / gaps.sum(), [], []
    for guess in guesses(len(order), low):
        solved, left = settled(pairs, order, low, full, gaps=guess)
        if left > AT_LEVEL:
            continue
        shares = solved / solved.sum()
        if np.abs(shares - theirs).max() < SAME:
            continue
        if any(np.abs(shares - other).max() < SAME for other in seen):
            continue
        seen.append(shares)
        entry = {
            "shares": shares.tolist(),
            "period": float(solved.sum() / gaps.sum()),
            "admitted": not admitted(solved, pairs, order, low, full),
        }
        if entry["admitted"]:
            system, state = prepared(solved, pairs, order, low, full, step)
            instants = follow(system, state, len(order))
            end = stretch(instants[len(instants) // 2 :], size)
            entry["ends"] = end["kind"]
            entry["parts at the end"] = len(end["parts"])
            entry["held"] = entry["returns"] = False
            cut = sorted(sorted(part) for part in order)
            if "gaps" in end and sorted(end["parts"]) == cut:
                first = end["order"].index(sorted(order[0]))
                ends = np.roll(np.asarray(end["gaps"], float), -first)
                ends = ends / ends.sum()
                entry["held"] = bool(
                    end["kind"] == "settled" and np.abs(ends - shares).max() < SAME
                )
                entry["returns"] = bool(np.abs(ends - theirs).max() < NEAR)
        others.append(entry)
    return others


def run(medium, full, step, kind, seed, model=None):
    """One run of a cell on the pairs of the medium, read in its instants.

    The run is that of the reading of the rates, carried through the windows
    of its grid and then over its stretch, whose instants are read by
    ``stretch``. A settled run also records the rates of its units after
    their emissions, what ``held_by_the_law`` finds and the other solutions
    of the law. ``model`` is the class of the model, the second form of the
    exact model when none is given.
    """
    system, size = rates.model_of(
        medium, full, step, kind, "pairs", model or FastRateExchangeModel
    )
    first = system.intrinsic.copy()
    state = start(size, seed)
    for _ in range(units.WINDOWS):
        for _ in range(units.WINDOW * size):
            _elapsed, _fired, state = system.event(state)
        system.close_window()
    refusals, at = system.refusals, system.steps
    instants, clock, held = [], 0.0, deque(maxlen=size + 1)
    for _ in range(units.AFTER * units.WINDOW * size):
        elapsed, fired, state = system.event(state)
        clock += elapsed
        joins = bool(instants) and elapsed < units.SAME
        units._note(instants, clock, elapsed, fired)
        if joins:
            held.pop()
        held.append(system.intrinsic.copy())
    found = stretch(instants, size)
    pairs = [list(pair) for pair in system.pairs]
    relations = [float(system.between[left, right]) for left, right in pairs]
    found.update(
        {
            "first": first.tolist(),
            "relations": relations,
            "refusals": int(system.refusals - refusals),
            "keeps": int(system.keeps.sum()),
            "steps": float(system.steps - at),
        }
    )
    if found["kind"] == "settled":
        count = len(found["order"])
        low = np.empty(size)
        for index, part in enumerate(found["order"]):
            low[part] = held[len(held) - count + index][part]
        found["low"] = low.tolist()
        found["law"] = held_by_the_law(found, pairs, low, full, relations)
        found["others"] = other_solutions(found, pairs, low, full, step, size)
    return found


def tasks():
    """The runs of the declared table."""
    return [
        (medium, full, step, kind, seed)
        for medium, full, step, kind, seeds in TABLE
        for seed in seeds
    ]


def _cell(task):
    try:
        return task, run(*task)
    except Exception as error:  # a run that breaks is recorded and not repeated
        return task, {"error": repr(error)}


def _share(count, total, bar=MOST):
    return [int(count), int(total), bool(total and count >= bar * total)]


def regularities(results):
    """The declared regularities of the lags over ``results``."""
    runs = [(task, outcome) for task, outcome in results if "error" not in outcome]
    read = {"runs": len(results), "broken": len(results) - len(runs)}
    count, tables = Counter(), {}
    cells, slack, widths, over, shares = {}, {}, [], [], []
    misses, relation, solutions = [], [], Counter()
    for task, outcome in runs:
        medium, full, step, kind = task[0], task[1], task[2], tuple(task[3])
        key = json.dumps([medium, full, step, list(kind)])
        cells.setdefault(key, []).append((task[4], outcome))
        kind_of = outcome["kind"]
        names = (medium, f"kappa {full}", f"share {step}", f"rates {kind[0]}")
        count[kind_of] += 1
        for name in names:
            table = tables.setdefault(name, Counter())
            table["runs"] += 1
            table[kind_of] += 1
        slack.setdefault(kind_of, Counter())[outcome["slack"]] += 1
        if kind_of != "settled":
            if kind_of == "moving":
                widths.append(outcome["width"])
            continue
        law = outcome["law"]
        misses.append(law["miss"])
        count["settled runs that solve the law"] += (
            law["miss"] <= AT_LEVEL and not law["notes"]
        )
        if law["pairs between parts"]:
            relation.append(law["relation miss"])
            count["settled runs with pairs between parts"] += 1
            count["their relations hold the lag"] += law["relation miss"] <= HELD
        count["pairs between parts"] += law["pairs between parts"]
        count["pairs between parts with no relation"] += law["pairs with no relation"]
        rhythm = np.asarray(outcome["rhythm"], float)
        over.append(float(np.median(rhythm) / rates.geometric(outcome["first"])))
        shares += law["shares"]
        others = outcome["others"]
        solutions["settled runs"] += 1
        solutions["runs with another solution"] += bool(others)
        solutions["other solutions"] += len(others)
        admitted_ = [entry for entry in others if entry["admitted"]]
        solutions["admitted"] += len(admitted_)
        solutions["runs with another admitted solution"] += bool(admitted_)
        solutions["held by the exact model"] += sum(
            entry["held"] for entry in admitted_
        )
        for entry in admitted_:
            if entry["held"]:
                continue
            if entry["returns"]:
                solutions["left for the gaps of the run"] += 1
            elif entry["parts at the end"] == len(outcome["parts"]):
                solutions["left with the count of parts of the run"] += 1
            else:
                solutions["left for another count of parts"] += 1
    by_cut = Counter()
    for key, members in cells.items():
        medium = json.loads(key)[0]
        groups, fine = {}, {}
        for _seed, outcome in members:
            if outcome["kind"] != "settled":
                continue
            cut = json.dumps(sorted(outcome["parts"]))
            groups.setdefault(cut, []).append(outcome)
        for cut, group in groups.items():
            if len(group) < 2:
                continue
            same = all(
                apart(member["lags"], group[0]["lags"]) <= SAME for member in group[1:]
            )
            by_cut["groups"] += 1
            by_cut["runs"] += len(group)
            by_cut["same lags"] += same
            table = tables.setdefault(medium, Counter())
            table["groups that share a cut"] += 1
            table["groups with the same lags"] += same
            # Inside a cut, the runs whose units rest at the same rates.
            for member in group:
                low = np.asarray(member["low"], float)
                for other in fine.setdefault(cut, []):
                    if (
                        float(np.abs(low / np.asarray(other[0]["low"]) - 1.0).max())
                        <= 1e-9
                    ):
                        other.append(member)
                        break
                else:
                    fine[cut].append([member])
        for cut, subgroups in fine.items():
            by_cut["places of the rates in a cut"] += len(subgroups)
            by_cut["cuts with several places of the rates"] += len(subgroups) > 1
            for subgroup in subgroups:
                if len(subgroup) < 2:
                    continue
                same = all(
                    apart(member["lags"], subgroup[0]["lags"]) <= SAME
                    for member in subgroup[1:]
                )
                by_cut["groups that share a cut and the rates"] += 1
                by_cut["of them with the same lags"] += same
    read["kinds"] = {name: count[name] for name in ("one", "settled", "moving")}
    read["T1 a settled run solves the law of a settled medium"] = _share(
        count["settled runs that solve the law"], count["settled"], 1.0
    )
    read["T2 a relation between two parts holds their lag"] = _share(
        count["their relations hold the lag"],
        count["settled runs with pairs between parts"],
        1.0,
    )
    read["T3 the starts that share a cut share their lags"] = _share(
        by_cut["same lags"], by_cut["groups"]
    )
    read["the starts that share a cut and the rates share their lags"] = [
        by_cut["of them with the same lags"],
        by_cut["groups that share a cut and the rates"],
    ]
    read["cuts with several places of the rates"] = [
        by_cut["cuts with several places of the rates"],
        by_cut["groups"],
    ]
    read["runs in the groups that share a cut"] = by_cut["runs"]
    if misses:
        read["largest miss of the law over the level"] = max(misses)
    if relation:
        read["largest miss of a relation over the full conductance"] = max(relation)
    read["pairs between parts"] = [
        count["pairs between parts with no relation"],
        count["pairs between parts"],
    ]
    if shares:
        read["share of the full conductance of a pair between parts that holds one"] = [
            min(shares),
            statistics.median(shares),
            max(shares),
        ]
    if over:
        read["rhythm of a settled run over the mean of its rates"] = [
            min(over),
            statistics.median(over),
            max(over),
        ]
    read["slack of the counts of two units"] = {
        name: dict(sorted(table.items())) for name, table in sorted(slack.items())
    }
    if widths:
        read["spread of the intervals of a unit in a moving run"] = [
            min(widths),
            statistics.median(widths),
            max(widths),
        ]
    read["other solutions of the law"] = dict(solutions)
    read["by"] = {name: dict(table) for name, table in sorted(tables.items())}
    return read


def load(path):
    with open(path, encoding="utf-8") as lines:
        return [tuple(json.loads(line)) for line in lines]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out")
    parser.add_argument("--read")
    parser.add_argument("--workers", type=int, default=6)
    arguments = parser.parse_args()
    if arguments.read:
        found = regularities(load(arguments.read))
        print(json.dumps(found, indent=1, default=lambda value: value.item()))
        return
    with (
        ProcessPoolExecutor(arguments.workers) as pool,
        open(arguments.out, "w", encoding="utf-8") as lines,
    ):
        for task, outcome in pool.map(_cell, tasks(), chunksize=1):
            lines.write(json.dumps([task, outcome]) + "\n")
            lines.flush()


if __name__ == "__main__":
    main()
