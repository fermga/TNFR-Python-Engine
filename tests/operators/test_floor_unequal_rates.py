"""How far apart the rates of the units of the floor rule set can lie.

A pair has three ways to share a rhythm: the flow of its relation, Reception
of the emitted form, and the holding event. The first two keep the pair in
alternation and the third keeps it together. The range of rate differences
of the alternation is derived here in two limits, for Reception without flow
and for a weak flow without Reception, and the exact model checks both
through the return map of the pair.

The supports are finite observations at the stated draws and starts.
"""

import math

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_emission_model as model
from tnfr.constants.canonical import DELTA_PHI_MAX, EN_MIX_FACTOR

QUARTER = DELTA_PHI_MAX / (2.0 * math.pi)


def _pair(coupling, slower, ratio=model.RATIO, mix=0.0):
    """Two related units; unit 1 is slower by the share ``slower``."""
    return model.FloorEmissionModel(
        nx.path_graph(2), coupling, mix=mix, ratio=ratio, intrinsic=(1.0, 1.0 - slower)
    )


def _alternating_states(pair, points=400):
    """Stable fixed points of the return of a pair in alternation.

    The state after an emission of unit 0 is its raised form and the form
    ``x`` of unit 1. One return is an emission of unit 1 and one of unit 0.
    Returns the forms ``x`` at which the return repeats and attracts.
    """

    def image(form):
        state = np.array([model.RAISED, form])
        _elapsed, first, state = pair.event(state)
        _elapsed, second, state = pair.event(state)
        return state[1], first == (1,) and second == (0,)

    grid = np.linspace(model.FLOOR + 1e-6, model.RAISED - 1e-9, points)
    values = [image(form) for form in grid]
    found = []
    for place in range(points - 1):
        (left, left_ok), (right, right_ok) = values[place], values[place + 1]
        if not (left_ok and right_ok):
            continue
        if (left - grid[place]) > 0.0 >= (right - grid[place + 1]):
            low, high = grid[place], grid[place + 1]
            for _ in range(40):
                middle = 0.5 * (low + high)
                if image(middle)[0] - middle > 0.0:
                    low = middle
                else:
                    high = middle
            step = 1e-7
            above, below = image(low + step), image(low - step)
            slope = (above[0] - below[0]) / (2.0 * step)
            if above[1] and below[1] and abs(slope) < 1.0:
                found.append(low)
    return found


def _reception_range(ratio, mix):
    """Derived slowdown at which the alternation under Reception alone ends."""
    floor = 1.0 - ratio
    lifted = (1.0 - mix) * floor + mix
    low, high = 1e-9, 1.0
    for _ in range(200):
        share = 0.5 * (low + high)
        if (1.0 - mix) * (floor / lifted) ** share + mix > floor ** (1.0 - share):
            low = share
        else:
            high = share
    return 1.0 - low


def _flow_slope(ratio):
    """Derived range of a weak flow over its coupling."""
    turn = math.log(1.0 / (1.0 - ratio))
    lag = np.linspace(1e-6, 0.5, 200001)

    def mean(value):
        return (1.0 - value) * np.exp(-value * turn) + value * np.exp(
            (1.0 - value) * turn
        )

    gap = mean(lag) - mean(1.0 - lag)
    return float(gap.max()), float(lag[int(np.argmax(gap))])


def _common_share(graph, coupling, rates, seed, mix=0.0, window=None):
    """Largest share of units reset equally often, within one, late in a run."""
    size = graph.number_of_nodes()
    system = model.FloorEmissionModel(
        graph, coupling, mix=mix, intrinsic=rates, window=window
    )
    spread = np.random.default_rng(seed).uniform(0.02, 0.98, size)
    record, _state = system.follow(model.FLOOR + model.BOOST * spread, 400 * size)
    resets = np.zeros(size, dtype=int)
    for _clock, targets, taken in record[-100 * size :]:
        resets[list(targets + taken)] += 1
    return (
        max(
            int(((resets >= low) & (resets <= low + 1)).sum())
            for low in set(resets.tolist())
        )
        / size
    )


def _rates(size, spread, draw):
    return 1.0 + spread * np.random.default_rng(draw).uniform(-1.0, 1.0, size)


@pytest.mark.parametrize(
    "ratio, mix, expected",
    [
        (0.5, EN_MIX_FACTOR, 0.1880),
        (0.5, 0.1, 0.1097),
        (0.2, EN_MIX_FACTOR, 0.1653),
        (0.8, EN_MIX_FACTOR, 0.2289),
    ],
)
def test_reception_alone_keeps_a_pair_alternating_up_to_a_derived_slowdown(
    ratio, mix, expected
):
    """No flow between the two units: the relation only carries Reception."""
    bound = _reception_range(ratio, mix)
    assert bound == pytest.approx(expected, abs=5e-5)
    assert _alternating_states(_pair(0.0, bound - 0.003, ratio, mix))
    assert not _alternating_states(_pair(0.0, bound + 0.003, ratio, mix))


def test_below_that_slowdown_a_pair_locks_and_above_it_a_unit_emits_twice():
    for slower, locked in ((0.15, True), (0.21, False)):
        pair = _pair(0.0, slower, mix=EN_MIX_FACTOR)
        record, _state = pair.run((model.FLOOR, model.FLOOR + 0.2), 400)
        tail = record[-60:]
        order = [targets for _clock, targets in tail]
        strict = all(left != right for left, right in zip(order, order[1:]))
        assert strict is locked
        if locked:
            spans = np.diff([clock for clock, _targets in tail])
            assert spans[2:] == pytest.approx(spans[:-2], abs=1e-9)


@pytest.mark.parametrize("ratio, coupling", [(0.5, 0.01), (0.8, 0.0025)])
def test_a_weak_flow_keeps_a_pair_alternating_in_a_range_proportional_to_it(
    ratio, coupling
):
    """First order in the coupling: the range is the derived slope times it."""
    slope, lag = _flow_slope(ratio)
    assert lag == pytest.approx(0.5 * (1.0 - 1.0 / math.sqrt(3.0)), abs=5e-3)
    assert _alternating_states(_pair(coupling, 0.9 * slope * coupling, ratio))
    assert not _alternating_states(_pair(coupling, 1.25 * slope * coupling, ratio))


def test_the_slope_of_the_flow_grows_steeply_with_the_sink_ratio():
    slopes = [_flow_slope(ratio)[0] for ratio in (0.2, 0.5, 0.8)]
    assert slopes == pytest.approx([0.00036, 0.01085, 0.14576], abs=2e-5)


def test_at_one_coupling_the_three_ranges_of_a_pair_are_far_apart():
    """Sink ratio one half and a coupling of half the sink conductance."""
    for mix, held, lost in ((0.0, 0.017, 0.019), (EN_MIX_FACTOR, 0.215, 0.231)):
        assert _alternating_states(_pair(0.5, held, mix=mix))
        assert not _alternating_states(_pair(0.5, lost, mix=mix))

    for slower, taken in ((0.31, (1,)), (0.33, ())):
        pair = model.FloorEmissionModel(
            nx.path_graph(2), 0.5, intrinsic=(1.0, 1.0 - slower), window=QUARTER
        )
        record, _state = pair.follow((model.RAISED, model.RAISED), 1)
        assert record[0][1:] == ((0,), taken)


@pytest.mark.slow
def test_on_sparse_supports_reception_carries_a_spread_of_five_percent():
    """Thirty units, one draw of rates and one start on each support."""
    ring = nx.cycle_graph(30)
    rates = _rates(30, 0.05, 170)
    assert _common_share(ring, 0.4, rates, 72) <= 0.6
    assert _common_share(ring, 0.4, rates, 72, mix=EN_MIX_FACTOR) == 1.0

    graph = nx.random_regular_graph(3, 30, seed=5)
    rates = _rates(30, 0.05, 70)
    assert _common_share(graph, 0.8 / 3, rates, 72) <= 0.7
    assert _common_share(graph, 0.8 / 3, rates, 72, mix=EN_MIX_FACTOR) == 1.0
    assert _common_share(graph, 0.8 / 3, rates, 72, window=QUARTER) <= 0.3


@pytest.mark.slow
def test_on_a_complete_support_holding_with_reception_carries_that_spread():
    """Twelve units: Reception alone leaves several silent or apart."""
    graph = nx.complete_graph(12)
    rates = _rates(12, 0.05, 170)
    assert _common_share(graph, 0.8 / 11, rates, 72) <= 0.7
    assert _common_share(graph, 0.8 / 11, rates, 72, mix=EN_MIX_FACTOR) <= 0.7
    assert (
        _common_share(graph, 0.8 / 11, rates, 72, mix=EN_MIX_FACTOR, window=QUARTER)
        == 1.0
    )
