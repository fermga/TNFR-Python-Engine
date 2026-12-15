"""An exchange of capacity at each emission of the floor rule set.

In the set the capacity of a unit is the rate of its rhythm. Here every
emission moves one step of capacity along each relation of the emitter: the
related unit rises by a factor and the emitter lowers by its reciprocal. The
rise is the registered step of Expansion or of Resonance and the lowering is
that of Silence with a derived factor.

The statements on a scaling of rates, on the product of the rates, on the
counting identity and on a free pair are derived, and the exact model checks
them. The supports are finite observations at the stated draws and starts.
"""

import math

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_emission_model as model
from tnfr.constants.canonical import (
    COUPLING_FINE,
    EN_MIX_FACTOR,
    SHA_VF_FACTOR,
    VAL_SCALE_FACTOR,
)

RISES = (1.0 + COUPLING_FINE, VAL_SCALE_FACTOR)


def _start(size, seed):
    spread = np.random.default_rng(seed).uniform(0.02, 0.98, size)
    return model.FLOOR + model.BOOST * spread


def _counts(system, state, events, tail):
    """Emission counts of each unit over the last ``tail`` events."""
    counts = np.zeros(len(system.nodes), dtype=int)
    state = np.array(state, dtype=float)
    for step in range(events):
        _elapsed, targets, state = system.event(state)
        if step >= events - tail:
            counts[list(targets)] += 1
    return counts


def _shared(counts):
    """Largest share of units whose counts lie within one of each other."""
    return max(
        int(((counts >= low) & (counts <= low + 1)).sum())
        for low in set(counts.tolist())
    ) / len(counts)


def test_a_common_scaling_of_the_rates_is_a_change_of_clock():
    """Every form orbit is kept and every time is divided by the factor."""
    graph, factor = nx.cycle_graph(5), 2.5
    rates = np.array([1.0, 1.2, 0.9, 1.1, 0.8])
    slow = model.FloorEmissionModel(graph, 0.3, mix=EN_MIX_FACTOR, intrinsic=rates)
    fast = model.FloorEmissionModel(
        graph, 0.3, mix=EN_MIX_FACTOR, intrinsic=factor * rates
    )
    start = _start(5, 4)
    for (clock, targets, receivers, forms), (quick, same, also, shapes) in zip(
        slow.trace(start, 40), fast.trace(start, 40)
    ):
        assert (targets, receivers) == (same, also)
        assert clock == pytest.approx(factor * quick, rel=1e-9)
        assert forms == pytest.approx(shapes, abs=1e-9)


def test_the_registered_rise_and_lowering_do_not_cancel_and_the_tempo_decays():
    """Expansion times Silence is ``1 - 1/(16 pi^2)`` at each exchange."""
    leak = VAL_SCALE_FACTOR * SHA_VF_FACTOR
    assert leak == pytest.approx(1.0 - 1.0 / (16.0 * math.pi**2), rel=1e-12)

    pair = model.FloorEmissionModel(
        nx.path_graph(2),
        0.0,
        mix=EN_MIX_FACTOR,
        intrinsic=(1.3, 1.0),
        exchange=VAL_SCALE_FACTOR,
        lowering=SHA_VF_FACTOR,
    )
    before = float(np.prod(pair.rate))
    record, _state = pair.run(_start(2, 1), 400)
    assert float(np.prod(pair.rate)) == pytest.approx(before * leak**400, rel=1e-9)
    spans = np.diff([clock for clock, _targets in record])
    assert spans[-2:].sum() > 3.0 * spans[:2].sum()

    kept = model.FloorEmissionModel(
        nx.path_graph(2),
        0.0,
        mix=EN_MIX_FACTOR,
        intrinsic=(1.3, 1.0),
        exchange=VAL_SCALE_FACTOR,
    )
    kept.run(_start(2, 1), 400)
    assert float(np.prod(kept.rate)) == pytest.approx(before, rel=1e-12)


@pytest.mark.parametrize("rise", RISES)
@pytest.mark.parametrize("ratio", [1.5, 3.0, 10.0])
def test_a_free_pair_ends_with_equal_counts_whatever_its_rates(ratio, rise):
    """No flow and no Reception: the two units only exchange capacity."""
    pair = model.FloorEmissionModel(
        nx.path_graph(2), 0.0, intrinsic=(ratio, 1.0), exchange=rise
    )
    gap = math.log(ratio) / (2.0 * math.log(rise))
    state, counts, late = _start(2, 2), np.zeros(2, dtype=int), []
    for step in range(1500):
        _elapsed, targets, state = pair.event(state)
        counts[list(targets)] += 1
        if step >= 700:
            late.append(counts[0] - counts[1] - gap)
            assert rise**-4 < pair.rate[0] / pair.rate[1] < rise**4
    assert -2.0 < min(late) and max(late) < 2.0
    assert float(np.prod(pair.rate)) == pytest.approx(ratio, rel=1e-12)


def test_the_rate_of_a_unit_counts_the_emissions_of_its_relations_against_its_own():
    """``ln r_i`` moves by ``ln g`` times the sum of ``N_j - N_i`` over its relations."""
    graph = nx.random_labeled_tree(9, seed=2)
    rates = 1.0 + 0.3 * np.random.default_rng(5).uniform(-1.0, 1.0, 9)
    system = model.FloorEmissionModel(
        graph, 0.2, mix=EN_MIX_FACTOR, intrinsic=rates, exchange=VAL_SCALE_FACTOR
    )
    before = system.rate.copy()
    state, counts = _start(9, 6), np.zeros(9, dtype=int)
    for _ in range(600):
        _elapsed, targets, state = system.event(state)
        counts[list(targets)] += 1
    for unit, related in enumerate(system.related):
        moved = sum(int(counts[other] - counts[unit]) for other in related)
        assert math.log(system.rate[unit] / before[unit]) == pytest.approx(
            moved * math.log(VAL_SCALE_FACTOR), abs=1e-9
        )


@pytest.mark.parametrize("ratio", [2.0, 5.0])
def test_with_reception_a_pair_of_very_unequal_units_locks_in_alternation(ratio):
    pair = model.FloorEmissionModel(
        nx.path_graph(2),
        0.5,
        mix=EN_MIX_FACTOR,
        intrinsic=(ratio, 1.0),
        exchange=1.0 + COUPLING_FINE,
    )
    record, _state = pair.run(_start(2, 3), 2000)
    tail = record[-60:]
    order = [targets for _clock, targets in tail]
    assert all(left != right for left, right in zip(order, order[1:]))
    spans = np.diff([clock for clock, _targets in tail])
    assert spans[2:] == pytest.approx(spans[:-2], abs=1e-7)


def test_a_silent_hub_emits_again_under_the_exchange():
    """A star of equal units: with Reception alone its hub only receives."""
    star = nx.star_graph(7)
    alone = model.FloorEmissionModel(star, 0.8 / 7, mix=EN_MIX_FACTOR, intrinsic=1.0)
    counts = _counts(alone, _start(8, 71), 4800, 1200)
    assert counts[0] == 0 and counts[1:].min() > 100

    shared = model.FloorEmissionModel(
        star, 0.8 / 7, mix=EN_MIX_FACTOR, intrinsic=1.0, exchange=VAL_SCALE_FACTOR
    )
    before = shared.rate.copy()
    counts = _counts(shared, _start(8, 71), 4800, 1200)
    assert _shared(counts) == 1.0 and counts.min() > 100
    assert shared.rate[0] / before[0] > 1.2


@pytest.mark.parametrize(
    "graph",
    [
        nx.path_graph(6),
        pytest.param(nx.random_labeled_tree(20, seed=3), marks=pytest.mark.slow),
    ],
)
def test_the_exchange_gives_an_irregular_support_of_equal_units_a_common_rhythm(graph):
    size = graph.number_of_nodes()
    degree = max(count for _node, count in graph.degree)
    alone = model.FloorEmissionModel(graph, 0.8 / degree, intrinsic=1.0)
    assert _shared(_counts(alone, _start(size, 71), 600 * size, 150 * size)) <= 0.7

    shared = model.FloorEmissionModel(
        graph, 0.8 / degree, intrinsic=1.0, exchange=VAL_SCALE_FACTOR
    )
    counts = _counts(shared, _start(size, 71), 600 * size, 150 * size)
    assert _shared(counts) == 1.0


@pytest.mark.slow
@pytest.mark.parametrize(
    "graph, mix, most",
    [
        (nx.cycle_graph(12), 0.0, 0.2),
        (nx.random_regular_graph(3, 30, seed=5), 0.0, 0.2),
        (nx.complete_graph(12), EN_MIX_FACTOR, 0.7),
    ],
)
def test_the_exchange_carries_rates_spread_by_half_on_three_supports(graph, mix, most):
    """One draw of rates within fifty percent and one start on each support."""
    size = graph.number_of_nodes()
    degree = max(count for _node, count in graph.degree)
    rates = 1.0 + 0.5 * np.random.default_rng(70).uniform(-1.0, 1.0, size)
    alone = model.FloorEmissionModel(graph, 0.8 / degree, mix=mix, intrinsic=rates)
    assert _shared(_counts(alone, _start(size, 71), 600 * size, 150 * size)) <= most

    shared = model.FloorEmissionModel(
        graph, 0.8 / degree, mix=mix, intrinsic=rates, exchange=VAL_SCALE_FACTOR
    )
    before = float(np.log(shared.rate).sum())
    counts = _counts(shared, _start(size, 71), 600 * size, 150 * size)
    assert _shared(counts) == 1.0
    assert float(np.log(shared.rate).sum()) == pytest.approx(before, abs=1e-9)
