"""Rates as a state of the law: the exchange of capacity with the memory.

The chapter derives what the exchange keeps, where it stops and what a pair
reaches, and declares a reading of the two grids. Each test sets a statement
of that derivation against the exact model: no engine code runs. The last
two hold cells of the declared reading, on the fast form of the model.
"""

import math

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_medium_identity as identity
from tests.operators import _floor_rate_exchange as rates
from tests.operators._floor_fast_model import FastRateExchangeModel
from tests.operators._floor_pressure_sweep import EVENTS_RATIO, start, weighted

RISE = rates.RISE


def _ring(size, fall, *, scale=1.0, **options):
    graph = nx.cycle_graph(size)
    options.setdefault("reading", "pairs")
    return rates.RateExchangeModel(
        weighted(graph, 0.0),
        intrinsic=scale * np.linspace(1.0, 1.0 - fall, size),
        ratio=EVENTS_RATIO,
        record=False,
        band=rates.GATE,
        rhythm=True,
        **options,
    )


def test_the_rise_is_the_registered_step_of_expansion():
    assert RISE == pytest.approx(1.0 + 1.0 / (4.0 * math.pi), rel=1e-15)
    with pytest.raises(ValueError):
        _ring(4, 0.1, full=0.1, step=1.0, exchange=1.0)
    with pytest.raises(ValueError):
        _ring(4, 0.1, full=0.1, step=1.0, reading="medium")


@pytest.mark.parametrize("reading", rates.READINGS)
def test_the_exchange_keeps_the_product_of_the_rates(reading):
    system = _ring(6, 0.3, full=0.3, step=0.1, reading=reading)
    first, state = system.intrinsic.copy(), start(6, 3)
    for _ in range(600):
        _elapsed, _fired, state = system.event(state)
    assert system.steps > 10.0
    assert np.abs(system.intrinsic / first - 1.0).max() > 0.05
    assert np.prod(system.intrinsic) == pytest.approx(np.prod(first), rel=1e-12)
    # The rate of a unit is its first rate moved by the steps that it took.
    assert system.intrinsic == pytest.approx(first * RISE**system.moved, rel=1e-12)
    alone = system.turn / (system.intrinsic * system.sinks)
    assert system.own == pytest.approx(alone, rel=1e-12)


def test_on_the_pairs_of_the_medium_a_rate_counts_emissions():
    """The steps of a unit are the emissions of its pairs less its own."""
    system = _ring(6, 0.3, full=0.3, step=0.1)
    state, shared = start(6, 3), 0
    for _ in range(600):
        _elapsed, fired, state = system.event(state)
        shared += len(fired) > 1
    counts = system.emitted
    expected = [
        sum(counts[other] - counts[unit] for other in system.related[unit])
        for unit in range(6)
    ]
    assert shared > 10
    assert np.abs(system.moved).max() >= 1.0
    assert system.moved.tolist() == expected


@pytest.mark.parametrize(
    "reading, scale, events, near",
    [
        ("pairs", 2.5, 300, 1e-9),
        ("relations", 4.0, 300, 1e-12),
        ("relations", 2.5, 300, 1e-6),
    ],
)
def test_a_scaling_of_every_rate_is_a_change_of_clock(reading, scale, events, near):
    one = _ring(5, 0.4, full=0.3, step=0.1, reading=reading)
    other = _ring(5, 0.4, full=0.3, step=0.1, reading=reading, scale=scale)
    left = right = start(5, 4)
    for _ in range(events):
        slow, fired, left = one.event(left)
        fast, again, right = other.event(right)
        assert again == fired
        assert fast * scale == pytest.approx(slow, rel=near, abs=1e-12)
    assert one.steps > 5.0
    assert right == pytest.approx(left, rel=near)
    assert other.between == pytest.approx(one.between, rel=near, abs=1e-12)
    assert other.intrinsic == pytest.approx(scale * one.intrinsic, rel=near)
    assert other.period * scale == pytest.approx(one.period, rel=near)


def test_units_that_emit_together_exchange_nothing():
    system = _ring(6, 0.0, full=0.1, step=1.0)
    state = np.full(6, rates.units.SINK + rates.units.SPAN)
    for _ in range(40):
        _elapsed, fired, state = system.event(state)
        assert fired == tuple(range(6))
    assert system.steps == 0.0
    assert system.intrinsic == pytest.approx(1.0)


def test_a_unit_that_holds_its_own_period_holds_it_at_its_present_rate():
    system = _ring(4, 0.3, full=0.1, step=1.0)
    state = start(4, 1)
    for _ in range(3):
        _elapsed, _fired, state = system.event(state)
    assert system.steps > 0.0 and system.keeps.any()
    own = system.turn / (system.intrinsic * system.sinks)
    assert system.own == pytest.approx(own)
    assert system.period[system.keeps].tolist() == own[system.keeps].tolist()
    # A period that a unit took is the time between its last two emissions.
    for _ in range(400):
        _elapsed, _fired, state = system.event(state)
    took = ~system.keeps
    assert took.any()
    assert np.abs(system.period[took] / own[took] - 1.0).max() > 1e-6


def test_the_ratios_that_a_pair_reaches_lie_one_step_apart():
    near, far = rates.lattice(1.0, 0.55)
    assert near == pytest.approx(1.0 / (0.55 * RISE**8), rel=1e-12)
    assert far == pytest.approx(0.55 * RISE**6, rel=1e-12)
    assert near / far == pytest.approx(RISE**2 * near**2, rel=1e-12)
    # A ratio already inside one step of one is its own nearest point.
    assert rates.lattice(0.97, 1.0)[0] == pytest.approx(0.97)
    assert rates.lattice(1.0, 0.97)[1] == pytest.approx(1.0 / (0.97 * RISE**2))
    # The worst pair of rates stands half a step from one.
    assert rates.lattice(1.0, 1.0 / RISE)[0] == pytest.approx(1.0 / RISE)


def test_the_least_conductance_makes_the_hold_edge_one_step_wide():
    least = rates.least_conductance()
    assert least == pytest.approx(0.0737, abs=1e-4)
    assert identity.wave_edge(least) == pytest.approx(1.0 / RISE, rel=1e-12)
    # At the conductances of the grids the edge is wider than a step.
    assert identity.hold_edge(0.1, 1) < 1.0 / RISE < identity.hold_edge(0.05, 1)


def test_the_band_of_a_medium_that_emits_as_one():
    low, high = rates.band(12, 0.1, 2)
    assert low == rates.BELOW == 0.95
    edge = identity.hold_edge(0.1, 2)
    assert high == pytest.approx(1.02 ** (1 / 12) * edge ** (-11 / 12), rel=1e-12)
    assert high == pytest.approx(1.1966, abs=1e-4)
    # Where the gate of Mutation binds the band is that of three quarters.
    assert rates.band(24, 0.3, 23)[1] == pytest.approx(
        1.02 ** (1 / 24) * 0.75 ** (-23 / 24), rel=1e-12
    )
    assert rates.geometric([1.0, 0.25]) == pytest.approx(0.5)


def test_the_declared_reading_is_two_readings_of_every_cell_from_six_starts():
    tasks = rates.tasks()
    assert len(tasks) == 2592
    assert [task[5] for task in tasks[:1296]] == ["pairs"] * 1296
    assert [task[5] for task in tasks[1296:]] == ["relations"] * 1296
    assert [task[:5] for task in tasks[:1296]] == identity.tasks()
    assert [task[:5] for task in tasks[1296:]] == identity.tasks()
    assert {task[4] for task in tasks} == {2, 3, 4, 5, 6, 7}


def _outcome(rhythm, first, last, steps, parts=None, whole=True):
    size = len(rhythm)
    return {
        "parts": [list(range(size))] if parts is None else parts,
        "whole": whole,
        "rhythm": list(rhythm),
        "emissions": [300] * size,
        "relations": [0.1] * size,
        "span": 300.0,
        "steps": [5.0] * 12 + [steps],
        "rates": {
            "first": list(first),
            "opening": list(last),
            "low": list(last),
            "high": list(last),
            "last": list(last),
        },
        "counting": 0.0,
        "refusals": 0,
    }


def test_the_reading_counts_what_it_declares():
    cell = ["ring12", 0.1, 1.0, ["step", 0.3]]
    first = np.linspace(1.0, 0.7, 12)
    mean = rates.geometric(first)
    settled = np.full(12, mean)
    results = []
    for seed in range(2, 8):
        rhythm = np.full(12, 1.04 * mean if seed < 7 else 1.07 * mean)
        results.append(([*cell, seed, "pairs"], _outcome(rhythm, first, settled, 0.0)))
    apart = np.where(np.arange(12) < 6, 1.0, 0.8)
    for seed in range(2, 8):
        outcome = _outcome(apart, first, first, 0.0, parts=[[0, 1], [2]])
        results.append(([*cell, seed, "relations"], outcome))
    results.append((["ring12", 0.3, 1.0, ["step", 0.3], 2, "pairs"], {"error": "x"}))
    control = [([*cell, seed], {"rhythm": apart.tolist()}) for seed in range(2, 8)]
    read = rates.regularities(results, "pairs", control)
    assert (read["runs"], read["broken"], read["cells"]) == (7, 1, 1)
    assert read["N1 one rhythm in a run"] == [6, 6, True]
    assert read["N2 every unit keeps one rhythm from every start"] == [0, 1, False]
    assert read["N3 a medium that emits as one stands in the band"] == [6, 6, True]
    assert read["N4 a run whose exchange has stopped emits as one"] == [6, 6, True]
    assert read["runs whose exchange has stopped"] == [6, 6]
    assert read["runs that keep the product of the rates"] == [6, 6]
    assert read["organizations of a cell"] == {2: 1}
    assert read["rhythm over the mean of the rates"] == pytest.approx(
        [1.04, 1.04, 1.07]
    )
    across = read["spread of the rhythm across the starts of a cell"]
    assert across == pytest.approx([1.07 / 1.04 - 1.0] * 2)
    assert read["against the control"]["control True, exchange False"] == 1
    other = rates.regularities(results, "relations", control)
    assert (other["runs"], other["broken"]) == (6, 0)
    assert other["N1 one rhythm in a run"] == [0, 6, False]
    assert other["N2 every unit keeps one rhythm from every start"] == [1, 1, True]
    assert other["N4 a run whose exchange has stopped emits as one"] == [0, 6, False]
    assert other["against the control"]["control True, exchange True"] == 1
    # A rhythm above the band counts against the third regularity.
    results[0][1]["rhythm"] = [1.3 * mean] * 12
    again = rates.regularities(results, "pairs")
    assert again["N3 a medium that emits as one stands in the band"][:2] == [5, 6]


@pytest.mark.slow
def test_a_pair_stops_at_the_first_ratio_inside_its_window():
    """Three steps bring a ratio of 0.55 above the capture edge of 0.85."""
    found = rates.pair(0.3, 1.0, 0.55, 0.3)
    last = found["rates"]
    assert found["as one"] and found["steps"] == 0.0
    assert min(last) / max(last) == pytest.approx(0.55 * RISE**6, rel=1e-9)
    assert 0.55 * RISE**4 < identity.CAPTURE[0.3, 1.0] < 0.55 * RISE**6
    assert np.prod(last) == pytest.approx(0.55, rel=1e-12)
    # As one, the two emit near the rate of the faster of them.
    assert found["rhythm"][0] == pytest.approx(max(last), rel=5e-3)
    # At the weaker conductance the same pair goes one step further.
    again = rates.pair(0.1, 1.0, 0.55, 0.3)
    assert again["as one"]
    assert min(again["rates"]) / max(again["rates"]) == pytest.approx(
        rates.lattice(1.0, 0.55)[0], rel=1e-9
    )


@pytest.mark.slow
def test_a_pair_with_no_ratio_inside_its_window_alternates_at_its_mean():
    """At a share of 0.1 the capture edge of 0.95 leaves 0.93 and 0.9226 out."""
    near, far = rates.lattice(1.0, 0.93)
    assert far < near < identity.CAPTURE[0.1, 0.1]
    found = rates.pair(0.1, 0.1, 0.93, 0.3)
    last = found["rates"]
    assert not found["as one"]
    assert found["steps"] == 600.0
    assert min(last) / max(last) == pytest.approx(near, rel=1e-9) or min(last) / max(
        last
    ) == pytest.approx(far, rel=1e-9)
    mean = rates.geometric([1.0, 0.93])
    assert found["rhythm"] == pytest.approx([mean, mean], rel=2e-3)
    # At a share of one the edge is 0.91 and the same pair emits as one.
    assert rates.pair(0.1, 1.0, 0.93, 0.3)["as one"]


@pytest.mark.slow
def test_on_relations_two_units_a_quarter_apart_exchange_nothing():
    found = rates.pair(0.1, 1.0, 0.7, 0.3, reading="relations")
    assert not found["as one"]
    assert found["rates"] == [1.0, 0.7]
    assert found["rhythm"] == pytest.approx([1.0, 0.7], rel=1e-4)
    # Nearer than a quarter they come to emit as one, at a ratio off the steps.
    near = rates.pair(0.1, 1.0, 0.8, 0.3, reading="relations")
    ratio = min(near["rates"]) / max(near["rates"])
    assert near["as one"] and near["steps"] == 0.0
    assert identity.hold_edge(0.1, 1) < ratio < 1.0
    assert min(abs(ratio - point) for point in rates.lattice(1.0, 0.8)) > 5e-3
    # On the pairs of the medium the same two units exchange and emit as one.
    assert rates.pair(0.1, 1.0, 0.7, 0.3)["as one"]


@pytest.mark.slow
def test_on_the_pairs_the_start_decides_where_a_ring_comes_to_rest():
    """A cell of the declared reading from two of its six starts.

    From each the ring ends as one set of twelve with the exchange stopped,
    and the two rhythms differ by eight percent. The declared runs were made
    on the layered model, whose numbers the fast one returns.
    """
    cell = ("ring12", 0.3, 1.0, ("draw", 0.3, 72))
    found = [
        rates.run(*cell, seed, "pairs", model=FastRateExchangeModel) for seed in (2, 3)
    ]
    mean = rates.geometric(found[0]["rates"]["first"])
    over = []
    for outcome in found:
        assert len(outcome["parts"]) == 1 and outcome["whole"]
        assert outcome["steps"][0] > 0.0 and not any(outcome["steps"][1:])
        assert outcome["counting"] == 0.0
        last = outcome["rates"]["last"]
        assert rates.geometric(last) == pytest.approx(mean, rel=1e-12)
        rhythm = np.array(outcome["rhythm"])
        assert rhythm.max() / rhythm.min() - 1.0 < 1e-9
        over.append(float(rhythm[0] / mean))
    assert over == pytest.approx([1.119687, 1.208586], abs=2e-3)
    low, high = rates.band(12, 0.3, 2)
    assert low <= min(over) and max(over) <= high


@pytest.mark.slow
def test_on_the_relations_a_unit_a_quarter_apart_stays_apart():
    """A cell of the declared reading from one of its six starts.

    Eleven units of the ring come to emit as one. The twelfth emits at its
    own rate, more than a quarter below their rhythm, and its two relations
    stand at none: the exchange has stopped with two rhythms in the medium.
    """
    cell = ("ring12", 0.3, 1.0, ("step", 0.3))
    outcome = rates.run(*cell, 2, "relations", model=FastRateExchangeModel)
    assert sorted(outcome["parts"], key=len) == [[10], [*range(10), 11]]
    assert outcome["whole"]
    assert outcome["steps"][0] > 0.0 and not any(outcome["steps"][1:])
    rhythm = np.array(outcome["rhythm"])
    others = np.delete(rhythm, 10)
    assert others.max() / others.min() - 1.0 < 1e-9
    assert rhythm[10] / others[0] == pytest.approx(0.742052, abs=2e-3)
    assert rhythm[10] / others[0] < 1.0 - rates.GATE
    assert rhythm[10] == pytest.approx(outcome["rates"]["last"][10], rel=1e-3)
    system, _size = rates.model_of(*cell, "relations")
    held = dict(zip(system.pairs, outcome["relations"]))
    assert held[9, 10] < 1e-12 and held[10, 11] < 1e-12
    assert min(held[pair] for pair in system.pairs if 10 not in pair) > 0.29
