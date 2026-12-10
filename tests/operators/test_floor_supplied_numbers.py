"""The numbers that the floor rule set receives by hand (Proposition 64).

The law reads four numbers that nothing derives, and one that the identity
of capacity and rhythm gives. These tests check how many it reads, that a
settled medium does not read the share of a step, the three tolerances of a
rate with the conductances at which two of them meet, the pairs that the
exchange holds apart, the lag at which the forms of two units stop moving
together, and the table of the declared reading.

Research evidence for the floor rule set; the set is not canonical. The
statements are derived or observed on exact models at stated parameters. The
[module](_floor_supplied_numbers.py) owns the functions and the declared
reading, and no engine code runs here.
"""

import copy
import math

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_medium_identity as identity
from tests.operators import _floor_part_units as pu
from tests.operators import _floor_rate_exchange as rates
from tests.operators import _floor_rule_survey as rs
from tests.operators import _floor_supplied_numbers as sn
from tests.operators._floor_pressure_sweep import start

RISE, QUARTER = sn.RISE, sn.QUARTER


def _events(system, state, count):
    found = []
    for _ in range(count):
        elapsed, fired, state = system.event(state)
        found.append((elapsed, tuple(fired)))
    return found, state


def test_the_law_reads_a_full_conductance_over_the_sink_conductance():
    """Every conductance times a number, and every rate over it: the same events."""
    graph = nx.cycle_graph(6)
    drawn = np.linspace(1.0, 1.3, 6)
    plain = sn.units_at(graph, drawn, sn.point_of(full=0.2, share=0.1))
    scaled = sn.units_at(
        graph, drawn / 2.5, sn.point_of(full=0.5, share=0.1), sinks=np.full(6, 2.5)
    )
    one, _state = _events(plain, start(6, 4), 150)
    other, _state = _events(scaled, start(6, 4), 150)
    assert [fired for _elapsed, fired in one] == [fired for _elapsed, fired in other]
    assert np.allclose(
        [elapsed for elapsed, _fired in one],
        [elapsed for elapsed, _fired in other],
        atol=1e-9,
    )
    assert np.allclose(plain.between * 2.5, scaled.between, atol=1e-12)


@pytest.fixture(scope="module")
def settled():
    """A complete medium of eight unlike units, settled in two parts."""
    system, state, found = pu.settle_on(
        nx.complete_graph(8), 0.1, 0.1, ("step", 0.3), 0, windows=1, after=1
    )
    assert found["kind"] == "settled"
    return system, state


def test_a_settled_medium_does_not_read_the_share_of_a_step(settled):
    system, state = settled
    one, other = copy.deepcopy(system), copy.deepcopy(system)
    other.step = 1.0
    assert one.step == 0.1
    kept, _state = _events(one, state.copy(), 40)
    moved, _state = _events(other, state.copy(), 40)
    assert [fired for _elapsed, fired in kept] == [fired for _elapsed, fired in moved]
    assert np.allclose(
        [elapsed for elapsed, _fired in kept],
        [elapsed for elapsed, _fired in moved],
        atol=1e-9,
    )


def test_the_three_tolerances_of_a_rate_and_where_two_of_them_meet():
    held = sn.tolerances()
    assert held["exchange"] == pytest.approx(1.0 - 1.0 / RISE)
    assert held["wave"] == pytest.approx(1.0 - identity.wave_edge(0.1))
    assert held["exchange"] < held["wave"] < held["gate"] == QUARTER
    # The wave holds as far as one step of the exchange at one sum of
    # relations, the least conductance of the chapter on the rates, and as
    # far as the gate at another. The two full conductances of the declared
    # readings stand between them.
    step, gate = sn.relations_at(1.0 / RISE), sn.relations_at(1.0 - QUARTER)
    assert step == pytest.approx(rates.least_conductance(), rel=1e-12)
    assert (step, gate) == (
        pytest.approx(0.07371, abs=1e-5),
        pytest.approx(0.31328, abs=1e-5),
    )
    assert step < 0.1 < 0.3 < gate
    for edge in (0.6, 0.75, 0.9, 1.0 / RISE):
        assert identity.wave_edge(sn.relations_at(edge)) == pytest.approx(
            edge, rel=1e-12
        )
    assert identity.hold_edge(0.1, 1) == pytest.approx(identity.wave_edge(0.1))
    assert identity.hold_edge(0.4, 1) == 1.0 - QUARTER
    # A wave opens a unit in the last part of its cycle only, and anywhere
    # in it when its relations add up to the sink conductance.
    assert sn.wave_window(0.0) == 0.0
    assert sn.wave_window(1.0) == pytest.approx(1.0)
    assert sn.wave_window(0.1) == pytest.approx(0.15857, abs=1e-5)
    assert sn.wave_window((math.exp(QUARTER) - 1.0) / (math.e - 1.0)) == pytest.approx(
        QUARTER
    )


@pytest.mark.parametrize("rise", [RISE, RISE**0.5, RISE**4])
def test_the_exchange_holds_two_units_within_a_step_and_apart_within_a_window(rise):
    for ratio in (1.0 / rise + 1e-9, 0.97, 1.0, 1.02, rise - 1e-9):
        if 1.0 / rise < ratio < rise:
            assert 0.0 < sn.lag_alone(ratio, rise) < 1.0
            gaps, period = rs.turns([ratio, 1.0], rise)
            assert gaps[0] / period == pytest.approx(sn.lag_alone(ratio, rise))
    assert sn.lag_alone(1.0, rise) == pytest.approx(0.5)
    assert sn.lag_alone(rise * 1.01, rise) > 1.0
    assert sn.lag_alone(0.99 / rise, rise) < 0.0
    low, high = sn.apart_window(rise)
    assert low * high == pytest.approx(1.0)
    assert sn.lag_alone(low, rise) == pytest.approx(QUARTER)
    assert sn.lag_alone(high, rise) == pytest.approx(1.0 - QUARTER)
    # To the first order the window is one less two quarter turns of a step.
    assert math.log(high) == pytest.approx(
        0.5 * math.log(rise), rel=0.02 + math.log(rise)
    )


def test_a_pair_within_the_window_takes_turns_for_good_with_no_relation():
    """Seen on the look of the chapter: a start that the exchange holds apart."""
    found = sn.pair_ends(0.1, 1.0, 0.9064, 0.7, 1.0)
    assert not found["as one"]
    assert found["relation"] == 0.0
    assert found["periods"][0] == pytest.approx(found["periods"][1], rel=1e-9)
    low, high = sn.apart_window()
    assert low < found["ratio after emissions"] < high
    assert found["lag"] == pytest.approx(
        sn.lag_alone(found["ratio after emissions"]), abs=1e-6
    )
    assert QUARTER < found["lag"] < 1.0 - QUARTER
    assert sn.held_apart(found, 1.0)


def test_a_pair_at_half_the_step_ends_as_one_from_the_same_start():
    found = sn.pair_ends(0.1, 1.0, 0.9064, 0.7, 0.5)
    assert found["as one"]
    assert found["relation"] == pytest.approx(1.0, abs=1e-6)


def test_the_forms_of_two_units_stop_moving_together_at_a_fifth_of_a_turn():
    reach = sn.overlap_reach()
    assert reach == pytest.approx(0.210527, abs=1e-6)
    assert sn.overlap(reach) == pytest.approx(0.0, abs=1e-14)
    own = (np.arange(200000) + 0.5) / 200000
    form = np.exp(-own)
    for lag in (0.0, 0.1, reach, 0.25, 0.4, 0.5):
        moved = np.exp(-((own + lag) % 1.0))
        counted = float(np.mean(form * moved) - np.mean(form) * np.mean(moved))
        # The midpoint rule on a form with one jump: an error of the mesh.
        assert counted == pytest.approx(sn.overlap(lag), abs=2e-6)
        assert sn.overlap(lag) == pytest.approx(sn.overlap(1.0 - lag), abs=1e-14)
    assert sn.overlap(0.2) > 0.0 > sn.overlap(QUARTER) > sn.overlap(0.5)


@pytest.mark.parametrize("rise", [RISE, RISE**2, 1.001])
def test_the_rhythm_of_units_with_no_relation_stands_at_the_mean_of_their_rates_or_above(
    rise,
):
    """One unit of own time in a period, and a product that the exchange keeps."""
    step = math.log(rise)
    after = np.exp(step * np.array([0.1, -0.2, 0.25, -0.05]))
    gaps, period = rs.turns(after, rise)
    count = len(after)
    assert gaps.min() > 0.0
    # Just after the emission of the first unit, a unit that emitted `k`
    # instants before it has risen `k` steps.
    risen = np.array([0] + [count - place for place in range(1, count)])
    mean = float(np.exp(np.mean(np.log(after) + step * risen)))
    rhythm = 1.0 / period
    assert rhythm >= mean
    assert rhythm <= float((after * rise ** (count - 1)).min()) * (1.0 + 1e-12)
    # The gap closes with the step.
    assert rhythm / mean - 1.0 < 2.0 * step**2 * count**2


def test_the_table_moves_one_number_at_a_time():
    jobs = sn.tasks()
    media = [task for task in jobs if task[0] == "medium"]
    pairs = [task for task in jobs if task[0] == "pair"]
    assert (len(media), len(pairs)) == (280, 960)
    moved = {sn.moved_of(task[4]) for task in media}
    assert None in moved and len(moved) == 14
    assert {key for key, _value in moved - {None}} == set(sn.BASE)
    with pytest.raises(ValueError):
        sn.moved_of(sn.point_of(power=2.0, full=0.3))
    for power in sn.PAIR_POWERS:
        ratios = sn.pair_ratios(power)
        assert len(ratios) == sn.PAIR_RATIOS
        assert RISE ** (-2.0 * power) < min(ratios) < max(ratios) < 1.0


@pytest.mark.slow
@pytest.mark.parametrize(
    "moved, kind, sizes, rhythm",
    [
        ({}, "settled", [2, 10], 1.127615),
        ({"power": 0.25}, "one", [12], 1.087917),
        ({"quarter": 0.375}, "one", [12], 1.167389),
        ({"quarter": 0.125}, "settled", [1, 5, 6], 1.084965),
        ({"full": 0.03}, "settled", [1, 1, 1, 1, 1, 1, 6], 1.101053),
    ],
)
def test_declared_runs_of_twelve_units_solved_again(moved, kind, sizes, rhythm):
    """Five rows of the declared table: one medium at the base and at four moves."""
    found = sn.run("complete12", ("step", 0.3), 2, sn.point_of(**moved))
    assert (found["kind"], found["sizes"]) == (kind, sizes)
    assert found["rhythm over mean"] == pytest.approx(rhythm, abs=1e-6)
    assert found["rhythms"] == 1 and abs(found["product moved"]) < 1e-9
    assert len(found["state"]["forms"]) == 12


@pytest.mark.slow
def test_declared_pairs_solved_again():
    """At half the step six declared pairs end as one, with their full relation."""
    for ratio in sn.pair_ratios(0.5)[:6]:
        found = sn.pair_ends(0.3, 1.0, ratio, 0.4, 0.5)
        assert found["as one"] and found["relation"] == pytest.approx(1.0, abs=1e-9)
