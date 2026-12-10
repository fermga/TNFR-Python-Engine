"""The passage of a difference through a settled medium, in its periods.

A difference placed in one part of a settled medium reaches the forms of its
related set at once, through the flow, and no other form. It reaches another
related set only at an emission of a part that differs, through the step of
the rates of the units that have a pair with it. Two parts that share a pair
and hold no relation emit a quarter of a period apart or more, so where no
two parts hold a relation every passage takes that long. Where the parts are
alone on a complete medium a difference of their gaps shrinks in each period
by the reciprocal of the rise to the number of units. At the solution that a
run reached a small difference dies, and at the other admitted solutions of
its equations it grows.

Research evidence for the floor rule set; the set is not canonical. The
statements are derived or observed on exact models at stated parameters. The
[module](_floor_settled_passage.py) owns the twin, the spread, the growth and
the declared reading, and no engine code runs here.
"""

import math

import numpy as np
import pytest

from tests.operators import _floor_rate_exchange as rates
from tests.operators import _floor_settled_passage as passing
from tests.operators import _floor_unit_times as times

RISE = times.RISE

# Runs from a start that no declared table uses, as they ended: the cell, the
# parts in their order of emission, the whole steps that the rate of each
# unit stands from the one supplied after its emission, and the shares of
# the period that follow the emission of each part.
RING = (
    ("ring12", 0.3, 1.0, ("step", 0.3)),
    [[0, 4, 5, 6, 7, 8, 9, 10, 11], [1, 2, 3]],
    [-2, -1, 0, -1, 0, 0, 0, 0, -1, 0, 1, 2],
    [0.333679, 0.666321],
)
THREE = (
    ("complete12", 0.1, 0.1, ("draw", 0.3, 73)),
    [[1, 2, 4, 5, 7, 10, 11], [3, 6, 8, 9], [0]],
    [-7, 0, 0, -8, 0, 0, -8, 0, -8, -8, 0, 0],
    [0.606101, 0.289242, 0.104657],
)
HALVES = (
    ("complete12", 0.3, 1.0, ("step", 0.6)),
    [[6, 7, 8, 9, 10], [0, 1, 2, 3, 4, 5, 11]],
    [-6, -6, -6, -6, -6, -6, -1, -1, -1, -1, -1, 6],
    [0.584923, 0.415077],
)


def _case(cell, order, steps, shares):
    """A settled medium solved from its cut, its order and its rates."""
    model, _size = rates.model_of(*cell)
    pairs = [list(pair) for pair in model.pairs]
    low = model.intrinsic * RISE ** np.array(steps, float)
    guess = np.array(shares) / float(np.mean(low))
    gaps, left = times.settled(pairs, order, low, cell[1], gaps=guess)
    assert left < 1e-10
    assert gaps / gaps.sum() == pytest.approx(shares, abs=1e-5)
    return pairs, low, gaps


def test_a_delay_of_one_of_two_units_alone_passes_at_its_next_emission():
    low = np.array([1.02, 1.0])
    gaps = times.in_turn(low)
    lag = gaps[0] / gaps.sum()
    assert lag == pytest.approx(times.alternating(1.02)[0])
    system, state, order = passing.opened([[0, 1]], [[0], [1]], gaps, low, 0.1, 0.1)
    found, moved, told, same = passing.twin(system, state, order, cycles=5)
    assert same and [fired for _clock, fired in found] == [(1,), (0,)] * 5
    # The second unit emits once before the first one does again: that
    # emission stays where it was, to the last digit.
    assert moved[0] == 0.0
    # Then every emission moves, each gap answering the one before it by
    # the reciprocal of the rise with the other sign.
    assert np.array(moved[1:]) / moved[1] == pytest.approx(passing.delays(9), rel=1e-9)
    assert passing.delays(3) == pytest.approx(
        [1.0, 1.0 - 1.0 / RISE, 1.0 - 1.0 / RISE + RISE**-2]
    )
    # The first emission of the second unit that moves does so by 0.074 of
    # the move of the first, a share of a period after it that is the lag.
    assert moved[2] / moved[1] == pytest.approx(1.0 - 1.0 / RISE)
    assert (found[2][0] - found[1][0]) / gaps.sum() == pytest.approx(lag)
    # The passage of the law carries the same moves to first order.
    assert told[0] == pytest.approx(0.0, abs=1e-15)
    assert np.array(told[1:]) == pytest.approx(np.array(moved[1:]), rel=2e-3)
    # The lags come back: the two end with one delay, the first one times
    # the rise over the rise plus one.
    assert passing.delays(400)[-1] == pytest.approx(RISE / (1.0 + RISE))


def test_a_difference_dies_by_the_rise_to_the_number_of_units_alone():
    # Three units of a complete medium a third of a period apart.
    low = np.ones(3)
    gaps = times.in_turn(low)
    pairs = [[0, 1], [0, 2], [1, 2]]
    system, state, order = passing.opened(pairs, [[0], [1], [2]], gaps, low, 0.1, 1.0)
    groups, shared = passing.related_sets(system, order)
    assert len(set(groups)) == 3 and len(shared) == 3
    value, cycles = passing.growth(system, state, 3)
    assert cycles == passing.CARRIED
    assert value == pytest.approx(-3.0 * math.log(RISE), rel=1e-6)
    assert math.exp(value) == pytest.approx(passing.shrinking(3))
    assert passing.shrinking(2) == pytest.approx(RISE**-2)


def test_two_parts_alone_on_a_complete_medium_shrink_a_difference_as_units():
    cell, order, _steps, _shares = HALVES
    pairs, low, gaps = _case(*HALVES)
    system, state, turn = passing.opened(pairs, order, gaps, low, cell[1], cell[2])
    groups, _shared = passing.related_sets(system, turn)
    assert len(set(groups)) == 2
    value, _cycles = passing.growth(system, state, 2)
    # Twelve units: a difference of the lag of the two parts falls to 0.399
    # of itself in each period.
    assert math.exp(value) == pytest.approx(passing.shrinking(12), rel=1e-6)
    assert passing.shrinking(12) == pytest.approx(0.398983, abs=1e-6)
    period = float(gaps.sum())
    for first, size in ((0, 5), (1, 7)):
        system, state, turn = passing.opened(
            pairs, order, gaps, low, cell[1], cell[2], first
        )
        read = passing.passages(system, state, turn, period)
        assert read["same order"] and read["given"]
        assert (read["early"], read["late"]) == (0, 0)
        (entry,) = read["passages"]
        assert not entry["related"] and entry["pair"]
        # The other part can differ from the next emission of the part
        # moved, a period on, and its first emission after it moves.
        assert entry["since"] == pytest.approx(1.0, abs=1e-9)
        lag = gaps[first] / period
        assert entry["first"] == pytest.approx(1.0 + lag, abs=1e-9)
        assert passing.LEAST <= lag <= 1.0 - passing.LEAST
        # Every unit of it has a pair with each unit of the part moved.
        assert entry["size"] == pytest.approx(1.0 - RISE**-size, rel=2e-3)


def test_between_two_arcs_with_no_relation_a_difference_waits_for_an_emission():
    cell, order, _steps, shares = RING
    pairs, low, gaps = _case(*RING)
    period = float(gaps.sum())
    for first in (0, 1):
        system, state, turn = passing.opened(
            pairs, order, gaps, low, cell[1], cell[2], first
        )
        found, moved, _told, same = passing.twin(system, state, turn)
        assert same
        # The other arc emits once before the arc moved does again, and
        # that emission stays where it was.
        assert len(found[0][1]) == len(turn[1]) and moved[0] == 0.0
        assert abs(moved[1]) > 1e-5 * period and abs(moved[2]) > 1e-7 * period
        read = passing.passages(system, state, turn, period)
        assert (read["early"], read["late"], read["given"]) == (0, 0, True)
        (entry,) = read["passages"]
        assert entry["since"] == pytest.approx(1.0, abs=1e-9)
        assert entry["first"] - entry["since"] == pytest.approx(shares[first], abs=1e-5)
        assert entry["first"] - entry["since"] >= passing.LEAST


def test_through_a_relation_a_difference_passes_before_any_emission():
    cell, order, _steps, _shares = THREE
    pairs, low, gaps = _case(*THREE)
    period = float(gaps.sum())
    # The unit that emits alone holds a relation with the seven units that
    # emit a tenth of a period after it, and none with the four others.
    system, state, turn = passing.opened(pairs, order, gaps, low, cell[1], cell[2], 2)
    groups, shared = passing.related_sets(system, turn)
    assert [len(part) for part in turn] == [1, 7, 4]
    assert groups[0] == groups[1] != groups[2] and len(shared) == 3
    read = passing.passages(system, state, turn, period)
    assert (read["early"], read["late"], read["given"]) == (0, 0, True)
    seven, four = read["passages"]
    # The seven move at their first emission, which the unit has not
    # reached with any emission of its own.
    assert seven["related"] and seven["since"] == 0.0
    assert seven["first"] == pytest.approx(0.104657, abs=1e-5)
    # The four can differ from that emission of the seven on.
    assert not four["related"] and four["pair"]
    assert four["since"] == pytest.approx(0.104657, abs=1e-5)
    assert four["first"] == pytest.approx(0.710758, abs=1e-5)
    # Moved themselves, the four reach the two others only by emitting.
    system, state, turn = passing.opened(pairs, order, gaps, low, cell[1], cell[2], 1)
    read = passing.passages(system, state, turn, period)
    assert [entry["since"] for entry in read["passages"]] == pytest.approx([1.0, 1.0])
    took = [entry["first"] - entry["since"] for entry in read["passages"]]
    assert took == pytest.approx([0.289242, 0.393899], abs=1e-5)
    assert read["early"] == 0


def test_a_small_difference_dies_at_the_solution_of_a_run_and_grows_at_another():
    cell, order, _steps, _shares = RING
    pairs, low, gaps = _case(*RING)
    system, state, _turn = passing.opened(pairs, order, gaps, low, cell[1], cell[2])
    value, cycles = passing.growth(system, state, 2)
    assert cycles == passing.CARRIED
    assert math.exp(value) == pytest.approx(0.9330, abs=1e-3)
    # The other admitted solution of the same cut, order and rates.
    guess = np.array([0.2044, 0.7956]) * gaps.sum()
    other, left = times.settled(pairs, order, low, cell[1], gaps=guess)
    assert left < 1e-10 and not times.admitted(other, pairs, order, low, cell[1])
    assert other / other.sum() == pytest.approx([0.2044, 0.7956], abs=1e-4)
    system, state, _turn = passing.opened(pairs, order, other, low, cell[1], cell[2])
    value, cycles = passing.growth(system, state, 2)
    # The medium leaves that state by itself after a few tens of cycles,
    # and a small difference more than doubles in each of them.
    assert 10 < cycles < 60
    assert math.exp(value) > 2.0


def test_the_spread_reaches_one_related_set_at_each_emission():
    order = [[0], [1], [2], [3]]
    shared = [(0, 1), (1, 2), (2, 3)]
    found = [(0.25 * place, tuple(order[place % 4])) for place in range(1, 13)]
    # Four parts in a row, none related: a quarter of a period for each.
    since = passing.reached(found, order, [0, 1, 2, 3], shared, 1.0)
    assert since == pytest.approx([0.0, 1.0, 1.25, 1.5])
    # With the second and the third related the two differ together.
    since = passing.reached(found, order, [0, 1, 1, 3], shared, 1.0)
    assert since == pytest.approx([0.0, 1.0, 1.0, 1.5])
    # A part that shares no pair with a part that differs is not reached.
    since = passing.reached(found, order, [0, 1, 2, 3], [(0, 1), (2, 3)], 1.0)
    assert since[:2] == pytest.approx([0.0, 1.0]) and since[2:] == [None, None]


def _read(sets, entries, value, others=()):
    """What ``read`` stores for a run of two parts moved in turn."""
    return {
        "parts": 2,
        "sets": sets,
        "shared": 1,
        "growth": value,
        "cycles": 160,
        "moved": [
            {
                "same order": True,
                "given": True,
                "early": early,
                "late": 0,
                "own": -1e-3,
                "passages": [
                    {
                        "part": 1,
                        "related": sets == 1,
                        "pair": True,
                        "since": since,
                        "first": first,
                        "size": 0.07,
                    }
                ],
            }
            for early, since, first in entries
        ],
        "others": [
            {"miss": 1e-13, "held": False, "returns": True, "ends": "moving", **other}
            for other in others
        ],
    }


def test_the_reading_counts_the_passages_and_the_growths():
    cell = ("ring12", 0.3, 1.0, ("step", 0.3))
    results = [
        # No relation, on time, a quarter or more: the difference dies.
        (
            (*cell, 2),
            _read(2, [(0, 1.0, 1.4), (0, 1.0, 1.6)], -0.07, [{"growth": 0.8}]),
        ),
        # One related set: the other part moves a tenth of a period on.
        ((*cell, 3), _read(1, [(0, 0.0, 0.1), (0, 0.0, 0.9)], -0.2)),
        # An emission that moves before it can, and a difference that grows.
        (
            (*cell, 4),
            _read(2, [(1, 1.0, 0.4), (0, 1.0, 1.2)], 0.01, [{"growth": -0.1}]),
        ),
        ((*cell, 5), {"error": "broken"}),
    ]
    read = passing.regularities(results)
    assert (read["runs"], read["broken"]) == (4, 1)
    assert read["U1 no emission moves before its part can differ"] == [2, 3, False]
    name = "U2 a passage with no relation takes a quarter of a period or more"
    assert read[name] == [1, 2, False]
    assert read["U3 a small difference dies in a settled run"] == [2, 3, False]
    name = "U4 a small difference grows at the other admitted solutions"
    assert read[name] == [1, 2, False]
    assert read["passages"] == 6 and read["others where it dies"] == 1
    assert read["periods of a passage with no relation"] == pytest.approx(
        [-0.6, 0.3, 0.6]
    )
    assert read["periods of a passage inside a related set"] == pytest.approx(
        [0.1, 0.5, 0.9]
    )


@pytest.mark.slow
def test_a_run_of_the_declared_reading_is_read_from_what_was_stored():
    """A cell of the declared reading: a complete medium in two parts."""
    task = ("complete12", 0.3, 1.0, ("step", 0.6), 4)
    stored = times.run(*task)
    assert stored["kind"] == "settled"
    found = passing.read(task, stored)
    assert (found["parts"], found["sets"], found["shared"]) == (2, 2, 1)
    # Twelve units and no relation between the two parts.
    assert math.exp(found["growth"]) == pytest.approx(passing.shrinking(12), rel=1e-6)
    took, sizes = [], []
    for moved in found["moved"]:
        assert moved["same order"] and moved["given"]
        assert (moved["early"], moved["late"]) == (0, 0)
        (entry,) = moved["passages"]
        assert entry["since"] == pytest.approx(1.0, abs=1e-9)
        took.append(entry["first"] - entry["since"])
        sizes.append(entry["size"])
    assert sorted(took) == pytest.approx([0.415077, 0.584923], abs=1e-5)
    assert sorted(sizes) == pytest.approx([1.0 - RISE**-5, 1.0 - RISE**-7], rel=2e-3)
    # Its equations have another admitted solution, where a difference grows.
    (other,) = found["others"]
    assert not other["held"] and math.exp(other["growth"]) > 5.0
    read = passing.regularities([(task, found)])
    assert read["U1 no emission moves before its part can differ"] == [1, 1, True]
    name = "U2 a passage with no relation takes a quarter of a period or more"
    assert read[name] == [1, 1, True]
    assert read["U3 a small difference dies in a settled run"] == [1, 1, True]
    name = "U4 a small difference grows at the other admitted solutions"
    assert read[name] == [1, 1, True]
