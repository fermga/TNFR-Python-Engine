"""What a push on the rate of a unit carries: an edge and a count of turns.

With supplied rates a set holds a unit against a push on its rate between
two edges, which are solved from its state of rest as one. Beyond an edge
the unit emits at its own rate and the turns go around it without end. With
the exchange on the pairs a turn around a unit moves as many steps of its
rate as it has pairs, against the push, so a push beyond an edge is answered
by a whole number of turns. Every statement reads ratios of rates: a change
of clock changes none of them.

Research evidence for the floor rule set; the set is not canonical. The
statements are derived or observed on exact models at stated parameters. The
[module](_floor_rate_pushes.py) owns the edges of a push, the turns that a
push can carry, the torus of equal units that emits as one, the push of a
rate and the declared reading, and no engine code runs here.
"""

import numpy as np
import pytest

from tests.operators import _floor_medium_identity as identity
from tests.operators import _floor_rate_pushes as pushes
from tests.operators import _floor_windings as wind
from tests.operators.test_floor_windings import TORUS, _settled

RISE = pushes.RISE
UNIT = pushes.UNIT


def _answer(law, full, ratio, emissions=40, share=1.0, rate=1.0):
    system, state, faces, one = pushes.model_as_one(full, share, law, rate)
    assert one
    pushes.push_rate(system, UNIT, ratio)
    return pushes.answered(system, state, faces, UNIT, emissions)


def test_the_two_edges_are_those_of_a_unit_beside_a_set():
    """Solved from the state of rest as one, against the hold edge.

    Below, the four neighbours of a slower unit open it down to the hold
    edge: the gate at a conductance of 0.1. Above, each neighbour of a
    faster unit is opened by it alone, and the hold edge bounds the rhythm
    of the medium, which stands a little under the rate of that unit.
    """
    lower, upper = pushes.edges(0.1)
    assert lower == pytest.approx(identity.hold_edge(0.1, 4), abs=1e-6) == 0.75
    led = 1.0 / identity.hold_edge(0.1, 1)
    assert led == pytest.approx(1.1078, abs=1e-4)
    assert led < upper == pytest.approx(1.1113, abs=1e-4)
    assert pushes.rests_as_one(0.1, 0.76) and not pushes.rests_as_one(0.1, 0.74)
    assert pushes.rests_as_one(0.1, 1.11) and not pushes.rests_as_one(0.1, 1.12)


def test_the_turns_that_a_push_can_carry():
    assert pushes.turns_of(0.9, 0.1) == (0, 0)
    # One turn moves four steps: 0.7 goes back between the edges at once.
    assert 0.7 * RISE**4 == pytest.approx(0.951, abs=1e-3)
    assert pushes.turns_of(0.7, 0.1) == (1, 1)
    assert pushes.turns_of(0.5, 0.1) == (2, 2)
    assert pushes.turns_of(2.0, 0.1) == (2, 2)
    # Between an edge and one turn of the rhythm a push may carry none.
    assert pushes.turns_of(0.74, 0.1) == (0, 1)
    assert pushes.turns_of(1.2, 0.1) == (0, 1)
    assert pushes.turns_of(0.4, 0.1) == (2, 3)
    assert pushes.grid(0.1)[:3] == [0.4, 0.5, 0.6] and len(pushes.grid(0.1)) == 14


def test_the_turns_around_a_unit_from_the_whole_numbers_of_its_pairs():
    class _Follower:
        pairs = [(0, 1), (1, 2), (0, 2)]
        whole = np.array([3.0, -1.0, 0.0])

    found = pushes.around(_Follower(), np.zeros(3), 3)
    assert found.tolist() == [-3.0, 4.0, -1.0] and found.sum() == 0.0
    assert pushes.apart(0, 35) == 2 and pushes.apart(14, 14) == 0


@pytest.mark.parametrize("ratio", [0.8, 1.05])
def test_with_supplied_rates_a_unit_between_the_edges_is_held(ratio):
    """A slower unit emits with the others, and they follow a faster one."""
    read = _answer("supplied", 0.1, ratio)
    assert pushes.held(read) and read["kind"] == "one" and read["carries"] == 0
    unit, far = read["rhythms"]
    assert unit == pytest.approx(far, rel=1e-9)
    if ratio < 1.0:
        assert far == pytest.approx(1.0, abs=1e-5)
    else:
        assert 1.04 < far < ratio


@pytest.mark.parametrize("ratio", [0.7, 1.3])
def test_with_supplied_rates_a_unit_beyond_an_edge_is_let_go_for_good(ratio):
    """It emits at its own rate, and each of its pairs carries what they differ."""
    read = _answer("supplied", 0.1, ratio)
    assert not pushes.held(read) and read["missed"] == 0
    less = pushes.whole_turns(read)
    assert less is not None and less >= 8
    unit, far = read["rhythms"]
    assert unit == pytest.approx(ratio, abs=0.02) and far == pytest.approx(
        1.0, abs=0.01
    )
    assert abs(read["turns"]) == pytest.approx(
        4 * less, abs=4 * (2 * read["stage"] + 1)
    )
    assert read["steps"] == 0.0 and read["miss"] is None


@pytest.mark.parametrize("ratio, turns", [(0.7, 1), (0.5, 2), (1.4, -1), (2.0, -2)])
def test_on_the_pairs_a_push_beyond_an_edge_is_answered_by_whole_turns(ratio, turns):
    """Each turn around the unit moves four steps of its rate against the push.

    The unit emits once less than each neighbour for a turn that slows the
    others, and once more for one that speeds them. Each neighbour gives or
    takes one step, and the steps add up to nothing.
    """
    read = _answer("pairs", 0.1, ratio)
    assert read["less"] == [turns] * 4 and read["missed"] == 0
    assert read["steps"] == 4.0 * turns and read["sum"] == 0.0
    assert read["miss"] <= 4 * (2 * read["stage"] + 1)
    assert abs(turns) in range(*np.add(pushes.turns_of(ratio, 0.1), (0, 1)))
    assert read["spread"]["1"] == -float(turns) and read["spread"]["3"] == 0.0
    assert read["last"] < 20.0


def test_on_the_pairs_a_push_between_the_edges_moves_no_step():
    read = _answer("pairs", 0.1, 0.8)
    assert pushes.held(read) and read["steps"] == 0.0 and read["turns"] == 0.0
    assert read["kind"] == "one" and read["sum"] == 0.0


@pytest.mark.parametrize("law, ratio", [("supplied", 0.7), ("pairs", 0.5)])
def test_a_change_of_clock_changes_no_answer(law, ratio):
    """Every rate doubled: the same emissions and steps, at twice the rhythm."""
    slow = _answer(law, 0.1, ratio)
    fast = _answer(law, 0.1, ratio, rate=2.0)
    assert fast["less"] == slow["less"] and fast["steps"] == slow["steps"]
    assert fast["turns"] == slow["turns"] and fast["stage"] == pytest.approx(
        slow["stage"]
    )
    assert fast["rhythms"] == pytest.approx([2.0 * value for value in slow["rhythms"]])
    assert fast["periods"] == pytest.approx(slow["periods"])
    assert fast["last"] == pytest.approx(slow["last"])


@pytest.mark.slow
def test_a_settled_torus_gives_a_push_of_a_rate_back_in_turns():
    """The settled torus with four places, with the rate of one unit pushed.

    The unit that emits alone is sped by eight steps. The exchange takes
    steps from it and gives them to the others while turns go around it:
    the steps of every rate are the turns around its unit, and they add up
    to nothing.
    """
    cell, order, steps, shares = TORUS
    graph, _cycles, _faces = wind.torus()
    system, _size = wind.model_on(graph, *cell)
    pairs, low, gaps, _found = _settled(system, order, steps, shares, cell[0])
    read = pushes.read_push(pairs, order, gaps, low, *cell[:2], 15, 8)
    assert read["rested"] and read["missed"] == 0 and read["part"] == 1
    assert read["sum"] == 0.0 and read["miss"] <= 4 * (2 * read["stage"] + 1)
    assert abs(read["steps"] + 8) <= pushes.SLACK
    assert read["turns"] == pytest.approx(
        read["steps"], abs=4 * (2 * read["stage"] + 1)
    )
    assert read["steps"] < 0.0 and not read["cut"]


def _edge(law, ratio, less, within, bounds=(0, 0), steps=0.0, miss=0.0, total=0.0):
    return (
        ["edge", [law, 0.1, 1.0, ratio]],
        {
            "less": [less] * 4,
            "turns": 4.0 * less,
            "miss": None if law == "supplied" else miss,
            "stage": 1.0,
            "steps": steps,
            "sum": total,
            "within": within,
            "bounds": list(bounds),
            "one": True,
        },
    )


def _push(steps, back, rested=True, cut=False, miss=1.0):
    return (
        ["push", [0.1, 1.0, ["draw", 0.3, 72], 2, 15, steps]],
        {
            "less": [0, 1, 0, 1],
            "turns": float(-back),
            "miss": miss,
            "stage": 1.0,
            "steps": float(-back),
            "sum": 0.0,
            "rested": rested,
            "cut": cut,
            "last": 5.0,
        },
    )


def test_the_reading_counts_the_edges_and_the_turns():
    results = [
        _edge("supplied", 0.8, 0, True),
        _edge("supplied", 0.7, 9, False),
        _edge("supplied", 0.77, 4, True),
        _edge("pairs", 0.8, 0, True),
        _edge("pairs", 0.7, 1, False, (1, 1), 4.0),
        _edge("pairs", 0.4, 1, False, (2, 3), 4.0),
        _edge("pairs", 1.2, 0, False, (0, 1)),
        _push(8, 7),
        _push(-4, -9),
        _push(1, 0, cut=True),
        _push(4, 4, miss=20.0),
        (["push", [0.1, 1.0, ["draw", 0.3, 72], 2, 2, 2]], {"error": "broken"}),
    ]
    read = pushes.regularities(results)
    assert (read["cases"], read["broken"]) == (12, 1)
    name = "R1 with supplied rates a unit is held between the two edges and no further"
    assert read[name] == [2, 3, False]
    name = "R2 on the pairs a push between the two edges carries no turn"
    assert read[name] == [1, 1, True]
    name = "R3 nine pushes in ten beyond an edge carry whole turns between their bounds"
    assert read[name] == [2, 3, False]
    name = "R4 on the pairs the steps of every rate are the turns around its unit"
    assert read[name] == [7, 8, False]
    name = "R5 nine large pushes in ten of a settled run are given back within one turn"
    assert read[name] == [2, 3, False]
    table = read["pushes of a settled run, by their steps"]
    assert table["8"]["steps given back +7"] == 1 and table["1"]["cut kept"] == 1
    assert read["turns of the pushes beyond an edge on the pairs"] == {
        "bounds 0 to 1, found 0": 1,
        "bounds 1 to 1, found 1": 1,
        "bounds 2 to 3, found 1": 1,
    }
