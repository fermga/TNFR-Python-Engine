"""The nearness that the law writes on a medium in which every pair can relate.

The write gives a relation the weight of the distance of two stages on a
circle. In a settled medium in which every pair can relate, two units are
related exactly when their lags stand less than the reach of that weight
apart, so the relations are the graph of closeness on one circle. Along it
two units of one piece stand fewer than ``2 / reach - 1`` steps apart,
whatever the number of units: six at the most at the registered quarter
turn. More units fill the same circle, and no count of them makes a
distance that grows.

Research evidence for the floor rule set; the set is not canonical. The
statements are derived or observed on exact models at stated parameters. The
[module](_floor_nearness.py) owns the graph of closeness, the steps, their
bounds, the complete medium and the declared reading, and no engine code
runs here.
"""

import numpy as np
import pytest

from tests.operators import _floor_nearness as nearness

REACH = nearness.REACH


def _most(lags, reach=REACH):
    return nearness.shape(nearness.closeness(lags, reach))["most"]


def test_two_units_are_near_when_their_lags_stand_within_the_reach():
    assert nearness.apart(0.1, 0.9) == pytest.approx(0.2)
    assert nearness.apart(0.0, 0.5) == pytest.approx(0.5)
    near = nearness.closeness([0.0, 0.2, 0.25, 0.8, 0.5])
    assert np.argwhere(np.triu(near)).tolist() == [[0, 1], [0, 3], [1, 2]]
    assert not near.diagonal().any() and (near == near.T).all()
    wide = nearness.closeness([0.0, 0.2, 0.25, 0.8, 0.5], 0.3)
    assert np.argwhere(np.triu(wide)).tolist() == [
        [0, 1],
        [0, 2],
        [0, 3],
        [1, 2],
        [2, 4],
    ]


def test_the_shape_of_a_graph_of_relations():
    """A path of four units and a couple apart from it."""
    near = np.zeros((6, 6), dtype=bool)
    for left, right in ((0, 1), (1, 2), (2, 3), (4, 5)):
        near[left, right] = near[right, left] = True
    read = nearness.shape(near)
    assert (read["pieces"], read["largest"], read["most"]) == (2, 4, 3)
    assert read["mean"] == pytest.approx((3 * 1 + 2 * 2 + 3 + 1) / 7)
    assert read["within"] == pytest.approx([4 / 7, 6 / 7, 1.0])
    alone = nearness.shape(np.zeros((3, 3), dtype=bool))
    assert (alone["pieces"], alone["most"], alone["mean"]) == (3, 0, None)
    assert alone["within"] == []


def test_the_bounds_of_the_steps_at_a_reach():
    assert (nearness.bound(), nearness.bound_around()) == (6, 4)
    assert (nearness.bound(0.125), nearness.bound_around(0.125)) == (14, 8)
    assert (nearness.bound(0.3), nearness.bound_around(0.3)) == (5, 4)
    assert (nearness.bound(0.2), nearness.bound_around(0.2)) == (8, 5)


def test_the_bounds_are_met_by_stated_lags():
    """Lags that stand exactly a reach apart in places reach the two bounds.

    Seven lags, four of them a quarter apart, stand six steps from end to
    end. Eight evenly spread lags make a ring of four steps. Lags that are
    not a reach apart anywhere stay one step under: five, and three.
    """
    assert _most([0.0, 0.1, 0.25, 0.36, 0.5, 0.62, 0.75]) == 6
    assert _most(np.arange(8) / 8.0) == 4
    assert nearness.around(np.arange(8) / 8.0)
    assert _most(0.126 * np.arange(6)) == 5
    assert not nearness.around(0.126 * np.arange(6))
    assert _most(np.arange(7) / 7.0) == 3
    assert _most(np.arange(32) / 32.0, 0.0625) == nearness.bound_around(0.0625) == 16


@pytest.mark.parametrize(
    "reach, most_found, ring_found",
    [(0.25, 5, 3), (0.125, 10, 6), (0.3, 4, 3), (0.2, 6, 4)],
)
def test_the_steps_along_a_circle_are_bounded_by_the_reach(
    reach, most_found, ring_found
):
    """Drawn lags of three to two hundred units, at four reaches.

    No two units of a piece stand further apart than the bound, and no two
    units of lags that go around the circle further than the bound of a
    ring. Drawn lags stay under both: at a quarter turn they reach five
    steps, and three around the circle.
    """
    draw = np.random.default_rng(11)
    most = ring = 0
    for size in (3, 5, 8, 12, 24, 48, 200):
        for _ in range(60 if size < 200 else 6):
            lags = draw.random(size)
            found = _most(lags, reach)
            assert found <= nearness.bound(reach)
            if nearness.around(lags, reach):
                assert found <= nearness.bound_around(reach)
                ring = max(ring, found)
            most = max(most, found)
    assert (most, ring) == (most_found, ring_found)
    assert most < nearness.bound(reach) and ring < nearness.bound_around(reach)


def test_more_units_fill_the_same_circle():
    """Drawn lags of 50, 200 and 1,000 units at the registered reach.

    The units within one step of a unit grow with the size, about half of
    them, and the most steps between two units stay at three.
    """
    draw = np.random.default_rng(3)
    for size in (50, 200, 1000):
        near = nearness.closeness(draw.random(size))
        read = nearness.shape(near)
        assert (read["pieces"], read["largest"], read["most"]) == (1, size, 3)
        assert near.sum(axis=1).mean() / size == pytest.approx(0.5, abs=0.04)
        assert read["within"][0] == pytest.approx(0.5, abs=0.04)
        assert read["within"][1] > 0.95


def test_a_settled_complete_medium_relates_the_units_within_the_reach():
    """Twelve units of drawn rates under the exchange on the pairs.

    They settle in two parts, 0.385 of a period apart. Every pair of one
    part holds a relation and no pair of two parts does: the relations are
    the closeness of the lags, and two pieces of one step each.
    """
    read = nearness.run(12, 0.1, 1.0, ("draw", 0.3, 72), "pairs", REACH, 0, 2, 50)
    assert read["kind"] == "settled" and read["parts"] == 2
    assert sorted(set(np.round(read["lags"], 3))) == pytest.approx([0.0, 0.385])
    assert read["differ"] == 0 and not read["around"]
    assert (read["held"]["pieces"], read["held"]["most"]) == (2, 1)
    assert read["held"] == read["resonant"]


def test_a_narrower_reach_leaves_more_parts_and_none_related():
    """The same medium with stepped rates at a reach of a sixteenth.

    It settles in five parts, each further than the reach from the next,
    so no two parts are related.
    """
    read = nearness.run(12, 0.1, 1.0, ("step", 0.3), "pairs", 0.0625, 0, 2, 50)
    assert read["kind"] == "settled" and read["parts"] == 5
    lags = sorted(set(np.round(read["lags"], 4)))
    assert min(np.diff(lags)) > 0.0625 and read["differ"] == 0
    assert (read["held"]["pieces"], read["held"]["most"]) == (5, 1)


def test_with_supplied_rates_the_pieces_are_sets_of_one_step():
    read = nearness.run(12, 0.1, 1.0, ("draw", 0.3, 72), "supplied", REACH, 0, 2, 50)
    assert read["kind"] == "moving" and read["rhythms"] == 3
    assert "lags" not in read
    assert read["held"]["most"] == read["resonant"]["most"] == 1
    assert (read["held"]["pieces"], read["resonant"]["pieces"]) == (2, 3)


def test_a_medium_that_emits_as_one_is_one_piece_of_one_step():
    read = nearness.run(12, 0.3, 1.0, ("draw", 0.15, 73), "pairs", REACH, 0, 2, 50)
    assert read["kind"] == "one" and read["differ"] == 0
    assert (read["held"]["pieces"], read["held"]["most"]) == (1, 1)
    assert read["held"]["within"] == [1.0]


def _read(most, kind="moving", pieces=2, differ=None, within=(0.5, 1.0)):
    shape = {
        "pieces": pieces,
        "largest": 6,
        "most": most,
        "mean": 1.5 if most else None,
        "within": list(within[:most]),
    }
    read = {
        "kind": kind,
        "parts": 3,
        "rhythms": 1,
        "held": shape,
        "resonant": dict(shape),
        "refusals": 2,
    }
    if differ is not None:
        read.update({"lags": [0.0, 0.4], "differ": differ, "around": False})
    return read


def test_the_reading_counts_the_steps_and_the_bounds():
    results = [
        (
            ["rest", 12, 0.1, 1.0, ["step", 0.3], "pairs", 0.25, 8, 8, 100],
            _read(1, "settled", differ=0),
        ),
        (
            ["rest", 12, 0.1, 0.1, ["step", 0.3], "pairs", 0.25, 9, 8, 100],
            _read(2, "settled", differ=1),
        ),
        (["rest", 48, 0.1, 1.0, ["step", 0.3], "pairs", 0.25, 8, 8, 100], _read(7)),
        (["large", 96, 0.1, 1.0, ["step", 0.3], "pairs", 0.25, 8, 2, 50], _read(4)),
        (
            ["supplied", 12, 0.1, 1.0, ["step", 0.3], "supplied", 0.25, 8, 8, 100],
            _read(1),
        ),
        (
            ["supplied", 24, 0.1, 1.0, ["step", 0.3], "supplied", 0.25, 8, 8, 100],
            _read(2),
        ),
        (["narrow", 12, 0.1, 1.0, ["step", 0.3], "pairs", 0.125, 8, 8, 100], _read(9)),
        (
            ["narrow", 24, 0.1, 1.0, ["step", 0.3], "pairs", 0.125, 8, 8, 100],
            {"error": "broke"},
        ),
    ]
    found = nearness.regularities(results)
    assert found["cases"] == 8 and found["broken"] == 1
    held = {name[:2]: value for name, value in found.items() if name[:1] == "D"}
    assert held["D1"] == [1, 2, False]
    assert held["D2"] == [6, 7, False]
    assert held["D3"] == [1, 2, False]
    assert held["D4"] == [1, 1, True]
    table = found["by part and size"]
    assert table["rest, 12 units"]["runs"] == 2
    assert table["rest, 12 units"]["kind settled"] == 2
    assert table["rest, 12 units"]["settled: pairs that disagree"] == 1
    assert table["rest, 48 units"]["held: most steps 7"] == 1
    assert found["the most steps found, by part and reach"] == {
        "rest, reach 0.25": 7,
        "large, reach 0.25": 4,
        "supplied, reach 0.25": 2,
        "narrow, reach 0.125": 9,
    }
    assert found["the bounds of the reaches"] == {"0.25": [6, 4], "0.125": [14, 8]}


def test_the_tasks_of_the_reading():
    found = nearness.tasks()
    parts = [task[0] for task in found]
    assert len(found) == 160
    assert [parts.count(name) for name in ("rest", "large", "supplied", "narrow")] == [
        72,
        16,
        36,
        36,
    ]
    assert {task[1] for task in found if task[0] == "large"} == {72, 96}
    assert {task[6] for task in found if task[0] == "narrow"} == {0.125}
    assert {task[7] for task in found} == {8, 9}
    assert all(task[5] == "supplied" for task in found if task[0] == "supplied")


@pytest.mark.slow
def test_a_complete_medium_of_24_units_that_moves_stays_within_the_bound():
    """Twenty-four units of drawn rates at ``kappa = 0.3``, which do not settle.

    The relations that they hold join them all within one step, and the
    pairs that resonate through a window make three pieces, of three steps
    at the most: under the six that the reach allows.
    """
    read = nearness.run(24, 0.3, 1.0, ("draw", 0.3, 72), "pairs", REACH, 0, 8, 100)
    assert read["kind"] == "moving" and "lags" not in read
    assert (read["held"]["pieces"], read["held"]["most"]) == (1, 1)
    assert (read["resonant"]["pieces"], read["resonant"]["most"]) == (3, 3)
    assert read["resonant"]["most"] <= nearness.bound()
