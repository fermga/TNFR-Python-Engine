"""The places that wind on the way of a medium to rest: their moves.

The stages of the units give a winding for every face at every instant at
which no two neighbours stand half a turn apart. It changes only at a
crossing, when two neighbours pass half a turn apart, and a crossing takes
one turn from one face of the pair and gives it to the other. Units of one
stage cross their neighbours together, so one turn is carried along their
common boundary, from the face at one end to the face at the other: two
places of opposite sense are made there, two are undone, or one place hops
from end to end. At rest the winding of the stages is that of the lags.

Research evidence for the floor rule set; the set is not canonical. The
statements are derived or observed on exact models at stated parameters. The
[module](_floor_winding_moves.py) owns the follower of the places, the push
that is followed and the declared reading, and no engine code runs here.
"""

import numpy as np
import pytest

from tests.operators import _floor_settled_passage as passing
from tests.operators import _floor_winding_moves as moves
from tests.operators import _floor_windings as wind
from tests.operators.test_floor_windings import TORUS, _settled

COLUMNS = wind.COLUMNS


class _Units:
    """Units that hold given count clocks, read as a model is read."""

    def __init__(self, held, period=None):
        self.clock = 0.0
        self.period = np.ones(len(held)) if period is None else np.array(period, float)
        self.put(held)

    def put(self, held):
        held = np.array(held, dtype=float)
        self.emitted = np.floor(held)
        self.last = self.clock - (held - self.emitted) * self.period


def _unit(row, column):
    return row * COLUMNS + column


def _face(row, column):
    return row * COLUMNS + column


def _winds(follower):
    return {face: value for face, value in enumerate(follower.winding) if value}


def _stages(held, face, faces):
    return len({round(float(held[unit]) % 1.0, 9) for unit in faces[face]})


@pytest.fixture(scope="module")
def torus():
    """A settled torus that holds four places, as a run of the law left it."""
    cell, order, steps, shares = TORUS
    graph, _cycles, faces = wind.torus()
    system, _size = wind.model_on(graph, *cell)
    pairs, low, gaps, found = _settled(system, order, steps, shares, cell[0])
    return cell, pairs, order, gaps, low, found, faces


def _watched(torus, part, push, **limits):
    cell, pairs, order, gaps, low, _found, faces = torus
    return moves.watched(
        pairs, order, gaps, low, *cell[:2], part, push, faces, **limits
    )


def test_the_faces_of_the_torus_stand_apart_by_the_shorter_way():
    assert moves.apart(_face(0, 0), _face(0, 0)) == 0
    assert moves.apart(_face(0, 0), _face(0, 5)) == 1
    assert moves.apart(_face(1, 0), _face(1, 4)) == 2
    assert moves.apart(_face(0, 1), _face(3, 4)) == 6
    assert moves.apart(_face(5, 2), _face(0, 2)) == 1


def test_the_stages_of_a_settled_medium_wind_as_its_lags(torus):
    cell, pairs, order, gaps, low, found, faces = torus
    system, _state, _turn = passing.opened(pairs, order, gaps, low, *cell[:2], 0)
    read = moves.face_windings(moves.clocks(system), faces)
    assert read == wind.windings(found["lags"], faces)
    assert {face: value for face, value in enumerate(read) if value} == {
        9: -1,
        10: 1,
        15: 1,
        16: -1,
    }


def test_a_unit_that_passes_half_a_turn_makes_two_places_side_by_side():
    """One unit crosses its three neighbours of one stage together.

    The chain of the three pairs runs around the unit, and its two ends are
    the two faces of its fourth pair, where a third stage is met.
    """
    _graph, _cycles, faces = wind.torus()
    held = np.zeros(36)
    held[_unit(2, 1)], held[_unit(2, 2)] = 0.2, 0.4
    units = _Units(held)
    follower = moves.Follower(units, faces)
    assert _winds(follower) == {}
    held[_unit(2, 2)] = 0.6
    units.put(held)
    follower.instant(units, 0.0)
    assert follower.carries == {"made at an instant": 1}
    assert follower.reach == {"made 1": 1}
    winds = _winds(follower)
    assert sorted(winds) == [_face(1, 1), _face(2, 1)]
    assert sum(winds.values()) == 0
    assert all(_stages(held, face, faces) == 3 for face in winds)
    first, second = follower.places
    assert (first["with"], second["with"]) == (1, 0)
    # The way back undoes the two.
    held[_unit(2, 2)] = 0.4
    units.put(held)
    follower.instant(units, 0.0)
    assert follower.carries == {"made at an instant": 1, "undone at an instant": 1}
    assert _winds(follower) == {} and follower.missed == 0
    assert [place["ends"] for place in follower.ended()] == ["undone", "undone"]
    assert (first["met"], second["met"]) == (1, 0)


def test_units_of_one_stage_carry_a_turn_along_their_boundary():
    """Three units of one stage in a row, between two units of another.

    Their pairs with the row above cross together, and so do those with the
    row below. Each chain carries one turn three faces away, between the two
    faces where the three stages meet. One of the three units then goes back
    alone, and the place at its end hops by one face.
    """
    _graph, _cycles, faces = wind.torus()
    held = np.zeros(36)
    held[_unit(2, 0)] = held[_unit(2, 4)] = 0.2
    block = [_unit(2, column) for column in (1, 2, 3)]
    held[block] = 0.4
    units = _Units(held)
    follower = moves.Follower(units, faces)
    assert _winds(follower) == {}
    held[block] = 0.6
    units.put(held)
    follower.instant(units, 0.0)
    assert follower.carries == {"made at an instant": 2}
    assert follower.reach == {"made 3": 2}
    winds = _winds(follower)
    ends = [_face(1, 0), _face(1, 3), _face(2, 0), _face(2, 3)]
    assert sorted(winds) == ends
    assert winds[_face(1, 0)] == -winds[_face(1, 3)] == -winds[_face(2, 0)]
    assert sum(winds.values()) == 0
    assert all(_stages(held, face, faces) == 3 for face in ends)
    # The faces that the chain runs through meet two stages and do not wind.
    assert all(_stages(held, _face(1, column), faces) == 2 for column in (1, 2))
    held[_unit(2, 1)] = 0.4
    units.put(held)
    follower.instant(units, 0.0)
    assert follower.carries == {"made at an instant": 2, "hop at an instant": 2}
    assert follower.reach == {"made 3": 2, "hop 1": 2}
    assert sorted(_winds(follower)) == [
        _face(1, 1),
        _face(1, 3),
        _face(2, 1),
        _face(2, 3),
    ]
    hopped = [place for place in follower.ended() if place["hops"]]
    assert [(place["from"][1], place["to"][1]) for place in hopped] == [
        (_face(1, 0), _face(1, 1)),
        (_face(2, 0), _face(2, 1)),
    ]
    assert follower.missed == follower.forked == 0


def test_a_carry_between_two_instants_falls_when_the_two_units_cross():
    """A unit of half the period runs ahead of its neighbours."""
    _graph, _cycles, faces = wind.torus()
    held, period = np.zeros(36), np.ones(36)
    held[_unit(2, 1)], held[_unit(2, 2)] = 0.2, 0.4
    period[_unit(2, 2)] = 0.5
    units = _Units(held, period)
    follower = moves.Follower(units, faces)
    units.clock = 0.25
    follower.instant(units, 0.25)
    # The stage of that unit runs from 0.4 by two for one of its neighbours.
    assert follower.carries == {"made between": 1}
    assert [place["from"][0] for place in follower.places] == pytest.approx([0.1, 0.1])
    assert follower.missed == 0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_every_change_of_the_windings_is_a_carry(seed):
    """Count clocks drawn anew thirty times, followed carry by carry."""
    _graph, _cycles, faces = wind.torus()
    draw = np.random.default_rng(seed)
    units = _Units(draw.uniform(0.0, 3.0, 36))
    follower = moves.Follower(units, faces)
    standing = sum(1 for value in follower.winding if value)
    for _ in range(30):
        held = draw.uniform(0.0, 3.0, 36)
        units.put(held)
        follower.instant(units, 0.0)
        assert follower.winding == moves.face_windings(held, faces)
        assert sum(follower.winding) == 0
        assert max(abs(value) for value in follower.winding) <= 1
    assert follower.missed == follower.forked == 0
    made = sum(count for name, count in follower.carries.items() if "made" in name)
    undone = sum(count for name, count in follower.carries.items() if "undone" in name)
    resting = sum(1 for value in follower.winding if value)
    assert made > 0 and undone > 0 and follower.carries["hop at an instant"] > 0
    assert standing + 2 * made - 2 * undone == resting
    places = follower.ended()
    assert sum(place["ends"] == "rests" for place in places) == resting


def test_a_settled_torus_carries_nothing(torus):
    read = _watched(torus, 1, 0.0, wait=20, more=1)
    assert read["carries"] == {} and read["missed"] == 0
    assert read["before"] == read["after"]
    assert read["kinds"] == {"stands and rests": 4}


def test_a_small_push_undoes_two_places_and_makes_them_again(torus):
    """The unit that emits alone is pushed by a tenth, and the torus rests.

    Its early emission is read late on its stage: two of the four places are
    undone between two instants, and made again at the same faces when the
    unit emits. The windings at rest are those of the start and of the lags.
    """
    read = _watched(torus, 0, 0.1)
    assert read["rest"] and read["cut"] and read["missed"] == 0
    assert read["carries"] == {"undone between": 1, "made at an instant": 1}
    assert read["reach"] == {"undone 1": 1, "made 1": 1}
    assert read["before"] == read["after"] == read["lags"]
    assert read["kinds"] == {
        "stands and undone": 2,
        "stands and rests": 2,
        "made and rests": 2,
    }
    undone = [place for place in read["places"] if place["ends"] == "undone"]
    made = [place for place in read["places"] if place["begins"] == "made"]
    assert sorted(place["to"][1] for place in undone) == [9, 15]
    assert sorted(place["from"][1] for place in made) == [9, 15]
    assert undone[0]["to"][0] < made[0]["from"][0] == pytest.approx(read["latest"])
    assert read["latest"] < 2.0
    assert moves.criteria([read])[
        "M2 at rest the windings followed are those of the lags"
    ] == [1, 1, True]


def test_a_push_of_another_part_carries_nothing(torus):
    read = _watched(torus, 1, 0.1, wait=20, more=1)
    assert read["carries"] == {} and read["cut"]
    assert read["before"] == read["after"]


def test_a_large_push_makes_undoes_and_moves_places(torus):
    """Four tenths on the same unit: the cut changes, and a place hops."""
    read = _watched(torus, 0, 0.4, wait=20, more=1)
    assert read["missed"] == 0 and not read["cut"]
    kinds = {name.split()[0] for name in read["carries"]}
    assert kinds == {"made", "undone", "hop"}
    assert read["reach"]["hop 2"] == 1
    assert sum(read["after"]) == 0
    assert read["kinds"]["stands and undone"] == 4
    hopped = [place for place in read["places"] if place["hops"]]
    assert [(place["begins"], place["ends"], place["way"]) for place in hopped] == [
        ("made", "undone", 2)
    ]
    assert read["latest"] < 10.0


def _push(carries, reach, places, rest=True, missed=0, size=0.1):
    winds = [0] * 36
    return {
        "push": size,
        "part": 0,
        "rest": rest,
        "cut": True,
        "periods": 400.0,
        "before": winds,
        "after": winds,
        "lags": winds if rest else None,
        "carries": carries,
        "reach": reach,
        "latest": 2.0,
        "forked": 0,
        "missed": missed,
        "kinds": {},
        "places": places,
    }


def _place(begins, ends, far, hops=0):
    return {
        "sense": 1,
        "begins": begins,
        "ends": ends,
        "from": [0.0, 0],
        "to": [2.0, far],
        "hops": hops,
        "way": far,
        "farthest": far,
        "ends at": far,
    }


def test_the_reading_counts_the_carries_and_the_places():
    hop = _push(
        {"hop between": 2, "made at an instant": 1},
        {"hop 1": 1, "hop 3": 1, "made 1": 1},
        [_place("stands", "rests", 3, 2), _place("stands", "rests", 0)],
    )
    still = _push({"made between": 1}, {"made 2": 1}, [_place("stands", "rests", 0)])
    quiet = _push({}, {}, [_place("stands", "rests", 0)], size=0.4)
    moving = _push({"hop between": 5}, {"hop 1": 5}, None, rest=False, missed=1)
    results = [
        ([0.1, 1.0, ["draw", 0.3, 72], 2], {"kind": "settled", "pushes": [hop, still]}),
        (
            [0.1, 1.0, ["draw", 0.3, 73], 2],
            {"kind": "settled", "pushes": [quiet, moving]},
        ),
        ([0.3, 1.0, ["step", 0.3], 2], {"kind": "one", "parts": 1}),
        ([0.3, 1.0, ["step", 0.6], 2], {"error": "broken"}),
    ]
    read = moves.regularities(results)
    assert (read["runs"], read["broken"]) == (4, 1)
    assert read["kinds of the runs"] == {"settled": 2, "one": 1}
    assert (read["pushes"], read["pushes that come to rest"]) == (4, 3)
    name = "M1 the windings followed are those read anew at every instant"
    assert read[name] == [3, 4, False]
    name = "M2 at rest the windings followed are those of the lags"
    assert read[name] == [3, 3, True]
    name = "M3 one push in four or more that carries holds a hop"
    assert read[name] == [1, 2, True]
    name = "M4 one hop in four or more reaches two faces or more"
    assert read[name] == [1, 2, True]
    name = "M5 one place in ten or more that stands and rests does so at another face"
    assert read[name] == [1, 4, True]
    assert read["push 0.1, at rest"]["with a carry"] == 2
    assert read["push 0.4, at rest"]["with a carry"] == 0
    assert read["not at rest"]["carries"] == {"hop between": 5}
