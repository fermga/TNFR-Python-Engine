"""The media that do not settle: their long cycles and what their places do.

In a medium of one rhythm the count clocks of two units stay within a bound,
so a pair is crossed about as often in one sense as in the other, and no
turn keeps going around a part. A medium that repeats itself after a long
cycle has every unit emit as often in it, and every winding is back at its
end: a place is undone and made again, or hops and comes back, with the pace
of the cycle. A medium that does not repeat itself can still hold a place
that goes to the next face and back at a slow pace.

Research evidence for the floor rule set; the set is not canonical. The
statements are derived or observed on exact models at stated parameters. The
[module](_floor_long_cycles.py) owns the long cycle of a stretch, the
following of a medium in its stages and the declared reading, and no engine
code runs here.
"""

import numpy as np
import pytest

from tests.operators import _floor_long_cycles as cycles
from tests.operators import _floor_settled_passage as passing
from tests.operators import _floor_winding_moves as moves
from tests.operators import _floor_windings as wind
from tests.operators.test_floor_winding_moves import _Units
from tests.operators.test_floor_windings import TORUS, _settled

# Two settled runs from a start that no declared table uses, as they ended:
# the parts in their order of emission, the whole steps that the rate of each
# unit stands from the one supplied after its emission, and the shares of the
# period that follow the emission of each part.
TWICE = (
    (0.3, 1.0, ("draw", 0.3, 72)),
    [
        [2, 7, 8, 14, 15],
        [3, 30, 31, 32, 33],
        [0, 1, 4, 5, 6, 9, 10, 11, 12, 13, *range(16, 30), 34, 35],
    ],
    [
        *(-3, 3, 1, 1, -1, -1, -2, 2, 0, -5, -2, 1),
        *(0, -2, -2, -1, -2, 1, -1, 1, -3, 3, -3, 0),
        *(2, -1, -2, -3, 0, 2, -2, -1, -3, -3, 3, 1),
    ],
    [0.242823, 0.22985, 0.527328],
)
SLOW = (
    (0.1, 1.0, ("draw", 0.3, 73)),
    [
        [0, 2, 5, 30, 31, 32],
        [10, 11, 16, 21, 22, 27],
        [35],
        [4],
        [18, 19, 23, 24, 25],
        [1, 3, 6, 7, 8, 9, 14, 15, 20, 26, 28, 33, 34],
        [29],
        [12, 13, 17],
    ],
    [
        *(-2, 0, 0, -5, 0, 1, -5, 2, -3, -2, 2, 1),
        *(-1, -3, 2, 0, -4, -1, -4, 2, -5, 2, 1, 2),
        *(-3, -4, 2, -1, -4, 2, 0, -1, 0, -4, -4, -5),
    ],
    [0.166553, 0.109791, 0.124377, 0.039025, 0.10598, 0.375326, 0.003724, 0.075223],
)


def _state(case):
    cell, order, steps, shares = case
    graph, _cycles, faces = wind.torus()
    system, _size = wind.model_on(graph, *cell)
    pairs, low, gaps, _found = _settled(system, order, steps, shares, cell[0])
    return cell, pairs, order, gaps, low, faces


def _instants(emitters, gaps, rounds):
    found, clock = [], 0.0
    for place in range(rounds * len(gaps)):
        clock += gaps[place % len(gaps)]
        found.append((clock, emitters[place % len(emitters)]))
    return found


def test_a_long_cycle_is_the_least_stretch_after_which_a_medium_repeats():
    turn = [(0,), (1,), (2,)]
    assert cycles.long_cycle(_instants(turn, [0.2, 0.3, 0.5], 30), 1.0)[0] == 3
    # Two parts whose gaps come back only after two rounds.
    lag, miss = cycles.long_cycle(_instants(turn[:2], [0.3, 0.7, 0.4, 0.6], 30), 1.0)
    assert (lag, miss) == (4, pytest.approx(0.0, abs=1e-12))
    assert (
        cycles.long_cycle(
            _instants(turn, [0.1, 0.2, 0.3, 0.4, 0.2, 0.3, 0.5, 0.6, 0.4], 20), 3.0
        )[0]
        == 9
    )
    # Gaps that swell slowly never come back, and the nearest round is told.
    slow = _instants(turn, [0.2, 0.3, 0.5], 60)
    slow = [
        (clock * (1.0 + 1e-6 * place), fired)
        for place, (clock, fired) in enumerate(slow)
    ]
    lag, nearest = cycles.long_cycle(slow, 1.0)
    assert lag is None and nearest[1] == 3 and 1e-9 < nearest[0] < 1e-3
    # Emitters that never repeat give no cycle and no nearest one.
    alone = [(float(place), (place,)) for place in range(60)]
    assert cycles.long_cycle(alone, 1.0) == (None, None)


def test_the_stays_of_a_medium_away_from_the_windings_that_it_holds_most():
    home, away, other = (0, 1, -1), (1, 0, -1), (0, 0, 0)
    patterns = [home] * 4 + [away] * 2 + [home] * 8 + [away] * 2 + [home] * 8
    found = cycles.stays(patterns, [0.5 * place for place in range(24)], 1.0)
    assert (found["patterns"], found["new"], found["stays"]) == (2, 0, 2)
    assert found["home"] == pytest.approx(20 / 24)
    assert found["between"] == [5.0, 5.0, 5.0]
    assert found["lasts"] == [1.0, 1.0, 1.0]
    late = cycles.stays(patterns + [other], [0.5 * place for place in range(25)], 1.0)
    assert (late["patterns"], late["new"], late["stays"]) == (3, 1, 3)
    still = cycles.stays([home] * 6, list(range(6)), 1.0)
    assert (still["stays"], still["between"], still["lasts"]) == (0, None, None)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_counts_within_a_bound_leave_no_pair_a_turn_that_keeps_going(seed):
    """Count clocks drawn anew two hundred times, with counts within two.

    A pair is crossed many times, and it never carries more turns in one
    sense than the bound of the first statement gives.
    """
    _graph, _cycles, faces = wind.torus()
    draw = np.random.default_rng(seed)
    bound, stage = 2, 1.5

    def drawn():
        return draw.integers(0, bound + 1, 36) + draw.uniform(0.0, stage, 36)

    units = _Units(drawn())
    follower = moves.Follower(units, faces)
    start, crossed = follower.whole.copy(), np.zeros(len(follower.whole))
    for _ in range(200):
        before = follower.whole
        units.put(drawn())
        follower.instant(units, 0.0)
        crossed += np.abs(follower.whole - before)
        assert np.abs(follower.whole - start).max() <= bound + 2 * stage + 1
    assert crossed.min() > 50 and follower.missed == 0
    assert sum(follower.carries.values()) > 1000


def test_a_settled_torus_is_a_long_cycle_of_one_emission():
    cell, pairs, order, gaps, low, faces = _state(TORUS)
    system, state, _turn = passing.opened(pairs, order, gaps, low, *cell[:2], 0)
    read = cycles.followed(system, state, faces, 24)
    assert read["kind"] == "settled" and read["parts"] == [1, 2, 16, 17]
    cycle = read["cycle"]
    assert (cycle["instants"], cycle["emissions"]) == (4, [1, 1])
    assert cycle["returns"] and cycle["net"] == 0 and cycle["carries"] == {}
    assert cycle["faces"] == read["faces"] == [9, 10, 15, 16]
    assert read["carries"] == {} and read["crossings"] == 0 and read["missed"] == 0
    assert read["stage"] == pytest.approx(1.0, abs=1e-9)
    assert read["stays"]["patterns"] == 1 and read["stays"]["stays"] == 0
    assert [place[1:] for place in read["lasting"]] == [
        [9, 9, 0, 0],
        [10, 10, 0, 0],
        [15, 15, 0, 0],
        [16, 16, 0, 0],
    ]
    found = cycles.criteria([read])
    assert [holds for _agree, _cases, holds in found.values()] == [True] * 4 + [None]


def test_a_push_leaves_a_long_cycle_of_two_emissions():
    """A settled torus in three parts, with one of them pushed by four tenths.

    It comes to a cycle of five instants in which every unit emits twice,
    at two unequal intervals. One unit emits alone, refuses the period once
    in each cycle and keeps its own. The count clock of every unit advances
    by two over the cycle, so every difference of two count clocks is back.
    """
    cell, pairs, order, gaps, low, faces = _state(TWICE)
    system, state = cycles.after_push(
        pairs, order, gaps, low, *cell[:2], 1, 0.4, wait=100, more=1
    )
    held = moves.clocks(system)
    again = np.array(state, dtype=float)
    for _ in range(5):
        _elapsed, _fired, again = system.event(again)
    assert moves.clocks(system) - held == pytest.approx(np.full(36, 2.0), abs=1e-9)
    read = cycles.followed(system, again, faces, 24)
    assert read["kind"] == "moving" and read["parts"] == [1, 10, 25]
    assert read["width"] == pytest.approx(0.886, abs=2e-3)
    cycle = read["cycle"]
    assert (cycle["instants"], cycle["emissions"]) == (5, [2, 2])
    assert cycle["periods"] == pytest.approx(2.0, abs=2e-3)
    assert cycle["returns"] and cycle["net"] == 0 and cycle["carries"] == {}
    assert (read["refusals"], read["keepers"]) == (12, 1)
    assert read["stage"] == pytest.approx(1.483, abs=2e-3)
    assert read["slack"] == 1 and read["net"] == 0 and read["missed"] == 0
    assert read["carries"] == {} and read["faces"] == []
    found = cycles.criteria([read])
    assert [holds for _agree, _cases, holds in found.values()] == [True] * 4 + [None]


@pytest.mark.parametrize("third", [False, True])
def test_a_unit_of_another_rhythm_is_crossed_in_one_sense_at_every_beat(third):
    """One unit of period 0.8 among units of period one, over five beats.

    Its count clock gains a quarter of a turn on theirs in each unit of
    time, so each of its pairs is crossed once in every four, always in one
    sense. Among units of one stage the chain closes around it and nothing
    is carried. With a unit of a third stage beside it, a turn goes around
    it once in each beat: two places are made on the two faces of that
    pair and undone when the unit crosses its third neighbour.
    """
    _graph, _cycles, faces = wind.torus()
    held, period = np.zeros(36), np.ones(36)
    fast, beside = 14, 13
    held[fast], period[fast] = 0.13, 0.8
    if third:
        held[beside] = 0.2
    units = _Units(held, period)
    follower = moves.Follower(units, faces)
    start, crossed = follower.whole.copy(), np.zeros(len(follower.whole))
    for _ in range(400):
        before = follower.whole
        units.clock += 0.05
        follower.instant(units, 0.05)
        crossed += np.abs(follower.whole - before)
    net = np.abs(follower.whole - start)
    for place, pair in enumerate(follower.pairs):
        turns = 5 if fast in pair else 0
        assert (net[place], crossed[place]) == (turns, turns)
    assert follower.missed == 0
    if not third:
        assert follower.carries == {}
        return
    assert follower.carries == {"made between": 5, "undone between": 5}
    places = follower.ended()
    assert {place["from"][1] for place in places} == {7, 13}
    lives = [place["to"][0] - place["from"][0] for place in places]
    assert lives == pytest.approx([0.8] * 10, abs=1e-9)
    made = sorted({round(place["from"][0], 6) for place in places})
    assert np.diff(made) == pytest.approx([4.0] * 4, abs=1e-6)


@pytest.mark.slow
def test_a_run_holds_a_pair_that_is_made_and_undone_in_every_long_cycle():
    """A run of the torus with stepped rates, after its windows.

    It repeats itself after two emissions of every unit. In each such cycle
    two places of opposite sense are made side by side at one instant and
    undone at another, half a period later: the two faces wind for a
    quarter of the time, at the pace of the cycle.
    """
    read = cycles.read_run(0.3, 1.0, ("step", 0.6), 0, 24)
    assert read["kind"] == "moving" and read["parts"] == [1, 15, 20]
    cycle = read["cycle"]
    assert (cycle["instants"], cycle["emissions"]) == (5, [2, 2])
    assert cycle["carries"] == {"made at an instant": 1, "undone at an instant": 1}
    assert cycle["returns"] and cycle["net"] == 0 and cycle["faces"] == [19, 20]
    assert read["carries"] == {"made at an instant": 12, "undone at an instant": 12}
    assert read["reach"] == {"made 1": 12, "undone 1": 12}
    assert read["places"] == {"made and undone": 24}
    assert read["lives"] == pytest.approx([0.5, 0.5, 0.5], abs=2e-3)
    assert read["stays"]["stays"] == 12
    assert read["stays"]["between"] == pytest.approx([2.0, 2.0, 2.0], abs=5e-3)
    # One pair is crossed 24 times and carries no turn in the end.
    assert (read["crossings"], read["net"], read["halves"]) == (24, 0, [12, 12])
    assert (read["keepers"], read["missed"]) == (1, 0)


@pytest.mark.slow
def test_a_place_goes_to_the_next_face_and_back_at_a_slow_pace():
    """A settled torus in eight parts, with one part pushed by a tenth.

    After the cycles of the reading of the moves it has not come to rest:
    the intervals of a unit differ by a thousandth, no unit refuses the
    period and no long cycle is found. Eight places stand through the
    stretch. One of them goes to the next face for five periods and a half
    and comes back, once in 112 periods.
    """
    cell, pairs, order, gaps, low, faces = _state(SLOW)
    system, state = cycles.after_push(pairs, order, gaps, low, *cell[:2], 4, 0.1)
    read = cycles.followed(system, state, faces, 240)
    assert read["kind"] == "moving" and read["parts"] == [1, 1, 1, 1, 5, 5, 7, 15]
    assert read["width"] == pytest.approx(1.0e-3, abs=1e-4)
    assert (read["refusals"], read["keepers"], read["slack"]) == (0, 0, 1)
    assert read["cycle"] is None and read["nearest"][0] == 8
    assert sum(read["carries"].values()) == 4 and read["reach"] == {"hop 1": 4}
    stays = read["stays"]
    assert (stays["patterns"], stays["new"], stays["stays"]) == (2, 0, 2)
    assert stays["between"][1] == pytest.approx(112.2, abs=0.5)
    assert 5.0 < stays["lasts"][0] <= stays["lasts"][2] < 6.0
    assert len(read["lasting"]) == 8
    moved = [place for place in read["lasting"] if place[3]]
    assert moved == [[1, 28, 28, 4, 1]]
    assert (read["net"], read["missed"], read["halves"]) == (0, 0, [2, 2])


def _medium(cycle=None, carries=None, halves=(0, 0), new=0, missed=0, net=0):
    return {
        "kind": "moving",
        "parts": [1, 35],
        "width": 0.9,
        "slack": 1,
        "rhythms": [1.1, 1.1],
        "periods": 2400.0,
        "stage": 1.5,
        "refusals": 10,
        "keepers": 1,
        "missed": missed,
        "forked": 0,
        "carries": carries or {},
        "reach": {},
        "halves": list(halves),
        "net": net,
        "crossings": 4,
        "faces": [3, 4] if carries else [],
        "stays": {
            "patterns": 2 if carries else 1,
            "new": new,
            "home": 0.8,
            "stays": 3 if carries else 0,
            "between": [2.0, 2.0, 2.0] if carries else None,
            "lasts": [0.5, 0.5, 0.5] if carries else None,
        },
        "cycle": cycle,
        "nearest": None,
        "places": {},
        "lives": None,
        "lasting": [],
    }


def _cycle(emissions=(2, 2), carries=None, returns=True, net=0):
    return {
        "instants": 5,
        "emissions": list(emissions),
        "periods": 2.0,
        "miss": 1e-13,
        "carries": carries or {},
        "returns": returns,
        "net": net,
        "faces": [3, 4] if carries else [],
    }


def test_the_reading_counts_the_cycles_and_the_carries():
    blink = {"made at an instant": 1, "undone at an instant": 1}
    results = [
        (["run", [0.3, 1.0, ["step", 0.6], 2]], _medium(_cycle())),
        (
            ["run", [0.3, 1.0, ["step", 0.6], 3]],
            _medium(_cycle(carries=blink), {"made at an instant": 40}, (20, 20)),
        ),
        (
            ["push", [0.1, 1.0, ["draw", 0.3, 73], 2, 4, 0.1]],
            _medium(None, {"hop between": 30}, (10, 20), new=1),
        ),
        (
            ["push", [0.3, 1.0, ["draw", 0.3, 72], 2, 0, 0.4]],
            _medium(_cycle((2, 3)), net=6),
        ),
        (["push", [0.3, 1.0, ["draw", 0.3, 72], 2, 1, 0.4]], {"error": "broken"}),
    ]
    read = cycles.regularities(results)
    assert (read["media"], read["broken"]) == (5, 1)
    name = "L1 the windings followed are those read anew at every instant"
    assert read[name] == [4, 4, True]
    name = "L2 no pair carries more turns in one sense than its bound"
    assert read[name] == [3, 4, False]
    name = "L3 after a long cycle every unit has emitted as often and every winding is back"
    assert read[name] == [2, 3, False]
    name = "L4 the windings of the second half were found in the first"
    assert read[name] == [3, 4, False]
    name = "L5 a medium that carries does so at one pace in its two halves"
    assert read[name] == [1, 2, False]
    assert read["runs"]["long cycles"] == {"2 emissions of a unit": 2}
    assert read["runs"]["with a carry in its long cycle"] == 1
    assert read["pushes"]["long cycles"] == {"3 emissions of a unit": 1, "none": 1}
    assert read["pushes"]["with a carry and no long cycle"] == 1
    assert cycles.steady({"halves": [28, 28]}) and cycles.steady({"halves": [0, 1]})
    assert not cycles.steady({"halves": [10, 20]})
