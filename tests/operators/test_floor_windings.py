"""The windings of a settled medium: whole numbers that its lags hold.

Around a cycle of a settled medium the lags of the units make a whole number
of turns, the times that the emission travels around the cycle in one
period. A cycle winds only through three boundaries between parts or more,
and with three or four of them some of its pairs hold no relation. On a
lattice the windings of the faces add up to those of the cycles around
them, so on a torus the faces that wind come in pairs of opposite sense. A
state that is held keeps its windings, and a push that keeps the cut of a
medium keeps them too.

Research evidence for the floor rule set; the set is not canonical. The
statements are derived or observed on exact models at stated parameters. The
[module](_floor_windings.py) owns the winding, the torus, the push and the
declared reading, and no engine code runs here.
"""

from collections import Counter

import numpy as np
import pytest

from tests.operators import _floor_rate_exchange as rates
from tests.operators import _floor_unit_times as times
from tests.operators import _floor_windings as wind

RISE = times.RISE

# Two runs from a start that no declared table uses, as they ended: the
# parts in their order of emission, the whole steps that the rate of each
# unit stands from the one supplied after its emission, and the shares of
# the period that follow the emission of each part.
RING = (
    ("ring24", 0.1, 1.0, ("draw", 0.15, 73)),
    [
        [0, 1, 18, 19, 20, 21, 22, 23],
        [9],
        [10, 11, 12, 13, 14, 15, 16, 17],
        [2, 3, 4, 5, 6],
        [7, 8],
    ],
    [-1, 0, 0, -2, 1, 1, -2, 1, -2, -2, 1, 1, 0, -2, 1, 1, -1, 0, -2, 1, -2, 1, 1, 1],
    [0.015686, 0.144474, 0.269009, 0.316078, 0.254753],
)
TORUS = (
    (0.1, 1.0, ("draw", 0.3, 72)),
    [
        [15],
        [0, 1, 12, 13, 17, 18, 19, 23, 24, 25, 28, 29, 30, 31, 34, 35],
        [10, 16],
        [2, 3, 4, 5, 6, 7, 8, 9, 11, 14, 20, 21, 22, 26, 27, 32, 33],
    ],
    [
        *(-4, 3, 2, 3, -3, 0, -3, 3, 1, -5, -5, 0),
        *(-2, -1, -1, -2, -3, -1, -3, 2, -5, 3, -4, -2),
        *(3, -2, 0, -5, 0, 2, 0, 0, 0, -3, 2, 4),
    ],
    [0.102472, 0.260878, 0.252226, 0.384424],
)


def _settled(system, order, steps, shares, full):
    """A settled state solved from its cut, its order and its rates.

    Returns the pairs, the rates after emission, the gaps, and the state as
    the reading of a run stores it: the lag and the relations of its units.
    """
    pairs = [list(pair) for pair in system.pairs]
    low = system.intrinsic * RISE ** np.array(steps, float)
    guess = np.array(shares) / float(np.mean(low))
    gaps, left = times.settled(pairs, order, low, full, gaps=guess)
    assert left < 1e-10
    assert gaps / gaps.sum() == pytest.approx(shares, abs=1e-5)
    _margins, _heights, between, lag = times.cycle(gaps, pairs, order, low, full)
    lags = np.empty(len(low))
    for place, part in enumerate(order):
        lags[part] = lag[place]
    found = {
        "order": order,
        "gaps": gaps.tolist(),
        "low": low.tolist(),
        "lags": ((lags - lags[0]) % 1.0).tolist(),
        "relations": [float(between[left, right]) for left, right in pairs],
    }
    return pairs, low, gaps, found


def test_a_winding_counts_the_turns_of_the_lags_around_a_cycle():
    assert wind.step(0.9, 0.1) == pytest.approx(0.2)
    assert wind.step(0.1, 0.9) == pytest.approx(-0.2)
    lags = [0.0, 0.3, 0.6, 0.9]
    assert wind.winding(lags, [0, 1, 2, 3]) == (1, pytest.approx(0.3))
    assert wind.winding(lags, [3, 2, 1, 0])[0] == -1
    # Two parts make no turn, and neither does a gap of more than a half.
    assert wind.winding([0.0, 0.0, 0.4, 0.4], [0, 1, 2, 3])[0] == 0
    assert wind.winding([0.0, 0.1, 0.2, 0.3], [0, 1, 2, 3])[0] == 0
    # Five units two fifths of a period apart make two turns.
    assert wind.winding([0.0, 0.4, 0.8, 0.2, 0.6], [0, 1, 2, 3, 4])[0] == 2
    # Two neighbours half a period apart leave the winding undefined.
    assert wind.windings([0.0, 0.5, 0.0, 0.5], [[0, 1, 2, 3]]) == [None]
    assert wind.windings(lags, [[0, 1, 2, 3], [0, 1]]) == [1, 0]


def test_the_faces_of_a_torus_add_up_to_its_rows_and_its_columns():
    graph, cycles, faces = wind.torus()
    assert (graph.number_of_nodes(), graph.number_of_edges()) == (36, 72)
    assert (len(cycles), len(faces)) == (12, 36)
    # Every pair lies on two faces, which go along it in opposite senses.
    along = Counter()
    for face in faces:
        for here, there in zip(face, face[1:] + face[:1]):
            assert graph.has_edge(here, there)
            along[(here, there)] += 1
    assert len(along) == 144 and set(along.values()) == {1}
    pairs = [sorted(pair) for pair in graph.edges]
    lags = np.random.default_rng(3).uniform(0.0, 1.0, 36)
    found = {"lags": lags.tolist(), "relations": [0.0] * 72}
    read = wind.state_of(found, pairs, 0.1, cycles, faces)
    # Drawn lags wind around many faces, and the windings still add up.
    assert sum(value != 0 for value in read["faces"]) > 6
    assert read["adds up"] and sum(read["faces"]) == 0
    grid = np.array(read["faces"]).reshape(6, 6)
    rows, columns = read["cycles"][:6], read["cycles"][6:]
    assert grid[2].sum() == rows[2] - rows[3]
    assert grid[:, 4].sum() == columns[5] - columns[4]


def test_a_winding_crosses_three_boundaries_and_pairs_with_no_relation():
    def held(lags, cycle, full=0.1):
        around = list(cycle) + [cycle[0]]
        return {
            (min(here, there), max(here, there)): full
            * max(0.0, 1.0 - 4.0 * abs(wind.step(lags[here], lags[there])))
            for here, there in zip(around, around[1:])
        }

    # Three parts: every step is under a half, so two are a quarter or more.
    lags, cycle = [0.0, 0.45, 0.8], [0, 1, 2]
    assert wind.winding(lags, cycle)[0] == 1
    assert wind.boundaries(lags, cycle, held(lags, cycle), 0.1) == (3, 2)
    # Four parts: one pair with no relation is enough.
    lags, cycle = [0.0, 0.2, 0.4, 0.6], [0, 1, 2, 3]
    assert wind.winding(lags, cycle)[0] == 1
    assert wind.boundaries(lags, cycle, held(lags, cycle), 0.1) == (4, 1)
    # Five parts a fifth of a period apart wind with a relation on every pair.
    lags, cycle = [0.0, 0.2, 0.4, 0.6, 0.8], [0, 1, 2, 3, 4]
    assert wind.winding(lags, cycle)[0] == 1
    assert wind.boundaries(lags, cycle, held(lags, cycle), 0.1) == (5, 0)
    # Units of one part cross no boundary.
    lags, cycle = [0.0, 0.0, 0.3, 0.3, 0.6, 0.6], [0, 1, 2, 3, 4, 5]
    assert wind.boundaries(lags, cycle, held(lags, cycle), 0.1) == (3, 3)


def test_a_ring_in_five_parts_holds_one_turn_and_keeps_it_with_its_cut():
    cell, order, steps, shares = RING
    system, size = rates.model_of(*cell)
    pairs, low, gaps, found = _settled(system, order, steps, shares, cell[1])
    cycles = [wind.ring(size)]
    read = wind.state_of(found, pairs, cell[1], cycles)
    # One turn through five boundaries, three of them with no relation.
    assert read["cycles"] == [1] and read["carried"] == [[1, 5, 3]]
    # The forms of the first part pushed by a tenth: the cut and the turn stay.
    after = wind.pushed(pairs, order, gaps, low, cell[1], cell[2], 0, 0.1, 150, 1)
    assert sorted(after["parts"]) == sorted(sorted(part) for part in order)
    assert wind.winding(after["lags"], cycles[0])[0] == 1
    assert times.apart(after["lags"], found["lags"]) < 1e-3


def test_a_torus_holds_faces_that_wind_in_pairs_of_opposite_sense():
    cell, order, steps, shares = TORUS
    graph, cycles, faces = wind.torus()
    system, _size = wind.model_on(graph, *cell)
    pairs, low, gaps, found = _settled(system, order, steps, shares, cell[0])
    assert times.admitted(gaps, pairs, order, low, cell[0]) == []
    read = wind.state_of(found, pairs, cell[0], cycles, faces)
    winds = {place: value for place, value in enumerate(read["faces"]) if value}
    assert winds == {9: -1, 10: 1, 15: 1, 16: -1}
    assert read["adds up"] and read["cycles"] == [0] * 12
    # Each of those faces meets three parts, with no relation between them.
    assert read["carried"] == [[-1, 3, 3], [1, 3, 3], [1, 3, 3], [-1, 3, 3]]
    small = {10, 15, 16}
    for place in winds:
        assert small & set(faces[place])
    # A small difference dies there: the state, and its windings, are held.
    value, cycles_read = wind.growth_of(found, pairs, cell[0], cell[1])
    assert cycles_read == 160
    assert np.exp(value) == pytest.approx(0.8217, abs=2e-3)


def _torus_outcome(faces, growth=-0.1, kept=True):
    values = [0] * 36
    for place, value in faces.items():
        values[place] = value
    return {
        "kind": "settled",
        "parts": 4,
        "cycles": [0] * 12,
        "faces": values,
        "carried": [[value, 3, 2] for value in faces.values()],
        "adds up": True,
        "miss": 1e-13,
        "relation miss": 1e-12,
        "admitted": True,
        "growth": growth,
        "pushes": [
            {"push": 0.1, "part": 0, "rest": True, "cut": kept, "windings": kept},
            {"push": 0.4, "part": 0, "rest": True, "cut": False, "windings": False},
        ],
    }


def test_the_reading_counts_the_windings_and_the_pushes():
    ring = {
        "cycles": [1],
        "faces": [],
        "carried": [[1, 5, 3]],
        "parts": 5,
        "pushes": [
            {"push": 0.1, "part": 0, "rest": True, "cut": True, "windings": True},
            {"push": 0.25, "part": 0, "rest": True, "cut": False, "windings": False},
        ],
    }
    still = {
        "cycles": [0],
        "faces": [],
        "carried": [],
        "parts": 2,
        "pushes": [
            {
                "push": 0.4,
                "part": 1,
                "rest": True,
                "cut": False,
                "windings": False,
                "winds": True,
            },
        ],
    }
    results = [
        (["ring", ["ring24", 0.1, 1.0, ["draw", 0.15, 73], 2]], ring),
        (["ring", ["ring12", 0.3, 1.0, ["step", 0.3], 2]], still),
        (["torus", [0.1, 1.0, ["draw", 0.3, 72], 2]], _torus_outcome({9: -1, 10: 1})),
        (["torus", [0.1, 1.0, ["draw", 0.3, 73], 2]], _torus_outcome({}, 0.02)),
        (["torus", [0.3, 1.0, ["step", 0.3], 2]], {"kind": "one", "parts": 1}),
        (["torus", [0.3, 1.0, ["step", 0.6], 2]], {"error": "broken"}),
    ]
    read = wind.regularities(results)
    assert (read["runs"], read["broken"]) == (6, 1)
    assert read["kinds of the runs of the torus"] == {"settled": 2, "one": 1}
    name = "W1 a settled run of the torus holds a face that winds"
    assert read[name] == [1, 2, True]
    assert read["W2 the windings of the faces add up"] == [2, 2, True]
    name = "W3 a winding crosses three boundaries and pairs with no relation"
    assert read[name] == [3, 3, True]
    name = "W4 a small difference dies in a settled run of the torus"
    assert read[name] == [1, 2, False]
    assert read["rings that wind"] == [1, 2]
    assert read["faces that wind in a settled run of the torus"] == {0: 1, 2: 1}
    assert read["a push of a tenth keeps the windings of a ring that winds"] == [1, 1]
    assert read["a push of a tenth keeps the windings of a torus that winds"] == [1, 1]
    assert read["pushes"]["ring, push 0.4: a winding made"] == 1
    assert read["pushes"]["torus, push 0.4: windings kept"] == 0


@pytest.mark.slow
def test_a_push_that_changes_the_cut_of_a_ring_undoes_its_turn():
    cell, order, steps, shares = RING
    system, size = rates.model_of(*cell)
    pairs, low, gaps, found = _settled(system, order, steps, shares, cell[1])
    after = wind.pushed(pairs, order, gaps, low, cell[1], cell[2], 0, 0.4)
    # The ring comes to rest in two parts, which hold no turn.
    assert after["kind"] == "settled" and len(after["parts"]) == 2
    assert wind.winding(after["lags"], wind.ring(size))[0] == 0
    read = wind.pushes(found, pairs, cell[1], cell[2], [wind.ring(size)], (), (0.1,))
    assert [entry["cut"] for entry in read] == [True, True, False, True, True]
    assert [entry["windings"] for entry in read] == [True, True, False, True, True]


@pytest.mark.slow
def test_a_ring_of_the_declared_reading_keeps_its_turn_with_its_cut():
    """A settled ring of the declared reading, made again and pushed."""
    task = ("ring12", 0.1, 0.1, ("step", 0.3), 2)
    stored = times.run(*task)
    assert stored["kind"] == "settled"
    read = wind.read_ring(task, stored)
    # Three parts, one turn, through three boundaries of which two hold
    # no relation.
    assert (read["parts"], read["cycles"]) == (3, [1])
    assert read["carried"] == [[1, 3, 2]]
    kept = {
        size: sum(
            entry["windings"] for entry in read["pushes"] if entry["push"] == size
        )
        for size in wind.PUSHES
    }
    assert kept == {0.1: 3, 0.25: 3, 0.4: 2}
    # A push that keeps the cut keeps the turn.
    for entry in read["pushes"]:
        assert entry["windings"] or not entry["cut"]
    found = wind.regularities([(["ring", list(task)], read)])
    assert found["rings that wind"] == [1, 1]
    assert found["a push of a tenth keeps the windings of a ring that winds"] == [3, 3]
