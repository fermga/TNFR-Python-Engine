"""What an emission passes on, and what bounds an influence in a settled medium.

A unit that holds no relation emits when its own time makes one turn, and
the emissions of its pairs step its rate. The move of its emission is then
an average of its own last move and of the moves of its pairs, with weights
that the rise fixes. From that average: no move grows, a difference passes
one step at an emission, a ring that emits in turn carries it by a drift and
spreads it, and a connected medium ends with one common move. Through a
relation the flow passes a difference at once, by a share that a bound
gives. In a settled medium every emission ends moved by one amount, and what
a lowering leaves depends on the unit that is lowered.

Research evidence for the floor rule set; the set is not canonical. The
statements are derived or observed on exact models at stated parameters. The
[module](_floor_influence.py) owns the average, the closed forms, the carry
of a difference and the declared reading, and no engine code runs here.
"""

import json
import math

import numpy as np
import pytest
from scipy.linalg import expm

from tests.operators import _floor_influence as influence
from tests.operators import _floor_rate_exchange as rates
from tests.operators import _floor_settled_passage as passing
from tests.operators import _floor_unit_times as times
from tests.operators import _floor_windings as winds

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


def _state(cell, order, steps, shares):
    """A settled medium solved from its cut, its order and its rates."""
    model, _size = rates.model_of(*cell)
    pairs = [list(pair) for pair in model.pairs]
    low = model.intrinsic * RISE ** np.array(steps, float)
    guess = np.array(shares) / float(np.mean(low))
    gaps, left = times.settled(pairs, order, low, cell[1], gaps=guess)
    assert left < 1e-10
    found = {"pairs": pairs, "order": order, "gaps": list(gaps), "low": list(low)}
    return (cell[1], cell[2]), found


@pytest.fixture(scope="module")
def alone():
    """Three units of one rate on a complete medium, a third of a period apart."""
    low = np.ones(3)
    found = {
        "pairs": [[0, 1], [0, 2], [1, 2]],
        "order": [[0], [1], [2]],
        "gaps": list(times.in_turn(low)),
        "low": list(low),
    }
    return found, influence.read((0.1, 1.0), found, cycles=60)


@pytest.fixture(scope="module")
def ring():
    task, found = _state(*RING)
    return found, influence.read(task, found, cycles=120)


@pytest.fixture(scope="module")
def three():
    task, found = _state(*THREE)
    return found, influence.read(task, found, cycles=200)


def test_the_weights_of_the_average_add_up_to_one():
    for degree in range(1, 7):
        own, others = influence.weights(degree)
        assert own + sum(others) == pytest.approx(1.0, abs=1e-15)
        assert own == pytest.approx(RISE**-degree)
        # The last pair to emit weighs one less the reciprocal of the rise,
        # and each earlier one less by that reciprocal.
        assert others[-1] == pytest.approx(1.0 - 1.0 / RISE)
        for earlier, later in zip(others, others[1:]):
            assert earlier == pytest.approx(later / RISE)
    own, others = influence.weights(4)
    assert own == pytest.approx(0.7362, abs=1e-4)
    assert others == pytest.approx([0.0586, 0.0632, 0.0683, 0.0737], abs=1e-4)
    assert influence.weights(0) == (1.0, [])


def test_a_unit_takes_one_less_the_rise_to_minus_its_pairs():
    assert influence.taken(1) == pytest.approx(1.0 - 1.0 / RISE)
    assert influence.taken(1) == pytest.approx(0.0737, abs=1e-4)
    for pairs in (2, 5, 7):
        # As many steps of one pair, one after the other.
        kept = (1.0 - influence.taken(1)) ** pairs
        assert influence.taken(pairs) == pytest.approx(1.0 - kept)
    # The shares that the reading of the passages found at five and seven pairs.
    assert influence.taken(5) == pytest.approx(0.318, abs=1e-3)
    assert influence.taken(7) == pytest.approx(0.415, abs=1e-3)


def test_two_units_alone_move_as_the_average_gives():
    # The emission of one unit is moved by one, and the two take turns.
    moves = [0.0, 1.0]
    for _ in range(11):
        moves.append(float(influence.averaged(moves[-2], [moves[-1]])))
    assert moves[1:] == pytest.approx(passing.delays(12), rel=1e-12)
    # They end with one move, the first one times the rise over the rise plus one.
    for _ in range(600):
        moves.append(float(influence.averaged(moves[-2], [moves[-1]])))
    assert moves[-1] == pytest.approx(RISE / (1.0 + RISE))
    assert moves[-2] == pytest.approx(moves[-1], abs=1e-12)


@pytest.mark.parametrize("size", [3, 5, 12])
def test_units_in_turn_on_a_complete_medium_shrink_a_gap_by_the_rise(size):
    # Every unit has a pair with every other, and each emits in its turn.
    moves = [0.0] * (size - 1) + [1.0]
    for _ in range(6 * size):
        moves.append(float(influence.averaged(moves[-size], moves[-size + 1 :])))
    gaps = np.diff(moves)
    later, sooner = gaps[3 * size : 5 * size], gaps[2 * size : 4 * size]
    # After the unit that was moved every other one moves by one amount, so
    # two gaps move in each round. They shrink by one factor.
    moving = np.abs(sooner) > 1e-12
    assert int(moving.sum()) == 4
    assert moves[size : 2 * size - 1] == pytest.approx([1.0 - 1.0 / RISE] * (size - 1))
    assert later[moving] / sooner[moving] == pytest.approx(
        passing.shrinking(size), rel=1e-8
    )
    # No move leaves the span of the moves of the start.
    assert min(moves) >= 0.0 and max(moves) <= 1.0


def test_a_row_in_turn_carries_a_difference_by_a_drift_and_spreads_it():
    drift, spread = influence.ring_in_turn()
    assert drift == pytest.approx((RISE - 1.0) ** 2 / RISE)
    assert (drift, spread) == pytest.approx((0.00587, 0.1542), abs=1e-4)
    size, middle = 401, 200
    rounds = influence.row_moves(size, 300)
    places = np.arange(size) - middle
    for count in (1, 100, 300):
        moves = rounds[count - 1]
        assert moves.sum() == pytest.approx(1.0, abs=1e-12)
        mean = float(places @ moves)
        assert mean == pytest.approx(drift * count, rel=1e-9)
        assert float((places - mean) ** 2 @ moves) == pytest.approx(
            spread * count, rel=1e-9
        )
    # Downstream a difference arrives in the round of the emission, by the
    # weight of the last pair at each step. Upstream it takes a round a step.
    kept, (early, late) = influence.weights(2)
    assert rounds[0][middle : middle + 4] == pytest.approx(
        (kept + late * early) * late ** np.arange(4), rel=1e-12
    )
    for count in (1, 2, 5):
        assert np.all(rounds[count - 1][: middle - count] == 0.0)
        assert rounds[count - 1][middle - count] == pytest.approx(early**count)
    # No move is larger than the one of the start, and none has its sign reversed.
    assert rounds.max() <= 1.0 and rounds.min() >= 0.0


def test_a_wave_of_moves_on_a_ring_in_turn_falls_by_its_factor():
    drift, spread = influence.ring_in_turn()
    assert influence.ring_factor(0.0) == pytest.approx(1.0)
    for wave in np.linspace(0.05, 2.0 * math.pi - 0.05, 40):
        assert abs(influence.ring_factor(wave)) < 1.0
    # A long wave turns by the drift and falls by half the spread.
    small = 1e-3
    factor = influence.ring_factor(small)
    assert np.angle(factor) == pytest.approx(-drift * small, rel=1e-5)
    assert 1.0 - abs(factor) == pytest.approx(0.5 * spread * small**2, rel=1e-4)
    # The moves of a row are made of such waves.
    size, middle, count = 801, 400, 50
    moves = influence.row_moves(size, count)[-1]
    places = np.arange(size) - middle
    for wave in (0.3, 1.1):
        summed = complex(moves @ np.exp(-1j * wave * places))
        assert summed == pytest.approx(influence.ring_factor(wave) ** count, abs=1e-12)


def test_the_flow_passes_at_most_its_bound_through_relations():
    # A ring of ten units of unequal rates, every relation at one conductance.
    size, full = 10, 0.3
    drawn = np.random.default_rng(7).uniform(0.8, 1.25, size)
    between = np.zeros((size, size))
    for unit in range(size):
        between[unit, (unit + 1) % size] = between[(unit + 1) % size, unit] = full
    outward = np.diag(1.0 + between.sum(axis=1)) - between
    most = float((drawn * between.sum(axis=1)).max())
    least = float((drawn * (1.0 + between.sum(axis=1))).min())
    for time in (0.05, 0.4, 1.0, 3.0):
        passed = expm(-time * drawn[:, None] * outward)
        for first in range(size):
            for second in range(size):
                steps = min(abs(first - second), size - abs(first - second))
                bound = influence.flow_bound(steps, time, most, least)
                # At once: no entry is zero. And no more than the bound.
                assert 0.0 < passed[first, second] <= bound * (1.0 + 1e-12)
    # At a tenth of the conductance and five relations, in one unit of own time.
    assert influence.flow_bound(5, 1.0, 0.2) == pytest.approx(3.3e-6, rel=0.02)
    assert influence.flow_bound(0, 1.0, 0.2, 1.2) == pytest.approx(math.exp(-1.0))


def test_units_with_no_relation_move_as_the_average_in_the_exact_model(alone):
    found, outcome = alone
    period = float(np.sum(found["gaps"]))
    assert (outcome["parts"], outcome["sets"], outcome["alone"]) == (3, 3, 3)
    assert outcome["relations"] == 0
    assert outcome["average"]["units"] == 3 and outcome["average"]["read"] > 170
    assert outcome["average"]["worst"] < 1e-13
    # Nothing moves before it can, and a unit first moves a third or two
    # thirds of a period after the emission that carries the difference.
    assert outcome["early"] == 0 and outcome["emissions"] == 6
    arrivals = sorted(arrival for _parts, arrival in outcome["quarters"])
    assert arrivals == pytest.approx([1.0 + 1.0 / 3.0] * 3 + [1.0 + 2.0 / 3.0] * 3)
    for entry in outcome["sources"]:
        # Its own emission comes sooner by the lowering, at its last rate.
        assert entry["own"] == pytest.approx(-1.0 / (RISE**2 * period), rel=1e-9)
        assert entry["largest"] == pytest.approx(-entry["own"])
        # The three end with one move, a third of the lowering.
        assert entry["common"] == pytest.approx(-1.0 / 3.0, abs=1e-5)
        assert entry["spread"] < 1e-5 and entry["odd"] < 1e-12
    control = outcome["sources"][0]["control"]
    assert control["same order"] and control["given"]


def test_the_moves_of_units_alone_are_carried_event_by_event():
    low = np.ones(3)
    gaps = times.in_turn(low)
    pairs = [[0, 1], [0, 2], [1, 2]]
    system, state, turn = passing.opened(pairs, [[0], [1], [2]], gaps, low, 0.1, 1.0)
    period = float(gaps.sum())
    found, whens, emitters, table = influence.carry(system, state, turn, period, 4)
    assert emitters[:6] == [(1,), (2,), (0,), (1,), (2,), (0,)]
    assert len(found) == 13 and whens[:3] == pytest.approx([1 / 3, 2 / 3, 1.0])
    lowered, raised = table[:, 0], table[:, 1]
    assert np.all(lowered[:2] == 0.0)
    assert raised == pytest.approx(-lowered, abs=1e-15)
    # Each of the two others takes its share of the first move.
    kept, (early, late) = influence.weights(2)
    assert lowered[3] == pytest.approx(late * lowered[2])
    assert lowered[4] == pytest.approx(early * lowered[2] + late * lowered[3])
    assert lowered[5] == pytest.approx(
        kept * lowered[2] + early * lowered[3] + late * lowered[4]
    )


def test_two_arcs_with_no_relation_pass_a_difference_at_an_emission(ring):
    _found, outcome = ring
    assert (outcome["parts"], outcome["sets"], outcome["alone"]) == (2, 2, 0)
    assert outcome["early"] == 0 and outcome["emissions"] == 12
    # The other arc first moves a quarter of a period or more after the
    # emission that carries the difference: here a third or two thirds.
    arrivals = [arrival for _parts, arrival in outcome["quarters"]]
    assert sorted(set(np.round(arrivals, 4))) == pytest.approx([1.3337, 1.6663])
    assert min(arrivals) - 1.0 >= influence.GATE
    by_unit = {entry["unit"]: entry for entry in outcome["sources"]}
    # With no relation between its parts a medium answers the two signs alike.
    assert max(entry["odd"] for entry in by_unit.values()) < 1e-9
    # Every lowering ends in one common move.
    for entry in by_unit.values():
        assert entry["spread"] <= 1e-3 * max(entry["largest"], 1e-9)
    # The unit at its level in the arc of three holds the clock of the ring:
    # lowered, it leaves three quarters of the lowering, and its two
    # neighbours a sixth each. The unit at its level in the arc of nine
    # comes sooner by nine tenths and leaves the ring later.
    assert by_unit[2]["common"] == pytest.approx(-0.739, abs=1e-3)
    assert by_unit[1]["common"] == pytest.approx(-0.153, abs=1e-3)
    assert by_unit[3]["common"] == pytest.approx(-0.160, abs=1e-3)
    assert by_unit[4]["own"] == pytest.approx(-0.938, abs=1e-3)
    assert by_unit[4]["common"] == pytest.approx(0.026, abs=1e-3)
    for unit in (0, 8, 9, 10, 11):
        assert abs(by_unit[unit]["common"]) < 1e-6
    found = influence.regularities([((0.3, 1.0), outcome)])
    assert found["units that hold nine tenths of the weight"] == {3: 1}
    assert found["B7 four parts in a period"] == [1, 1, True]
    assert found["least margin over the quarters"] == pytest.approx(0.0837, abs=1e-3)


def test_a_relation_passes_a_difference_before_any_emission(three):
    _found, outcome = three
    assert (outcome["parts"], outcome["sets"]) == (3, 2)
    assert outcome["early"] == 0
    # The unit that emits alone holds a relation with the seven that emit a
    # tenth of a period after it. Each of the seven, once lowered, moves its
    # emission, and the unit alone moves that of the seven by a tenth of
    # the lowering.
    firsts = [share for relations, share in outcome["firsts"] if relations == 1]
    assert len(firsts) == 8 and min(firsts) > 1e-4
    assert max(firsts) == pytest.approx(0.115, abs=1e-3)
    by_unit = {entry["unit"]: entry for entry in outcome["sources"]}
    for entry in by_unit.values():
        assert entry["spread"] <= 1e-6
    # Where two parts hold a relation the two signs are not answered alike:
    # the write has a corner at equal periods.
    assert min(entry["odd"] for entry in by_unit.values()) > 0.1
    assert by_unit[0]["odd"] == pytest.approx(0.774, abs=1e-3)
    # Lowered, the unit alone comes sooner and leaves the medium later.
    assert by_unit[0]["own"] == pytest.approx(-0.775, abs=1e-3)
    assert by_unit[0]["common"] == pytest.approx(1.158, abs=1e-3)
    assert by_unit[1]["common"] == pytest.approx(-0.674, abs=1e-3)
    control = by_unit[1]["control"]
    assert control["same order"] and control["given"]


def _run(**changes):
    """One synthetic run of the reading, with what a test changes."""
    couples = []
    for relations, share in zip((1, 2, 3, 4, 5), (1e-3, 1e-4, 1e-5, 1e-6, 1e-7)):
        couples.append([relations, relations, 0, 0, 1, share, 4.0, 1.0, 1.0, 1.0])
    for parts, half in ((0, 2.0), (1, 6.0), (2, 9.0)):
        couples += [[1, -1, parts, int(not parts), 0, 0.0, half, -1.0, 2.0, 1.5]] * 20
    outcome = {
        "parts": 3,
        "sets": 3,
        "early": 0,
        "emissions": 40,
        "sources": [
            {"unit": 0, "largest": 0.9, "common": -0.6, "spread": 1e-6, "odd": 0.01},
            {"unit": 1, "largest": 0.1, "common": -0.4, "spread": 1e-6, "odd": 0.02},
        ],
        "couples": couples,
        "firsts": [[1, 1e-3], [2, 1e-4], [3, 1e-5], [4, 0.0]],
        "quarters": [[1, 1.3], [2, 1.6], [1, None]],
        "average": {"units": 2, "read": 30, "worst": 1e-15},
    }
    outcome["sources"][0]["control"] = {"same order": True, "given": True}
    outcome.update(changes)
    return (0.1, 1.0), outcome


def test_the_regularities_of_a_reading_follow_its_criteria():
    found = influence.regularities([_run(), ((0.3, 1.0), {"error": "broken"})])
    assert (found["runs"], found["broken"]) == (2, 1)
    for name in (
        "B1 the cone",
        "B2 at the first instant",
        "B4 one common move",
        "B6 the average",
        "B7 four parts in a period",
    ):
        assert found[name][2], name
    assert found["B3 falls with the relations"]
    assert found["B5 later with the parts between"]
    assert found["B2 at the first instant"][:2] == [3, 3]
    assert found["least margin over the quarters"] == pytest.approx(0.05)
    assert found["time to half by parts between"][:3] == [
        [0, 25, 2.0],
        [1, 20, 6.0],
        [2, 20, 9.0],
    ]
    assert found["largest weight of a run"] == [0.6, 0.6, 0.6]
    assert found["twins that the passage gives"] == [1, 1, True]
    passed = found["first passing of a share of the lowering"]
    assert passed["0.01"]["by parts between"][1] == [1, 20, 0, None]
    assert passed["0.0001"]["by parts between"][1] == [1, 20, 20, 2.0]
    # An emission that moves before it can.
    assert not influence.regularities([_run(early=1)])["B1 the cone"][2]
    # First emissions that do not move, inside a related set.
    still = influence.regularities([_run(firsts=[[1, 0.0], [2, 1e-4]])])
    assert still["B2 at the first instant"] == [1, 2, False]
    # A share that does not fall with the relations.
    task, outcome = _run()
    outcome["couples"][2][5] = 1e-3
    assert not influence.regularities([(task, outcome)])["B3 falls with the relations"]
    # A source whose moves do not end as one.
    task, outcome = _run()
    outcome["sources"][1]["spread"] = 0.5
    found = influence.regularities([(task, outcome)])
    assert found["B4 one common move"] == [1, 2, False]
    assert found["runs with a source that is not settled"] == 1
    # A half that arrives no later with the parts between.
    task, outcome = _run()
    for row in outcome["couples"]:
        if row[2] == 2:
            row[6] = 5.0
    assert not influence.regularities([(task, outcome)])[
        "B5 later with the parts between"
    ]
    # An average that misses, and an arrival inside the quarters.
    missed = influence.regularities(
        [_run(average={"units": 1, "read": 3, "worst": 1e-6})]
    )
    assert not missed["B6 the average"][2]
    inside = influence.regularities([_run(quarters=[[2, 1.4]])])
    assert inside["B7 four parts in a period"] == [0, 1, False]
    # A run with related parts is not read for the quarters.
    related = influence.regularities([_run(sets=2, quarters=[[2, 1.4]])])
    assert related["B7 four parts in a period"] == [0, 0, False]
    assert related["runs none of whose parts is related"] == 0


def test_the_table_is_made_of_the_settled_runs_that_a_reading_stored(tmp_path):
    lines = [
        [[0.1, 1.0, ["step", 0.3], 2], {"kind": "settled", "order": [[0], [1]]}],
        [[0.1, 1.0, ["step", 0.3], 3], {"kind": "moving"}],
        [[0.3, 0.1, ["draw", 0.3, 72], 4], {"kind": "one"}],
    ]
    path = tmp_path / "moves.jsonl"
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    jobs = influence.tasks(str(path))
    assert [task[3] for task, _outcome in jobs] == [2]
    assert (influence.CYCLES, influence.NEAR) == (200, 3)
    assert (influence.STILL, influence.EXACT, influence.SETTLED) == (1e-12, 1e-9, 1e-2)
    assert influence.SHARES == (1e-2, 1e-4, 1e-6)
    task, outcome = influence._cell(((0.1, 1.0), {"pairs": [[0, 1]]}))
    assert task == (0.1, 1.0) and "error" in outcome


# Two runs of the declared table, as its reading stored them: the full
# conductance, the share of the write and the supplied rates, the parts in
# their order of emission, the whole steps of the rates after emission and
# the shares of the period that follow the emission of each part.
BARE = (
    (0.3, 0.1, ("step", 0.6)),
    [
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14, 15, 18, 19, 20]
        + [22, 23, 24, 25, 27, 28, 29, 30, 31, 32, 33, 34, 35],
        [10, 11, 16, 17],
        [26],
        [21],
    ],
    [-4, -4, -4, -5, -6, -6, -3, -2, -2, -3, -2, -2, -3, -2, -2, -4, -3, -3]
    + [0, 1, -1, -1, 1, 2, 1, 1, 1, 2, 2, 3, 4, 5, 3, 7, 6, 7],
    [0.365879, 0.341939, 0.032868, 0.259314],
)
RELATED = (
    (0.1, 1.0, ("draw", 0.3, 72)),
    [
        [24, 28, 29, 30, 34, 35],
        [0, 1, 2, 3, 7, 8, 9, 14, 15, 20, 21, 25, 26, 27, 31, 32, 33],
        [22],
        [4, 5, 11],
        [6, 10, 12, 13, 16, 17, 18, 19, 23],
    ],
    [-4, 5, 2, 2, -3, 0, -2, 2, 1, -4, -5, -1, -2, -1, 0, -2, -3, 0]
    + [-4, 1, -5, 3, -4, -3, 2, -1, 0, -5, 0, 2, -2, 1, 0, -3, 2, 4],
    [0.205906, 0.374028, 0.025606, 0.264986, 0.129474],
)


def _torus(cell, order, steps, shares):
    """A settled run of the torus, solved again from what its reading stored."""
    full, write, kind = cell
    system, _size = winds.model_on(winds.torus()[0], full, write, kind)
    pairs = [list(pair) for pair in system.pairs]
    low = system.intrinsic * RISE ** np.array(steps, float)
    guess = np.array(shares) / float(np.mean(low))
    gaps, left = times.settled(pairs, order, low, full, gaps=guess)
    assert left < 1e-10
    assert gaps / gaps.sum() == pytest.approx(shares, abs=1e-5)
    found = {"pairs": pairs, "order": order, "gaps": list(gaps), "low": list(low)}
    return (full, write), found


@pytest.mark.slow
def test_a_declared_run_with_no_related_parts_keeps_the_quarters():
    task, found = _torus(*BARE)
    outcome = influence.read(task, found)
    assert (outcome["parts"], outcome["sets"], outcome["alone"]) == (4, 4, 2)
    # No emission moves before it can, among 117 that are made before.
    assert (outcome["early"], outcome["emissions"]) == (0, 117)
    # The two units that hold no relation move as the average gives.
    assert outcome["average"]["read"] == 398
    assert outcome["average"]["worst"] < 1e-13
    read = influence.regularities([(task, outcome)])
    assert read["B7 four parts in a period"] == [1, 1, True]
    assert read["least margin over the quarters"] == pytest.approx(0.0093, abs=1e-4)
    assert read["B4 one common move"] == [36, 36, True]
    # One unit of each part moves its own next emission by half the lowering
    # or more. That of the part of thirty leaves half of a lowering, that of
    # the part of four little, and the two units alone nothing.
    level = {
        entry["unit"]: entry for entry in outcome["sources"] if abs(entry["own"]) >= 0.5
    }
    assert sorted(level) == [7, 10, 21, 26]
    assert level[7]["common"] == pytest.approx(-0.4934, abs=1e-4)
    assert level[10]["common"] == pytest.approx(-0.0241, abs=1e-4)
    assert abs(level[21]["common"]) < 1e-4 and abs(level[26]["common"]) < 1e-4
    assert level[21]["own"] == pytest.approx(-0.9316, abs=1e-4)
    # With no related parts the two signs are answered alike.
    assert max(entry["odd"] for entry in outcome["sources"]) < 1e-9


@pytest.mark.slow
def test_a_declared_run_with_related_parts_passes_a_difference_at_once():
    task, found = _torus(*RELATED)
    outcome = influence.read(task, found)
    assert (outcome["parts"], outcome["sets"], outcome["alone"]) == (5, 3, 1)
    assert (outcome["early"], outcome["emissions"]) == (0, 51)
    assert outcome["average"]["read"] == 199
    assert outcome["average"]["worst"] < 1e-13
    read = influence.regularities([(task, outcome)])
    # Every part within three relations of a source moves at its first
    # emission, and the first share falls at each relation more.
    assert read["B2 at the first instant"] == [44, 44, True]
    assert read["B3 falls with the relations"]
    shares = [share for _count, _couples, share in read["first shares by relations"]]
    assert shares == pytest.approx(
        [1.15e-5, 7.22e-6, 6.35e-7, 4.72e-8, 3.67e-9], rel=0.01
    )
    assert read["B4 one common move"] == [36, 36, True]
    level = {
        entry["unit"]: entry for entry in outcome["sources"] if abs(entry["own"]) >= 0.5
    }
    assert sorted(level) == [4, 14, 17, 22, 28]
    assert level[17]["common"] == pytest.approx(-0.3654, abs=1e-4)
    assert read["units that hold nine tenths of the weight"] == {7: 1}
    # A part of the related set of the source moves before the source emits.
    arrivals = [arrival for _parts, arrival in outcome["quarters"] if arrival]
    assert min(arrivals) == pytest.approx(0.1295, abs=1e-4)
