"""The law in the times of its units: a settled medium and the lags of its parts.

Under the exchange of capacity on the pairs of the medium the parts of a
medium emit in turn at one rhythm. The law reads no instant of its parameter
and no duration alone. In a settled medium a relation between two parts
holds their lag, the rate of a unit counts the emissions of its pairs, and
the gaps between the emissions of the parts solve one equation for each
part, from the cut, the order of emission and the rates alone. Two units
that hold no relation take turns at a lag that the ratio of their rates
fixes. The equations can have other solutions, which the exact model
leaves.

Research evidence for the floor rule set; the set is not canonical. The
statements are derived or observed on exact models at stated parameters. The
[module](_floor_unit_times.py) owns the law of a settled medium and the
declared reading, and no engine code runs here.
"""

import math

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_domain_units as units
from tests.operators import _floor_medium_identity as identity
from tests.operators import _floor_rate_exchange as rates
from tests.operators import _floor_unit_times as times
from tests.operators._floor_pressure_sweep import EVENTS_RATIO, weighted

RISE = times.RISE

# Two runs from a start that the declared table does not use, as they ended:
# the parts in their order of emission and the whole steps that the rate of
# each unit stands from the one supplied, after its emission.
RING = (
    ("ring12", 0.3, 1.0, ("step", 0.3)),
    [[0, 4, 5, 6, 7, 8, 9, 10, 11], [1, 2, 3]],
    [-2, -1, 0, -1, 0, 0, 0, 0, -1, 0, 1, 2],
)
COMPLETE = (
    ("complete12", 0.1, 0.1, ("draw", 0.3, 73)),
    [[1, 2, 4, 5, 7, 10, 11], [3, 6, 8, 9], [0]],
    [-7, 0, 0, -8, 0, 0, -8, 0, -8, -8, 0, 0],
)


def _case(cell, _order, steps):
    """Pairs of the medium of a case and the rates of its units at rest."""
    system, size = rates.model_of(*cell)
    first = system.intrinsic.copy()
    low = first * RISE ** np.array(steps, float)
    return [list(pair) for pair in system.pairs], low, size, first


def _pair(first, second, full, share, events, lag=0.3):
    """Two units of the exact model with no relation at the start."""
    graph = nx.path_graph(2)
    system = rates.RateExchangeModel(
        weighted(graph, 0.0),
        full=full,
        step=share,
        intrinsic=np.array([first, second]),
        ratio=EVENTS_RATIO,
        record=False,
        band=rates.GATE,
        rhythm=True,
    )
    top = units.SINK + units.SPAN
    low = units.SINK + units.SPAN ** (1.0 - lag) * units.LEVEL**lag
    state, clock, instants = np.array([top, low]), 0.0, []
    for _ in range(events):
        elapsed, fired, state = system.event(state)
        clock += elapsed
        instants.append((clock, fired))
    return system, instants


def test_two_units_with_no_relation_take_turns_at_the_lag_of_their_ratio():
    # After its emission the second unit stands at 0.93 times the rise of
    # the first after its own: the one place of its lattice between the
    # reciprocal of the rise and the rise.
    ratio = 0.93 * RISE
    lag, rhythm = times.alternating(ratio)
    assert 1.0 / RISE < ratio < RISE
    assert (lag, rhythm) == pytest.approx((0.526126, 1.000731), abs=1e-6)

    system, instants = _pair(1.0, 0.93, 0.1, 0.1, 800)
    last = instants[-4:]
    assert [fired for _clock, fired in last] == [(0,), (1,), (0,), (1,)]
    period = last[2][0] - last[0][0]
    assert last[3][0] - last[1][0] == pytest.approx(period, rel=1e-12)
    # From an emission of the second unit to the next of the first.
    assert (last[2][0] - last[1][0]) / period == pytest.approx(lag, abs=1e-10)
    mean = math.sqrt(0.93)
    assert 1.0 / (period * mean) == pytest.approx(rhythm, rel=1e-10)
    # The relation that the two were first written has fallen to nothing.
    assert system.between.max() < 1e-30
    # The two reach no other ratio: the start decides nothing here.
    other, instants = _pair(1.0, 0.93, 0.1, 0.1, 800, lag=0.7)
    again = instants[-1][0] - instants[-3][0]
    assert again == pytest.approx(period, rel=1e-10)


def test_the_lag_of_two_units_alone_follows_their_ratio():
    assert times.alternating(1.0)[0] == pytest.approx(0.5)
    assert times.alternating(1.0)[1] == pytest.approx(
        (RISE + 1.0) / (2.0 * math.sqrt(RISE))
    )
    for ratio in (0.95, 1.0, 1.03, 1.07):
        lag, rhythm = times.alternating(ratio)
        back, same = times.alternating(1.0 / ratio)
        assert lag + back == pytest.approx(1.0)
        assert rhythm == pytest.approx(same)
        assert 1.0 <= rhythm <= times.alternating(1.0)[1]
    # At the ends of the lattice step the two emit at one instant.
    assert times.alternating(1.0 / RISE)[0] == pytest.approx(0.0, abs=1e-12)
    assert times.alternating(RISE)[0] == pytest.approx(1.0)


def test_units_alone_on_a_complete_medium_take_turns_at_the_gaps_of_their_rates():
    low = np.array([1.0, 0.99, 1.02])
    gaps = times.in_turn(low)
    assert np.all(gaps > 0.0)
    # Each unit makes one turn over a cycle, one step faster after each gap.
    for place in range(3):
        turn = sum(
            low[place] * RISE**after * gaps[(place + after) % 3] for after in range(3)
        )
        assert turn == pytest.approx(1.0)
    assert gaps.sum() == pytest.approx(
        (1.0 / low).sum() / (1.0 + RISE + RISE**2), rel=1e-12
    )
    # The equations of a settled medium give the same gaps with no relation.
    pairs = [[0, 1], [0, 2], [1, 2]]
    solved, left = times.settled(pairs, [[0], [1], [2]], low, 0.0)
    assert left < 1e-12
    assert solved == pytest.approx(gaps, rel=1e-10)
    two = times.in_turn([1.03, 1.0])
    assert two[0] / two.sum() == pytest.approx(times.alternating(1.03)[0])


def test_the_steps_of_a_unit_count_the_emissions_of_its_pairs():
    pairs = [[0, 1], [1, 2], [2, 3], [0, 3]]
    place, steps = times.risen(pairs, [[0, 1], [2], [3]], 4)
    assert place.tolist() == [0, 0, 1, 2]
    # After the first part the third unit has seen its two pairs emit since
    # it did, and the last unit one of its two.
    assert steps.tolist() == [
        [0.0, 0.0, 2.0, 1.0],
        [0.0, 1.0, 0.0, 2.0],
        [1.0, 1.0, 1.0, 0.0],
    ]
    # Before its emission a unit has risen once for each pair outside its part.
    assert [steps[place[unit] - 1, unit] for unit in range(4)] == [1.0, 1.0, 2.0, 2.0]


def test_a_settled_medium_is_solved_from_its_cut_and_its_rates():
    cell, order, _steps = RING
    pairs, low, size, first = _case(*RING)
    gaps, left = times.settled(pairs, order, low, cell[1])
    assert left < 1e-10
    assert times.admitted(gaps, pairs, order, low, cell[1]) == []
    assert gaps / gaps.sum() == pytest.approx([0.333679, 0.666321], abs=1e-6)
    # The equations read the ratios of the rates: every rate times 2.5
    # divides every gap by it and keeps the lags.
    faster, _left = times.settled(pairs, order, 2.5 * low, cell[1])
    assert 2.5 * faster == pytest.approx(gaps, rel=1e-9)
    # No instant of a run entered: the exact model, prepared there, holds it.
    system, state = times.prepared(
        gaps, pairs, order, low, cell[1], cell[2], model=rates.RateExchangeModel
    )
    instants = times.follow(system, state, len(order), cycles=40)
    found = times.stretch(instants[20:], size)
    assert found["kind"] == "settled" and found["slack"] == 1
    assert sorted(found["parts"]) == sorted(sorted(part) for part in order)
    turn = found["order"].index(order[0])
    assert np.roll(found["gaps"], -turn) == pytest.approx(gaps, rel=1e-9)
    assert system.refusals == 0 and not system.keeps.any()
    # Its rhythm stands above the geometric mean of its rates, which the
    # exchange keeps.
    mean = rates.geometric(first)
    assert rates.geometric(system.intrinsic) == pytest.approx(mean, rel=1e-12)
    assert 1.0 / (gaps.sum() * mean) == pytest.approx(1.1110, abs=1e-4)


def test_a_relation_between_two_parts_holds_their_lag():
    cell, order, _steps = COMPLETE
    full = cell[1]
    pairs, low, size, _first = _case(*COMPLETE)
    gaps, left = times.settled(pairs, order, low, full)
    assert left < 1e-10 and times.admitted(gaps, pairs, order, low, full) == []
    system, state = times.prepared(
        gaps, pairs, order, low, full, cell[2], model=rates.RateExchangeModel
    )
    instants = times.follow(system, state, len(order), cycles=40)
    found = times.stretch(instants[30:], size)
    assert found["kind"] == "settled"
    lags = np.array(found["lags"])
    held, none = [], 0
    for left_unit, right_unit in pairs:
        gap = abs(lags[left_unit] - lags[right_unit]) % 1.0
        gap = min(gap, 1.0 - gap)
        relation = system.between[left_unit, right_unit]
        assert relation == pytest.approx(
            full * max(0.0, 1.0 - 4.0 * gap), abs=1e-9 * full
        )
        if gap > 1e-9:
            none += relation == 0.0
            held.append(relation / full)
    # The unit that emits alone stands a tenth of a period before seven
    # units and holds 0.58 of the full conductance with each. Every other
    # pair between two parts stands a quarter apart or more and holds none.
    assert (len(held), none) == (39, 32)
    assert max(held) == pytest.approx(1.0 - 4.0 * 0.104657, abs=1e-5)
    assert sorted(held)[-7] == pytest.approx(max(held), rel=1e-9)


def test_the_equations_have_other_solutions_that_the_exact_model_leaves():
    cell, order, _steps = RING
    pairs, low, size, first = _case(*RING)
    gaps, _left = times.settled(pairs, order, low, cell[1])
    found = {"order": order, "gaps": gaps.tolist()}
    others = times.other_solutions(found, pairs, low, cell[1], cell[2], size)
    assert len(others) == 2
    admitted = [entry for entry in others if entry["admitted"]]
    assert len(admitted) == 1
    (entry,) = admitted
    # The two parts a fifth of a period apart, with a relation. The law
    # admits it, and the exact model prepared there does not stay: by the
    # last digits of the state it comes to emit as one or goes back to the
    # gaps of the run.
    assert entry["shares"] == pytest.approx([0.2044, 0.7956], abs=1e-4)
    assert not entry["held"]
    assert entry["returns"] or entry["parts at the end"] == 1


def test_the_law_reads_no_instant_of_its_parameter():
    def ring():
        return rates.RateExchangeModel(
            weighted(nx.cycle_graph(4), 0.0),
            full=0.3,
            step=0.3,
            intrinsic=np.array([1.0, 0.9, 0.8, 0.7]),
            ratio=EVENTS_RATIO,
            record=False,
            band=rates.GATE,
            rhythm=True,
        )

    forms = units.SINK + units.SPAN * np.exp(-np.array([0.0, 0.2, 0.45, 0.7]))
    first, second = ring(), ring()
    left, right = forms.copy(), forms.copy()
    for place in range(60):
        if place == 20:
            # Every instant that the second model holds moves by one amount.
            second.clock += 4096.0
            second.last += 4096.0
        elapsed, fired, left = first.event(left)
        again, same, right = second.event(right)
        assert same == fired
        assert again == pytest.approx(elapsed, abs=1e-9)
    assert second.between == pytest.approx(first.between, abs=1e-9)
    assert second.intrinsic == pytest.approx(first.intrinsic, rel=1e-12)
    assert second.period == pytest.approx(first.period, abs=1e-9)
    assert first.steps > 0.0 and second.steps == first.steps


def test_a_stretch_is_read_as_one_settled_or_moving():
    turns = [(0.25 * place, ((0, 1), (2,))[place % 2]) for place in range(1, 41)]
    found = times.stretch(turns, 3)
    assert found["kind"] == "settled" and found["slack"] == 1
    assert found["parts"] == [[0, 1], [2]]
    assert found["gaps"] == pytest.approx([0.25, 0.25])
    assert sorted(found["lags"]) == pytest.approx([0.0, 0.0, 0.5])
    assert found["rhythm"] == pytest.approx([2.0, 2.0, 2.0])
    # The same order with unequal intervals takes turns and is not settled.
    uneven = [
        (0.25 * place + 0.01 * (place % 4 == 0), fired)
        for place, (_clock, fired) in enumerate(turns, 1)
    ]
    found = times.stretch(uneven, 3)
    assert found["kind"] == "moving" and "gaps" in found
    # An order that does not repeat gives no gaps.
    broken = turns[:20] + [(5.2, (0, 1)), (5.3, (0, 1)), (5.6, (2,)), (5.9, (2,))]
    found = times.stretch(broken, 3)
    assert found["kind"] == "moving" and "gaps" not in found
    assert found["slack"] == 3
    whole = [(float(place), (0, 1, 2)) for place in range(1, 9)]
    assert times.stretch(whole, 3)["kind"] == "one"
    assert times.apart([0.0, 0.98], [0.0, 0.01]) == pytest.approx(0.03)


def test_the_table_is_made_of_starts_of_the_reading_of_the_rates():
    cells = {tuple(task[:4]) for task in identity.tasks()}
    tasks = times.tasks()
    assert (len(times.TABLE), len(tasks)) == (118, 555)
    assert len(set(tasks)) == len(tasks)
    for medium, full, step, kind, seeds in times.TABLE:
        assert (medium, full, step, kind) in cells
        # A start is in the table with another that shares its cut.
        assert len(seeds) >= 2 and set(seeds) <= set(range(2, 8))
        assert list(seeds) == sorted(seeds)


def _settled(lags, low, parts=((0, 1), (2,))):
    """A settled outcome as ``run`` records it, with what the reading uses."""
    return {
        "kind": "settled",
        "parts": [list(part) for part in parts],
        "slack": 1,
        "width": 1e-13,
        "rhythm": [1.0, 1.0, 1.0],
        "first": [1.0, 1.0, 1.0],
        "lags": lags,
        "low": low,
        "law": {
            "miss": 1e-13,
            "notes": [],
            "pairs between parts": 2,
            "pairs with no relation": 1,
            "relation miss": 1e-12,
            "shares": [0.2],
        },
        "others": [
            {
                "admitted": True,
                "held": False,
                "returns": True,
                "ends": "moving",
                "parts at the end": 2,
            },
            {"admitted": False},
        ],
    }


def test_the_reading_groups_the_starts_of_a_cell_by_their_cut():
    cell = ("ring12", 0.3, 1.0, ("step", 0.3))
    rest, moved = [1.0, 1.0, 1.0], [1.0, RISE, 1.0 / RISE]
    results = [
        ((*cell, 2), _settled([0.0, 0.0, 0.4], rest)),
        # The same lags read from the other side of the turn.
        ((*cell, 3), _settled([0.0, 0.0, 0.4 + 5e-7], rest)),
        # The same cut with the rates at another place and other lags.
        ((*cell, 4), _settled([0.0, 0.0, 0.3], moved)),
        (
            (*cell, 5),
            {"kind": "moving", "slack": 2, "width": 0.4, "parts": [[0], [1, 2]]},
        ),
        ((*cell, 6), {"kind": "one", "slack": 0, "width": 1e-13, "parts": [[0, 1, 2]]}),
        ((*cell, 7), {"error": "broken"}),
    ]
    read = times.regularities(results)
    assert (read["runs"], read["broken"]) == (6, 1)
    assert read["kinds"] == {"one": 1, "settled": 3, "moving": 1}
    assert read["T1 a settled run solves the law of a settled medium"] == [3, 3, True]
    assert read["T2 a relation between two parts holds their lag"] == [3, 3, True]
    # One group of three starts shares the cut and not the lags.
    assert read["T3 the starts that share a cut share their lags"] == [0, 1, False]
    assert read["the starts that share a cut and the rates share their lags"] == [1, 1]
    assert read["cuts with several places of the rates"] == [1, 1]
    assert read["slack of the counts of two units"] == {
        "moving": {2: 1},
        "one": {0: 1},
        "settled": {1: 3},
    }
    other = read["other solutions of the law"]
    assert (other["other solutions"], other["admitted"]) == (6, 3)
    assert other["held by the exact model"] == 0
    assert other["left for the gaps of the run"] == 3


@pytest.mark.slow
def test_two_starts_that_share_a_cut_share_their_lags():
    """A cell from two starts that the declared table does not use."""
    cell = ("ring12", 0.1, 0.1, ("draw", 0.3, 72))
    first, second = (times.run(*cell, seed) for seed in (0, 1))
    for found in (first, second):
        assert found["kind"] == "settled" and found["slack"] == 1
        assert sorted(len(part) for part in found["parts"]) == [3, 9]
        assert found["refusals"] == 0 and found["keeps"] == 0
        # The gaps of the run solve the law, which admits them.
        assert found["law"]["miss"] < 1e-11 and found["law"]["notes"] == []
        # The two arcs stand more than a quarter apart and hold no relation.
        assert found["law"]["pairs between parts"] == 2
        assert found["law"]["pairs with no relation"] == 2
        assert found["law"]["relation miss"] < 1e-12
        # The equations have another admitted solution, which is not held.
        admitted = [entry for entry in found["others"] if entry["admitted"]]
        assert len(admitted) == 1 and not admitted[0]["held"]
    assert first["parts"] == second["parts"]
    assert times.apart(first["lags"], second["lags"]) < 1e-9
    assert first["low"] == pytest.approx(second["low"], rel=1e-12)
    lags = sorted(set(np.round(first["lags"], 6)))
    assert lags == pytest.approx([0.0, 0.573817], abs=1e-6)
    read = times.regularities([((*cell, 0), first), ((*cell, 1), second)])
    assert read["T3 the starts that share a cut share their lags"] == [1, 1, True]


@pytest.mark.slow
def test_the_place_of_the_rates_carries_the_lags_of_a_cut():
    """A cell of the declared reading, from two of its starts.

    Both end settled with one cut of three parts. Two neighbouring units
    rest one step of their rates apart from one start to the other, and the
    lags of the two runs stand half a period apart.
    """
    cell = ("ring12", 0.1, 1.0, ("draw", 0.15, 73))
    first, second = (times.run(*cell, seed) for seed in (2, 7))
    system, _size = rates.model_of(*cell)
    pairs = [list(pair) for pair in system.pairs]
    for found in (first, second):
        assert found["kind"] == "settled" and len(found["parts"]) == 3
        assert found["law"]["miss"] < 1e-11 and found["law"]["notes"] == []
        assert found["law"]["relation miss"] < 1e-9
        # The equations give the gaps of the run from its cut and its rates.
        gaps = np.array(found["gaps"])
        solved, left = times.settled(
            pairs, found["order"], found["low"], cell[1], gaps=1.01 * gaps
        )
        assert left < 1e-10 and solved == pytest.approx(gaps, rel=1e-8)
    assert first["parts"] == second["parts"]
    assert sorted(map(tuple, first["order"])) == sorted(map(tuple, second["order"]))
    moved = np.log(np.array(second["low"]) / np.array(first["low"])) / math.log(RISE)
    assert moved == pytest.approx([0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 0, 0], abs=1e-9)
    assert times.apart(first["lags"], second["lags"]) == pytest.approx(0.4945, abs=1e-4)
    read = times.regularities([((*cell, 2), first), ((*cell, 7), second)])
    assert read["T3 the starts that share a cut share their lags"] == [0, 1, False]
    assert read["cuts with several places of the rates"] == [1, 1]
