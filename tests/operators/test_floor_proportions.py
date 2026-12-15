"""The second resonance: the law when it reads periods in a whole proportion.

Two units whose periods stand in a whole proportion hold one lag on the
cycle of the quicker of the two, and the write as it stands reads their
stages each on its own cycle. The reading of proportions counts the stage of
the slower unit as many times as the proportion, and it is the write as it
stands at the proportion one. With supplied rates a slower unit then holds a
whole proportion with a quicker one and keeps a rhythm of its own. The steps
between two units along relations that read circles are bounded by the reach
and by the rhythms held, whatever the number of units. As it stands the
exchange of capacity brings two units to one rhythm, and counted on the
circle of the pair it keeps a whole proportion.

Research evidence for the floor rule set; the set is not canonical. Exact
models only: no engine code runs.
"""

from collections import Counter
from fractions import Fraction

import numpy as np
import pytest

from tests.operators import _floor_nearness as near
from tests.operators import _floor_proportions as prop
from tests.operators import _floor_rate_exchange as rates
from tests.operators._floor_pressure_sweep import start

SEED = 7


def _same(first, second, size, instants):
    """Whether two models give the same instants, emitters, forms and relations."""
    one, two = start(size, SEED), start(size, SEED)
    for _ in range(instants):
        elapsed, fired, one = first.event(one)
        other, emitted, two = second.event(two)
        if elapsed != other or fired != emitted or not np.array_equal(one, two):
            return False
        if not np.array_equal(first.between, second.between):
            return False
    return True


def test_a_pair_in_a_whole_proportion_holds_one_lag_on_the_cycle_of_the_quicker():
    quick, shift = Fraction(1), Fraction(1, 5)
    for count in (2, 3, 4):
        slow = Fraction(count)
        assert len(prop.lags(quick, slow, shift, quick)) == 1
        assert len(prop.lags(quick, slow, shift, quick / 2)) == 1
        # On the cycle of the slower unit the pair reads as many lags.
        assert len(prop.lags(quick, slow, shift, slow)) == count
    assert len(prop.lags(quick, Fraction(4), shift, Fraction(2))) == 2
    assert prop.lags(quick, Fraction(3), shift, quick) == [Fraction(4, 5)]


def test_two_periods_hold_one_lag_on_the_circle_of_their_common_measure():
    first, second, shift = Fraction(2), Fraction(3), Fraction(1, 5)
    assert len(prop.lags(first, second, shift, Fraction(1))) == 1
    assert len(prop.lags(first, second, shift, Fraction(1, 2))) == 1
    assert len(prop.lags(first, second, shift, first)) == 2
    assert len(prop.lags(first, second, shift, second)) == 3
    # Two periods with no common measure hold one lag on no circle.
    assert len(prop.lags(1.0, 2.0**0.5, 0.2, 1.0)) > 30


@pytest.mark.parametrize("full", [0.1, 0.3])
def test_at_the_proportion_one_the_reading_is_the_write_as_it_stands(full):
    periods = (1.0, 1.08, 1.17, 1.25, 1.31, 1.4)
    present = prop.supplied(periods, full, write="present")
    reading = prop.supplied(periods, full, write="proportion")
    assert _same(present, reading, len(periods), 400)
    assert present.between.max() > 0.0


def test_the_reading_gives_a_weight_within_the_reach_of_a_whole_proportion():
    reach = prop.REACH
    for count in (1, 2, 3, 4):
        low, high = count**2 / (count + reach), count**2 / (count - reach)
        for ratio in (max(1.0, low) + 0.01, float(count), high - 0.01):
            found, apart, missed, weight = prop.read_pair((0.0, 0.0), (1.0, ratio))
            assert found == count and apart == 0.0
            assert 0.0 <= missed < reach and weight > 0.0
        assert prop.read_pair((0.0, 0.0), (1.0, high + 0.01))[3] == 0.0
    assert float(prop.miss(1.0, 2.5)) == pytest.approx(0.4)
    # At the proportion one it is the weight as it stands.
    count, apart, missed, weight = prop.read_pair((0.1, 0.3), (1.0, 1.2))
    assert (count, apart, missed) == pytest.approx((1.0, 0.2, 1.0 - 1.0 / 1.2))
    assert weight == pytest.approx((1.0 - 0.2 / reach) * (1.0 - (1.0 / 6.0) / reach))
    # The stage of the slower unit is counted as many times as the proportion.
    assert prop.read_pair((0.0, 0.5), (1.0, 2.0)) == (2.0, 0.0, 0.0, 1.0)
    assert prop.read_pair((0.0, 0.25), (1.0, 2.0))[1] == pytest.approx(0.5)


@pytest.mark.parametrize("count", [2, 3, 4, 5, 6])
def test_a_relation_in_proportion_bears_an_uneven_cycle_under_the_reach_over_it(count):
    slow = 7.0
    for uneven in (0.01, -0.02, 0.03, 0.05):
        quick = (slow / count) * (1.0 + uneven)
        assert float(prop.miss(quick, slow)) == pytest.approx(count * abs(uneven))
        weight = prop.read_pair((0.0, 0.0), (quick, slow))[3]
        assert weight == pytest.approx(max(0.0, 1.0 - count * abs(uneven) / prop.REACH))


def test_no_two_units_stand_further_than_the_circles_and_the_rhythms_allow():
    assert prop.bound() == 7
    assert prop.bound(0.25, circles=2) == 31
    assert prop.bound(0.25, rhythms=3) == 23
    chance = np.random.default_rng(11)
    for circles, reach in ((1, 0.25), (2, 0.25), (2, 0.3), (3, 0.34)):
        for _ in range(40):
            size = int(chance.integers(3, 200))
            points = chance.uniform(0.0, 1.0, (size, circles))
            gap = np.abs(points[:, None, :] - points[None, :, :]) % 1.0
            close = (np.minimum(gap, 1.0 - gap) < reach).all(axis=2)
            np.fill_diagonal(close, False)
            assert near.shape(close)["most"] <= prop.bound(reach, circles)
    # Units of several rhythms, related inside a rhythm by the closeness of
    # their lags and across two rhythms by any pairs at all.
    for rhythms in (2, 3, 5):
        for _ in range(40):
            each = int(chance.integers(2, 40))
            lags = chance.uniform(0.0, 1.0, rhythms * each)
            kind = np.repeat(np.arange(rhythms), each)
            alike = kind[:, None] == kind[None, :]
            close = near.closeness(lags, 0.25) & alike
            across = (chance.uniform(0.0, 1.0, alike.shape) < 0.02) & ~alike
            close = close | across | across.T
            assert near.shape(close)["most"] <= prop.bound(0.25, rhythms=rhythms)


@pytest.mark.parametrize("period, count", [(2.05, 2), (3.08, 3), (4.1, 4)])
def test_a_slower_unit_holds_a_whole_proportion_with_the_quicker(period, count):
    read = prop.stair(period, 0.1, 1.0, SEED)
    assert prop.held_whole(read, count)
    # The two keep a relation and two rhythms: every emission of the slower
    # falls at an instant of the quicker, whose cycles are no longer even.
    assert read["low"] > 0.5 and read["joint"] == 1.0
    assert 0.01 < read["uneven"] < 0.02


@pytest.mark.parametrize("period", [1.6, 2.5])
def test_between_two_whole_proportions_two_units_hold_no_relation(period):
    read = prop.stair(period, 0.1, 1.0, SEED)
    assert read["high"] == 0.0 and read["joint"] == 0.0
    assert read["proportion"] == pytest.approx(period, rel=1e-9)


def test_the_write_as_it_stands_gives_two_rhythms_no_relation():
    system = prop.supplied((1.0, 2.05), 0.1, write="present")
    emitted, _low, high, _slow, _quick, _state = prop.follow(
        system, start(2, SEED), 800
    )
    mean, _spread = prop.rhythms(emitted)
    assert high[0, 1] == 0.0
    assert mean[1] / mean[0] == pytest.approx(2.05, rel=1e-9)


def test_a_relation_in_the_proportion_six_falls_to_nothing_within_a_cycle():
    read = prop.stair(6.1, 0.1, 1.0, SEED)
    assert prop.held_whole(read, 6) and read["joint"] == 1.0
    assert read["low"] == 0.0 and read["high"] > 0.9


@pytest.mark.parametrize("draw", [0, 1])
def test_a_tower_of_doublings_holds_its_rungs(draw):
    read = prop.tower((1, 2, 4), draw, 0.1, SEED)
    assert read["periods"][1] > 2.02 and read["periods"][2] > 4.04
    assert prop.off_rungs(read, (1, 2, 4)) < 1e-4
    assert read["sometimes"]["pieces"] == 1 and read["sometimes"]["most"] == 1
    assert read["refusals"] == 0


@pytest.mark.parametrize("draw", [0, 1])
def test_two_rhythms_with_no_proportion_are_joined_through_a_third(draw):
    read = prop.tower((2, 3, 6), draw, 0.1, SEED)
    high = np.asarray(read["high"])
    assert high[0, 1] == 0.0
    assert high[0, 2] > 0.9 and high[1, 2] > 0.7
    assert read["sometimes"]["pieces"] == 1 and read["sometimes"]["most"] == 2
    # The slowest unit holds three periods of the first, near two of the second.
    assert read["rhythms"][2] == pytest.approx(3.0, abs=1e-3)
    assert read["rhythms"][2] / read["rhythms"][1] == pytest.approx(2.0, abs=0.1)


def test_as_it_stands_the_exchange_brings_two_units_to_one_rhythm():
    for law in ("stands", "write"):
        read = prop.exchange(2.1, 0.1, law, SEED)
        assert read["proportion"] == pytest.approx(1.0, abs=1e-9)
        assert read["low"] == pytest.approx(1.0)


def test_counted_on_the_circle_of_the_pair_the_exchange_keeps_a_proportion():
    read = prop.exchange(2.1, 0.1, "counted", SEED)
    assert read["proportion"] == pytest.approx(2.0, abs=1e-3)
    assert read["low"] > 0.6
    slow, quick = np.asarray(read["rates"])
    # Each rate moves by one step within a cycle of the slower unit.
    assert quick / slow == pytest.approx([rates.RISE] * 2)
    assert prop.exchange(1.2, 0.1, "counted", SEED)["proportion"] == pytest.approx(1.0)


def test_the_counted_exchange_keeps_the_product_of_the_rates():
    system = prop.exchanged((1.0, 2.1), 0.1, "counted")
    state = start(2, SEED)
    for _ in range(600):
        _elapsed, _fired, state = system.event(state)
        assert float(np.prod(system.intrinsic)) == pytest.approx(1.0 / 2.1, rel=1e-12)
    assert system.emitted.tolist() == [600, 300]


@pytest.mark.parametrize("law", ["write", "counted"])
def test_at_the_proportion_one_the_exchange_is_the_exchange_as_it_stands(law):
    periods = (1.0, 1.1, 1.2)
    assert _same(
        prop.exchanged(periods, 0.1, "stands"),
        prop.exchanged(periods, 0.1, law),
        len(periods),
        400,
    )


def test_the_reading_of_proportions_needs_the_periods_and_the_pairs():
    support = prop.weighted(prop.nx.complete_graph(2), 0.0)
    options = prop._options((1.0, 2.0), 0.1, 1.0, prop.REACH)
    with pytest.raises(ValueError, match="rhythm"):
        prop.ProportionStageModel(support, **{**options, "rhythm": False})
    with pytest.raises(ValueError, match="pairs"):
        prop.ProportionExchangeModel(
            support, reading="relations", counted=True, **options
        )


def test_the_declared_reading_has_its_cases():
    tasks = prop.tasks()
    assert len(tasks) == 5160
    assert Counter(task[0] for task in tasks) == {
        "stair": 4008,
        "tower": 480,
        "medium": 72,
        "exchange": 600,
    }
    assert {task[4] for task in tasks if task[0] == "stair"} == {5, 6}
    assert {task[2] for task in tasks if task[0] == "tower"} == set(range(10, 20))
    assert prop.ordered(tasks)[0][:2] == ["medium", 48]


def test_the_reading_counts_the_declared_regularities():
    held = {"steady": 0.0, "uneven": 0.01, "high": 0.9, "joint": 1.0, "refusals": 0}
    shape = {"pieces": 1, "largest": 3, "most": 1, "mean": 1.0, "within": [1.0]}
    tower = {"steady": 0.0, "sometimes": shape, "always": shape, "refusals": 0}
    joined = [[0.0, 0.0, 0.9], [0.0, 0.0, 0.8], [0.9, 0.8, 0.0]]

    def medium(steps):
        return {
            "rhythms": 3,
            "held": {**shape, "most": steps},
            "resonant": shape,
            "proportions": {"1": 4},
            "silent": 0,
            "refusals": 0,
        }

    kind = ["spread", 8.0]
    results = [
        (["stair", 2.05, 0.1, 1.0, 5], {**held, "proportion": 2.0, "low": 0.5}),
        (["stair", 4.05, 0.1, 1.0, 5], {**held, "proportion": 4.0, "low": 0.0}),
        (["stair", 3.05, 0.1, 1.0, 5], {**held, "proportion": 3.05, "low": 0.0}),
        (["stair", 2.05, 0.3, 1.0, 5], {**held, "proportion": 2.3, "low": 0.0}),
        (
            ["tower", [1, 2, 4], 10, 0.1, 5, "supplied"],
            {**tower, "rhythms": [1.0, 2.0, 4.001], "high": joined},
        ),
        (
            ["tower", [2, 3, 6], 10, 0.1, 5, "supplied"],
            {**tower, "rhythms": [1.0, 1.53, 3.0], "high": joined},
        ),
        (["medium", 12, kind, 0.1, "proportion", 5], medium(3)),
        (["medium", 48, kind, 0.1, "proportion", 5], medium(4)),
        (["medium", 12, kind, 0.1, "present", 5], medium(1)),
        (["medium", 48, kind, 0.1, "present", 5], medium(3)),
        (["exchange", 2.1, 0.1, "stands", 5], {"proportion": 1.0, "low": 1.0}),
        (["exchange", 2.1, 0.1, "counted", 5], {"proportion": 2.004, "low": 0.5}),
        (["exchange", 2.9, 0.1, "counted", 5], {"proportion": 2.5, "low": 0.0}),
        (["exchange", 3.3, 0.1, "counted", 5], {"error": "broken"}),
    ]
    found = prop.regularities(results)
    assert (found["cases"], found["broken"]) == (14, 1)
    verdicts = [found[name] for name in found if name[:1] == "P"]
    assert verdicts == [
        [2, 3, False],
        [1, 2, False],
        [1, 1, True],
        [1, 1, True],
        [1, 2, False],
        [1, 1, True],
        [1, 2, False],
    ]
    assert found["media"]["proportion, 48 units"]["the most steps in either graph"] == 4
    assert found["exchange of two units"]["counted, full 0.1"] == {
        "end in a proportion of two or more": 1,
        "end in no whole proportion": 1,
        "end in the proportion 2": 1,
        "proportion 2: a relation throughout": 1,
        "runs": 2,
    }


@pytest.mark.slow
def test_a_medium_in_which_every_pair_can_relate_is_joined_within_a_few_steps():
    kind = ("rungs", (1.0, 2.0, 4.0), 0.05)
    reading = prop.medium(12, kind, 0.1, "proportion", SEED)
    present = prop.medium(12, kind, 0.1, "present", SEED)
    # As it stands the write leaves one piece of one step for each rung.
    assert (present["held"]["pieces"], present["held"]["most"]) == (3, 1)
    # The reading of proportions joins them in one piece, two steps across.
    assert (reading["held"]["pieces"], reading["held"]["most"]) == (1, 2)
    assert reading["held"]["most"] <= prop.bound(rhythms=reading["rhythms"])


@pytest.mark.slow
def test_a_tower_of_four_rungs_holds_them():
    read = prop.tower((1, 2, 4, 8), 0, 0.1, SEED)
    assert prop.off_rungs(read, (1, 2, 4, 8)) < 1e-3
    assert read["sometimes"]["most"] == 1
    assert np.asarray(read["high"])[0, 3] > 0.9
