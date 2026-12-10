"""An event that holds close units together in the floor rule set.

Below a mix of one a receiver never takes the emitted form, so the set holds
emissions apart. Here a receiver whose angle lies within a quarter turn of
its emitter takes that form. The angle of a unit is the share of its free
fall from the raised form to the floor that its form has covered, so a unit
that just rose stands at angle zero. The quarter turn is the registered
bound of U3.

The statements on a pair are derived and the exact model checks them. The
supports are finite observations at the stated parameters and starts.
"""

import math

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_conductance_model as law
from tests.operators import _floor_emission_model as model
from tnfr.constants.canonical import DELTA_PHI_MAX, EN_MIX_FACTOR

QUARTER = DELTA_PHI_MAX / (2.0 * math.pi)
RATIOS = (0.2, 0.35, 0.5, 0.65, 0.8)
SHARES = (0.1, 0.5, 0.9)


def _pair(coupling, ratio=model.RATIO, mix=0.0, slower=0.0):
    """A pair with the window; unit 1 is slower by the share ``slower``."""
    return model.FloorEmissionModel(
        nx.path_graph(2),
        coupling,
        mix=mix,
        ratio=ratio,
        intrinsic=(1.0, 1.0 - slower),
        window=QUARTER,
    )


def _held(graph, share, **options):
    """Units on ``graph`` with the window, at a share of the admissible coupling."""
    degree = max(count for _node, count in graph.degree)
    options.setdefault("intrinsic", 1.0)
    return model.FloorEmissionModel(graph, share / degree, window=QUARTER, **options)


def _band(ratio):
    """Heights above the floor between which a receiver is outside the window."""
    span = model.BOOST / ratio
    floor = 1.0 - ratio
    return span * (floor ** (1.0 - QUARTER) - floor), span * (floor**QUARTER - floor)


def _form_at(system, angle):
    """Form of a unit at ``angle`` of its free fall."""
    return system.sink + (model.RAISED - system.sink) * math.exp(-angle * system.turn)


def _start(size, seed):
    spread = np.random.default_rng(seed).uniform(0.02, 0.98, size)
    return model.FLOOR + model.BOOST * spread


def _common_share(record, size):
    """Largest share of units reset equally often, within one, over the record.

    A unit is reset when it emits or takes an emitted form.
    """
    resets = np.zeros(size, dtype=int)
    for _clock, targets, taken in record:
        resets[list(targets + taken)] += 1
    return (
        max(
            int(((resets >= low) & (resets <= low + 1)).sum())
            for low in set(resets.tolist())
        )
        / size
    )


def _roles(record):
    """Emissions and takings of each unit over the recorded events."""
    emits, takes = {}, {}
    for _clock, targets, taken in record:
        for unit in targets:
            emits[unit] = emits.get(unit, 0) + 1
        for unit in taken:
            takes.setdefault(unit, []).append(targets)
    return emits, takes


@pytest.mark.parametrize("ratio", [0.2, 0.5, 0.8])
def test_the_window_is_a_band_of_heights_above_the_floor(ratio):
    pair = _pair(0.1, ratio)
    low, high = _band(ratio)
    assert 0.0 < low < high < model.BOOST
    for height, inside in (
        (0.5 * low, True),
        (low - 1e-9, True),
        (low + 1e-9, False),
        (0.5 * (low + high), False),
        (high - 1e-9, False),
        (high + 1e-9, True),
        (model.BOOST, True),
    ):
        assert pair.inside(model.FLOOR + height) is inside
    assert pair.angle(model.RAISED) == 0.0
    assert pair.angle(model.FLOOR) == pytest.approx(1.0, abs=1e-12)


def test_a_receiver_inside_the_window_takes_the_form_and_the_pair_stays_together():
    pair = _pair(0.3)
    low, _high = _band(model.RATIO)
    record, state = pair.follow((model.FLOOR, model.FLOOR + 0.5 * low), 8)
    assert record[0][1:] == ((0,), (1,))
    assert all(entry[1:] == ((0, 1), ()) for entry in record[1:])
    assert state[0] == pytest.approx(state[1], abs=1e-12)


@pytest.mark.parametrize("ratio", RATIOS)
@pytest.mark.parametrize("share", SHARES)
def test_alternation_survives_beside_emitting_together(share, ratio):
    """The receiver of the alternating state stands outside the window."""
    coupling = share * (1.0 - ratio) / ratio
    low, high = _band(ratio)
    rest = model.BOOST * (1.0 - law.alternation(coupling, ratio)[1])
    assert low < rest < high

    pair = _pair(coupling, ratio)
    record, _state = pair.follow((model.FLOOR, model.FLOOR + rest), 40)
    assert [targets for _clock, targets, _taken in record] == [(0,), (1,)] * 20
    assert not any(taken for _clock, _targets, taken in record)


def test_reception_at_a_strong_coupling_leaves_only_emitting_together():
    """With the registered mix the alternating receiver falls inside the window."""
    low, _high = _band(model.RATIO)
    free = model.FloorEmissionModel(
        nx.path_graph(2), 0.9, mix=EN_MIX_FACTOR, intrinsic=1.0
    )
    forms = free.trace((model.FLOOR, model.FLOOR + 0.2), 200)[-1][3]
    lead = abs(forms[0] - forms[1])
    assert model.BOOST - lead / (1.0 - EN_MIX_FACTOR) < low

    pair = _pair(0.9, mix=EN_MIX_FACTOR)
    for angle in (np.arange(12) + 0.5) / 12:
        record, _state = pair.follow((model.FLOOR, _form_at(pair, angle)), 200)
        assert record[-1][1:] == ((0, 1), ())


def test_more_than_half_of_the_starts_of_a_pair_end_together():
    """Starts are the angle of one unit when the other first emits."""
    pair = _pair(0.5)
    together = 0
    for angle in (np.arange(40) + 0.5) / 40:
        record, _state = pair.follow((model.FLOOR, _form_at(pair, angle)), 60)
        first = next((place for place, entry in enumerate(record) if entry[2]), None)
        if min(angle, 1.0 - angle) < QUARTER:
            assert first == 0
        together += first is not None
    assert together / 40 == pytest.approx(0.65, abs=0.05)


@pytest.mark.parametrize(
    "coupling, held, lost",
    [(1e-6, 0.249, 0.251), (0.1, 0.26, 0.27), (0.5, 0.31, 0.33), (0.9, 0.37, 0.39)],
)
def test_a_slower_unit_follows_up_to_a_quarter_and_further_with_coupling(
    coupling, held, lost
):
    """From a joint start the faster unit emits and the slower takes its form."""
    pair = _pair(coupling, slower=held)
    record, _state = pair.follow((model.RAISED, model.RAISED), 12)
    assert all(entry[1:] == ((0,), (1,)) for entry in record)
    spans = np.diff([clock for clock, _targets, _taken in record])
    assert spans == pytest.approx(spans[0], abs=1e-9)
    if coupling < 1e-3:
        assert spans[0] == pytest.approx(math.log(1.0 / (1.0 - model.RATIO)), abs=1e-4)

    pair = _pair(coupling, slower=lost)
    record, _state = pair.follow((model.RAISED, model.RAISED), 1)
    assert record[0][1:] == ((0,), ())


@pytest.mark.parametrize("coupling, slower", [(0.1, 0.03), (0.5, 0.1)])
def test_unequal_units_end_held_from_every_start(coupling, slower):
    """Beyond the range in which alternation locks, no start stays apart."""
    pair = _pair(coupling, slower=slower)
    for angle in (np.arange(12) + 0.5) / 12:
        record, _state = pair.follow((model.FLOOR, _form_at(pair, angle)), 300)
        assert all(entry[1:] == ((0,), (1,)) for entry in record[-20:])


@pytest.mark.parametrize("apart", [0.05, 0.2, 0.24, 0.26, 0.5, 0.74, 0.76, 0.95])
def test_free_units_within_a_quarter_turn_are_held_at_their_next_emission(apart):
    """Without flow between two units the difference of their angles is kept."""
    pair = _pair(0.0)
    for angle in (0.1, 0.4, 0.7):
        other = (angle + apart) % 1.0
        start = (_form_at(pair, angle), _form_at(pair, other))
        record, _state = pair.follow(start, 1)
        assert bool(record[0][2]) == (min(apart, 1.0 - apart) <= QUARTER)


@pytest.mark.parametrize("size", [3, 4, 5, 6])
def test_a_complete_support_settles_into_one_or_two_groups(size):
    graph = nx.complete_graph(size)
    for seed in range(4):
        system = _held(graph, 0.8)
        record, state = system.follow(_start(size, seed), 120 * size)
        tail = record[-4 * size :]
        assert not any(taken for _clock, _targets, taken in tail)
        groups = {targets for _clock, targets, _taken in tail}
        assert sorted(unit for group in groups for unit in group) == list(range(size))
        assert len(groups) <= 2
        for group in groups:
            assert np.ptp(state[list(group)]) <= 1e-12


def test_three_groups_fit_at_a_weak_coupling_and_four_do_not():
    """Equally spaced starts: thirds stay apart and quarters merge in pairs."""
    three = _held(nx.complete_graph(3), 0.3)
    record, _state = three.follow([_form_at(three, unit / 3) for unit in range(3)], 90)
    assert not any(taken for _clock, _targets, taken in record)
    assert {targets for _clock, targets, _taken in record} == {(0,), (1,), (2,)}

    four = _held(nx.complete_graph(4), 0.3)
    record, _state = four.follow([_form_at(four, unit / 4) for unit in range(4)], 120)
    assert {targets for _clock, targets, _taken in record[-8:]} == {(0, 1), (2, 3)}


def test_a_complete_support_of_unequal_units_shares_the_rhythm_of_its_fastest():
    """Rates spread by five percent: no common rhythm without the window."""
    rates = 1.0 + 0.05 * np.random.default_rng(72).uniform(-1.0, 1.0, 8)
    graph = nx.complete_graph(8)

    free = model.FloorEmissionModel(graph, 0.8 / 7, intrinsic=rates)
    emits, _takes = _roles(
        [entry + ((),) for entry in free.run(_start(8, 80), 1200)[0][-320:]]
    )
    assert max(emits.values()) - min(emits.values()) >= 3

    for seed, leaders in ((80, {0}), (81, {0, 4})):
        system = _held(graph, 0.8, intrinsic=rates)
        record, _state = system.follow(_start(8, seed), 1200)
        emits, takes = _roles(record[-60:])
        assert set(emits) == leaders
        assert max(emits.values()) - min(emits.values()) <= 1
        assert set(takes) == set(range(8)) - leaders
        for unit, sources in takes.items():
            assert len(set(sources)) == 1
            (leader,) = sources[0]
            assert len(sources) == emits[leader]
            assert rates[leader] > rates[unit]


def test_a_ring_of_six_with_reception_settles_into_three_held_pairs():
    """Three alternate units emit and each holds one neighbor."""
    ring = nx.cycle_graph(6)
    for seed in range(3):
        system = _held(ring, 0.8, mix=EN_MIX_FACTOR)
        record, _state = system.follow(_start(6, seed), 1200)
        emits, takes = _roles(record[-30:])
        assert set(emits) in ({0, 2, 4}, {1, 3, 5})
        assert set(emits.values()) == {10}
        assert set(takes) == set(range(6)) - set(emits)
        for unit, sources in takes.items():
            assert len(set(sources)) == 1 and len(sources) == 10
            assert ring.has_edge(unit, sources[0][0])


@pytest.mark.parametrize("drop, events", [(0.1, 1), (0.4, 1), (0.9, 2), (0.5, 3)])
def test_a_group_of_four_takes_a_kicked_unit_back(drop, events):
    """One unit of a group at the raised form is lowered by a share of the boost."""
    system = _held(nx.complete_graph(4), 0.6)
    state = np.full(4, model.RAISED)
    state[2] -= drop * model.BOOST
    record, final = system.follow(state, events + 3)
    assert all(targets != (0, 1, 2, 3) for _clock, targets, _taken in record[:events])
    assert all(entry[1:] == ((0, 1, 2, 3), ()) for entry in record[events:])
    assert np.ptp(final) <= 1e-12


def test_the_conductance_law_starves_the_relation_of_a_held_pair():
    """Equal forms carry no difference, so the conductance only decays."""
    support = law.ring(2)
    numeric = law.ConductanceModel(
        support, rate=0.2, gain=0.8, row="sum", window=QUARTER
    )
    record, _forms, held = numeric.run(np.array((0.35, 0.33)), 0.1 * support, 40.0)
    assert len(numeric.taken) == 1 and numeric.taken[0][1] == (0,)
    first = numeric.taken[0][0]
    assert all(units == (0, 1) for clock, units in record if clock > first)
    assert held[0, 1] == pytest.approx(0.1 * math.exp(-0.2 * 40.0), rel=0.05)


@pytest.mark.parametrize("slower", [0.05, 0.15])
def test_a_held_pair_of_unequal_units_keeps_a_weak_relation(slower):
    """The conductance rests at the gain times the mean form difference."""
    support = law.ring(2)
    numeric = law.ConductanceModel(
        support,
        rate=0.2,
        gain=0.8,
        row="sum",
        window=QUARTER,
        intrinsic=(1.0, 1.0 - slower),
    )
    record, _forms, held = numeric.run(np.array((0.35, 0.33)), 0.1 * support, 120.0)
    tail = [units for clock, units in record if clock > 105.0]
    assert set(tail) == {(0,)}
    assert [units for clock, units in numeric.taken if clock > 105.0] == [(1,)] * len(
        tail
    )

    turn = math.log(1.0 / (1.0 - model.RATIO))
    span = model.RAISED - model.SINK
    floor = 1.0 - model.RATIO
    mean = (
        span / turn * ((1.0 - floor ** (1.0 - slower)) / (1.0 - slower) - model.RATIO)
    )
    assert held[0, 1] == pytest.approx(0.8 * mean, rel=0.01)


@pytest.mark.slow
def test_on_a_ring_of_unequal_units_reception_shares_a_rhythm_and_the_window_removes_it():
    """Thirty units with rates spread by five percent, one draw and one start."""
    ring = nx.cycle_graph(30)
    rates = 1.0 + 0.05 * np.random.default_rng(70).uniform(-1.0, 1.0, 30)
    shares = {}
    for mix, window in ((0.0, None), (EN_MIX_FACTOR, None), (EN_MIX_FACTOR, QUARTER)):
        system = model.FloorEmissionModel(
            ring, 0.4, mix=mix, intrinsic=rates, window=window
        )
        record, _state = system.follow(_start(30, 71), 12000)
        shares[mix, window] = _common_share(record[-3000:], 30)

    assert shares[0.0, None] <= 0.5
    assert shares[EN_MIX_FACTOR, None] == 1.0
    assert shares[EN_MIX_FACTOR, QUARTER] <= 0.3


@pytest.mark.slow
def test_the_window_removes_the_common_rhythm_of_a_random_regular_support():
    """Twenty equal units with three relations each share a rhythm without it."""
    graph = nx.random_regular_graph(3, 20, seed=5)
    shares = {}
    for window in (None, QUARTER):
        system = model.FloorEmissionModel(graph, 0.8 / 3, intrinsic=1.0, window=window)
        record, _state = system.follow(_start(20, 0), 8000)
        shares[window] = _common_share(record[-2000:], 20)

    assert shares[None] == 1.0
    assert shares[QUARTER] <= 0.3
