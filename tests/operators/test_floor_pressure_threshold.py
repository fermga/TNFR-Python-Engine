"""Emission opened by a floor on pressure, a variant of the floor rule set.

The floor of the set reads the form of a unit. Here it reads the pressure
of the unit instead: a unit emits when its outflow, the rate of its fall
over its intrinsic rate, falls to the value it has at the floor of a unit
alone. Without relations the two rules are one. With relations the
emission of a unit lowers the outflow of its relations, so an emission
opens those that are close. Everything runs on the exact model.

The window and the contraction are proved in the chapter. The outcomes on
supports are finite observations at the stated starts.
"""

import math

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_emission_model as model
from tests.operators._floor_pressure_model import OccurrenceModel, PressureFloorModel

SPAN = model.RAISED - model.SINK
HEIGHT = model.FLOOR - model.SINK
PERIOD = math.log(SPAN / HEIGHT)


def _weighted(support, coupling):
    weighted = support.copy()
    nx.set_edge_attributes(weighted, coupling, "weight")
    return weighted


def _pair(coupling, **options):
    return PressureFloorModel(_weighted(nx.path_graph(2), coupling), **options)


def _random_start(size, seed):
    spread = np.random.default_rng(seed).uniform(0.02, 0.98, size)
    return model.FLOOR + model.BOOST * spread


def _tail(system, start, events, last=8):
    record, state = system.run(start, events)
    spans = np.diff([clock for clock, _targets in record[-last:]])
    return [targets for _clock, targets in record[-last:]], spans, state


def test_the_outflow_of_a_unit_is_its_rate_of_fall_over_its_intrinsic_rate():
    draw = np.random.default_rng(6)
    support = nx.gnp_random_graph(7, 0.6, seed=4)
    for left, right in support.edges:
        support[left][right]["weight"] = float(draw.uniform(0.05, 0.3))
    sinks, rates = draw.uniform(0.5, 1.5, 7), draw.uniform(0.6, 1.4, 7)
    system = PressureFloorModel(support, sinks=sinks, intrinsic=rates)
    forms = _random_start(7, 2)
    assert system.slope(forms) == pytest.approx(-rates * system.outflow(forms))


def test_without_relations_the_floor_on_pressure_is_the_floor_on_form():
    alone = PressureFloorModel(nx.empty_graph(1))
    record, state = alone.run([model.RAISED], 3)
    assert record[0][0] == pytest.approx(PERIOD, abs=1e-9)
    assert state[0] == pytest.approx(model.RAISED, abs=1e-9)


@pytest.mark.parametrize("coupling", [0.1, 0.5, 0.9])
def test_an_emission_opens_a_relation_inside_a_derived_window(coupling):
    """The other unit emits at once when it stands within `q X / (1 + 2 q)`."""
    window = coupling * model.BOOST / (1.0 + 2.0 * coupling)
    for share, both in ((0.98, True), (1.02, False)):
        apart = share * window
        mean = HEIGHT + (0.5 + coupling) * apart
        state = model.SINK + np.array([mean + 0.5 * apart, mean - 0.5 * apart])
        elapsed, targets, after = _pair(coupling).event(state)
        assert elapsed == 0.0
        assert targets == ((0, 1) if both else (1,))
        # A joint emission keeps the difference of the two forms.
        if both:
            assert after[0] - after[1] == pytest.approx(apart, abs=1e-12)


@pytest.mark.parametrize("coupling", [0.2, 0.5])
def test_inside_the_window_the_difference_contracts_every_cycle(coupling):
    """By `exp(-(1 + 2 q) a T)`, close to `(1 - rho)^(1 + 2 q)`."""
    pair = _pair(coupling)
    apart = 0.3 * coupling * model.BOOST / (1.0 + 2.0 * coupling)
    state = np.array([model.RAISED + apart, model.RAISED])
    before = apart
    for _ in range(4):
        elapsed, targets, state = pair.event(state)
        assert targets == (0, 1)
        after = float(state[0] - state[1])
        assert after / before == pytest.approx(
            math.exp(-(1.0 + 2.0 * coupling) * elapsed), rel=1e-9
        )
        assert after / before == pytest.approx(
            (1.0 - model.RATIO) ** (1.0 + 2.0 * coupling), rel=0.05
        )
        before = after


@pytest.mark.parametrize("coupling", [0.1, 0.3, 0.5, 0.9])
def test_a_pair_ends_emitting_together_from_every_start_tried(coupling):
    for lead in (0.02, 0.2, 0.5, 0.8):
        start = (model.FLOOR + lead * model.BOOST, model.RAISED)
        targets, spans, state = _tail(_pair(coupling), start, 300)
        assert all(emitted == (0, 1) for emitted in targets)
        assert spans == pytest.approx([PERIOD] * len(spans), abs=1e-9)
        assert abs(state[0] - state[1]) < 1e-9
    # Under the floor on form the same pair alternates.
    plain = model.FloorEmissionModel(nx.path_graph(2), coupling, intrinsic=1.0)
    record, _state = plain.run((model.FLOOR + 0.02 * model.BOOST, model.RAISED), 300)
    assert all(len(emitted) == 1 for _clock, emitted in record[-8:])


@pytest.mark.parametrize(
    "support, coupling",
    [
        (nx.path_graph(4), 0.3),
        (nx.cycle_graph(6), 0.3),
        (nx.star_graph(4), 0.2),
        (nx.complete_graph(5), 0.15),
        (nx.cycle_graph(12), 0.3),
        (nx.random_labeled_tree(20, seed=3), 0.3),
        (nx.random_regular_graph(3, 20, seed=5), 0.25),
    ],
)
def test_supports_of_equal_units_end_in_one_common_emission(support, coupling):
    """Regular, complete and irregular supports, three starts each."""
    size = len(support)
    system = PressureFloorModel(_weighted(support, coupling))
    for seed in range(3):
        targets, spans, state = _tail(system, _random_start(size, seed), 60 * size)
        assert all(len(emitted) == size for emitted in targets)
        assert spans == pytest.approx([PERIOD] * len(spans), abs=1e-8)
        assert float(np.ptp(state)) < 1e-8


def test_unequal_units_follow_their_fastest_unit_inside_a_tolerance():
    ring = _weighted(nx.cycle_graph(12), 0.3)
    rates = 1.0 + 0.1 * np.random.default_rng(70).uniform(-1.0, 1.0, 12)
    system = PressureFloorModel(ring, intrinsic=rates)
    targets, spans, _state = _tail(system, _random_start(12, 0), 1500)
    assert all(len(emitted) == 12 for emitted in targets)
    assert spans.mean() == pytest.approx(PERIOD / rates.max(), rel=0.01)

    wide = 1.0 + 0.3 * np.random.default_rng(70).uniform(-1.0, 1.0, 12)
    system = PressureFloorModel(ring, intrinsic=wide)
    targets, _spans, _state = _tail(system, _random_start(12, 0), 1500, last=40)
    assert max(len(emitted) for emitted in targets) < 12

    for slower, held in ((0.1, True), (0.2, False)):
        pair = _pair(0.3, intrinsic=(1.0, 1.0 - slower))
        targets, _spans, _state = _tail(pair, _random_start(2, 0), 600, last=40)
        assert all(emitted == (0, 1) for emitted in targets) == held


def _alternating(coupling, share, ratio=model.RATIO):
    """Half period, difference and firing-map slope of the alternating state.

    Forms are measured from the sink in units of the raised height. The
    lower unit emits when the difference of the two forms is ``apart``, and
    the slope is that of the map from one such difference to the next.
    """
    boost, height = ratio, 1.0 - ratio
    power, weight = 1.0 + 2.0 * coupling, 0.5 + share * coupling

    def state(span):
        fall = math.exp(-span)
        apart = boost * fall**power / (1.0 + fall**power)
        return fall, apart

    early, late = 1e-9, 50.0
    for _ in range(200):
        span = 0.5 * (early + late)
        fall, apart = state(span)
        level = height + weight * apart
        if (level + boost / 2.0) * fall > level:
            early = span
        else:
            late = span
    fall, apart = state(early)
    level = height + weight * apart
    slope = -(1.0 / (boost - apart) + power * weight / (level + boost / 2.0)) / (
        1.0 / apart - power * weight / level
    )
    return early, apart, slope


def _critical_share(coupling, ratio=model.RATIO):
    """Share of the relations at which the alternating state stops attracting."""
    early, late = 0.0, 1.0
    for _ in range(100):
        share = 0.5 * (early + late)
        if abs(_alternating(coupling, share, ratio)[2]) < 1.0:
            early = share
        else:
            late = share
    return late


def _at_the_alternation(coupling, share, shift=0.0):
    """Forms of a pair whose lower unit is at its level, `shift` off the state."""
    _span, apart, _slope = _alternating(coupling, share)
    apart = apart * SPAN + shift
    mean = HEIGHT + (0.5 + share * coupling) * apart
    return model.SINK + np.array([mean + 0.5 * apart, mean - 0.5 * apart])


@pytest.mark.parametrize("share", [0.25, 0.5, 1.0])
def test_the_window_grows_with_the_share_of_the_relations(share):
    coupling = 0.5
    window = share * coupling * model.BOOST / (1.0 + 2.0 * share * coupling)
    for part, both in ((0.98, True), (1.02, False)):
        apart = part * window
        mean = HEIGHT + (0.5 + share * coupling) * apart
        state = model.SINK + np.array([mean + 0.5 * apart, mean - 0.5 * apart])
        _elapsed, targets, _after = _pair(coupling, share=share).event(state)
        assert targets == ((0, 1) if both else (1,))


@pytest.mark.parametrize("coupling, share", [(0.3, 0.0), (0.5, 0.02), (0.9, 0.2)])
def test_the_slope_of_the_firing_map_at_the_alternating_state(coupling, share):
    """The derived slope against a difference quotient of the exact model."""
    pair = _pair(coupling, share=share)
    span, apart, slope = _alternating(coupling, share)

    def following(shift):
        _elapsed, first, state = pair.event(_at_the_alternation(coupling, share, shift))
        elapsed, second, state = pair.event(state)
        assert (first, second) == ((1,), (0,))
        # The difference when the second unit emitted, before its rise.
        return elapsed, float(state[1] - state[0] + model.BOOST)

    elapsed, returned = following(0.0)
    assert elapsed == pytest.approx(span, rel=1e-9)
    assert returned == pytest.approx(apart * SPAN, rel=1e-9)
    step = 1e-6
    quotient = (following(step)[1] - following(-step)[1]) / (2.0 * step)
    assert quotient == pytest.approx(slope, rel=1e-5)


def test_under_the_floor_on_form_the_slope_is_that_of_the_earlier_runs():
    """Its square is the slope of the return map recorded for the set."""
    for coupling, recorded in ((0.5, 0.916), (0.9, 0.757)):
        assert _alternating(coupling, 0.0)[2] ** 2 == pytest.approx(recorded, abs=5e-4)


def test_the_alternation_stops_attracting_at_a_small_share_of_the_relations():
    shares = [_critical_share(coupling) for coupling in (0.1, 0.3, 0.5, 0.9)]
    assert shares == pytest.approx([0.04423, 0.05360, 0.06348, 0.08501], abs=2e-5)
    # At a weak coupling the critical share depends on the sink ratio alone.
    for ratio in (0.2, 0.5, 0.8):
        turn = math.log(1.0 / (1.0 - ratio))
        derived = turn * (1.0 / ratio - 0.5) - 1.0
        assert _critical_share(0.001, ratio) == pytest.approx(derived, rel=5e-3)

    coupling = 0.5
    critical = _critical_share(coupling)
    start = _at_the_alternation(coupling, 0.8 * critical, 1e-4)
    below = _pair(coupling, share=0.8 * critical)
    record, _state = below.run(start, 2000)
    assert all(len(emitted) == 1 for _clock, emitted in record[-8:])
    above = _pair(coupling, share=1.25 * critical)
    start = _at_the_alternation(coupling, 1.25 * critical, 1e-4)
    record, _state = above.run(start, 6000)
    assert all(emitted == (0, 1) for _clock, emitted in record[-8:])


def test_a_write_of_pressure_is_a_move_toward_the_local_equilibrium():
    """With its neighbors held, a factor on the pressure of a unit moves its form."""
    draw = np.random.default_rng(11)
    support = nx.gnp_random_graph(6, 0.7, seed=8)
    for left, right in support.edges:
        support[left][right]["weight"] = float(draw.uniform(0.05, 0.3))
    sinks = draw.uniform(0.5, 1.5, 6)
    system = PressureFloorModel(support, sinks=sinks)
    forms = _random_start(6, 5)
    total = sinks + system.between.sum(axis=1)
    rest = (sinks * system.sink + system.between @ forms) / total
    for unit, factor in ((2, 0.7), (4, 1.3)):
        moved = forms.copy()
        moved[unit] = rest[unit] + factor * (forms[unit] - rest[unit])
        assert system.outflow(moved)[unit] == pytest.approx(
            factor * system.outflow(forms)[unit], rel=1e-12
        )
    # Without relations it is a move of the angle by `ln(1/factor)` over the turn.
    alone = PressureFloorModel(nx.empty_graph(1))
    form, factor = model.FLOOR + 0.6 * model.BOOST, 0.7
    moved = model.SINK + factor * (form - model.SINK)
    turned = math.log((form - model.SINK) / (moved - model.SINK)) / alone.turn
    assert turned == pytest.approx(math.log(1.0 / factor) / PERIOD, rel=1e-12)


def _unequal_pair(coupling, slower):
    return _pair(coupling, intrinsic=(1.0, 1.0 - slower))


def _locked_difference(coupling, slower):
    """Difference of a pair at its joint emissions, from the linear flow alone.

    Heights above the sink, rates one and ``1 - slower``. After a joint
    emission with the difference ``apart`` the two units fall until the
    outflow of the faster one is at its level, and the difference found
    there is the next one. Returns the fixed point of that map.
    """
    slow = 1.0 - slower
    matrix = -np.array(
        [[1.0 + coupling, -coupling], [-slow * coupling, slow * (1.0 + coupling)]]
    )
    values, vectors = np.linalg.eig(matrix)
    inverse = np.linalg.inv(vectors)

    def following(apart):
        fast = HEIGHT + coupling * apart + model.BOOST
        modes = inverse @ np.array([fast, fast + apart])
        early, late = 0.0, 8.0
        for _ in range(48):
            middle = 0.5 * (early + late)
            low, high = (vectors @ (np.exp(values * middle) * modes)).real
            if low + coupling * (low - high) > HEIGHT:
                early = middle
            else:
                late = middle
        low, high = (vectors @ (np.exp(values * late) * modes)).real
        return high - low

    apart = 0.01
    for _ in range(80):
        apart = following(apart)
    return apart


@pytest.mark.parametrize("coupling, tolerance", [(0.3, 0.180), (0.5, 0.270)])
def test_a_slower_unit_follows_up_to_a_derived_slowdown(coupling, tolerance):
    """The difference at joint emissions has to fit the window of an emission."""
    window = coupling * model.BOOST / (1.0 + 2.0 * coupling)
    early, late = 0.0, 0.9
    for _ in range(26):
        slower = 0.5 * (early + late)
        if _locked_difference(coupling, slower) <= window:
            early = slower
        else:
            late = slower
    assert early == pytest.approx(tolerance, abs=1e-3)
    # A closed estimate: the window over the growth of a cycle that is left.
    kept = 1.0 - (1.0 - model.RATIO) ** (1.0 + 2.0 * coupling)
    estimate = window * kept / (HEIGHT * PERIOD)
    assert estimate == pytest.approx(early, rel=0.02)

    start = (model.RAISED, model.RAISED)
    for slower, held in ((0.97 * early, True), (1.03 * early, False)):
        record, _state = _unequal_pair(coupling, slower).run(start, 600)
        assert all(emitted == (0, 1) for _clock, emitted in record[-40:]) == held


def test_beyond_that_slowdown_a_pair_locks_at_a_ratio_of_whole_numbers():
    """One emission of the slower unit for two of the faster, always a joint one."""
    record, _state = _unequal_pair(0.3, 0.5).run((model.RAISED, model.RAISED), 1500)
    tail = record[-600:]
    fast = sum(0 in emitted for _clock, emitted in tail)
    slow = sum(1 in emitted for _clock, emitted in tail)
    joint = sum(len(emitted) == 2 for _clock, emitted in tail)
    assert (fast, slow, joint) == (600, 300, 300)
    # Six emissions of the slower unit for seven of the faster at a slowdown of 0.2.
    record, _state = _unequal_pair(0.3, 0.2).run((model.RAISED, model.RAISED), 1500)
    tail = record[-700:]
    fast = sum(0 in emitted for _clock, emitted in tail)
    slow = sum(1 in emitted for _clock, emitted in tail)
    assert slow / fast == pytest.approx(6.0 / 7.0, abs=3e-3)


def _frequencies(support, coupling, rates, events=4000, tail=1600):
    system = PressureFloorModel(_weighted(support, coupling), intrinsic=rates)
    record, _state = system.run(_random_start(len(support), 0), events)
    last = record[-tail:]
    counts = np.zeros(len(support))
    for _clock, emitted in last[1:]:
        counts[list(emitted)] += 1.0
    sizes = {len(emitted) for _clock, emitted in last}
    return counts / (last[-1][0] - last[0][0]) * PERIOD, sizes


def test_unequal_units_form_domains_that_lock_at_whole_ratios():
    """Six fast and six slow units on a ring: two domains, two emissions to one."""
    rates = np.array([1.0] * 6 + [0.55] * 6)
    rhythm, sizes = _frequencies(nx.cycle_graph(12), 0.3, rates)
    assert sizes == {6, 12}
    assert rhythm[:6] == pytest.approx([rhythm[0]] * 6, rel=1e-3)
    assert rhythm[6:] == pytest.approx([rhythm[6]] * 6, rel=1e-3)
    assert rhythm[0] / rhythm[6] == pytest.approx(2.0, rel=2e-3)
    # Each domain is faster than its units alone: an emission only advances.
    assert rhythm[0] > 1.0 and rhythm[6] > 0.55

    # On a path whose rates step down, the domains keep the ratios 15:13:11:9:7.
    rhythm, _sizes = _frequencies(nx.path_graph(8), 0.3, np.linspace(1.0, 0.44, 8))
    domains = [(0, 1, 2), (3,), (4, 5), (6,), (7,)]
    for units, share in zip(domains, (15, 13, 11, 9, 7)):
        for unit in units:
            assert rhythm[unit] / rhythm[0] == pytest.approx(share / 15.0, abs=5e-3)


def test_dissonance_out_of_phase_shortens_the_way_to_a_joint_emission():
    """The condition of the founding document, with the registered factors."""
    keep = math.pi / (math.pi + 1.0)

    def first_joint(lead, **options):
        pair = OccurrenceModel(_weighted(nx.path_graph(2), 0.3), keep=keep, **options)
        state = np.array([model.FLOOR + lead * model.BOOST, model.RAISED])
        for index in range(600):
            _elapsed, emitted, state = pair.event(state)
            if len(emitted) == 2:
                return index, pair
        return None, pair

    leads = (0.05, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9)
    plain = [first_joint(lead, coherence=False, dissonance=False)[0] for lead in leads]
    apart = [first_joint(lead, coherence=False)[0] for lead in leads]
    close = [first_joint(lead, dissonance=False)[0] for lead in leads]
    assert plain == [1, 1, 1, 6, 2, 0, 0]
    assert apart == [1, 1, 1, 1, 2, 0, 0]
    # Coherence inside the gate advances a unit that has just emitted, away
    # from the emitter: the registered write lengthens the way.
    assert close == [35, 3, 1, 6, 12, 0, 0]
    index, pair = first_joint(0.45, coherence=False)
    assert pair.log[: index + 1] == [((0,), {1: "OZ"}), ((0, 1), {})]


def test_coherence_and_dissonance_of_a_unit_alone_cancel_in_any_order():
    """Reciprocal factors on its pressure are opposite moves of its angle."""
    keep = math.pi / (math.pi + 1.0)
    form = model.FLOOR + 0.6 * model.BOOST
    height = form - model.SINK
    for word in (
        (keep, 1.0 / keep),
        (1.0 / keep, keep),
        (keep, keep, 1 / keep, 1 / keep),
    ):
        moved = height
        for factor in word:
            moved *= factor
        assert moved == pytest.approx(height, rel=1e-12)
    assert math.log(1.0 / keep) / PERIOD == pytest.approx(0.3987, abs=1e-4)


def test_under_the_floor_on_pressure_the_exchange_of_capacity_stops_by_itself():
    """It moves capacity until the units emit together, and keeps their product."""
    rise = 1.0 + 1.0 / (4.0 * math.pi)
    for coupling, slower in ((0.3, 0.3), (0.3, 0.5), (0.1, 0.3)):
        pair = _pair(coupling, intrinsic=(1.0, 1.0 - slower), rise=rise)
        total = 1.0 + coupling
        steps, state, last = [], np.array([model.RAISED, model.RAISED]), None
        for index in range(400):
            _elapsed, emitted, state = pair.event(state)
            steps.append(pair.exchanged)
            last = emitted
        # The exchange ended within thirty events, at rates inside the tolerance.
        assert steps[30] == steps[-1] > 10 and last == (0, 1)
        fast, slow = pair.rate / total
        assert fast * slow == pytest.approx(1.0 - slower, rel=1e-12)
        assert 1.0 - slower < slow / fast < 1.0

    ring = _weighted(nx.cycle_graph(12), 0.3)
    rates = 1.0 + 0.3 * np.random.default_rng(70).uniform(-1.0, 1.0, 12)
    system = PressureFloorModel(ring, intrinsic=rates, rise=rise)
    record, _state = system.run(_random_start(12, 0), 6000)
    assert all(len(emitted) == 12 for _clock, emitted in record[-60:])
    reached = system.rate / 1.6
    assert reached.max() / reached.min() < 1.2 < 1.8 < rates.max() / rates.min()
    assert float(np.prod(reached)) == pytest.approx(float(np.prod(rates)), rel=1e-9)
