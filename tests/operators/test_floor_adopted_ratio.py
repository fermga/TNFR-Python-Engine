"""The floor rule set at its adopted sink ratio, ``1 - 1/e``.

The earlier tests of the set run at a supplied sink ratio of one half. The
chapter adopts the ratio at which a unit alone emits at its capacity,
counted in events per unit time. This module holds at that ratio the
closed forms that move with it, the observations under the floor on
pressure that were measured again there, and runs of the research law
against the exact model. The exact models run no engine code.

The propositions are proved in the chapter for any sink ratio. The
outcomes on supports are finite observations at the stated starts.
"""

import math
import warnings

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_conductance_model as law
from tests.operators import _floor_emission_model as model
from tests.operators._floor_cycle_model import CycleModel
from tests.operators._floor_pressure_assembly_model import PressureAssemblyModel
from tests.operators._floor_pressure_model import OccurrenceModel, PressureFloorModel
from tests.operators._floor_pressure_sweep import EVENTS_RATIO
from tnfr.constants.canonical import (
    COHERENCE_RETENTION,
    DELTA_PHI_MAX,
    VAL_SCALE_FACTOR,
)
from tnfr.research.floor_emission import prepare_floor_units, run_floor_emission

RATIO = EVENTS_RATIO
KEEP = COHERENCE_RETENTION
QUARTER = DELTA_PHI_MAX / (2.0 * math.pi)
SINK = model.RAISED - model.BOOST / RATIO
SPAN = model.RAISED - SINK
HEIGHT = model.FLOOR - SINK
WEAK, STRONG = 0.05, 0.3
TREE = nx.random_labeled_tree(20, seed=3)


def _weighted(support, coupling):
    weighted = support.copy()
    nx.set_edge_attributes(weighted, coupling, "weight")
    return weighted


def _pair(coupling, **options):
    return PressureFloorModel(
        _weighted(nx.path_graph(2), coupling), ratio=RATIO, **options
    )


def _start(size, seed):
    spread = np.random.default_rng(seed).uniform(0.02, 0.98, size)
    return model.FLOOR + model.BOOST * spread


def _at(angle):
    """Form of a unit at ``angle`` of its free fall, whose turn is one."""
    return SINK + SPAN * math.exp(-angle)


def _emitters(system, state, events):
    state, record = np.array(state, dtype=float), []
    for _ in range(events):
        _elapsed, targets, state = system.event(state)
        record.append(targets)
    return record


def _settled(record, size):
    """First event from which every event is one emission of all the units."""
    late = [place for place, targets in enumerate(record) if len(targets) < size]
    return late[-1] + 1 if late else 0


def _alternating(coupling, share, ratio):
    """Difference and firing-map slope of the alternating state of a pair.

    Heights are measured from the sink over the raised height. ``share`` is
    the weight of the relation in the floor, as in the family of floors.
    """
    boost, height = ratio, 1.0 - ratio
    power, weight = 1.0 + 2.0 * coupling, 0.5 + share * coupling

    def state(span):
        fall = math.exp(-span)
        return fall, boost * fall**power / (1.0 + fall**power)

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
    return apart, slope


def _critical_share(coupling, ratio):
    early, late = 0.0, 1.0
    for _ in range(100):
        share = 0.5 * (early + late)
        if abs(_alternating(coupling, share, ratio)[1]) < 1.0:
            early = share
        else:
            late = share
    return late


def test_the_fall_of_a_unit_alone_is_one_time_unit_and_its_levels_follow():
    """The floor stands at the boost over ``e - 1`` above the sink."""
    alone = PressureFloorModel(nx.empty_graph(1), ratio=RATIO)
    assert alone.sink == pytest.approx(SINK) and alone.turn == pytest.approx(1.0)
    assert HEIGHT == pytest.approx(model.BOOST / (math.e - 1.0))
    record, _state = alone.run([model.RAISED], 4)
    assert np.diff([0.0] + [clock for clock, _t in record]) == pytest.approx(1.0)
    # Under the floor on form a coupling is admissible below `1/(e - 1)`.
    bound = 1.0 / (math.e - 1.0)
    for coupling, admitted in ((0.99 * bound, True), (1.01 * bound, False)):
        plain = model.FloorEmissionModel(nx.path_graph(2), coupling, ratio=RATIO)
        assert plain.admissible is admitted

    # The two bands of the holding window, in boosts above the floor.
    held = model.FloorEmissionModel(nx.path_graph(2), 0.1, ratio=RATIO, window=QUARTER)
    low = (math.exp(-0.75) - math.exp(-1.0)) / RATIO
    high = (math.exp(-0.25) - math.exp(-1.0)) / RATIO
    assert (low, high) == pytest.approx((0.1653, 0.6501), abs=1e-4)
    for share, inside in (
        (0.99 * low, True),
        (1.01 * low, False),
        (0.99 * high, False),
        (1.01 * high, True),
    ):
        assert held.inside(model.FLOOR + share * model.BOOST) is inside


def test_the_window_of_a_pair_and_its_contraction_at_the_adopted_ratio():
    """The window does not read the ratio, and a cycle contracts by `e^-(1+2q)`."""
    for coupling in (0.1, 0.5):
        window = coupling * model.BOOST / (1.0 + 2.0 * coupling)
        for share, both in ((0.98, True), (1.02, False)):
            apart = share * window
            mean = HEIGHT + (0.5 + coupling) * apart
            state = SINK + np.array([mean + 0.5 * apart, mean - 0.5 * apart])
            elapsed, targets, _after = _pair(coupling).event(state)
            assert elapsed == 0.0 and targets == ((0, 1) if both else (1,))
        pair = _pair(coupling)
        state = np.array([model.RAISED + 0.3 * window, model.RAISED])
        before = 0.3 * window
        for _ in range(3):
            _elapsed, targets, state = pair.event(state)
            assert targets == (0, 1)
            after = float(state[0] - state[1])
            assert after / before == pytest.approx(
                math.exp(-(1.0 + 2.0 * coupling)), rel=0.05
            )
            before = after


def test_a_related_unit_emits_at_a_level_of_form_that_its_relations_move():
    """The weighted mean of the floor of a unit alone and of its relations."""
    draw = np.random.default_rng(9)
    support = nx.gnp_random_graph(7, 0.6, seed=4)
    for left, right in support.edges:
        support[left][right]["weight"] = float(draw.uniform(0.05, 0.3))
    sinks = draw.uniform(0.5, 1.5, 7)
    system = PressureFloorModel(support, sinks=sinks, ratio=RATIO)
    state = _start(7, 2)
    for _ in range(12):
        margin = system.margin(state)
        if margin.min() > 1e-9:
            # The first unit to reach its level, read before any rise.
            early, late = 0.0, 8.0
            for _step in range(80):
                middle = 0.5 * (early + late)
                if system.margin(system.flow(state, middle)).min() > 0.0:
                    early = middle
                else:
                    late = middle
            before = system.flow(state, late)
            unit = int(np.argmin(system.margin(before)))
            total = sinks[unit] + system.between[unit].sum()
            level = (sinks[unit] * model.FLOOR + system.between[unit] @ before) / total
            assert before[unit] == pytest.approx(level, abs=1e-9)
            # Above the floor of form exactly when its relations stand above it.
            assert (level > model.FLOOR) == bool(
                system.between[unit] @ (before - model.FLOOR) > 0.0
            )
        _elapsed, _targets, state = system.event(state)


@pytest.mark.parametrize("coupling", [0.1, 0.3, 0.9])
def test_a_pair_ends_emitting_together_from_every_start_tried(coupling):
    for lead in (0.02, 0.2, 0.5, 0.8):
        start = (model.FLOOR + lead * model.BOOST, model.RAISED)
        record, state = _pair(coupling).run(start, 300)
        assert all(emitted == (0, 1) for _clock, emitted in record[-8:])
        assert np.diff([clock for clock, _e in record[-8:]]) == pytest.approx(1.0)
        assert abs(state[0] - state[1]) < 1e-9


def test_a_pair_holds_a_wider_slowdown_and_locks_beyond_it():
    """At a coupling of 0.3 the tolerance is 0.250, against 0.180 at one half."""
    for slower, held in ((0.2, True), (0.24, True), (0.26, False)):
        record, _state = _pair(0.3, intrinsic=(1.0, 1.0 - slower)).run(
            _start(2, 0), 600
        )
        assert all(emitted == (0, 1) for _clock, emitted in record[-40:]) is held
    half = PressureFloorModel(_weighted(nx.path_graph(2), 0.3), intrinsic=(1.0, 0.8))
    record, _state = half.run(_start(2, 0), 600)
    assert not all(emitted == (0, 1) for _clock, emitted in record[-40:])

    # Beyond it: three emissions of the slower unit for four, and one for two.
    for slower, counts in ((0.3, (480, 360, 240)), (0.5, (600, 300, 300))):
        pair = _pair(0.3, intrinsic=(1.0, 1.0 - slower))
        record, _state = pair.run((model.RAISED, model.RAISED), 1500)
        tail = [emitted for _clock, emitted in record[-600:]]
        fast = sum(0 in emitted for emitted in tail)
        slow = sum(1 in emitted for emitted in tail)
        joint = sum(len(emitted) == 2 for emitted in tail)
        assert (fast, slow, joint) == counts


def _frequencies(support, coupling, rates, events=4000, tail=1600):
    system = PressureFloorModel(
        _weighted(support, coupling), intrinsic=rates, ratio=RATIO
    )
    record, _state = system.run(_start(len(support), 0), events)
    last = record[-tail:]
    counts = np.zeros(len(support))
    for _clock, emitted in last[1:]:
        counts[list(emitted)] += 1.0
    sizes = {len(emitted) for _clock, emitted in last}
    return counts / (last[-1][0] - last[0][0]), sizes


@pytest.mark.slow
def test_supports_of_unequal_units_at_the_adopted_ratio():
    """A ring follows its fastest unit, two rates lock, a stepping path does not."""
    ring = _weighted(nx.cycle_graph(12), 0.3)
    rates = 1.0 + 0.1 * np.random.default_rng(70).uniform(-1.0, 1.0, 12)
    record, _state = PressureFloorModel(ring, intrinsic=rates, ratio=RATIO).run(
        _start(12, 0), 1500
    )
    assert all(len(emitted) == 12 for _clock, emitted in record[-8:])
    spans = np.diff([clock for clock, _e in record[-8:]])
    assert spans.mean() == pytest.approx(1.0 / rates.max(), rel=0.01)
    wide = 1.0 + 0.3 * np.random.default_rng(70).uniform(-1.0, 1.0, 12)
    record, _state = PressureFloorModel(ring, intrinsic=wide, ratio=RATIO).run(
        _start(12, 0), 1500
    )
    assert max(len(emitted) for _clock, emitted in record[-40:]) < 12

    # Six fast and six slow units: two domains, two emissions to one.
    rhythm, sizes = _frequencies(
        nx.cycle_graph(12), 0.3, np.array([1.0] * 6 + [0.55] * 6)
    )
    assert sizes == {6, 12}
    assert rhythm[0] / rhythm[6] == pytest.approx(2.0, rel=2e-3)
    assert rhythm[0] > 1.0 and rhythm[6] > 0.55

    # A path whose rates step down: at one half its five domains keep the
    # ratios 15:13:11:9:7. Here the first four units share one rhythm, and
    # the rhythms of the other four stand at no such ratios.
    rhythm, _sizes = _frequencies(nx.path_graph(8), 0.3, np.linspace(1.0, 0.44, 8))
    assert rhythm / rhythm[0] == pytest.approx(
        [1.0, 1.0, 1.0, 1.0, 0.7905, 0.7016, 0.6047, 0.4977], abs=5e-3
    )


@pytest.mark.slow
def test_the_alternation_stops_attracting_at_a_larger_share():
    """The critical share of the family of floors, at both ratios."""
    couplings = (0.1, 0.3, 0.5, 0.9)
    recorded = [_critical_share(coupling, 0.5) for coupling in couplings]
    assert recorded == pytest.approx([0.04423, 0.05360, 0.06348, 0.08501], abs=2e-5)
    adopted = [_critical_share(coupling, RATIO) for coupling in couplings]
    assert adopted == pytest.approx([0.09233, 0.11457, 0.13910, 0.19661], abs=2e-5)
    # At a weak coupling it is `T (1/rho - 1/2) - 1`, with a turn of one.
    weak = 1.0 / RATIO - 1.5
    assert weak == pytest.approx(0.08198, abs=1e-5)
    assert _critical_share(0.001, RATIO) == pytest.approx(weak, rel=5e-3)

    coupling = 0.5
    critical = _critical_share(coupling, RATIO)

    def at_the_alternation(share, shift):
        apart = _alternating(coupling, share, RATIO)[0] * SPAN + shift
        mean = HEIGHT + (0.5 + share * coupling) * apart
        return SINK + np.array([mean + 0.5 * apart, mean - 0.5 * apart])

    below = _pair(coupling, share=0.8 * critical)
    record, _state = below.run(at_the_alternation(0.8 * critical, 1e-4), 2000)
    assert all(len(emitted) == 1 for _clock, emitted in record[-8:])
    above = _pair(coupling, share=1.25 * critical)
    record, _state = above.run(at_the_alternation(1.25 * critical, 1e-4), 6000)
    assert all(emitted == (0, 1) for _clock, emitted in record[-8:])


def test_the_rule_for_coherence_and_dissonance_does_not_shorten_the_way_here():
    """At one half a Dissonance outside the gate shortens it. Here it does not."""

    def first_joint(lead, ratio, **options):
        pair = OccurrenceModel(
            _weighted(nx.path_graph(2), 0.3), keep=KEEP, ratio=ratio, **options
        )
        state = np.array([model.FLOOR + lead * model.BOOST, model.RAISED])
        for index in range(600):
            _elapsed, emitted, state = pair.event(state)
            if len(emitted) == 2:
                return index
        return None

    leads = (0.05, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9)
    rows = {
        "plain": {"coherence": False, "dissonance": False},
        "apart": {"coherence": False},
        "close": {"dissonance": False},
    }
    found = {
        name: [first_joint(lead, RATIO, **options) for lead in leads]
        for name, options in rows.items()
    }
    assert found == {
        "plain": [1, 1, 1, 2, 0, 0, 0],
        "apart": [1, 1, 1, 8, 0, 0, 0],
        "close": [1, 1, 1, 2, 0, 0, 0],
    }
    # The recorded rows at one half, where the same rule shortens the way.
    assert [first_joint(lead, 0.5, coherence=False) for lead in leads] == [
        1,
        1,
        1,
        1,
        2,
        0,
        0,
    ]
    # A unit alone is moved by 0.276 of a turn, against 0.399 at one half.
    assert math.log(1.0 / KEEP) == pytest.approx(0.2764, abs=1e-4)


@pytest.mark.slow
def test_the_exchange_of_capacity_stops_after_fewer_steps():
    """The tolerance is wider, so less capacity has to move."""
    for coupling, slower, steps in ((0.3, 0.3, 3), (0.3, 0.5, 7), (0.1, 0.3, 18)):
        pair = _pair(coupling, intrinsic=(1.0, 1.0 - slower), rise=VAL_SCALE_FACTOR)
        state, counted, last = np.array([model.RAISED, model.RAISED]), [], None
        for _ in range(400):
            _elapsed, last, state = pair.event(state)
            counted.append(pair.exchanged)
        assert counted[30] == counted[-1] == steps and last == (0, 1)
        fast, slow = pair.rate / (1.0 + coupling)
        assert fast * slow == pytest.approx(1.0 - slower, rel=1e-12)
        assert 1.0 - slower < slow / fast < 1.0

    ring = _weighted(nx.cycle_graph(12), 0.3)
    rates = 1.0 + 0.3 * np.random.default_rng(70).uniform(-1.0, 1.0, 12)
    system = PressureFloorModel(
        ring, intrinsic=rates, rise=VAL_SCALE_FACTOR, ratio=RATIO
    )
    record, _state = system.run(_start(12, 0), 6000)
    assert all(len(emitted) == 12 for _clock, emitted in record[-60:])
    reached = system.rate / 1.6
    assert system.exchanged == 186
    assert reached.max() / reached.min() < 1.3 < 1.8 < rates.max() / rates.min()
    assert float(np.prod(reached)) == pytest.approx(float(np.prod(rates)), rel=1e-9)


def _law(gain, slower, horizon, lead=1.0):
    system = law.ConductanceModel(
        law.complete(2),
        rate=0.5,
        gain=gain,
        row="sum",
        share=1.0,
        intrinsic=(1.0, 1.0 - slower),
        ratio=RATIO,
    )
    forms = np.array([model.FLOOR + lead * model.BOOST, model.RAISED])
    record, forms, held = system.run(forms, 0.3 * law.complete(2), horizon)
    tail = [units for clock, units in record if clock > horizon - 30.0]
    return tail, float(held[0, 1])


@pytest.mark.slow
def test_the_conductance_law_keeps_a_weaker_relation_between_unequal_units():
    """At a gain of four: 0.089, 0.167 and 0.309, against 0.122, 0.222 and 0.400."""
    tail, relation = _law(2.0, 0.0, 60.0, lead=0.5)
    assert all(units == (0, 1) for units in tail) and relation < 1e-10
    relations = []
    for slower in (0.05, 0.1, 0.2):
        tail, relation = _law(4.0, slower, 300.0)
        assert all(units == (0, 1) for units in tail)
        relations.append(relation)
    assert relations == pytest.approx([0.0894, 0.1671, 0.3086], abs=3e-3)
    # At a gain of two the relation is too weak for a joint emission.
    tail, relation = _law(2.0, 0.05, 300.0)
    assert not any(units == (0, 1) for units in tail) and relation < 0.06
    assert sum(0 in units for units in tail) == sum(1 in units for units in tail)
    tail, _relation = _law(1.0, 0.2, 300.0)
    assert sum(0 in units for units in tail) > sum(1 in units for units in tail) + 5


def _created(relation, **options):
    return PressureAssemblyModel(
        nx.path_graph(2), relation=relation, ratio=RATIO, **options
    )


def test_the_gate_of_u3_lies_inside_the_window_of_a_creation_from_a_lower_coupling():
    """From a conductance of 0.198, against 0.233 at one half."""
    edge = (math.exp(QUARTER) - 1.0) / (math.e - 1.0)
    crossing = edge / (1.0 - edge)
    assert crossing == pytest.approx(0.1980, abs=1e-4)
    for relation, together in ((crossing - 0.01, False), (crossing + 0.01, True)):
        pair = _created(relation)
        _elapsed, targets, _after = pair.event((model.FLOOR, _at(0.751)))
        assert pair.created == ((0, 1),)
        assert (targets == (0, 1)) is together
    # The window `q X / (1 + q)` of a creation, below that crossing.
    for relation in (WEAK, 0.15):
        window = relation * model.BOOST / (1.0 + relation)
        for lead, together in ((0.98 * window, True), (1.02 * window, False)):
            pair = _created(relation)
            _elapsed, targets, _after = pair.event((model.FLOOR, model.FLOOR + lead))
            assert pair.created == ((0, 1),) and (targets == (0, 1)) is together
    # Above it a partner beyond the window is no longer inside the gate.
    window = 0.2 * model.BOOST / 1.2
    pair = _created(0.2)
    _elapsed, targets, _after = pair.event((model.FLOOR, model.FLOOR + 1.02 * window))
    assert pair.created == () and targets == (0,)


@pytest.mark.parametrize(
    "angle, first", [(0.9, 2), (0.84, 4), (0.76, 10), (0.24, 11), (0.1, 3), (0.02, 1)]
)
def test_a_created_pair_ends_emitting_together_sooner(angle, first):
    """At one half the same six starts took 4, 8, 14, 15, 3 and 1 events."""
    pair = _created(WEAK)
    record, state = pair.run((model.FLOOR, _at(angle)), 60)
    assert record[0][2] == ((0, 1),)
    joint = [len(targets) == 2 for _clock, targets, _created, _takers in record]
    assert joint.index(True) == first and all(joint[first:])
    assert state[0] == pytest.approx(state[1], abs=1e-9)
    spans = np.diff([clock for clock, _t, _c, _k in record[-6:]])
    assert spans == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("angle", [0.74, 0.5, 0.26])
def test_equal_units_outside_the_quarter_turn_keep_their_offset(angle):
    pair = _created(WEAK)
    _record, state = pair.run((model.FLOOR, _at(angle)), 40)
    assert not pair.between.any() and pair.refused == 0
    turns = np.log(SPAN / (np.asarray(state) - SINK)) % 1.0
    gap = abs(turns[0] - turns[1]) % 1.0
    assert min(gap, 1.0 - gap) == pytest.approx(min(angle, 1.0 - angle), abs=1e-9)


def _tree(relation, spread, events, exchange=None):
    rates = 1.0 + spread * np.random.default_rng(72).uniform(-1.0, 1.0, 12)
    system = PressureAssemblyModel(
        nx.complete_graph(12),
        relation=relation,
        intrinsic=rates,
        ratio=RATIO,
        exchange=exchange,
    )
    record, state = system.run(_start(12, 0), events)
    support = nx.from_numpy_array((system.between > 0.0).astype(int))
    return system, record, state, support


@pytest.mark.parametrize("seed, sizes", [(0, [1, 11]), (1, [12]), (2, [12])])
def test_equal_units_on_a_complete_medium_assemble_as_at_one_half(seed, sizes):
    system = PressureAssemblyModel(nx.complete_graph(12), relation=WEAK, ratio=RATIO)
    record, state = system.run(_start(12, seed), 600)
    support = nx.from_numpy_array((system.between > 0.0).astype(int))
    groups = [sorted(group) for group in nx.connected_components(support)]
    assert nx.is_forest(support) and sorted(len(group) for group in groups) == sizes
    # Every relation is created within the first fall of a unit alone.
    made = [clock for clock, _targets, created, _takers in record if created]
    assert max(made) < 1.0 < record[-1][0]
    late = {targets for _clock, targets, _created, _takers in record[-30:]}
    assert late == {tuple(group) for group in groups}
    for group in groups:
        assert np.ptp(state[group]) < 1e-9
    turns = (np.log(SPAN / (state - SINK))) % 1.0
    means = [float(turns[group[0]]) for group in groups]
    for place, one in enumerate(means):
        for other in means[place + 1 :]:
            gap = abs(one - other) % 1.0
            assert min(gap, 1.0 - gap) > QUARTER


def test_a_created_tree_carries_a_wider_spread_of_rates():
    """A conductance of 0.3 carries fifteen percent, which at one half it does not."""
    for relation, spread, events, together in (
        (WEAK, 0.05, 1200, False),
        (STRONG, 0.05, 1200, True),
        (STRONG, 0.15, 2400, True),
    ):
        _system, record, _state, support = _tree(relation, spread, events)
        assert nx.is_tree(support)
        late = {targets for _clock, targets, _created, _takers in record[-100:]}
        assert (late == {tuple(range(12))}) is together

    # With the exchange of capacity the tree reaches one emission in fewer steps.
    for spread, steps in ((0.15, 62), (0.3, 217)):
        system, record, state, support = _tree(
            STRONG, spread, 400, exchange=VAL_SCALE_FACTOR
        )
        assert nx.is_tree(support) and system.exchanged == steps
        late = {targets for _clock, targets, _created, _takers in record[-200:]}
        assert late == {tuple(range(12))}
        system.run(state, 50)
        assert system.exchanged == steps
        assert system.intrinsic.max() / system.intrinsic.min() < 1.3


def _cycle(support, coupling, **options):
    return CycleModel(_weighted(support, coupling), keep=KEEP, ratio=RATIO, **options)


def test_the_cycle_of_a_unit_alone_and_of_a_star_at_a_weak_coupling():
    """Its period is 0.724 of the fall. A star of five ends in one emission."""
    alone = CycleModel(nx.empty_graph(1), keep=KEEP, ratio=RATIO)
    record, _state = alone.run([model.RAISED], 6)
    spans = np.diff([clock for clock, *_rest in record])
    assert spans == pytest.approx(1.0 - math.log(1.0 / KEEP), abs=1e-12)
    assert spans[0] == pytest.approx(0.7236, abs=1e-4)

    # At one half the same two starts keep no common rhythm for 3000 events.
    for seed, quiet, whole in ((0, 16, 7), (1, 13, 11)):
        start = _start(5, seed)
        alone = _cycle(nx.star_graph(4), 0.1, dissonance=False)
        assert _settled(_emitters(alone, start, 400), 5) == quiet
        star = _cycle(nx.star_graph(4), 0.1)
        record = _emitters(star, start, 400)
        assert _settled(record, 5) == whole
        assert not any(dissonant for _t, dissonant, _r in star.log[-300:])


def test_the_grammar_still_refuses_a_unit_that_has_not_emitted():
    """A star of five at a coupling of 0.3: two leaves are refused by U4a."""
    star = _cycle(nx.star_graph(4), 0.3)
    record, _state = star.run(_start(5, 2), 6)
    log = [entry[1:] for entry in record]
    assert log[0] == ((0, 1, 3), (), ((2, ("U4a",)), (4, ("U4a",))))
    assert all(entry == ((0, 1, 2, 3, 4), (), ()) for entry in log[1:])
    assert star.debt == [0] * 5


@pytest.mark.slow
@pytest.mark.parametrize(
    "coupling, worst, refusals",
    [
        (0.1, {"without": 36, "coherence": 40, "free": 35, "cycle": 100}, 12),
        (0.3, {"without": 10, "coherence": 6, "free": 2, "cycle": 2}, 6),
    ],
)
def test_the_way_of_a_pair_to_a_joint_emission_under_the_cycle(
    coupling, worst, refusals
):
    """Events before the first joint emission, at worst over twenty-five starts.

    At a coupling of 0.1 the cycle under both rules lengthens the way.
    """
    support = _weighted(nx.path_graph(2), coupling)
    found, refused, debts = {}, 0, 0
    for name, options in (
        ("without", None),
        ("coherence", {"dissonance": False}),
        ("free", {"u4a": False, "u2": False}),
        ("cycle", {}),
    ):
        firsts = []
        for lead in np.round(np.arange(0.02, 1.0, 0.04), 2):
            system = (
                PressureFloorModel(support, ratio=RATIO)
                if options is None
                else CycleModel(support, keep=KEEP, ratio=RATIO, **options)
            )
            start = (model.RAISED, model.RAISED - lead * model.BOOST)
            record = _emitters(system, start, 150)
            firsts.append(next(i for i, units in enumerate(record) if len(units) == 2))
            assert _settled(record, 2) == firsts[-1]
            if name == "cycle":
                refused += sum(
                    "U4a" in rules for _t, _d, no in system.log for _u, rules in no
                )
                debts += sum(
                    "U2" in rules for _t, _d, no in system.log for _u, rules in no
                )
        found[name] = max(firsts)
    assert found == worst
    assert refused == refusals and debts == 0


@pytest.mark.slow
def test_a_tree_at_a_weak_coupling_ends_in_one_emission_under_the_cycle():
    """At one half it stays in three groups. Here it takes longer and ends as one."""
    start = _start(20, 0)
    plain = PressureFloorModel(_weighted(TREE, 0.1), ratio=RATIO)
    assert _settled(_emitters(plain, start, 600), 20) == 150
    for options, first in (({"dissonance": False}, 77), ({}, 473)):
        system = _cycle(TREE, 0.1, **options)
        record = _emitters(system, start, 2000)
        assert _settled(record, 20) == first
        assert {len(units) for units in record[-300:]} == {20}

    # At a coupling of 0.3 no unit is held back without end when the rules are off.
    for options, first in (
        ({"u4a": False, "u2": False}, 14),
        ({"u4a": False}, 16),
        ({}, 11),
    ):
        system = _cycle(TREE, 0.3, **options)
        assert _settled(_emitters(system, _start(20, 1), 400), 20) == first


def _law_run(support, coupling, forms, horizon, **options):
    graph = prepare_floor_units(
        support, coupling=coupling, sink=SINK, forms=list(forms), boost=model.BOOST
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = run_floor_emission(
            graph,
            floor=model.FLOOR,
            boost=model.BOOST,
            horizon=horizon,
            step=0.02,
            pressure=1.0,
            **options,
        )
    return graph, result


def test_the_research_law_follows_the_exact_model_at_the_adopted_ratio():
    """The floor on pressure on a star of six, with the registered Emission."""
    star, coupling = nx.star_graph(5), 0.3
    forms = _start(6, 3)
    exact = PressureFloorModel(_weighted(star, coupling), ratio=RATIO)
    record, state = exact.run(forms, 8)
    _graph, result = _law_run(star, coupling, forms, record[-1][0] + 0.004)
    assert len(result.events) == len(record)
    for event, (clock, targets) in zip(result.events, record):
        assert event.time == pytest.approx(clock, abs=1e-7)
        assert event.targets == targets
    assert result.events[-1].forms_after == pytest.approx(state, abs=1e-7)
    assert record[-1][1] == tuple(range(6))


def test_the_cycle_in_the_research_law_follows_the_exact_model_at_the_adopted_ratio():
    """Coherence, the requests of Dissonance and the refusals of the live grammar."""
    star, coupling = nx.star_graph(4), 0.3
    forms = _start(5, 2)
    exact = _cycle(star, coupling)
    record, state = exact.run(forms, 5)
    graph, result = _law_run(star, coupling, forms, record[-1][0] + 0.004, cycle=KEEP)
    assert graph.graph["GRAMMAR_REJECTION_MODE"] == "raise"
    assert result.cycle == KEEP and len(result.events) == len(record)
    for event, (clock, targets, dissonant, refused) in zip(result.events, record):
        assert event.time == pytest.approx(clock, abs=1e-7)
        assert event.targets == targets
        assert event.dissonant == dissonant and event.refused == refused
        assert [stage.glyph for stage in event.coherences] == ["IL"]
    assert result.events[0].refused == ((2, ("U4a",)), (4, ("U4a",)))
    assert result.events[-1].forms_after == pytest.approx(state, abs=1e-7)
