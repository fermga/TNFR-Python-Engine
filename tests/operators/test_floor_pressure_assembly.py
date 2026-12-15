"""Relations created at emissions under a floor on pressure.

The rule of creation is that of the registered Coupling (UM): a pair inside
the bound of U3, in two components, whose own relations lie inside that
bound. Under the floor on pressure a created relation needs no other event
to bring its two units together. The exact model carries the runs.

The window at a creation and the pieces of equal units are derived and the
model checks them. The supports are finite observations at the stated
starts.
"""

import math

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_emission_model as model
from tests.operators._floor_pressure_assembly_model import PressureAssemblyModel
from tnfr.constants.canonical import DELTA_PHI_MAX, VAL_SCALE_FACTOR

QUARTER = DELTA_PHI_MAX / (2.0 * math.pi)
WEAK, STRONG = 0.05, 0.3


def _start(size, seed):
    spread = np.random.default_rng(seed).uniform(0.02, 0.98, size)
    return model.FLOOR + model.BOOST * spread


def _rates(size, spread):
    return 1.0 + spread * np.random.default_rng(72).uniform(-1.0, 1.0, size)


def _at(angle):
    """Form of a unit of the model at ``angle`` of its free fall."""
    return model.SINK + (model.RAISED - model.SINK) * 0.5**angle


def _support(system):
    return nx.from_numpy_array((system.between > 0.0).astype(int))


def _groups(system):
    return [sorted(group) for group in nx.connected_components(_support(system))]


def _angles(system, state):
    heights = (np.asarray(state) - system.sink) / (model.RAISED - system.sink)
    return (np.log(1.0 / heights) / system.turn) % 1.0


def _apart(first, second):
    gap = abs(first - second) % 1.0
    return min(gap, 1.0 - gap)


def _emitters(record, last):
    return {targets for _clock, targets, _created, _takers in record[-last:]}


def _counts(record, size, share=4):
    emits = np.zeros(size, dtype=int)
    for _clock, targets, _created, _takers in record[-len(record) // share :]:
        emits[list(targets)] += 1
    return emits


@pytest.mark.parametrize("relation", [WEAK, 0.2])
def test_a_creation_opens_its_partner_inside_a_derived_window(relation):
    """An unrelated partner ``D`` above an unrelated emitter: ``D <= q X/(1 + q)``."""
    window = relation * model.BOOST / (1.0 + relation)
    for lead, together in ((0.98 * window, True), (1.02 * window, False)):
        pair = PressureAssemblyModel(nx.path_graph(2), relation=relation)
        _elapsed, targets, _after = pair.event((model.FLOOR, model.FLOOR + lead))
        assert pair.created == ((0, 1),)
        assert (targets == (0, 1)) is together
    # The window of a standing relation is narrower, as its lower unit emits early.
    assert window > relation * model.BOOST / (1.0 + 2.0 * relation)


def test_above_a_derived_coupling_the_gate_of_u3_lies_inside_that_window():
    """Every admitted partner behind the emitter then emits at its creation."""
    edge = ((1.0 - model.RATIO) ** -QUARTER - 1.0) * (1.0 - model.RATIO) / model.RATIO
    crossing = edge / (1.0 - edge)
    assert crossing == pytest.approx(0.2334, abs=1e-4)
    for relation, together in ((crossing - 0.01, False), (crossing + 0.01, True)):
        pair = PressureAssemblyModel(nx.path_graph(2), relation=relation)
        _elapsed, targets, _after = pair.event((model.FLOOR, _at(0.751)))
        assert pair.created == ((0, 1),)
        assert (targets == (0, 1)) is together
    for angle in (0.76, 0.84, 0.98):
        pair = PressureAssemblyModel(nx.path_graph(2), relation=STRONG)
        assert pair.event((model.FLOOR, _at(angle)))[1] == (0, 1)


def test_a_creation_with_a_lower_partner_lifts_its_emitter_above_its_level():
    """The partner emits in its place inside ``q |D|``; otherwise no unit does."""
    above = 0.1
    low = model.FLOOR + STRONG * above / (1.0 + STRONG)
    for margin, emits in ((0.002, True), (0.015, False)):
        system = PressureAssemblyModel(nx.complete_graph(3), relation=STRONG)
        system.between[0, 1] = system.between[1, 0] = STRONG
        system._prepare()
        state = np.array((low, model.FLOOR + above, model.FLOOR + margin))
        # Unit 0 stands at its level above the floor of form, below its relation.
        assert system.margin(state)[0] == pytest.approx(0.0, abs=1e-15)
        assert system.margin(state)[1:].min() > 1e-3
        lifted = float(STRONG * (low - state[2]))
        assert (margin <= lifted) is emits
        elapsed, targets, _after = system.event(state)
        assert system.created[0] == (0, 2) and system.refused == 0
        if emits:
            assert elapsed == 0.0 and system.stalled == 0
            assert set(targets) >= {0, 2}
        else:
            assert elapsed > 0.0 and system.stalled == 1


@pytest.mark.parametrize(
    "angle, first", [(0.9, 4), (0.84, 8), (0.76, 14), (0.24, 15), (0.1, 3), (0.02, 1)]
)
def test_a_created_pair_ends_emitting_together_without_a_holding_event(angle, first):
    """Under the floor on form the same pair ends in alternation."""
    pair = PressureAssemblyModel(nx.path_graph(2), relation=WEAK)
    record, state = pair.run((model.FLOOR, _at(angle)), 60)
    assert record[0][2] == ((0, 1),)
    joint = [len(targets) == 2 for _clock, targets, _created, _takers in record]
    assert joint.index(True) == first and all(joint[first:])
    assert state[0] == pytest.approx(state[1], abs=1e-9)
    spans = np.diff([clock for clock, _t, _c, _k in record[-6:]])
    assert spans == pytest.approx(math.log(2.0), abs=1e-9)


@pytest.mark.parametrize("angle", [0.74, 0.5, 0.26])
def test_equal_units_outside_the_quarter_turn_keep_their_offset(angle):
    pair = PressureAssemblyModel(nx.path_graph(2), relation=WEAK)
    record, state = pair.run((model.FLOOR, _at(angle)), 40)
    assert not pair.between.any() and pair.refused == 0
    turns = _angles(pair, state)
    assert _apart(turns[0], turns[1]) == pytest.approx(
        min(angle, 1.0 - angle), abs=1e-9
    )


@pytest.mark.parametrize("seed, sizes", [(0, [1, 11]), (1, [12]), (2, [12])])
def test_equal_units_on_a_complete_medium_assemble_into_trees_that_emit_as_one(
    seed, sizes
):
    """Creation alone: no holding event, Reception or exchange."""
    system = PressureAssemblyModel(nx.complete_graph(12), relation=WEAK)
    record, state = system.run(_start(12, seed), 600)
    support, groups = _support(system), _groups(system)
    assert nx.is_forest(support) and sorted(len(group) for group in groups) == sizes
    made = [clock for clock, _targets, created, _takers in record if created]
    assert max(made) < math.log(2.0) < record[-1][0]
    assert _emitters(record, 30) == {tuple(group) for group in groups}
    for group in groups:
        assert np.ptp(state[group]) < 1e-9
    # The trees are not stars: a later emitter reaches a unit of another tree.
    largest = max(groups, key=len)
    assert 4 <= max(support.degree[unit] for unit in largest) < len(largest) - 1

    # No more than three pieces can stand a quarter turn apart from each other.
    turns = _angles(system, state)
    means = [float(turns[group[0]]) for group in groups]
    assert len(groups) <= 3
    assert all(
        _apart(first, second) > QUARTER
        for place, first in enumerate(means)
        for second in means[place + 1 :]
    )


def test_a_created_tree_shares_an_emission_when_its_relation_carries_the_rates():
    """Twelve units on a complete medium, rates spread by five and fifteen percent."""
    medium, start = nx.complete_graph(12), _start(12, 0)
    for relation, spread, events, together in (
        (WEAK, 0.05, 1200, False),
        (STRONG, 0.05, 1200, True),
        (STRONG, 0.15, 2400, False),
    ):
        system = PressureAssemblyModel(
            medium, relation=relation, intrinsic=_rates(12, spread)
        )
        record, _state = system.run(start, events)
        assert nx.is_tree(_support(system))
        made = [clock for clock, _targets, created, _takers in record if created]
        assert max(made) < 1.0
        counts = _counts(record, 12)
        if together:
            assert _emitters(record, 100) == {tuple(range(12))}
        else:
            assert counts.max() - counts.min() >= 4


def test_with_the_exchange_a_created_tree_reaches_one_emission_and_the_exchange_ends():
    """Rates spread by fifteen and by thirty percent on a complete medium."""
    for spread in (0.15, 0.3):
        system = PressureAssemblyModel(
            nx.complete_graph(12),
            relation=STRONG,
            intrinsic=_rates(12, spread),
            exchange=VAL_SCALE_FACTOR,
        )
        product = float(np.log(system.intrinsic).sum())
        record, state = system.run(_start(12, 0), 400)
        assert nx.is_tree(_support(system))
        steps = system.exchanged
        assert steps > 100
        assert _emitters(record, 200) == {tuple(range(12))}
        system.run(state, 50)
        assert system.exchanged == steps
        assert float(np.log(system.intrinsic).sum()) == pytest.approx(product, abs=1e-9)
        assert system.intrinsic.max() / system.intrinsic.min() < 1.25


@pytest.mark.slow
@pytest.mark.parametrize(
    "medium, pieces",
    [
        (nx.cycle_graph(12), (2, 8)),
        (nx.random_regular_graph(3, 20, seed=5), (1, 1)),
    ],
)
def test_on_a_local_medium_equal_units_keep_the_pieces_that_stand_apart(medium, pieces):
    """Two starts each: every piece emits as one and keeps its offset."""
    size = medium.number_of_nodes()
    for seed, number in zip((0, 1), pieces):
        system = PressureAssemblyModel(medium, relation=WEAK)
        record, state = system.run(_start(size, seed), 100 * size)
        groups = _groups(system)
        assert nx.is_forest(_support(system)) and len(groups) == number
        assert _emitters(record, 4 * number) == {tuple(group) for group in groups}
        label = {unit: place for place, group in enumerate(groups) for unit in group}
        turns = _angles(system, state)
        assert all(
            _apart(turns[left], turns[right]) > QUARTER
            for left, right in medium.edges
            if label[left] != label[right]
        )


@pytest.mark.slow
@pytest.mark.parametrize(
    "medium", [nx.cycle_graph(12), nx.random_regular_graph(3, 20, seed=5)]
)
def test_on_a_local_medium_unequal_rates_complete_the_tree(medium):
    """Unequal rhythms carry the pieces past each other."""
    size = medium.number_of_nodes()
    everyone = {tuple(range(size))}

    # A relation of 0.05 joins every unit and carries no common emission.
    weak = PressureAssemblyModel(medium, relation=WEAK, intrinsic=_rates(size, 0.05))
    record, _state = weak.run(_start(size, 0), 200 * size)
    assert nx.is_tree(_support(weak))
    assert _emitters(record, 100) != everyone

    # A relation of 0.3 carries a spread of five percent.
    strong = PressureAssemblyModel(
        medium, relation=STRONG, intrinsic=_rates(size, 0.05)
    )
    record, _state = strong.run(_start(size, 0), 200 * size)
    assert nx.is_tree(_support(strong))
    assert _emitters(record, 100) == everyone

    # At fifteen percent it needs the exchange of capacity, which then ends.
    alone = PressureAssemblyModel(medium, relation=STRONG, intrinsic=_rates(size, 0.15))
    record, _state = alone.run(_start(size, 0), 200 * size)
    assert nx.is_tree(_support(alone))
    assert _emitters(record, 100) != everyone

    shared = PressureAssemblyModel(
        medium,
        relation=STRONG,
        intrinsic=_rates(size, 0.15),
        exchange=VAL_SCALE_FACTOR,
    )
    record, state = shared.run(_start(size, 0), 600)
    assert nx.is_tree(_support(shared))
    assert _emitters(record, 100) == everyone
    steps = shared.exchanged
    shared.run(state, 50)
    assert shared.exchanged == steps
