"""A domain of the rule of resonant relations as one unit.

Under the floor on pressure and at the adopted sink ratio. The content of a
set of units, in which every unit counts by its inverse rate, falls at the
sum of their outflows, which no relation inside the set enters. A set that
emits as one does so above the level of one unit by an excess that its
relations bound, so a domain of unequal units runs above the harmonic mean
of its rates. A unit related to a form that is held runs faster than alone,
and to first order so does a unit among units that pass it, unless they
keep a ratio of whole numbers. On parts of equal units the two reduced laws
repeat the exact model.

Research evidence for the floor rule set; the set is not canonical. The
exact models run no engine code.
"""

import math

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_domain_units as units
from tests.operators import _floor_emission_model as model
from tests.operators._floor_pressure_sweep import EVENTS_RATIO
from tests.operators._floor_resonant_relation_model import (
    ResonantRelationModel,
    rest_as_one,
    set_at_rest,
)

GOLDEN = (math.sqrt(5.0) - 1.0) / 2.0


def _complete(size, relation):
    support = nx.complete_graph(size)
    nx.set_edge_attributes(support, relation, "weight")
    return support


def _domain_alone(rates, full):
    """The exact model of a domain alone, from its full relations."""
    system = ResonantRelationModel(
        _complete(len(rates), full),
        full=full,
        step=1.0,
        intrinsic=rates,
        ratio=EVENTS_RATIO,
        record=False,
    )
    return system, np.full(len(rates), model.RAISED)


def _held_pair(relation, rates, events, skip):
    """Emission times of two units with a held relation."""
    pair = nx.path_graph(2)
    pair[0][1]["weight"] = relation
    system = ResonantRelationModel(
        pair, full=1.0, step=0.0, intrinsic=rates, ratio=EVENTS_RATIO, record=False
    )
    state = np.array([model.RAISED, model.FLOOR + 0.37 * model.BOOST])
    record, clock = [], 0.0
    for count in range(events):
        elapsed, fired, state = system.event(state)
        clock += elapsed
        if count >= skip:
            units._note(record, clock, elapsed, fired)
    return units.emissions(record, ((0,), (1,)))[0]


def test_the_content_of_a_set_falls_at_the_sum_of_its_outflows():
    """No relation inside the set enters, and the spread adds a known term."""
    random = np.random.default_rng(11)
    size, inside = 7, [1, 3, 4]
    outside = [unit for unit in range(size) if unit not in inside]
    support = nx.complete_graph(size)
    for left, right in support.edges:
        support[left][right]["weight"] = float(random.uniform(0.0, 0.3))
    rates = random.uniform(0.6, 1.0, size)
    system = ResonantRelationModel(
        support, full=0.3, step=1.0, intrinsic=rates, ratio=EVENTS_RATIO, record=False
    )
    state = model.FLOOR + model.BOOST * random.uniform(0.1, 0.9, size)
    between = system.between
    whole = 1.0 / (1.0 / rates[inside]).sum()
    form = whole * (state[inside] / rates[inside]).sum()
    fall = whole * (system.slope(state)[inside] / rates[inside]).sum()
    crossing = between[np.ix_(inside, outside)]
    outflows = (state[inside] - units.SINK).sum() + (
        crossing * (state[inside][:, None] - state[outside][None, :])
    ).sum()
    assert fall == pytest.approx(-whole * outflows, rel=1e-12)
    as_one = (
        len(inside) * (form - units.SINK)
        + (crossing.sum(axis=0) * (form - state[outside])).sum()
    )
    spread = ((1.0 + crossing.sum(axis=1)) * (state[inside] - form)).sum()
    assert outflows == pytest.approx(as_one + spread, rel=1e-12)
    assert ((state[inside] - form) / rates[inside]).sum() == pytest.approx(
        0.0, abs=1e-14
    )


@pytest.mark.parametrize(
    "size, stepping, full", [(5, 0.1, 0.1), (7, 0.2, 0.3), (4, 0.0, 0.3)]
)
def test_a_set_that_emits_as_one_does_so_above_the_level_of_a_unit(
    size, stepping, full
):
    """By an excess below a boost times its relations, and zero for equal units."""
    rates = np.linspace(1.0, 1.0 - stepping, size)
    system, state = _domain_alone(rates, full)
    for _ in range(60 * size):
        before = system.between.copy()
        _elapsed, fired, state = system.event(state)
        assert len(fired) == size
    assert np.abs(system.between - before).max() < 1e-9
    form = state - model.BOOST
    outflow = (form - units.SINK) + before.sum(axis=1) * form - before @ form
    excess = outflow.sum() - size * units.LEVEL
    inside = system.between[np.triu_indices(size, 1)].sum()
    assert -1e-9 <= excess <= model.BOOST * inside + 1e-9
    solved = rest_as_one(
        rates, full, np.ones((size, size)) - np.eye(size), EVENTS_RATIO
    )
    heights = set_at_rest(rates, solved[0], EVENTS_RATIO)[1]
    assert excess == pytest.approx(heights.sum() - size * units.LEVEL, abs=1e-6)
    if stepping == 0.0:
        assert excess == pytest.approx(0.0, abs=1e-9)
    else:
        assert excess > 0.05 * size * units.LEVEL


@pytest.mark.parametrize(
    "size, stepping, full, above, level, ratio",
    [
        (5, 0.1, 0.1, 1.053, 1.084, 0.613),
        (12, 0.2, 0.1, 1.112, 1.179, 0.593),
        (12, 0.3, 0.3, 1.164, 1.262, 0.577),
    ],
)
def test_a_domain_of_unequal_units_runs_above_the_harmonic_mean_of_its_rates(
    size, stepping, full, above, level, ratio
):
    """Its reduced unit has that rhythm at a level above that of a unit."""
    rates = np.linspace(1.0, 1.0 - stepping, size)
    shape = units.shape_of(rates, full)
    harmonic = size / (1.0 / rates).sum()
    assert 1.0 / (shape.period * harmonic) == pytest.approx(above, abs=1e-3)
    assert shape.level / units.LEVEL == pytest.approx(level, abs=1e-3)
    assert -math.expm1(-harmonic * shape.period) == pytest.approx(ratio, abs=1e-3)
    assert ratio < EVENTS_RATIO
    assert 0.97 < 1.0 / (shape.period * rates.max()) < 1.0
    # The exact model of the domain alone and its shaped unit keep that period.
    system, state = _domain_alone(rates, full)
    clock, joint = 0.0, []
    for _ in range(40 * size):
        elapsed, fired, state = system.event(state)
        clock += elapsed
        if len(fired) == size:
            joint.append(clock)
    assert (joint[-1] - joint[-11]) / 10 == pytest.approx(shape.period, abs=1e-7)
    alone = units.DomainUnitsModel(
        (tuple(range(size)),),
        rates,
        full=full,
        step=1.0,
        relations=np.zeros((1, 1)),
        shapes=[shape],
    )
    form, times, clock = np.array([model.RAISED]), [], 0.0
    for _ in range(5):
        elapsed, _fired, form = alone.event(form)
        clock += elapsed
        times.append(clock)
    assert times[-1] - times[-2] == pytest.approx(shape.period, abs=1e-8)


def test_units_of_one_rate_have_the_shape_of_one_unit():
    shape = units.shape_of(np.full(4, 0.8), 0.3)
    assert shape.period == pytest.approx(1.0 / 0.8, abs=1e-9)
    assert shape.level == pytest.approx(units.LEVEL, abs=1e-9)
    assert np.abs(shape.ahead(model.FLOOR + 0.4 * model.BOOST)).max() < 1e-12
    assert units.shape_of(np.linspace(1.0, 0.4, 5), 0.1) is None


@pytest.mark.parametrize("held", [model.RAISED + 0.3, model.RAISED + 1.7])
@pytest.mark.parametrize("relation, rate", [(0.05, 1.0), (0.4, 0.7)])
def test_a_unit_related_to_a_held_form_runs_faster_than_alone(held, relation, rate):
    """At a period that the level of the held form does not enter."""
    pair = nx.path_graph(2)
    pair[0][1]["weight"] = relation
    system = ResonantRelationModel(
        pair,
        full=1.0,
        step=0.0,
        intrinsic=(rate, 1e-12),
        ratio=EVENTS_RATIO,
        record=False,
    )
    state, clock, times = np.array([model.RAISED, held]), 0.0, []
    for _ in range(8):
        elapsed, fired, state = system.event(state)
        clock += elapsed
        assert fired == (0,)
        times.append(clock)
    expected = math.log(1.0 + (1.0 + relation) * (math.e - 1.0)) / (
        (1.0 + relation) * rate
    )
    assert times[-1] - times[-2] == pytest.approx(expected, abs=1e-7)
    assert units.held_period(rate, relation) == pytest.approx(expected, rel=1e-12)
    assert expected < 1.0 / rate
    assert units.held_period(rate, 2.0 * relation) < expected


def test_the_first_order_of_the_rise_is_one_over_e_at_the_adopted_ratio():
    assert units.first_order() == pytest.approx(1.0 / math.e, rel=1e-12)
    small = 1e-6
    rise = 1.0 / units.held_period(1.0, small) - 1.0
    assert rise / small == pytest.approx(units.first_order(), abs=1e-5)
    assert units.first_order(0.5) == pytest.approx(1.0 - 0.5 / math.log(2.0), rel=1e-12)


@pytest.mark.slow
def test_a_unit_among_units_that_pass_it_rises_by_the_first_order():
    """Rates in the golden ratio keep no ratio of whole numbers."""
    for relation, low in ((0.01, 0.355), (0.04, 0.34)):
        times = _held_pair(relation, (1.0, GOLDEN), 6000, 800)
        assert units.kept_ratio(*times) is None
        for found, rate in zip(times, (1.0, GOLDEN)):
            rise = (units.rhythm(found) / rate - 1.0) / relation
            assert low < rise < units.first_order()


@pytest.mark.slow
def test_units_with_rates_in_whole_numbers_keep_a_ratio():
    """And a slower unit that keeps one for two runs below its rhythm alone."""
    times = _held_pair(0.02, (1.0, 0.7), 3000, 600)
    assert units.kept_ratio(*times) == (10, 7)
    times = _held_pair(0.2, (1.0, 0.55), 3000, 600)
    assert units.kept_ratio(*times) == (2, 1)
    assert units.rhythm(times[1]) < 0.55 and units.rhythm(times[0]) > 1.0


@pytest.mark.parametrize(
    "sizes, rates, full, step",
    [
        ((2, 3, 4), (1.0, 0.8, 0.55), 0.1, 0.3),
        ((5, 7), (1.0, 0.7), 0.1, 1.0),
        ((3, 3, 2, 4), (1.0, 0.83, 0.61, 0.47), 0.3, 0.05),
    ],
)
def test_on_parts_of_equal_units_both_laws_repeat_the_exact_model(
    sizes, rates, full, step
):
    intrinsic = np.concatenate([[rate] * count for rate, count in zip(rates, sizes)])
    edges = np.cumsum((0,) + sizes)
    parts = tuple(tuple(range(low, high)) for low, high in zip(edges, edges[1:]))
    system = ResonantRelationModel(
        _complete(len(intrinsic), 0.0),
        full=full,
        step=step,
        intrinsic=intrinsic,
        ratio=EVENTS_RATIO,
        record=False,
    )
    heights = (0.93, 0.41, 0.67, 0.22)
    state = np.concatenate(
        [
            [model.FLOOR + model.BOOST * heights[place]] * count
            for place, count in enumerate(sizes)
        ]
    )
    opening = (state.copy(), system.between.copy())
    record, clock, total = [], 0.0, np.zeros_like(system.between)
    for _ in range(240):
        before = system.between.copy()
        elapsed, targets, state = system.event(state)
        clock += elapsed
        total += before * elapsed
        units._note(record, clock, elapsed, targets)
    times, whole = units.emissions(record, parts)
    assert all(whole)
    assert units.together(record, len(intrinsic)) == parts
    summed = units.reduce(parts, intrinsic, opening[0], total / clock)[3]
    alone = tuple((place,) for place in range(len(parts)))
    for shapes in (
        None,
        [units.shape_of(intrinsic[list(part)], full) for part in parts],
    ):
        again, relations = units.reduced(
            parts,
            intrinsic,
            opening,
            full=full,
            step=step,
            horizon=clock,
            shapes=shapes,
        )
        mine = units.emissions(again, alone)[0]
        assert [len(found) for found in mine] == [len(found) for found in times]
        assert np.allclose(np.concatenate(mine), np.concatenate(times), atol=1e-8)
        assert np.allclose(relations, summed, atol=1e-9)


def test_the_readings_of_a_stretch():
    """Rhythms, kept ratios and parts on records written by hand."""
    fast = [0.5 * count for count in range(40)]
    slow = [float(count) for count in range(20)]
    assert units.rhythm(fast) == pytest.approx(2.0)
    assert units.rhythm([3.0]) is None
    assert units.kept_ratio(fast, slow) == (2, 1)
    assert units.kept_ratio(slow, fast) == (1, 2)
    assert units.kept_ratio(fast, [0.25 + 0.75 * count for count in range(26)]) == (
        3,
        2,
    )
    assert units.kept_ratio(fast, [GOLDEN * count for count in range(30)]) is None
    assert units.kept_ratio(fast, []) is None
    record = [(0.5 * count, (0, 1) if count % 2 else (0, 1, 2)) for count in range(12)]
    record[3] = (1.5, (0, 1, 3))
    assert units.together(record, 5) == ((0, 1), (2,), (3,), (4,))
    times, whole = units.emissions(record, ((0, 1), (2, 3)))
    assert len(times[0]) == 12 and whole == [True, False]
    again = []
    units._note(again, 1.0, 1.0, (0,))
    units._note(again, 1.0, 0.0, (2,))
    units._note(again, 1.4, 0.4, (1,))
    assert again == [(1.0, (0, 2)), (1.4, (1,))]


def test_the_grid_is_the_declared_one():
    found = units.tasks()
    assert len(found) == 144
    assert {task[0] for task in found} == {"complete12", "complete24"}
    assert {task[1] for task in found} == {0.1, 0.3}
    assert {task[2] for task in found} == {1.0, 0.1, 0.01}
    assert {task[3] for task in found} == {
        ("step", 0.3),
        ("step", 0.6),
        ("draw", 0.15, 72),
        ("draw", 0.15, 73),
        ("draw", 0.3, 72),
        ("draw", 0.3, 73),
    }
    assert {task[4] for task in found} == {("none", 0), ("none", 1)}
    assert (units.WINDOW, units.WINDOWS, units.AFTER) == (100, 12, 3)
    assert (units.RHYTHM, units.RELATION, units.LONGEST) == (0.01, 0.05, 24)


@pytest.mark.slow
def test_a_cell_where_the_shaped_law_gives_the_rhythms_and_the_bare_law_does_not():
    """Two domains of five and seven units at a slow share."""
    outcome = units.run("complete12", 0.1, 0.01, ("draw", 0.15, 72), ("none", 0))
    assert outcome["scope"] and outcome["viable"] and outcome["kept"]
    assert outcome["parts"] == [[0, 4, 6, 9, 10], [1, 2, 3, 5, 7, 8, 11]]
    assert outcome["domains"] == outcome["parts"]
    exact = outcome["exact"]
    assert exact["rhythm"] == pytest.approx([1.1623, 0.9895], abs=2e-3)
    assert outcome["alone"] == pytest.approx([1.1349, 0.9528], abs=1e-3)
    assert outcome["harmonic"] == pytest.approx([1.0877, 0.9065], abs=1e-3)
    assert exact["ratio"] == []
    assert exact["relation"][0][1] == pytest.approx(0.152, abs=0.01)
    bare, shaped = units.judged(outcome, "bare"), units.judged(outcome, "shaped")
    assert shaped[0] < units.RHYTHM < 0.04 < bare[0] < 0.07
    assert shaped[1] and shaped[2] < units.RELATION
    for mine, alone, mean in zip(
        exact["rhythm"], outcome["alone"], outcome["harmonic"]
    ):
        assert mine > alone > mean
    assert all(spare > 0.05 for spare in exact["excess"])


@pytest.mark.slow
def test_a_cell_where_two_parts_keep_a_ratio_that_no_reduced_law_gives():
    """Seven emissions for six, and two for three, on the medium of 12."""
    outcome = units.run("complete12", 0.1, 0.1, ("draw", 0.3, 73), ("none", 1))
    assert outcome["scope"]
    assert [len(part) for part in outcome["parts"]] == [1, 7, 1, 3]
    assert outcome["exact"]["ratio"] == [[0, 1, 7, 6], [1, 2, 2, 3]]
    assert outcome["bare"]["ratio"] == [] and outcome["shaped"]["ratio"] == []
    bare, shaped = units.judged(outcome, "bare"), units.judged(outcome, "shaped")
    assert shaped[0] < units.RHYTHM < bare[0]
    assert not shaped[1] and not bare[1]
    for mine, alone in zip(outcome["exact"]["rhythm"], outcome["alone"]):
        assert mine > alone


@pytest.mark.slow
def test_a_cell_where_a_part_is_held_from_outside():
    """Nine units emit as one among three, and do not rest in one domain alone."""
    outcome = units.run("complete12", 0.1, 1.0, ("step", 0.3), ("none", 0))
    assert outcome["scope"]
    assert outcome["parts"] == [list(range(9)), [9], [10], [11]]
    assert outcome["alone"][0] is None and "shaped" not in outcome
    assert outcome["exact"]["rhythm"][0] == pytest.approx(1.0026, abs=2e-3)
    for place in (1, 2, 3):
        assert outcome["exact"]["rhythm"][place] > 1.15 * outcome["alone"][place]
    assert units.judged(outcome, "bare")[0] > 0.08


def test_nine_units_of_the_stepping_rates_do_not_rest_in_one_domain_alone():
    rates = np.linspace(1.0, 0.7, 12)
    assert units.shape_of(rates[:8], 0.1) is not None
    assert units.shape_of(rates[:9], 0.1) is None


@pytest.mark.parametrize(
    "size, full, holds, fails",
    [(2, 0.1, 0.095, 0.105), (12, 0.1, 0.54, 0.56), (12, 0.3, 0.79, 0.81)],
)
def test_with_full_relations_a_complete_medium_holds_a_wider_stepping(
    size, full, holds, fails
):
    """What a domain at rest holds when every relation inside it is full."""
    medium = np.ones((size, size)) - np.eye(size)
    for stepping, expected in ((holds, True), (fails, False)):
        rates = np.linspace(1.0, 1.0 - stepping, size)
        assert set_at_rest(rates, full * medium, EVENTS_RATIO)[3] is expected
        if size > 2:
            assert rest_as_one(rates, full, medium, EVENTS_RATIO) is None


@pytest.mark.slow
def test_what_is_outside_a_part_is_related_most_to_its_nearest_units():
    """A unit alone below a part of nine units, at a share of one."""
    found = units.exact("complete12", 0.1, 1.0, ("step", 0.3), ("none", 0))
    assert found["parts"][0] == tuple(range(9)) and found["parts"][1] == (9,)
    kept = found["relations"][9, :9] / 0.1
    assert np.all(np.diff(kept) > 0.0)
    assert kept[0] < 0.12 and kept[-1] > 0.5
