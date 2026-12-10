"""The rule of resonant relations read on the stage of a unit.

Under the floor on pressure and at the adopted sink ratio. A unit keeps the
time of its last emission and its last period, and its stage is the time
since that emission over that period. For a unit alone the stage is the
angle of its form. Units that emit as one share it, where the angles of
their forms differ. Under the rule read on the stage a set at rest keeps
every relation full, a unit outside it is related equally to each of its
units, and a pair holds the slowdown that a held relation holds. On parts of
equal units the two reduced laws repeat the exact model.

Research evidence for the floor rule set; the set is not canonical. The
exact models run no engine code.
"""

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_domain_units as units
from tests.operators import _floor_emission_model as model
from tests.operators import _floor_stage_units as stage
from tests.operators._floor_pressure_sweep import EVENTS_RATIO
from tests.operators._floor_resonant_relation_model import rest_as_one


def _complete(size, relation):
    support = nx.complete_graph(size)
    nx.set_edge_attributes(support, relation, "weight")
    return support


def _system(support, rates, full, step):
    return stage.StageRelationModel(
        support,
        full=full,
        step=step,
        intrinsic=rates,
        ratio=EVENTS_RATIO,
        record=False,
    )


@pytest.mark.parametrize("rate", [1.0, 0.6])
def test_the_stage_of_a_unit_alone_is_the_angle_of_its_form(rate):
    system = _system(nx.empty_graph(1), (rate,), 0.1, 1.0)
    state = np.array([model.FLOOR + 0.3 * model.BOOST])
    assert system.stages(state)[0] == pytest.approx(system.angles(state)[0])
    for _ in range(3):
        _elapsed, _fired, state = system.event(state)
    assert system.period[0] == pytest.approx(1.0 / rate, rel=1e-12)
    for share in (0.2, 0.5, 0.8):
        later = system.flow(state, share / rate)
        system.clock += share / rate
        assert system.stages(later)[0] == pytest.approx(share, abs=1e-9)
        assert system.angles(later)[0] == pytest.approx(share, abs=1e-9)
        system.clock -= share / rate


@pytest.mark.parametrize(
    "size, stepping, full, angles_rest",
    [(5, 0.3, 0.1, False), (12, 0.5, 0.1, False), (7, 0.1, 0.03, True)],
)
def test_a_set_at_rest_keeps_every_relation_full(size, stepping, full, angles_rest):
    """Its units share one stage, and the angles of their forms differ."""
    rates = np.linspace(1.0, 1.0 - stepping, size)
    system = _system(_complete(size, full), rates, full, 1.0)
    state, clock, joint, sizes = np.full(size, model.RAISED), 0.0, [], []
    for _ in range(40 * size):
        elapsed, fired, state = system.event(state)
        clock += elapsed
        sizes.append(len(fired))
        if len(fired) == size:
            joint.append(clock)
    assert sizes[-20:] == [size] * 20
    inside = system.between[np.triu_indices(size, 1)]
    assert np.allclose(inside, full, atol=1e-12)
    solved = stage.rest_with_full_relations(rates, full)
    assert (joint[-1] - joint[-11]) / 10 == pytest.approx(solved[0], abs=1e-7)
    assert np.ptp(system.last) == 0.0 and np.ptp(system.period) < 1e-9
    assert np.ptp(system.stages(state)) < 1e-9
    assert np.ptp(system.angles(state)) > 0.3 * stepping
    medium = np.ones((size, size)) - np.eye(size)
    assert (rest_as_one(rates, full, medium, EVENTS_RATIO) is not None) is angles_rest


@pytest.mark.parametrize("step", [1.0, 0.1])
def test_a_unit_outside_is_related_equally_to_the_units_of_a_set(step):
    rates = np.array([1.0, 0.96, 0.92, 0.88, 0.84, 0.45])
    system = _system(_complete(6, 0.0), rates, 0.1, step)
    state = np.array([model.RAISED] * 5 + [model.FLOOR + 0.6 * model.BOOST])
    widest, kept = 0.0, []
    for count in range(900):
        _elapsed, fired, state = system.event(state)
        if count >= 600:
            assert not set(fired) & set(range(5)) or set(range(5)) <= set(fired)
            widest = max(widest, float(np.ptp(system.between[5, :5])))
            kept.append(system.between[5, 0])
    assert widest < 1e-12
    assert max(kept) > 0.02
    assert np.allclose(system.between[:5, :5][np.triu_indices(5, 1)], 0.1, atol=1e-9)


@pytest.mark.parametrize(
    "full, holds, fails", [(0.1, 0.09, 0.11), (0.3, 0.2, 0.27), (0.05, 0.045, 0.06)]
)
def test_a_pair_holds_the_slowdown_that_a_held_relation_holds(full, holds, fails):
    for slower, together in ((holds, True), (fails, False)):
        solved = stage.rest_with_full_relations((1.0, 1.0 - slower), full)
        assert (solved is not None) is together
        pair = nx.path_graph(2)
        pair[0][1]["weight"] = full
        system = _system(pair, (1.0, 1.0 - slower), full, 1.0)
        state, joint = np.full(2, model.RAISED), 0
        for count in range(500):
            _elapsed, fired, state = system.event(state)
            joint += count >= 300 and len(fired) == 2
        assert (joint == 200) is together
        if together:
            assert system.between[0, 1] == pytest.approx(full, abs=1e-12)


@pytest.mark.parametrize(
    "size, full, holds, fails",
    [(12, 0.1, 0.54, 0.56), (24, 0.3, 0.89, 0.91), (12, 0.03, 0.26, 0.28)],
)
def test_the_stepping_that_a_complete_medium_holds_under_the_stage_rule(
    size, full, holds, fails
):
    assert stage.rest_with_full_relations(np.linspace(1.0, 1.0 - holds, size), full)
    assert (
        stage.rest_with_full_relations(np.linspace(1.0, 1.0 - fails, size), full)
        is None
    )


def test_the_level_of_a_part_under_the_stage_rule():
    rates = np.linspace(1.0, 0.7, 5)
    assert stage.level_of(rates, 0.1) / units.LEVEL == pytest.approx(1.3014, abs=1e-3)
    assert stage.level_of(rates[:1], 0.1) == units.LEVEL
    assert stage.level_of(np.full(4, 0.8), 0.1) == pytest.approx(units.LEVEL, abs=1e-9)
    assert stage.level_of(np.linspace(1.0, 0.3, 5), 0.1) is None


@pytest.mark.parametrize(
    "sizes, rates, full, step",
    [
        ((5, 7), (1.0, 0.7), 0.1, 1.0),
        ((3, 3, 2, 4), (1.0, 0.83, 0.61, 0.47), 0.03, 0.05),
        ((2, 3, 4), (1.0, 0.8, 0.55), 0.1, 0.3),
    ],
)
def test_on_parts_of_equal_units_both_laws_repeat_the_exact_model(
    sizes, rates, full, step
):
    intrinsic = np.concatenate([[rate] * count for rate, count in zip(rates, sizes)])
    edges = np.cumsum((0,) + sizes)
    parts = tuple(tuple(range(low, high)) for low, high in zip(edges, edges[1:]))
    system = _system(_complete(len(intrinsic), 0.0), intrinsic, full, step)
    heights = (0.93, 0.41, 0.67, 0.22)
    state = np.concatenate(
        [
            [model.FLOOR + model.BOOST * heights[place]] * count
            for place, count in enumerate(sizes)
        ]
    )
    for _ in range(40):
        _elapsed, _targets, state = system.event(state)
    opening = (state.copy(), system.between.copy())
    memory = (system.last - system.clock, system.period.copy())
    record, clock, total = [], 0.0, np.zeros_like(system.between)
    for _ in range(120):
        before = system.between.copy()
        elapsed, targets, state = system.event(state)
        clock += elapsed
        total += before * elapsed
        units._note(record, clock, elapsed, targets)
    times, whole = units.emissions(record, parts)
    assert all(whole)
    for part in parts:
        assert np.ptp(memory[0][list(part)]) == 0.0
    summed = units.reduce(parts, intrinsic, opening[0], total / clock)[3]
    alone = tuple((place,) for place in range(len(parts)))
    for levels in (
        None,
        [stage.level_of(intrinsic[list(part)], full) for part in parts],
    ):
        again, relations = stage.reduced(
            parts,
            intrinsic,
            opening,
            memory,
            full=full,
            step=step,
            horizon=clock,
            levels=levels,
        )
        mine = units.emissions(again, alone)[0]
        assert [len(found) for found in mine] == [len(found) for found in times]
        assert np.allclose(np.concatenate(mine), np.concatenate(times), atol=1e-8)
        assert np.allclose(relations, summed, atol=1e-9)


def test_the_grid_is_the_declared_one():
    found = stage.tasks()
    assert len(found) == 288
    assert {task[0] for task in found} == {"complete12", "complete24"}
    assert {task[1] for task in found} == {0.03, 0.05, 0.1, 0.3}
    assert {task[2] for task in found} == {1.0, 0.1, 0.01}
    assert {task[3] for task in found} == set(units.KINDS)
    assert {task[4] for task in found} == {("none", 0), ("none", 1)}
    assert (stage.WINDOW, stage.WINDOWS, stage.AFTER) == (100, 12, 3)


@pytest.mark.slow
def test_a_cell_where_a_part_with_a_memory_is_a_unit_with_its_own_level():
    """Eleven units in one part and one alone, which keep four for three."""
    outcome = stage.run("complete12", 0.1, 0.1, ("step", 0.3), ("none", 0))
    assert outcome["scope"] and outcome["same_memory"] and outcome["unequal"] < 1e-6
    assert outcome["parts"] == [list(range(11)), [11]]
    assert outcome["spread"][0] == pytest.approx(0.273, abs=1e-3)
    assert outcome["exact"]["rhythm"] == pytest.approx([0.9915, 0.7437], abs=2e-3)
    assert outcome["exact"]["ratio"] == [[0, 1, 4, 3]] == outcome["shaped"]["ratio"]
    bare, shaped = units.judged(outcome, "bare"), units.judged(outcome, "shaped")
    assert shaped[0] < 0.002 and shaped[1] and bare[0] > 0.1
    for mine, alone in zip(outcome["exact"]["rhythm"], outcome["alone"]):
        assert mine > alone


@pytest.mark.slow
def test_a_cell_where_the_shaped_law_repeats_the_ratio_of_two_parts():
    outcome = stage.run("complete12", 0.1, 0.1, ("draw", 0.3, 73), ("none", 0))
    assert outcome["scope"] and outcome["same_memory"]
    assert [len(part) for part in outcome["parts"]] == [1, 7, 4]
    assert outcome["exact"]["ratio"] == [[1, 2, 2, 3]] == outcome["shaped"]["ratio"]
    shaped = units.judged(outcome, "shaped")
    assert shaped[0] < units.RHYTHM and shaped[1] and shaped[2] < units.RELATION
    assert units.judged(outcome, "bare")[0] > 0.1


@pytest.mark.slow
def test_a_cell_where_the_rule_joins_every_unit_of_a_wide_stepping():
    outcome = stage.run("complete12", 0.3, 1.0, ("step", 0.6), ("none", 0))
    assert outcome["parts"] == [list(range(12))]
    assert outcome["viable"] and outcome["same_memory"] and not outcome["scope"]
    assert outcome["spread"][0] == pytest.approx(0.6)


GATE = 0.25


@pytest.mark.parametrize(
    "size, full, holds, fails",
    [(12, 0.1, 0.25, 0.27), (24, 0.3, 0.27, 0.30), (6, 0.03, 0.13, 0.15)],
)
def test_with_the_gate_a_complete_medium_holds_a_stepping_of_a_quarter(
    size, full, holds, fails
):
    """Or less, where the tolerance of a full relation is what limits it."""
    inside = np.linspace(1.0, 1.0 - holds, size)
    beyond = np.linspace(1.0, 1.0 - fails, size)
    assert stage.rest_with_full_relations(inside, full, GATE) is not None
    assert stage.rest_with_full_relations(beyond, full, GATE) is None
    period = stage.rest_with_full_relations(inside, full, GATE)[0]
    assert inside.min() * period >= 1.0 - GATE
    assert stage.level_of(beyond, full, GATE) is None


@pytest.mark.parametrize("full", [0.3, 0.9])
def test_with_the_gate_a_pair_holds_no_more_than_a_quarter(full):
    for slower, together in ((0.2, True), (0.27, False)):
        rates = (1.0, 1.0 - slower)
        assert (
            stage.rest_with_full_relations(rates, full, GATE) is not None
        ) is together
        pair = nx.path_graph(2)
        pair[0][1]["weight"] = full
        system = stage.StageRelationModel(
            pair,
            full=full,
            step=1.0,
            intrinsic=rates,
            ratio=EVENTS_RATIO,
            record=False,
            band=GATE,
        )
        state, joint = np.full(2, model.RAISED), 0
        for count in range(600):
            _elapsed, fired, state = system.event(state)
            joint += count >= 400 and len(fired) == 2
        assert (joint == 200) is together
    assert stage.rest_with_full_relations((1.0, 0.73), 0.9) is not None


def test_a_unit_opened_early_in_its_own_cycle_keeps_its_own_period():
    """A refusal, and no break while the unit holds its own period."""
    pair = nx.path_graph(2)
    pair[0][1]["weight"] = 0.9
    system = stage.StageRelationModel(
        pair,
        full=0.9,
        step=0.0,
        intrinsic=(1.0, 0.5),
        ratio=EVENTS_RATIO,
        record=False,
        band=GATE,
    )
    state, emitted = np.full(2, model.RAISED), 0
    while emitted < 2:
        _elapsed, fired, state = system.event(state)
        emitted += 1 in fired
    assert system.own[1] == pytest.approx(2.0)
    assert system.period[1] == system.own[1]
    assert system.refusals >= 1 and system.breaks == 0
    assert system.period[0] != system.own[0] or system.refusals > 1
    alone = stage.StageRelationModel(
        nx.empty_graph(1),
        full=0.1,
        intrinsic=(0.7,),
        ratio=EVENTS_RATIO,
        record=False,
        band=GATE,
    )
    form = np.array([model.RAISED])
    for _ in range(5):
        _elapsed, _fired, form = alone.event(form)
    assert alone.refusals == 0 and alone.period[0] == pytest.approx(alone.own[0])


@pytest.mark.parametrize("stepping, sizes", [(0.2, [5]), (0.3, [4, 1])])
def test_five_units_keep_or_lose_their_slowest_by_the_gate(stepping, sizes):
    rates = np.linspace(1.0, 1.0 - stepping, 5)
    system = stage.StageRelationModel(
        _complete(5, 0.1),
        full=0.1,
        step=1.0,
        intrinsic=rates,
        ratio=EVENTS_RATIO,
        record=False,
        band=GATE,
    )
    state, record, clock = np.full(5, model.RAISED), [], 0.0
    for count in range(1500):
        elapsed, fired, state = system.event(state)
        clock += elapsed
        if count >= 1000:
            units._note(record, clock, elapsed, fired)
    parts = units.together(record, 5)
    assert [len(part) for part in parts] == sizes
    rhythm = units.rhythm(units.emissions(record, parts)[0][0])
    assert rates[list(parts[0])].min() >= (1.0 - GATE) * rhythm
    assert (system.refusals == 0) is (stepping == 0.2)


def test_a_write_of_a_relation_moves_pressure_between_two_units_and_makes_none():
    """With every form held, the outflows of its two units change by opposites."""
    random = np.random.default_rng(3)
    size = 6
    support = nx.complete_graph(size)
    for left, right in support.edges:
        support[left][right]["weight"] = float(random.uniform(0.0, 0.3))
    rates = random.uniform(0.6, 1.0, size)
    system = _system(support, rates, 0.3, 1.0)
    state = model.FLOOR + model.BOOST * random.uniform(0.1, 0.9, size)
    before = system.outflow(state).copy()
    content = (system.slope(state) / rates).sum()
    system.between[1, 4] = system.between[4, 1] = system.between[1, 4] + 0.07
    system._rewire()
    change = system.outflow(state) - before
    assert change[1] == pytest.approx(0.07 * (state[1] - state[4]), rel=1e-12)
    assert change[4] == pytest.approx(-change[1], rel=1e-12)
    assert np.abs(np.delete(change, [1, 4])).max() == 0.0
    assert change.sum() == pytest.approx(0.0, abs=1e-15)
    assert (system.slope(state) / rates).sum() == pytest.approx(content, rel=1e-12)


@pytest.mark.parametrize("step", [1.0, 0.1])
def test_two_units_of_disparate_rhythm_lose_their_relation(step):
    """And it is not rebuilt: rates of 1 and 0.6 with a full conductance of 0.9."""
    pair = nx.path_graph(2)
    pair[0][1]["weight"] = 0.9
    system = stage.StageRelationModel(
        pair,
        full=0.9,
        step=step,
        intrinsic=(1.0, 0.6),
        ratio=EVENTS_RATIO,
        record=False,
        band=GATE,
        rhythm=True,
    )
    state, kept, late = np.full(2, model.RAISED), [], 0
    for count in range(800):
        refused = system.refusals
        _elapsed, _fired, state = system.event(state)
        if count >= 400:
            kept.append(system.between[0, 1])
            late += system.refusals > refused
    assert max(kept) < 1e-9
    assert late == 0


@pytest.mark.parametrize(
    "full, forms, fails", [(0.1, 0.07, 0.075), (0.3, 0.13, 0.14), (0.05, 0.04, 0.046)]
)
def test_the_slowdown_up_to_which_a_pair_forms_under_the_write(full, forms, fails):
    """Two units on their own periods read the weight of those periods."""
    for slower, holds in ((forms, True), (fails, False)):
        relation = full * (1.0 - slower / GATE)
        found = stage.rest_with_full_relations((1.0, 1.0 - slower), relation)
        assert (found is not None) is holds
    assert stage.rest_with_full_relations((1.0, 1.0 - fails), full) is not None


def test_twelve_units_end_in_parts_of_close_rates_that_are_unrelated():
    """A stepping of 0.5 at a share of one, started together with full relations.

    Two parts whose rhythms differ by more than a quarter keep no relation.
    """
    rates = np.linspace(1.0, 0.5, 12)
    system = stage.StageRelationModel(
        _complete(12, 0.1),
        full=0.1,
        step=1.0,
        intrinsic=rates,
        ratio=EVENTS_RATIO,
        record=False,
        band=GATE,
        rhythm=True,
    )
    state, record, clock = np.full(12, model.RAISED), [], 0.0
    for count in range(3000):
        elapsed, fired, state = system.event(state)
        clock += elapsed
        if count >= 2000:
            units._note(record, clock, elapsed, fired)
    parts = units.together(record, 12)
    assert [len(part) for part in parts] == [5, 4, 2, 1]
    times, whole = units.emissions(record, parts)
    assert all(whole) and system.refusals == 0
    for part, found in zip(parts, times):
        assert rates[list(part)].min() >= (1.0 - GATE) * units.rhythm(found)
        inside = system.between[np.ix_(list(part), list(part))]
        assert np.allclose(inside[~np.eye(len(part), dtype=bool)], 0.1, atol=1e-9)
    rhythms = [units.rhythm(found) for found in times]
    apart = 0
    for at, left in enumerate(parts):
        for other, right in enumerate(parts[at + 1 :], at + 1):
            closeness = min(rhythms[at], rhythms[other]) / max(
                rhythms[at], rhythms[other]
            )
            kept = system.between[np.ix_(list(left), list(right))].max()
            # The weight of two periods bounds what two parts can keep.
            assert kept <= 0.1 * max(0.0, 1.0 - (1.0 - closeness) / GATE) + 2e-3
            if closeness < 0.7:
                apart += 1
                assert kept < 1e-9
    assert apart == 3


@pytest.mark.slow
def test_a_cell_where_the_gate_keeps_two_parts_where_the_memory_joined_all():
    """The medium of 12 at a stepping of 0.3 and a full conductance of 0.3."""
    task = ("complete12", 0.3, 0.1, ("step", 0.3), ("none", 0))
    alone = stage.run(*task)
    gated = stage.run(*task, band=GATE)
    assert alone["parts"] == [list(range(12))]
    assert len(gated["parts"]) > 1
    assert all(spread <= 0.27 for spread in gated["spread"])
    assert stage.rest_with_full_relations(np.linspace(1.0, 0.7, 12), 0.3) is not None
    assert stage.rest_with_full_relations(np.linspace(1.0, 0.7, 12), 0.3, GATE) is None


@pytest.mark.slow
def test_a_cell_where_the_gate_settles_and_a_part_is_a_unit():
    """Drawn rates of spread 0.3 at a weak conductance and a slow share."""
    outcome = stage.run(
        "complete12", 0.05, 0.01, ("draw", 0.3, 72), ("none", 0), band=GATE
    )
    assert outcome["scope"] and outcome["refusals"][1] == 0
    assert outcome["same_memory"] and outcome["unequal"] < 1e-6
    assert outcome["slowest"] >= 1.0 - GATE
    shaped = units.judged(outcome, "shaped")
    assert shaped[0] < units.RHYTHM and shaped[1]


@pytest.mark.slow
def test_a_cell_where_the_three_contracts_leave_three_unrelated_parts():
    """The wide stepping at a strong conductance, which a memory alone joined."""
    outcome = stage.run(
        "complete12", 0.3, 1.0, ("step", 0.6), ("none", 0), band=GATE, rhythm=True
    )
    assert outcome["scope"] and outcome["refusals"][1] == 0
    assert [len(part) for part in outcome["parts"]] == [5, 4, 3]
    assert max(outcome["spread"]) < GATE and outcome["slowest"] >= 1.0 - GATE
    assert outcome["exact"]["rhythm"] == pytest.approx(
        [0.9878, 0.7198, 0.5052], abs=2e-3
    )
    relations = outcome["exact"]["relation"]
    assert max(relations[0][1], relations[0][2], relations[1][2]) < 1e-9
    assert outcome["disparate"][0] == 1 and outcome["disparate"][1] < 1e-9
    shaped = units.judged(outcome, "shaped")
    assert shaped[0] < 1e-6 and shaped[1]
    assert units.judged(outcome, "bare")[0] > 0.05


@pytest.mark.slow
def test_a_cell_where_parts_of_close_rhythm_stay_related_and_keep_a_ratio():
    outcome = stage.run(
        "complete12", 0.1, 0.01, ("step", 0.3), ("none", 0), band=GATE, rhythm=True
    )
    assert outcome["scope"] and outcome["refusals"] == [0, 0]
    assert [len(part) for part in outcome["parts"]] == [8, 3, 1]
    assert outcome["exact"]["ratio"] == [[1, 2, 10, 9]] == outcome["shaped"]["ratio"]
    relations = outcome["exact"]["relation"]
    assert relations[0][2] < 1e-9 < relations[0][1] < relations[1][2]
    shaped = units.judged(outcome, "shaped")
    assert shaped[0] < 0.002 and shaped[1]
