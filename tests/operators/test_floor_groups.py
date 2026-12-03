"""A group of the floor rule set as one unit of a next level.

The first tests check an identity of the form row: the relations inside a
group do not pull on it, so a group with equal forms has the row of one
unit. The others take complete groups held by the window, whose members
have different relations with the outside, and compare them with the
support of groups. Everything runs on the exact model.

The identity and the bound on the spread are proved in the chapter. The
departures in time are finite observations at the stated supports.
"""

import math

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_emission_model as model
from tests.operators._floor_group_model import (
    WeightedFloorModel,
    complete_groups,
    group_support,
    spread_bound,
)

SPAN = model.RAISED - model.SINK
PERIOD = math.log(1.0 / (1.0 - model.RATIO))
LOW_BAND = SPAN * ((1.0 - model.RATIO) ** 0.75 - (1.0 - model.RATIO))
ONE_BRIDGE = [((0, 2), (1, 0))]
RING = [((0, 2), (1, 0)), ((1, 2), (2, 0)), ((2, 2), (0, 0))]
TWO_BRIDGES = [((0, 2), (1, 0)), ((0, 1), (1, 3))]


def _at_turn(turn):
    """Form of a unit alone that has covered ``turn`` of its fall."""
    return model.SINK + SPAN * (1.0 - model.RATIO) ** turn


class _Quotient(WeightedFloorModel):
    """The support of groups, built from a full model."""

    def __init__(self, full, groups, **options):
        support, sinks, intrinsic = group_support(full, groups)
        super().__init__(support, sinks=sinks, intrinsic=intrinsic, **options)


def _held(sizes, inner, bridges, outer, turns, cycles=12, window=0.25):
    """Follow complete groups from equal forms; compare with their quotient."""
    support, groups = complete_groups(sizes, inner, bridges, outer)
    full = WeightedFloorModel(support, window=window)
    member = {unit: place for place, group in enumerate(groups) for unit in group}
    start = [_at_turn(turn) for turn in turns]
    state = np.array([start[member[unit]] for unit in range(len(member))])
    times = [[] for _group in groups]
    seen = {"spread": 0.0, "above": 0.0, "whole": True, "foreign": 0, "falling": True}
    clock = 0.0
    while min(len(emitted) for emitted in times) < cycles:
        elapsed, targets, after = full.event(state)
        for moment in np.linspace(0.0, elapsed, 30):
            forms = full.flow(state, moment)
            for group in groups:
                spread = float(np.linalg.norm(forms[group] - forms[group].mean()))
                seen["spread"] = max(seen["spread"], spread)
        before = full.flow(state, elapsed)
        seen["falling"] &= bool(np.all(full.slope(before)[list(targets)] < 0.0))
        emitting = {member[unit] for unit in targets}
        seen["foreign"] += sum(member[unit] not in emitting for unit in full.adopters)
        for place in emitting:
            took = {
                unit for unit in (*targets, *full.adopters) if member[unit] == place
            }
            seen["whole"] &= took == set(groups[place])
            mean = float(before[groups[place]].mean())
            seen["above"] = max(seen["above"], mean - model.FLOOR)
            times[place].append(clock + elapsed)
        clock += elapsed
        state = after
    quotient = _Quotient(full, groups, window=window)
    record, _state = quotient.run(start, cycles * len(groups) + 4)
    expected = [
        [clock for clock, targets in record if place in targets][:cycles]
        for place in range(len(groups))
    ]
    seen["first"] = max(abs(got[0] - want[0]) for got, want in zip(times, expected))
    seen["bound"] = max(spread_bound(full, group) for group in groups)
    return seen


def test_the_relations_inside_a_group_do_not_pull_on_it():
    """Sum of the rates over the intrinsic rates, for any forms."""
    draw = np.random.default_rng(3)
    support = nx.gnp_random_graph(9, 0.5, seed=2)
    for left, right in support.edges:
        support[left][right]["weight"] = float(draw.uniform(0.02, 0.2))
    sinks, rates = draw.uniform(0.5, 1.5, 9), draw.uniform(0.6, 1.4, 9)
    full = WeightedFloorModel(support, sinks=sinks, intrinsic=rates)
    forms = model.FLOOR + model.BOOST * draw.uniform(0.05, 0.95, 9)
    group = [1, 4, 5, 7]
    outside = [unit for unit in range(9) if unit not in group]
    assert np.count_nonzero(full.between[np.ix_(group, group)]) >= 4
    pull = sum(
        sinks[unit] * (full.sink - forms[unit])
        + sum(
            full.between[unit, other] * (forms[other] - forms[unit])
            for other in outside
        )
        for unit in group
    )
    assert float((full.slope(forms)[group] / rates[group]).sum()) == pytest.approx(
        pull, abs=1e-12
    )


def test_a_group_with_equal_forms_has_the_row_of_one_unit():
    """Unequal rates, sinks and outside relations: the inverse rates add."""
    draw = np.random.default_rng(8)
    support = nx.gnp_random_graph(10, 0.6, seed=5)
    for left, right in support.edges:
        support[left][right]["weight"] = float(draw.uniform(0.02, 0.2))
    sinks, rates = draw.uniform(0.5, 1.5, 10), draw.uniform(0.6, 1.4, 10)
    full = WeightedFloorModel(support, sinks=sinks, intrinsic=rates)
    groups = [[0, 3, 4], [1, 2, 6, 9], [5], [7, 8]]
    level = model.FLOOR + model.BOOST * draw.uniform(0.05, 0.95, len(groups))
    forms = np.empty(10)
    for group, form in zip(groups, level):
        forms[group] = form
    slopes = full.slope(forms)
    quotient = _Quotient(full, groups)
    assert quotient.intrinsic[1] == pytest.approx(1.0 / (1.0 / rates[groups[1]]).sum())
    assert quotient.sinks[1] == pytest.approx(sinks[groups[1]].sum())
    for place, group in enumerate(groups):
        weighted = (slopes[group] / rates[group]).sum() / (1.0 / rates[group]).sum()
        assert quotient.slope(level)[place] == pytest.approx(weighted, abs=1e-12)
    # The members do not share that rate: the forms of a group then part.
    assert float(np.ptp(slopes[groups[1]])) > 1e-3


def test_balanced_groups_of_unequal_size_run_as_two_units():
    """A complete bipartite support of two and three units."""
    support = nx.complete_bipartite_graph(2, 3)
    nx.set_edge_attributes(support, 0.12, "weight")
    full = WeightedFloorModel(support)
    groups = [[0, 1], [2, 3, 4]]
    quotient = _Quotient(full, groups)
    assert quotient.intrinsic.tolist() == pytest.approx([1 / 2, 1 / 3])
    assert quotient.sinks.tolist() == [2.0, 3.0]
    assert quotient.between[0, 1] == pytest.approx(6 * 0.12)
    start = (model.RAISED - 0.11, model.RAISED - 0.3)
    forms = [start[0]] * 2 + [start[1]] * 3
    record, final = full.run(forms, 40)
    expected, _final = quotient.run(start, 40)
    for (clock, targets), (wanted, emitting) in zip(record, expected):
        assert clock == pytest.approx(wanted, abs=1e-9)
        assert set(targets) == {unit for place in emitting for unit in groups[place]}
    assert float(np.ptp(final[:2])) < 1e-9 and float(np.ptp(final[2:])) < 1e-9


@pytest.mark.parametrize(
    "sizes, inner, bridges, outer, turns, certified",
    [
        ((3, 3), 0.3, ONE_BRIDGE, 0.2, (0.1, 0.6), True),
        ((3, 3), 3.0, ONE_BRIDGE, 0.2, (0.1, 0.6), True),
        ((3, 4), 0.3, TWO_BRIDGES, 0.15, (0.1, 0.6), True),
        ((3, 3), 0.01, ONE_BRIDGE, 0.2, (0.1, 0.6), False),
        ((3, 3, 3), 0.3, RING, 0.2, (0.05, 0.4, 0.7), False),
    ],
)
def test_the_spread_of_a_held_group_stays_inside_its_bound(
    sizes, inner, bridges, outer, turns, certified
):
    seen = _held(sizes, inner, bridges, outer, turns)
    assert seen["falling"] and seen["foreign"] == 0
    assert 0.0 < seen["spread"] <= seen["bound"]
    # The group emits when its lowest member is at the floor.
    assert 0.0 < seen["above"] <= seen["bound"]
    # The bound inside the low band of the window is sufficient, not necessary.
    assert (math.sqrt(2.0) * seen["bound"] <= LOW_BAND) == certified
    assert seen["whole"]


def test_without_the_window_a_group_does_not_emit_as_one():
    held = _held((3, 3), 0.3, ONE_BRIDGE, 0.2, (0.1, 0.6), cycles=6)
    free = _held((3, 3), 0.3, ONE_BRIDGE, 0.2, (0.1, 0.6), cycles=6, window=None)
    assert held["whole"] and not free["whole"]


def test_a_held_group_emits_close_to_the_unit_of_its_quotient():
    """Departure of the first emissions, in periods of a unit alone."""
    errors = [
        _held((3, 3), inner, ONE_BRIDGE, 0.2, (0.1, 0.6), cycles=2)["first"] / PERIOD
        for inner in (0.3, 1.0, 3.0, 10.0, 30.0)
    ]
    assert errors == sorted(errors, reverse=True)
    assert 0.008 < errors[0] < 0.012 and 0.0003 < errors[-1] < 0.0006
    weak = _held((3, 3), 0.3, ONE_BRIDGE, 0.05, (0.1, 0.6), cycles=2)["first"]
    strong = _held((3, 3), 0.3, ONE_BRIDGE, 0.4, (0.1, 0.6), cycles=2)["first"]
    assert weak / PERIOD < 0.003 < 0.015 < strong / PERIOD
