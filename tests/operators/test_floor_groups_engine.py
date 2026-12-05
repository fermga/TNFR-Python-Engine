"""Groups of the floor rule set in the research law.

The research law runs a support of groups as it runs a support of units. A
group of equal units is there one unit with the sum of their sink
conductances, the sum of their conductances to each other group and the
intrinsic rate of one of them over their number. No engine code changes for
it. The exact model gives the expected values and runs no engine code.
"""

import math
import warnings

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_emission_model as model
from tests.operators._floor_group_model import (
    WeightedFloorModel,
    complete_groups,
    group_support,
)
from tnfr.constants.canonical import DELTA_PHI_MAX
from tnfr.research.floor_emission import (
    prepare_floor_units,
    run_floor_emission,
    set_capacity_by_total_conductance,
)

QUARTER = DELTA_PHI_MAX / (2.0 * math.pi)


def _engine(support, forms, sinks=None, intrinsic=None):
    """Units on ``support`` with its conductances, sink conductances and rates."""
    units = tuple(support)
    graph = prepare_floor_units(
        support, coupling=1.0, sink=model.SINK, forms=list(forms), boost=model.BOOST
    )
    for left, right, weight in support.edges(data="weight"):
        graph[left][right]["weight"] = weight
    for unit, weight in zip(units, sinks or (1.0,) * len(units)):
        graph[unit][("sink", unit)]["weight"] = weight
    set_capacity_by_total_conductance(
        graph, dict(zip(units, intrinsic or (1.0,) * len(units)))
    )
    return graph


def _run(graph, horizon, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return run_floor_emission(
            graph,
            floor=model.FLOOR,
            boost=model.BOOST,
            horizon=horizon,
            step=0.02,
            **options,
        )


def test_the_research_law_runs_balanced_groups_as_the_units_of_their_quotient():
    """A complete bipartite support of two and three units, and its two groups."""
    support = nx.complete_bipartite_graph(2, 3)
    nx.set_edge_attributes(support, 0.12, "weight")
    groups = [[0, 1], [2, 3, 4]]
    start = (model.RAISED - 0.11, model.RAISED - 0.3)
    level, sinks, intrinsic = group_support(WeightedFloorModel(support), groups)
    assert (sinks, intrinsic) == ([2.0, 3.0], pytest.approx([1 / 2, 1 / 3]))
    exact = WeightedFloorModel(level, sinks=sinks, intrinsic=intrinsic)
    expected = exact.trace(start, 10)
    horizon = expected[-1][0] + 0.004

    below = _run(_engine(support, [start[0]] * 2 + [start[1]] * 3), horizon)
    above = _run(_engine(level, start, sinks, intrinsic), horizon)

    assert len(below.events) == len(above.events) == len(expected)
    for unit_event, group_event, (clock, emitting, _receivers, after) in zip(
        below.events, above.events, expected
    ):
        assert group_event.time == pytest.approx(clock, abs=1e-7)
        assert unit_event.time == pytest.approx(clock, abs=1e-7)
        assert group_event.targets == emitting
        assert set(unit_event.targets) == {
            unit for place in emitting for unit in groups[place]
        }
        assert group_event.forms_after == pytest.approx(after, abs=1e-7)
        for place, group in enumerate(groups):
            for unit in group:
                assert unit_event.forms_after[unit] == pytest.approx(
                    after[place], abs=1e-7
                )


def test_the_research_law_holds_groups_with_unequal_outside_relations():
    """Two complete groups of three joined by one relation, with the window."""
    support, groups = complete_groups((3, 3), 0.3, [((0, 2), (1, 0))], 0.2)
    span = model.RAISED - model.SINK
    forms = [
        model.SINK + span * (1.0 - model.RATIO) ** turn
        for turn in (0.1, 0.6)
        for _unit in range(3)
    ]
    exact = WeightedFloorModel(support, window=QUARTER)
    state, clock, expected = np.array(forms), 0.0, []
    for _ in range(8):
        elapsed, targets, state = exact.event(state)
        clock += elapsed
        expected.append((clock, targets, exact.adopters, state.copy()))

    result = _run(_engine(support, forms), expected[-1][0] + 0.004, holding=QUARTER)

    assert len(result.events) == len(expected)
    for event, (clock, targets, taken, after) in zip(result.events, expected):
        assert event.time == pytest.approx(clock, abs=1e-7)
        assert event.targets == targets
        assert event.held == taken
        assert event.forms_after == pytest.approx(after, abs=1e-7)
        # Every emission is that of a whole group, led by its free members.
        assert set(event.targets) | set(event.held) in (set(groups[0]), set(groups[1]))
        assert not {2, 3} & set(event.targets)
