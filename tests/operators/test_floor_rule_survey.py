"""What the propositions of the floor rule set share (Proposition 63).

The survey of the rules that the set lacks proves five statements: the
exchange leaves one free number, the rates hold no state beyond the counts
of the emissions, a unit that holds no relation lives one unit of its own
time between two emissions, the share reading of the exchange has the same
steps at every level, and a write that reads circles writes no more
dimensions than it reads circles.

Research evidence for the floor rule set; the set is not canonical. The
statements are derived or observed on exact models at stated parameters. The
[module](_floor_rule_survey.py) owns the model of the share reading and the
helpers. One test runs the coarse-graining certificate of the engine on cuts
of a medium, and no other engine code runs here.
"""

import math

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_rule_survey as rs
from tests.operators._floor_pressure_sweep import start
from tests.operators._floor_proportions import ProportionExchangeModel
from tnfr.constants.aliases import ALIAS_EPI, ALIAS_VF
from tnfr.constants.canonical import NUL_SCALE_FACTOR, VAL_SCALE_FACTOR
from tnfr.physics.structural_morphism import certify_epi_coarse_graining

RISE = rs.RISE
STEP = math.log(RISE)


def _rates(size):
    return np.linspace(1.0, 1.3, size)


def test_the_registered_lowering_is_not_the_reciprocal_of_the_rise():
    """Keeping the product of a pair is a premise: the registered factors lose it."""
    assert RISE == VAL_SCALE_FACTOR
    lost = VAL_SCALE_FACTOR * NUL_SCALE_FACTOR
    assert lost == pytest.approx(1.0 - 1.0 / (16.0 * math.pi**2), rel=1e-12)
    assert lost < 1.0 < RISE


@pytest.mark.parametrize("model", [ProportionExchangeModel, rs.ShareExchangeModel])
def test_a_unit_with_no_relation_lives_one_unit_of_own_time(model):
    """Whatever the emissions of its pairs, under either reading."""
    system = rs.units_on(nx.cycle_graph(6), _rates(6), model=model, full=0.0)
    found, _most, _state = rs.lived(system, start(6, 3), 180)
    assert len(found) > 100
    assert max(abs(own - 1.0) for _unit, own in found) < 1e-7
    assert float(np.ptp(np.log(system.intrinsic))) > 1e-3


def test_a_unit_that_holds_relations_lives_another_own_time():
    """With relations the own time of a cycle is no longer one for every unit."""
    system = rs.units_on(nx.complete_graph(6), _rates(6), full=0.3)
    found, _most, _state = rs.lived(system, start(6, 3), 240)
    assert max(abs(own - 1.0) for _unit, own in found) > 1e-3


def test_the_sum_reading_moves_a_unit_by_its_pairs_and_the_share_reading_by_a_step():
    graph = nx.complete_graph(8)
    as_it_stands = rs.units_on(graph, _rates(8), full=0.0)
    _found, most, _state = rs.lived(as_it_stands, start(8, 1), 60)
    assert most == pytest.approx(7.0 * STEP, rel=1e-9)
    shared = rs.units_on(graph, _rates(8), model=rs.ShareExchangeModel, full=0.0)
    _found, most, _state = rs.lived(shared, start(8, 1), 60)
    assert most <= STEP * (1.0 + 1e-12)
    assert most == pytest.approx(STEP, rel=1e-9)


def test_the_share_reading_keeps_the_rates_to_the_power_of_their_pairs():
    graph = nx.wheel_graph(7)
    system = rs.units_on(graph, _rates(7), model=rs.ShareExchangeModel, full=0.0)
    ends = np.array([graph.degree[unit] for unit in system.nodes], dtype=float)
    assert sorted(set(ends.tolist())) == [3.0, 6.0]
    began = np.log(system.intrinsic)
    _found, _most, _state = rs.lived(system, start(7, 2), 200)
    moved = np.log(system.intrinsic) - began
    assert abs(float(ends @ moved)) < 1e-10
    assert abs(float(moved.sum())) > 1e-3


def test_the_share_reading_counts_the_emissions_of_the_pairs_over_the_pairs():
    graph = nx.wheel_graph(7)
    system = rs.units_on(graph, _rates(7), model=rs.ShareExchangeModel, full=0.0)
    began = np.log(system.intrinsic)
    _found, _most, _state = rs.lived(system, start(7, 2), 200)
    counts = np.array(system.emitted, dtype=float)
    where = {unit: at for at, unit in enumerate(system.nodes)}
    for unit in system.nodes:
        others = [where[other] for other in graph.neighbors(unit)]
        told = STEP * (counts[others] - counts[where[unit]]).sum() / len(others)
        found = math.log(system.intrinsic[where[unit]]) - began[where[unit]]
        assert found == pytest.approx(told, abs=1e-10)


def test_on_equal_pairs_the_share_reading_is_the_sum_reading_at_a_root_of_the_rise():
    graph = nx.cycle_graph(8)
    shared = rs.units_on(graph, _rates(8), model=rs.ShareExchangeModel, full=0.2)
    summed = rs.units_on(graph, _rates(8), full=0.2, exchange=math.sqrt(RISE))
    one, other = start(8, 4), start(8, 4)
    for _ in range(120):
        elapsed, fired, one = shared.event(one)
        beside, also, other = summed.event(other)
        assert fired == also
        assert elapsed == pytest.approx(beside, abs=1e-8)
    assert np.allclose(shared.intrinsic, summed.intrinsic, rtol=1e-9)


def test_a_part_takes_the_share_of_its_pair_ends_that_the_emitter_holds():
    """An even cut in shares of a medium whose units have unequal pairs."""
    graph = nx.complete_multipartite_graph(2, 3, 4)
    parts = [tuple(range(0, 2)), tuple(range(2, 5)), tuple(range(5, 9))]
    system = rs.units_on(graph, np.ones(9), model=rs.ShareExchangeModel)
    began = np.log(system.intrinsic)
    system._after(system.between.copy(), system.last.copy(), parts[1])
    moved = (np.log(system.intrinsic) - began) / STEP
    ends = [sum(graph.degree[unit] for unit in part) for part in parts]
    between = [
        sum(1 for unit in parts[1] for other in part if graph.has_edge(unit, other))
        for part in parts
    ]
    assert (ends, between) == ([14, 18, 20], [6, 0, 12])
    assert np.allclose(moved[list(parts[0])], 6.0 / 14.0)
    assert np.allclose(moved[list(parts[2])], 12.0 / 20.0)
    assert np.allclose(moved[list(parts[1])], -(6.0 + 12.0) / 18.0)
    assert (
        abs(float(np.array([graph.degree[unit] for unit in range(9)]) @ moved)) < 1e-12
    )


def test_where_every_pair_can_relate_a_part_takes_the_share_of_the_units_that_emit():
    size, emitters = 12, tuple(range(7, 12))
    system = rs.units_on(
        nx.complete_graph(size), np.ones(size), model=rs.ShareExchangeModel
    )
    system._after(system.between.copy(), system.last.copy(), emitters)
    moved = np.log(system.intrinsic) / STEP
    assert np.allclose(moved[:7], len(emitters) / (size - 1.0))
    assert np.allclose(moved[7:], -7.0 / (size - 1.0))


@pytest.mark.parametrize("rise", [1.01, 1.001])
def test_units_that_take_turns_solve_the_first_order_of_their_law(rise):
    """The shares by which the others stand ahead against the logarithm of a rate."""
    step = math.log(rise)
    after = np.exp(step * np.array([0.1, -0.2, 0.25, -0.05]))
    gaps, period = rs.turns(after, rise)
    count = len(after)
    assert gaps.min() > 0.0
    for unit in range(count):
        own = sum(
            after[unit] * rise**passed * gaps[(unit + passed) % count]
            for passed in range(count)
        )
        assert own == pytest.approx(1.0, abs=1e-12)
    sums = rs.ahead(gaps)
    first = -np.log(after * period) / step
    apart = np.abs(sums - first)
    assert apart.max() <= step * (count - 1) ** 2 / 8.0 * 1.05
    assert apart.max() > step / 100.0
    place = np.concatenate([[0.0], np.cumsum(gaps)[:-1]]) / period
    spread = count * place - place.sum()
    whole = spread - sums
    assert np.allclose(whole, np.rint(whole), atol=1e-9)


def test_two_units_that_take_turns_stand_half_a_period_apart_at_equal_rates():
    gaps, period = rs.turns([1.0, 1.0], RISE)
    assert gaps[0] / period == pytest.approx(0.5)
    assert period == pytest.approx(2.0 / (1.0 + RISE))


@pytest.mark.parametrize("circles, reach", [(1, 0.01), (2, 0.05), (3, 0.14)])
def test_a_write_on_circles_writes_no_more_dimensions_than_it_reads(circles, reach):
    draw = np.random.default_rng(11 + circles)
    points = draw.uniform(0.0, 1.0, (300, circles))
    graph = rs.written(points, reach)
    most = max(degree for _unit, degree in graph.degree)
    assert most >= 2
    for unit in range(0, 300, 15):
        for steps in range(1, 8):
            assert rs.reached(graph, unit, steps) <= (most + 1) * (2 * steps) ** circles
    piece = max(nx.connected_components(graph), key=len)
    assert len(piece) > 30
    for unit in sorted(piece)[::7]:
        far = max(nx.single_source_shortest_path_length(graph, unit).values())
        assert far >= 0.5 * (len(piece) / (most + 1.0)) ** (1.0 / circles)


def test_a_fixed_reach_bounds_the_steps_and_not_the_pairs():
    """The same write at a fixed reach: more units give more pairs, not more steps."""
    draw = np.random.default_rng(5)
    steps, pairs = [], []
    for size in (60, 240, 960):
        graph = rs.written(draw.uniform(0.0, 1.0, size), 0.25)
        assert nx.is_connected(graph)
        steps.append(nx.diameter(graph))
        pairs.append(max(degree for _unit, degree in graph.degree))
    assert max(steps) <= 3
    assert pairs[0] < pairs[1] < pairs[2]


def _related(graph, rates, relation=0.2):
    """A medium whose pairs all hold one relation, as a graph of the engine.

    The capacity of a unit is its rate times its total conductance, the
    reading of the set.
    """
    medium = nx.Graph()
    for unit in graph.nodes:
        capacity = float(rates[unit]) * relation * graph.degree[unit]
        medium.add_node(unit, **{ALIAS_VF[0]: capacity, ALIAS_EPI[0]: 0.1 * unit})
    medium.add_edges_from(graph.edges, weight=relation)
    return medium


@pytest.mark.parametrize(
    "graph, rates, parts, closes",
    [
        (nx.cycle_graph(6), [1.0] * 6, [(0, 2, 4), (1, 3, 5)], True),
        (nx.cycle_graph(6), [1.0] * 6, [(0, 1, 2), (3, 4, 5)], False),
        (
            nx.cycle_graph(6),
            [1.0, 1.0, 1.2, 1.0, 1.0, 1.0],
            [(0, 2, 4), (1, 3, 5)],
            False,
        ),
        (nx.complete_graph(6), [1.0] * 3 + [1.3] * 3, [(0, 1, 2), (3, 4, 5)], True),
        (
            nx.complete_graph(6),
            [1.0, 1.1, 1.0] + [1.3] * 3,
            [(0, 1, 2), (3, 4, 5)],
            False,
        ),
    ],
)
def test_the_closure_condition_of_the_engine_tells_the_cuts_that_are_units(
    graph, rates, parts, closes
):
    """The flow of the parts is that of their units on an even cut of alike units."""
    found = certify_epi_coarse_graining(_related(graph, rates), parts)
    worst = max(found.relative_lift_residual, found.relative_projection_residual)
    if closes:
        assert worst < 1e-12
    else:
        assert worst > 1e-2
