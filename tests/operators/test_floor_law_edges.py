"""The research laws of the floor set at the edges of their domain.

The set as it stands is the law of resonant relations with the memory,
the gate, the weight of the periods read in proportions and the exchange
of capacity: on units with relations it follows the exact model of that
set.

A run ends at its horizon when the clock no longer resolves what is left of
it, and a step of the flow or a floor crossing that the clock does not
resolve is refused. The exchange of capacity runs its registered stages
under the configured rails of capacity, ``VF_MIN`` and ``VF_MAX``, and
refuses a step that they would cut. A held period that is the one that a
unit has alone, up to rounding, moves with the rate of the unit when a run
is continued. A unit made at an Expansion holds its own period when its
maker holds its own, as in the exact model of the histories. A remesh takes
a medium that the law admits, keeps the rails of the clock of its graph and
is asked with no gate under the exchange. The exact models read the quarter
turn, the rise and the weight of a pair that the law reads from the engine.

Research evidence for the floor rule set; the set is not canonical. The
exact models give the expected events, rates and relations, and run no
engine code.
"""

import math
import warnings

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_domain_remesh as remeshed
from tests.operators import _floor_emission_model as model
from tests.operators import _floor_grammar_words as worded
from tests.operators import _floor_history as hist
from tests.operators import _floor_nearness as near
from tests.operators import _floor_pressure_sweep as sweep
from tests.operators import _floor_proportions as prop
from tests.operators import _floor_rate_exchange as rates
from tests.operators import _floor_resonant_relation_model as relation
from tests.operators import _floor_resonant_relation_sweep as relations
from tests.operators import _floor_sparse_media as sparse
from tests.operators import _floor_supplied_numbers as numbers
from tests.operators._floor_pressure_sweep import EVENTS_RATIO as RATIO
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_VF
from tnfr.constants.canonical import DELTA_PHI_MAX, VAL_SCALE_FACTOR, VF_MAX_CANONICAL
from tnfr.research.floor_domains import remesh_floor_domains
from tnfr.research.floor_emission import (
    prepare_floor_units,
    run_floor_emission,
    set_capacity_by_total_conductance,
)
from tnfr.research.floor_history import run_floor_history
from tnfr.research.floor_resonance import resonance_weight, run_floor_resonance

# With this sink the free fall of a unit has a turn of one, so a unit with a
# sink conductance of one has, alone, the period one over its rate.
SINK = model.RAISED - model.BOOST / RATIO
SPAN = model.RAISED - SINK
RISE, GATE = rates.RISE, rates.GATE
FULL = 0.1


def _at(angle):
    """Form of a unit at ``angle`` of its free fall."""
    return SINK + SPAN * math.exp(-angle)


def _pair(speeds, **configuration):
    """Two units with no relation: the second has fallen 0.3 of its turn."""
    graph = prepare_floor_units(
        nx.empty_graph(2),
        coupling=0.0,
        sink=SINK,
        forms=[_at(0.0), _at(0.3)],
        boost=model.BOOST,
    )
    set_capacity_by_total_conductance(graph, dict(enumerate(speeds)))
    graph.graph.update(configuration)
    return graph


def _law(graph, horizon, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return run_floor_resonance(
            graph,
            medium=[(0, 1)],
            full=FULL,
            share=1.0,
            floor=model.FLOOR,
            boost=model.BOOST,
            horizon=horizon,
            step=0.02,
            stage=True,
            gate=GATE,
            rhythm=True,
            exchange=RISE,
            **options,
        )


@pytest.mark.parametrize(
    "start, count", [(0.0, 10), (0.0, 11), (0.0, 13), (5.92, 2), (5.92, 3)]
)
def test_a_quiet_run_ends_at_a_horizon_that_is_a_multiple_of_its_step(start, count):
    # The steps of the flow add up to the horizon but for one rounding of
    # the clock, which does not resolve the stages of a stretch that short.
    rate, step = 0.05, 0.02
    graph = prepare_floor_units(
        nx.empty_graph(1),
        coupling=0.0,
        sink=SINK,
        forms=[model.RAISED],
        boost=model.BOOST,
        intrinsic=rate,
    )
    graph.graph["_t"] = start
    result = run_floor_emission(
        graph, floor=model.FLOOR, boost=model.BOOST, horizon=count * step, step=step
    )
    assert result.events == ()
    assert result.end_time == start + count * step == graph.graph["_t"]
    # A unit alone falls toward its sink at its rate.
    assert result.forms[0] == pytest.approx(
        SINK + SPAN * math.exp(-rate * count * step), rel=1e-12
    )


def test_a_clock_that_does_not_resolve_the_flow_is_refused():
    def alone(clock):
        graph = prepare_floor_units(
            nx.empty_graph(1),
            coupling=0.0,
            sink=SINK,
            forms=[model.RAISED],
            boost=model.BOOST,
        )
        graph.graph["_t"] = clock
        return graph

    options = dict(floor=model.FLOOR, boost=model.BOOST)
    # At a clock of 1e17 two representable times stand 16 apart.
    graph = alone(1e17)
    with pytest.raises(ValueError, match="does not resolve the step"):
        run_floor_emission(graph, horizon=1e3, step=1.0, **options)
    assert graph.graph["_t"] == 1e17
    # At 1e15 they stand an eighth apart: the clock resolves a step of a
    # half, and not the crossing of the floor that the tolerance asks.
    graph = alone(1e15)
    with pytest.raises(ValueError, match="does not resolve the floor crossing"):
        run_floor_emission(graph, horizon=5.0, step=0.5, **options)
    assert graph.graph["_t"] == 1e15
    assert get_attr(graph.nodes[0], ALIAS_VF, 0.0) == 1.0
    # From a clock that resolves it the same unit emits once in a period,
    # which the coarse step gives to its own error.
    result = run_floor_emission(alone(0.0), horizon=5.0, step=0.5, **options)
    assert [event.time for event in result.events] == pytest.approx(
        [1.0, 2.0, 3.0, 4.0], abs=5e-3
    )


def test_an_exchange_across_a_rail_of_capacity_is_refused_before_its_stages():
    # With no relation the capacity of a unit is its rate. The second unit
    # emits first, and the first one would rise from 6 across a declared
    # ceiling of capacity, here the registered one of the engine.
    speeds = (6.0, 5.0)
    assert speeds[0] < VF_MAX_CANONICAL < speeds[0] * RISE
    graph = _pair(speeds, VF_MAX=VF_MAX_CANONICAL)
    with pytest.raises(ValueError, match="across a configured rail"):
        _law(graph, 0.3)
    # The graph is as it was: no stage of the exchange ran.
    assert graph.graph.get("_t", 0.0) == 0.0
    assert [get_attr(graph.nodes[unit], ALIAS_VF, 0.0) for unit in (0, 1)] == list(
        speeds
    )
    for unit in (0, 1):
        spoken = list(graph.nodes[unit].get("glyph_history", ()))
        assert "VAL" not in spoken and "SHA" not in spoken

    # A prepared graph declares no ceiling. On it every pair of an instant
    # with one emitter moves one step, the other unit up and the emitter
    # down.
    graph = _pair(speeds)
    assert graph.graph["VF_MAX"] == math.inf
    result = _law(graph, 0.4)
    assert result.exchanges[0] == (0, ((0, 1.0), (1, -1.0)))
    emitters = {}
    for instant, event in zip(result.instants, result.events):
        emitters.setdefault(instant, set()).update(event.targets)
    net = [0, 0]
    for inside in emitters.values():
        if len(inside) == 1:
            (emitter,) = inside
            net[emitter] -= 1
            net[1 - emitter] += 1
    assert len(emitters) >= 3
    assert result.rates == pytest.approx(
        [speed * RISE**steps for speed, steps in zip(speeds, net)], rel=1e-12
    )


def test_a_capacity_beyond_the_rails_keeps_the_arithmetic_of_the_exchange():
    # The registered stages keep their arithmetic on a capacity that lies
    # outside the rails already, so the law refuses nothing there.
    speeds = (7.0, 6.5)
    assert min(speeds) > VF_MAX_CANONICAL
    result = _law(_pair(speeds, VF_MAX=VF_MAX_CANONICAL), 0.12)
    assert [event.targets for event in result.events] == [(1,)]
    assert result.exchanges == ((0, ((0, 1.0), (1, -1.0))),)
    assert result.rates == pytest.approx(
        [speeds[0] * RISE, speeds[1] / RISE], rel=1e-12
    )


def test_an_exchange_below_a_declared_floor_of_capacity_is_refused():
    # The emitter lowers its rate, here from 0.8 across a floor of 0.75.
    speeds = (1.0, 0.8)
    assert speeds[1] / RISE < 0.75 < speeds[1]
    graph = _pair(speeds, VF_MIN=0.75)
    with pytest.raises(ValueError, match="across a configured rail"):
        _law(graph, 1.0)
    assert [get_attr(graph.nodes[unit], ALIAS_VF, 0.0) for unit in (0, 1)] == list(
        speeds
    )
    # With the floor below the lowered rate the same run exchanges.
    result = _law(_pair(speeds, VF_MIN=0.7), 1.0)
    assert result.exchanges[0] == (0, ((0, 1.0), (1, -1.0)))


def test_a_node_related_to_itself_is_refused():
    graph = _pair((1.0, 0.8))
    graph.add_edge(0, 0, weight=0.1)
    with pytest.raises(ValueError, match="related to itself"):
        run_floor_emission(
            graph, floor=model.FLOOR, boost=model.BOOST, horizon=0.1, step=0.02
        )


def test_the_exchange_of_the_emission_law_refuses_a_rail_alike():
    # In the emission law a unit related to an emitter rises and the emitter
    # lowers, by the same registered stages. With a relation of 0.1 the
    # capacity of the first unit is 5.5 times 1.1, below the registered
    # ceiling when a graph declares it, and one rise would carry it across.
    def related(**configuration):
        graph = prepare_floor_units(
            nx.path_graph(2),
            coupling=0.1,
            sink=SINK,
            forms=[_at(0.0), _at(0.3)],
            boost=model.BOOST,
        )
        set_capacity_by_total_conductance(graph, {0: 5.5, 1: 5.0})
        graph.graph.update(configuration)
        return graph

    def capacities(graph):
        return [get_attr(graph.nodes[unit], ALIAS_VF, 0.0) for unit in (0, 1)]

    def run(graph):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return run_floor_emission(
                graph,
                floor=model.FLOOR,
                boost=model.BOOST,
                horizon=0.16,
                step=0.02,
                exchange=RISE,
            )

    graph = related(VF_MAX=VF_MAX_CANONICAL)
    held = capacities(graph)
    assert held[0] < VF_MAX_CANONICAL < held[0] * RISE
    with pytest.raises(ValueError, match="across a configured rail"):
        run(graph)
    assert capacities(graph) == held
    graph = related()
    assert graph.graph["VF_MAX"] == math.inf
    result = run(graph)
    assert [event.targets for event in result.events] == [(1,)]
    assert capacities(graph) == pytest.approx(
        [held[0] * RISE, held[1] / RISE], rel=1e-12
    )


def test_a_period_that_is_the_own_one_up_to_rounding_moves_with_the_rate():
    # The second unit emits first: the first one rises one step before it
    # has emitted, so it holds the period that it has alone.
    speeds = (1.0, 0.8)
    (event,) = _law(_pair(speeds), 2.0, max_events=1).events
    assert event.targets == (1,)
    own = 1.0 / speeds[0]
    for held in (own, math.nextafter(own, math.inf), math.nextafter(own, 0.0)):
        result = _law(
            _pair(speeds),
            event.time + 0.01,
            memory={0: (None, held), 1: (None, 1.0 / speeds[1])},
        )
        assert [found.targets for found in result.events] == [(1,)]
        assert result.exchanges == ((0, ((0, 1.0), (1, -1.0))),)
        # It holds that period at its new rate.
        assert result.rates[0] == pytest.approx(speeds[0] * RISE, rel=1e-12)
        assert result.memory[0] == (None, pytest.approx(own / RISE, rel=1e-12))
    # A period that it took is not its own, however close: it stays until
    # its next emission.
    for taken in (0.9 * own, own * (1.0 + 1e-9)):
        result = _law(
            _pair(speeds),
            event.time + 0.01,
            memory={0: (None, taken), 1: (None, 1.0 / speeds[1])},
        )
        assert result.rates[0] == pytest.approx(speeds[0] * RISE, rel=1e-12)
        assert result.memory[0] == (None, taken)


def _units(forms):
    graph = prepare_floor_units(
        nx.empty_graph(len(forms)),
        coupling=0.0,
        sink=SINK,
        forms=list(forms),
        boost=model.BOOST,
    )
    set_capacity_by_total_conductance(graph, dict.fromkeys(range(len(forms)), 1.0))
    return graph


def _history(graph, pairs, horizon, order, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return run_floor_history(
            graph,
            medium=list(pairs),
            full=FULL,
            share=1.0,
            floor=model.FLOOR,
            boost=model.BOOST,
            horizon=horizon,
            step=0.02,
            exchange=RISE,
            gate=GATE,
            source_order=order,
            **options,
        )


def _exact(pairs, forms, horizon, order):
    """Events, births, rates and relations of the exact model at ``horizon``."""
    history = hist.History(
        pairs, forms, full=FULL, share=1.0, rule="mother", order=order
    )
    events = []
    rate, held = history.system.intrinsic.copy(), {}
    while True:
        _elapsed, fired, made = history.event()
        if history.clock > horizon:
            break
        events.append((history.clock, fired, made))
        rate = history.system.intrinsic.copy()
        held = {
            (left, right): float(history.system.between[left, right])
            for left, right in sorted(history.pairs)
            if history.system.between[left, right] > 0.0
        }
    births = [birth for birth in history.births if birth[0] <= horizon]
    return events, births, rate, held


def _follows(pairs, forms, horizon, order, exact_order):
    """Hold a history of the law to the exact model; return the births."""
    size = len(forms)

    def named(unit):
        """The name that the law gives the unit ``unit`` of the exact model."""
        return unit if unit < size else ("unit", unit - size)

    events, births, rate, held = _exact(pairs, forms, horizon, exact_order)
    result = _history(_units(forms), pairs, horizon, order)
    assert len(result.births) == len(births)
    for (when, maker, child), (clock, mother, _emitters, unit) in zip(
        result.births, births
    ):
        assert when == pytest.approx(clock, abs=1e-6)
        assert (maker, child) == (named(mother), named(unit))
    emitted = {}
    for event in result.events:
        emitted.setdefault(round(event.time, 6), set()).update(event.targets)
    assert len(emitted) == len(events)
    for (when, targets), (clock, fired, _made) in zip(sorted(emitted.items()), events):
        assert when == pytest.approx(clock, abs=1e-6)
        assert targets == {named(unit) for unit in fired}
    assert result.rates == pytest.approx(rate, rel=1e-9)
    # The relations that the write gave, which read the periods that the
    # units hold.
    found = {(left, right): value for left, right, value in result.relations}
    assert set(found) == {(named(left), named(right)) for left, right in held}
    for (left, right), value in held.items():
        assert found[(named(left), named(right))] == pytest.approx(value, rel=1e-6)
    return births


@pytest.mark.parametrize("order, rate", [("post_val", RISE), ("pre_val", 1.0)])
def test_a_new_unit_holds_its_own_period_when_its_maker_holds_its_own(order, rate):
    pairs, forms = hist.pair_start(0.5)
    result = _history(_units(forms), pairs, 6.0, order, most_units=3)
    # The second unit emits first, and the first one, which has not emitted
    # and holds its own period, rises and makes a unit.
    ((_when, maker, child),) = result.births
    assert (maker, child) == (0, ("unit", 0))
    assert result.units == (0, 1, child)
    # The new unit has the rate of its maker after the rise or before it,
    # and the period that a unit of that rate has alone.
    assert result.rates[0] == pytest.approx(RISE, rel=1e-12)
    assert result.rates[2] == pytest.approx(rate, rel=1e-12)
    assert result.memory[0] == (None, pytest.approx(1.0 / RISE, rel=1e-12))
    assert result.memory[2] == (None, pytest.approx(1.0 / rate, rel=1e-12))


@pytest.mark.parametrize(
    "horizon, least", [(1.2, 2), pytest.param(3.0, 4, marks=pytest.mark.slow)]
)
def test_a_history_of_units_made_before_the_rise_follows_the_exact_model(
    horizon, least
):
    # Over the longer horizon a maker has emitted, or holds a period that
    # it took, when it makes a unit.
    pairs, forms = hist.pair_start(0.5)
    births = _follows(pairs, forms, horizon, "pre_val", "pre")
    assert len(births) >= least


@pytest.mark.slow
@pytest.mark.parametrize(
    "order, exact_order", [("post_val", "post"), ("pre_val", "pre")]
)
def test_units_made_at_one_exchange_follow_the_exact_model(order, exact_order):
    # On a ring two units rise at one instant, and each makes a unit.
    pairs, forms = hist.ring_start(4, 0)
    births = _follows(pairs, forms, 1.0, order, exact_order)
    together = {}
    for clock, _maker, _emitters, _unit in births:
        together[round(clock, 9)] = together.get(round(clock, 9), 0) + 1
    assert len(births) >= 6 and max(together.values()) >= 2


def _square(**configuration):
    """Four equal units, every pair of which can relate, and their medium."""
    whole = nx.complete_graph(4)
    graph = prepare_floor_units(
        whole, coupling=0.0, sink=SINK, forms=[_at(0.0)] * 4, boost=model.BOOST
    )
    graph.graph.update(configuration)
    options = dict(
        medium=list(whole.edges), full=FULL, floor=model.FLOOR, boost=model.BOOST
    )
    return graph, options


def test_a_remesh_takes_a_medium_that_the_law_admits():
    # A relation of two units that is no pair of the medium: the law refuses
    # the graph, and so does its remesh.
    graph = prepare_floor_units(
        nx.path_graph(3),
        coupling=0.05,
        sink=SINK,
        forms=[_at(0.0), _at(0.2), _at(0.5)],
        boost=model.BOOST,
    )
    options = dict(medium=[(0, 1)], full=FULL, floor=model.FLOOR, boost=model.BOOST)
    with pytest.raises(ValueError, match="must be in the medium"):
        run_floor_resonance(graph, share=1.0, horizon=0.1, step=0.02, **options)
    with pytest.raises(ValueError, match="must be in the medium"):
        remesh_floor_domains(graph, [[0], [1], [2]], **options)


def test_a_domain_of_one_unit_has_the_period_that_the_law_gives_it_alone():
    # Three unequal units on a path, with relations, each a domain.
    path, speeds = nx.path_graph(3), (1.0, 0.9, 0.7)
    graph = prepare_floor_units(
        path,
        coupling=0.05,
        sink=SINK,
        forms=[_at(0.0), _at(0.2), _at(0.5)],
        boost=model.BOOST,
    )
    set_capacity_by_total_conductance(graph, dict(enumerate(speeds)))
    options = dict(
        medium=list(path.edges), full=FULL, floor=model.FLOOR, boost=model.BOOST
    )
    found = remesh_floor_domains(graph, [[0], [1], [2]], **options)
    result = run_floor_resonance(
        graph, share=1.0, horizon=1e-3, step=0.02, stage=True, **options
    )
    assert result.events == ()
    # The same floats: the two laws read the sums of a unit in one place.
    assert found.periods == tuple(period for _since, period in result.memory)
    assert found.periods == pytest.approx([1.0 / speed for speed in speeds], rel=1e-12)


def test_a_remesh_with_the_exchange_is_asked_with_no_gate():
    graph, options = _square()
    parts = [(0, 1), (2, 3)]
    assert remesh_floor_domains(graph, parts, gate=GATE, **options).steps is None
    stepped = remesh_floor_domains(graph, parts, exchange=True, **options)
    assert stepped.steps == {(0, 1): 2.0, (1, 0): 2.0}
    with pytest.raises(ValueError, match="asked with no gate"):
        remesh_floor_domains(graph, parts, exchange=True, gate=GATE, **options)


@pytest.mark.parametrize("ceiling", [VF_MAX_CANONICAL, 40.0, math.inf])
def test_a_remesh_keeps_the_clock_and_the_rails_of_capacity_of_its_graph(ceiling):
    graph, options = _square(VF_MAX=ceiling, _t=1.5)
    found = remesh_floor_domains(graph, [(0, 1), (2, 3)], **options)
    assert found.graph.graph["_t"] == 1.5
    assert (found.graph.graph["VF_MIN"], found.graph.graph["VF_MAX"]) == (0.0, ceiling)
    # The rest of the configuration is that of a prepared graph.
    assert found.graph.graph["GRAMMAR_REJECTION_MODE"] == "raise"


def test_the_exact_models_read_the_quarter_turn_and_the_rise_of_the_engine():
    # The bound of U3 as a share of a turn, which the law reads in the
    # weight of the stages, in that of the periods and in the gate.
    quarter = DELTA_PHI_MAX / math.tau
    for stated in (
        remeshed.GATE,
        worded.GATE,
        sweep.GATE,
        relation.GATE,
        sparse.GATE,
        relations.QUARTER,
        near.REACH,
        numbers.QUARTER,
        numbers.BASE["quarter"],
        GATE,
    ):
        assert stated == quarter
    assert numbers.RISE == RISE == VAL_SCALE_FACTOR
    # The weight of the exact models is the one that the law reads from the
    # registered phase affinity above its value at that bound.
    for apart in (0.0, 0.03, 0.1, 0.2, 0.24, 0.25, 0.3, 0.5):
        assert relation.weight(apart) == pytest.approx(
            resonance_weight(0.3, 0.3 + math.tau * apart), abs=1e-12
        )
    assert relation.weight(0.0) == 1.0 and relation.weight(quarter) == 0.0


@pytest.mark.parametrize(
    "medium, angles, periods, events",
    [
        (nx.path_graph(2), (0.0, 0.1), (1.0, 2.05), 14),
        pytest.param(
            nx.complete_graph(3),
            (0.0, 0.1, 0.2),
            (1.0, 2.05, 4.2),
            30,
            marks=pytest.mark.slow,
        ),
    ],
)
def test_the_set_as_it_stands_follows_its_exact_model(medium, angles, periods, events):
    size = medium.number_of_nodes()
    forms = [_at(angle) for angle in angles]
    speeds = [1.0 / period for period in periods]
    support = medium.copy()
    nx.set_edge_attributes(support, 0.0, "weight")
    exact = prop.ProportionExchangeModel(
        support,
        full=FULL,
        step=1.0,
        intrinsic=speeds,
        ratio=RATIO,
        band=GATE,
        rhythm=True,
        reading="pairs",
    )
    record, _state = exact.run(forms, events)
    # Both rules act: the write gives relations to units in proportion, and
    # the exchange moves the rates.
    assert max(relation.max() for relation in exact.relations) > 0.2 * FULL
    assert exact.steps >= events
    moved = [abs(now / first - 1.0) for now, first in zip(exact.intrinsic, speeds)]
    assert max(moved) > 0.05

    graph = prepare_floor_units(
        nx.empty_graph(size), coupling=0.0, sink=SINK, forms=forms, boost=model.BOOST
    )
    set_capacity_by_total_conductance(graph, dict(enumerate(speeds)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = run_floor_resonance(
            graph,
            medium=list(medium.edges),
            full=FULL,
            share=1.0,
            floor=model.FLOOR,
            boost=model.BOOST,
            horizon=record[-1][0] + 0.003,
            step=0.02,
            stage=True,
            gate=GATE,
            rhythm=True,
            proportion=True,
            exchange=RISE,
        )
    assert result.instants[-1] == len(record) - 1
    between = np.zeros((size, size))
    for place, (clock, targets) in enumerate(record):
        emitted = set()
        for event, instant, rewritten in zip(
            result.events, result.instants, result.rewrites
        ):
            if instant != place:
                continue
            assert event.time == pytest.approx(clock, abs=1e-6)
            emitted.update(event.targets)
            for left, right, _weight, value in rewritten:
                between[left, right] = between[right, left] = value
        assert tuple(sorted(emitted)) == targets
        assert between == pytest.approx(exact.relations[place], abs=5e-6)
    for unit, (since, period) in enumerate(result.memory):
        assert since == pytest.approx(exact.last[unit], abs=1e-6)
        assert period == pytest.approx(exact.period[unit], abs=1e-6)
    assert (result.refusals, result.breaks) == (exact.refusals, exact.breaks)
    assert result.rates == pytest.approx(exact.intrinsic.tolist(), rel=1e-7)
    # The exchange keeps the product of the rates.
    assert np.prod(result.rates) == pytest.approx(np.prod(speeds), rel=1e-9)
