"""Relations that follow resonance, executed by the research law.

``run_floor_resonance`` runs every event through ``run_floor_emission`` with
the floor on pressure, so each emission is the registered Emission (AL)
under live grammar. It writes the stored phases before the rises of an
instant, reads the weight of a pair with the registered phase affinity and
rewrites the conductance by its own declared rule. The exact model gives the
expected events and conductances and runs no engine code.
"""

import math
import warnings

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_emission_model as model
from tests.operators import _floor_resonant_relation_model as resonant
from tests.operators._floor_pressure_sweep import EVENTS_RATIO as RATIO
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_EPI, ALIAS_VF
from tnfr.research.floor_emission import (
    prepare_floor_units,
    set_capacity_by_total_conductance,
)
from tnfr.research.floor_resonance import resonance_weight, run_floor_resonance

SINK = model.RAISED - model.BOOST / RATIO
SPAN = model.RAISED - SINK


def _at(angle):
    """Form of a unit at ``angle`` of its free fall, whose turn is one."""
    return SINK + SPAN * math.exp(-angle)


def _units(medium, forms, rates, begin):
    related = medium if begin > 0.0 else nx.empty_graph(medium.number_of_nodes())
    graph = prepare_floor_units(
        related, coupling=begin, sink=SINK, forms=forms, boost=model.BOOST
    )
    set_capacity_by_total_conductance(graph, dict(enumerate(rates)))
    return graph


def _run(graph, medium, horizon, full, share, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return run_floor_resonance(
            graph,
            medium=list(medium.edges),
            full=full,
            share=share,
            floor=model.FLOOR,
            boost=model.BOOST,
            horizon=horizon,
            step=0.02,
            **options,
        )


EQUAL = (1.0, 1.0)
CASES = [
    # medium, angles at the start, rates, full, share, conductance at the start, events
    (nx.path_graph(2), (0.0, 0.1), EQUAL, 0.3, 1.0, 0.0, 8),
    (nx.path_graph(2), (0.0, 0.2), EQUAL, 0.3, 0.3, 0.0, 12),
    (nx.path_graph(2), (0.0, 0.0), (1.0, 0.95), 0.3, 0.3, 0.3, 14),
    (nx.path_graph(2), (0.0, 0.4), EQUAL, 0.3, 1.0, 0.3, 8),
    pytest.param(
        nx.complete_graph(4),
        (0.0, 0.1, 0.45, 0.6),
        (1.0, 1.0, 1.0, 1.0),
        0.3,
        0.3,
        0.0,
        14,
        marks=pytest.mark.slow,
    ),
    pytest.param(
        nx.cycle_graph(6),
        (0.0, 0.15, 0.3, 0.5, 0.65, 0.8),
        (1.0, 0.97, 1.03, 0.9, 1.05, 0.95),
        0.3,
        1.0,
        0.3,
        12,
        marks=pytest.mark.slow,
    ),
    pytest.param(
        nx.complete_graph(5),
        (0.0, 0.2, 0.9, 0.5, 0.7),
        (1.0, 0.95, 1.05, 0.9, 1.1),
        0.1,
        0.1,
        0.0,
        14,
        marks=pytest.mark.slow,
    ),
]


@pytest.mark.parametrize("medium, angles, rates, full, share, begin, events", CASES)
def test_the_rule_in_the_research_law_follows_the_exact_model(
    medium, angles, rates, full, share, begin, events
):
    size = medium.number_of_nodes()
    forms = [_at(angle) for angle in angles]
    support = medium.copy()
    nx.set_edge_attributes(support, begin, "weight")
    exact = resonant.ResonantRelationModel(
        support, full=full, step=share, intrinsic=rates, ratio=RATIO
    )
    record, state = exact.run(forms, events)

    graph = _units(medium, forms, rates, begin)
    assert graph.graph["GRAMMAR_REJECTION_MODE"] == "raise"
    result = _run(graph, medium, record[-1][0] + 0.003, full, share)

    # The events that rewritten relations open at one time are one instant.
    assert result.instants[-1] == len(record) - 1
    between = np.zeros((size, size))
    for left, right, weight in support.edges(data="weight"):
        between[left, right] = between[right, left] = weight
    for place, (clock, targets) in enumerate(record):
        emitted = set()
        for event, instant, rewritten in zip(
            result.events, result.instants, result.rewrites
        ):
            if instant != place:
                continue
            assert event.time == pytest.approx(clock, abs=1e-7)
            assert not emitted.intersection(event.targets)
            emitted.update(event.targets)
            for left, right, weight, value in rewritten:
                assert 0.0 <= weight <= 1.0
                between[left, right] = between[right, left] = value
        assert tuple(sorted(emitted)) == targets
        # A conductance carries the error of the flow through the angle read.
        assert between == pytest.approx(exact.relations[place], abs=2e-6)
    assert result.events[-1].forms_after == pytest.approx(state, abs=2e-7)

    # A pair is a relation exactly while its conductance is positive.
    for left, right in medium.edges:
        assert graph.has_edge(left, right) == (between[left, right] > 0.0)
    assert {(left, right): value for left, right, value in result.relations} == {
        (left, right): graph[left][right]["weight"]
        for left, right in medium.edges
        if graph.has_edge(left, right)
    }
    for unit in range(size):
        total = sum(data["weight"] for data in graph[unit].values())
        assert get_attr(graph.nodes[unit], ALIAS_VF, 0.0) == pytest.approx(
            rates[unit] * total, rel=1e-9
        )


def test_the_weight_of_the_law_is_the_weight_of_the_exact_model():
    """One at equal phases, and zero from the bound of U3."""
    for apart in (0.0, 0.05, 0.1, 0.2, 0.25, 0.3, 0.5, 0.8, 0.95):
        assert resonance_weight(0.3, 0.3 + math.tau * apart) == pytest.approx(
            resonant.weight(min(apart, 1.0 - apart)), abs=1e-12
        )
    assert resonance_weight(1.0, 1.0) == 1.0
    assert resonance_weight(0.0, math.pi / 2.0) == 0.0


def test_a_relation_rests_at_the_conductance_that_the_proposition_gives():
    """Unequal units started together at the full conductance."""
    full, slower = 0.3, 0.1
    graph = _units(nx.path_graph(2), [model.RAISED] * 2, (1.0, 1.0 - slower), full)
    result = _run(graph, nx.path_graph(2), 40.0, full, 1.0, max_events=18)
    assert all(event.targets == (0, 1) for event in result.events)
    rest = resonant.resting_relation(slower, full, RATIO)
    assert result.relations == ((0, 1, pytest.approx(rest, abs=1e-6)),)
    assert rest == pytest.approx(0.1536, abs=1e-4)


def test_units_outside_the_quarter_turn_stay_unrelated_in_the_research_law():
    graph = _units(nx.path_graph(2), [_at(0.0), _at(0.4)], EQUAL, 0.0)
    result = _run(graph, nx.path_graph(2), 3.2, 0.3, 0.3)
    assert len(result.events) >= 5 and result.relations == ()
    assert all(len(event.targets) == 1 for event in result.events)
    assert all(value == 0.0 for changes in result.rewrites for *_p, value in changes)
    assert not graph.has_edge(0, 1)


def test_a_failure_in_the_middle_of_a_run_restores_the_graph(monkeypatch):
    """Forms, capacities, relations and the clock return to the start."""
    from tnfr.research import floor_resonance

    forms = [_at(0.0), _at(0.1)]
    graph = _units(nx.path_graph(2), forms, EQUAL, 0.0)
    capacities = [get_attr(graph.nodes[unit], ALIAS_VF, 0.0) for unit in (0, 1)]
    execute, related = floor_resonance.run_floor_emission, []

    def failing(*arguments, **options):
        related.append(graph.has_edge(0, 1))
        if len(related) > 3:
            raise RuntimeError("stopped")
        return execute(*arguments, **options)

    monkeypatch.setattr(floor_resonance, "run_floor_emission", failing)
    with pytest.raises(RuntimeError, match="stopped"):
        _run(graph, nx.path_graph(2), 5.0, 0.3, 1.0)
    # The run had created the relation before it failed.
    assert related == [False, True, True, True]
    assert not graph.has_edge(0, 1)
    assert [get_attr(graph.nodes[unit], ALIAS_EPI, 0.0) for unit in (0, 1)] == forms
    assert [get_attr(graph.nodes[unit], ALIAS_VF, 0.0) for unit in (0, 1)] == capacities
    assert graph.graph.get("_t", 0.0) == 0.0


def test_invalid_arguments_are_rejected_and_the_graph_is_restored():
    forms = [_at(0.0), _at(0.1)]
    pair = nx.path_graph(2)
    for options in (
        {"share": 0.0},
        {"share": -1.0},
        {"share": True},
        {"share": 1.5},
        {"full": 0.0},
        {"medium": [(0, 0)]},
        {"medium": [(0, 7)]},
        {"max_events": 0},
    ):
        graph = _units(pair, forms, EQUAL, 0.0)
        arguments = {
            "medium": [(0, 1)],
            "full": 0.3,
            "share": 0.3,
            "floor": model.FLOOR,
            "boost": model.BOOST,
            "horizon": 1.0,
            "step": 0.02,
            **options,
        }
        with pytest.raises((TypeError, ValueError)):
            run_floor_resonance(graph, **arguments)
        assert not graph.has_edge(0, 1)
        assert [get_attr(graph.nodes[unit], ALIAS_EPI, 0.0) for unit in (0, 1)] == forms
    # A relation at the start has to be a pair of the medium.
    graph = _units(nx.path_graph(3), [_at(0.0), _at(0.1), _at(0.2)], (1.0,) * 3, 0.2)
    with pytest.raises(ValueError, match="medium"):
        _run(graph, nx.path_graph(2), 1.0, 0.3, 0.3)
