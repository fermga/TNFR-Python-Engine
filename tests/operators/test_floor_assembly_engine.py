"""Relations created at emissions, executed by the research law.

``run_floor_assembly`` lets every unit that reaches its floor ask the
registered Coupling (UM) stage for its admissible partners, under live
grammar, and then runs the event on the new support. The exact model gives
the expected events, relations and refusals and runs no engine code.
"""

import warnings

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_emission_model as model
from tests.operators._floor_assembly_model import AssemblyModel
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_VF
from tnfr.constants.canonical import EN_MIX_FACTOR, VAL_SCALE_FACTOR
from tnfr.research.floor_assembly import run_floor_assembly
from tnfr.research.floor_emission import (
    ConductanceLaw,
    prepare_floor_units,
    set_capacity_by_total_conductance,
)

RELATION = 0.05
QUARTER = 0.25


def _units(size, forms, reception=None, rates=None):
    graph = prepare_floor_units(
        nx.empty_graph(size),
        coupling=0.0,
        sink=model.SINK,
        forms=forms,
        boost=model.BOOST,
        reception=reception,
    )
    if rates is not None:
        set_capacity_by_total_conductance(graph, dict(enumerate(rates)))
    return graph


def _assemble(graph, medium, horizon, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return run_floor_assembly(
            graph,
            medium=list(medium.edges),
            relation=RELATION,
            floor=model.FLOOR,
            boost=model.BOOST,
            horizon=horizon,
            step=0.02,
            **options,
        )


CASES = [
    # medium, start, events, rates, two_way, options of the law
    (nx.path_graph(2), (0.0, 0.1), 5, None, True, {"holding": QUARTER}),
    (nx.complete_graph(4), (0.0, 0.2, 0.9, 0.5), 8, None, True, {"holding": QUARTER}),
    (
        nx.complete_graph(4),
        (0.0, 0.2, 0.9, 0.5),
        10,
        None,
        True,
        {"exchange": VAL_SCALE_FACTOR},
    ),
    (
        nx.cycle_graph(6),
        (0.0, 0.2, 0.9, 0.5, 0.75, 0.1),
        14,
        None,
        True,
        {"reception": EN_MIX_FACTOR, "exchange": VAL_SCALE_FACTOR},
    ),
    (
        nx.cycle_graph(6),
        (0.0, 0.2, 0.9, 0.5, 0.75, 0.1),
        14,
        None,
        False,
        {"reception": EN_MIX_FACTOR, "exchange": VAL_SCALE_FACTOR},
    ),
    (
        nx.complete_graph(5),
        (0.0, 0.2, 0.9, 0.5, 0.7),
        12,
        (1.0, 0.95, 1.05, 0.9, 1.1),
        True,
        {"holding": QUARTER},
    ),
]


@pytest.mark.parametrize("medium, start, events, rates, two_way, options", CASES)
def test_the_assembly_in_the_engine_follows_the_exact_model(
    medium, start, events, rates, two_way, options
):
    size = medium.number_of_nodes()
    forms = [model.FLOOR + model.BOOST * share for share in start]
    exact = AssemblyModel(
        medium,
        relation=RELATION,
        intrinsic=1.0 if rates is None else rates,
        mix=options.get("reception") or 0.0,
        hold="holding" in options,
        exchange=options.get("exchange"),
        two_way=two_way,
    )
    record, state = exact.run(forms, events)

    graph = _units(size, forms, options.get("reception"), rates)
    assert graph.graph["GRAMMAR_REJECTION_MODE"] == "raise"
    result = _assemble(graph, medium, record[-1][0] + 0.003, two_way=two_way, **options)

    assert len(result.events) == len(record)
    for event, (clock, targets, _created, takers) in zip(result.events, record):
        assert event.time == pytest.approx(clock, abs=1e-7)
        assert event.targets == targets
        assert event.held == takers
    assert result.events[-1].forms_after == pytest.approx(state, abs=1e-7)
    made = [pair for _clock, _targets, created, _takers in record for pair in created]
    assert [(emitter, partner) for _clock, emitter, partner in result.created] == made
    assert result.created and result.refused == exact.refused

    # The support of the graph is the forest that the model built.
    between = nx.Graph(
        (left, right)
        for left, right in graph.edges
        if left in medium and right in medium
    )
    assert nx.is_forest(between)
    for emitter, partner in made:
        assert graph[emitter][partner]["weight"] == RELATION
    for unit in range(size):
        total = sum(data["weight"] for data in graph[unit].values())
        assert get_attr(graph.nodes[unit], ALIAS_VF, 0.0) == pytest.approx(
            exact.intrinsic[unit] * total, rel=1e-9
        )


def test_with_a_conductance_law_only_created_relations_move():
    """The law adjusts the relations that Coupling created and creates none."""
    forms = [model.FLOOR + model.BOOST * share for share in (0.0, 0.2, 0.9, 0.5)]
    graph = _units(4, forms)
    medium = nx.complete_graph(4)
    result = _assemble(
        graph,
        medium,
        4.0,
        holding=QUARTER,
        conductance=ConductanceLaw(rate=0.2, gain=0.8),
    )
    made = {frozenset(pair[1:]) for pair in result.created}
    between = {
        frozenset(edge)
        for edge in graph.edges
        if edge[0] in medium and edge[1] in medium
    }
    assert made and between == made
    assert all(0.0 < graph[left][right]["weight"] < RELATION for left, right in made)


def test_invalid_assemblies_are_rejected_and_a_failed_run_restores_the_graph():
    forms = [model.FLOOR + model.BOOST * share for share in (0.0, 0.1)]
    pair = nx.path_graph(2)
    for options in (
        {"relation": 0.0},
        {"relation": True},
        {"medium": [(0, 0)]},
        {"medium": [(0, 7)]},
        {"two_way": 1},
    ):
        graph = _units(2, forms)
        settings = {
            "medium": list(pair.edges),
            "relation": RELATION,
            "floor": model.FLOOR,
            "boost": model.BOOST,
            "horizon": 1.0,
            "step": 0.02,
        }
        settings.update(options)
        with pytest.raises((TypeError, ValueError)):
            run_floor_assembly(graph, **settings)

    # A declared mix other than the configured one fails after a creation.
    graph = _units(2, [model.FLOOR, model.FLOOR + 0.1 * model.BOOST], reception=0.5)
    capacities = [get_attr(graph.nodes[unit], ALIAS_VF, 0.0) for unit in (0, 1)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with pytest.raises(RuntimeError, match="declared mix"):
            run_floor_assembly(
                graph,
                medium=[(0, 1)],
                relation=RELATION,
                floor=model.FLOOR,
                boost=model.BOOST,
                horizon=3.0,
                step=0.02,
                reception=0.25,
            )
    assert not graph.has_edge(0, 1)
    assert [get_attr(graph.nodes[unit], ALIAS_VF, 0.0) for unit in (0, 1)] == capacities


def test_units_outside_the_quarter_turn_stay_unrelated_in_the_engine():
    forms = [model.FLOOR, model.SINK + (model.RAISED - model.SINK) * np.sqrt(0.5)]
    graph = _units(2, forms)
    result = _assemble(graph, nx.path_graph(2), 3.0, holding=QUARTER)
    assert len(result.events) >= 4 and result.created == () and result.refused == 0
    assert not graph.has_edge(0, 1)
