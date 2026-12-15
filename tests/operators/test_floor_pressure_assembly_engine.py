"""Relations created under a floor on pressure, executed by the research law.

``run_floor_assembly`` with a declared pressure lets every unit whose outflow
reaches its level ask the registered Coupling (UM) stage for its admissible
partners, under live grammar, and then runs the event for the units at their
levels on the new support. The exact model gives the expected events,
relations and refusals and runs no engine code.
"""

import warnings

import networkx as nx
import pytest

from tests.operators import _floor_emission_model as model
from tests.operators._floor_pressure_assembly_model import PressureAssemblyModel
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_EPI, ALIAS_VF
from tnfr.constants.canonical import VAL_SCALE_FACTOR
from tnfr.research.floor_assembly import run_floor_assembly
from tnfr.research.floor_emission import (
    prepare_floor_units,
    set_capacity_by_total_conductance,
)

WEAK, STRONG = 0.05, 0.3


def _units(size, forms, rates=None):
    graph = prepare_floor_units(
        nx.empty_graph(size),
        coupling=0.0,
        sink=model.SINK,
        forms=forms,
        boost=model.BOOST,
    )
    if rates is not None:
        set_capacity_by_total_conductance(graph, dict(enumerate(rates)))
    return graph


def _assemble(graph, medium, horizon, relation, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return run_floor_assembly(
            graph,
            medium=list(medium.edges),
            relation=relation,
            floor=model.FLOOR,
            boost=model.BOOST,
            horizon=horizon,
            step=0.02,
            pressure=1.0,
            **options,
        )


RING = (0.38, 0.58, 0.5, 0.68, 0.64, 0.85)
CASES = [
    # medium, start, events, rates, relation, two_way, exchange, stalled
    (nx.path_graph(2), (0.0, 0.1), 6, None, WEAK, True, None, 0),
    (nx.path_graph(2), (0.0, 0.15), 4, None, STRONG, True, None, 0),
    (nx.complete_graph(4), (0.0, 0.2, 0.9, 0.5), 10, None, WEAK, True, None, 0),
    (nx.cycle_graph(6), RING, 14, None, WEAK, True, None, 1),
    (nx.cycle_graph(6), RING, 14, None, WEAK, False, None, 1),
    (
        nx.cycle_graph(6),
        (0.85, 0.28, 0.59, 0.76, 0.7, 0.9),
        14,
        None,
        WEAK,
        True,
        None,
        2,
    ),
    (
        nx.complete_graph(5),
        (0.0, 0.2, 0.9, 0.5, 0.7),
        11,
        (1.0, 0.95, 1.05, 0.9, 1.1),
        STRONG,
        True,
        None,
        0,
    ),
    (
        nx.complete_graph(4),
        (0.0, 0.2, 0.9, 0.5),
        10,
        (1.0, 0.9, 1.1, 0.8),
        STRONG,
        True,
        VAL_SCALE_FACTOR,
        0,
    ),
]


@pytest.mark.parametrize(
    "medium, start, events, rates, relation, two_way, exchange, stalled", CASES
)
def test_the_assembly_under_the_floor_on_pressure_follows_the_exact_model(
    medium, start, events, rates, relation, two_way, exchange, stalled
):
    size = medium.number_of_nodes()
    forms = [model.FLOOR + model.BOOST * share for share in start]
    exact = PressureAssemblyModel(
        medium,
        relation=relation,
        intrinsic=1.0 if rates is None else rates,
        exchange=exchange,
        two_way=two_way,
    )
    record, state = exact.run(forms, events)
    # A creation that lifts its emitter above its level leaves no emission.
    assert exact.stalled == stalled

    graph = _units(size, forms, rates)
    assert graph.graph["GRAMMAR_REJECTION_MODE"] == "raise"
    options = {} if exchange is None else {"exchange": exchange}
    result = _assemble(
        graph, medium, record[-1][0] + 0.003, relation, two_way=two_way, **options
    )

    assert len(result.events) == len(record)
    for event, (clock, targets, _created, _takers) in zip(result.events, record):
        assert event.time == pytest.approx(clock, abs=1e-7)
        assert event.targets == targets
        assert event.held == ()
    assert result.events[-1].forms_after == pytest.approx(state, abs=2e-7)
    made = [pair for _clock, _targets, created, _takers in record for pair in created]
    assert [(emitter, partner) for _clock, emitter, partner in result.created] == made
    assert result.created and result.refused == exact.refused

    between = nx.Graph(
        (left, right)
        for left, right in graph.edges
        if left in medium and right in medium
    )
    assert nx.is_forest(between)
    for emitter, partner in made:
        assert graph[emitter][partner]["weight"] == relation
    for unit in range(size):
        total = sum(data["weight"] for data in graph[unit].values())
        assert get_attr(graph.nodes[unit], ALIAS_VF, 0.0) == pytest.approx(
            exact.intrinsic[unit] * total, rel=1e-9
        )


def test_a_created_relation_opens_its_partner_in_a_further_stage_of_the_event():
    """A partner inside the window of the creation emits at the same instant."""
    relation = 0.2
    window = relation * model.BOOST / (1.0 + relation)
    for lead, together in ((0.98 * window, True), (1.02 * window, False)):
        graph = _units(2, [model.FLOOR, model.FLOOR + lead])
        result = _assemble(graph, nx.path_graph(2), 0.01, relation)
        assert [pair[1:] for pair in result.created] == [(0, 1)]
        event = result.events[0]
        assert event.time == 0.0
        assert event.targets == ((0, 1) if together else (0,))
        assert len(event.waves) == (1 if together else 0)


def test_units_outside_the_quarter_turn_stay_unrelated_under_the_floor_on_pressure():
    forms = [model.FLOOR, model.SINK + (model.RAISED - model.SINK) * 0.5**0.5]
    graph = _units(2, forms)
    result = _assemble(graph, nx.path_graph(2), 3.0, WEAK)
    assert len(result.events) >= 4 and result.created == () and result.refused == 0
    assert not graph.has_edge(0, 1)


def test_an_invalid_share_is_rejected_and_the_graph_is_restored():
    forms = [model.FLOOR, model.FLOOR + 0.1 * model.BOOST]
    for share in (0.0, -1.0, True, 1.5):
        graph = _units(2, forms)
        with pytest.raises((TypeError, ValueError)):
            run_floor_assembly(
                graph,
                medium=[(0, 1)],
                relation=WEAK,
                floor=model.FLOOR,
                boost=model.BOOST,
                horizon=1.0,
                step=0.02,
                pressure=share,
            )
        assert not graph.has_edge(0, 1)
        assert [get_attr(graph.nodes[unit], ALIAS_EPI, 0.0) for unit in (0, 1)] == forms
