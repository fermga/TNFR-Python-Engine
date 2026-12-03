"""Contract of the floor emission research law on the engine's own owners.

The flow runs on the shared RK4 kernel with the default pressure, and every
event is the registered Emission executed by the atomic pointwise stage
under live grammar. The expected event times come from the exact arithmetic
model, which runs no engine code.
"""

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_emission_model as model
from tests.operators._floor_emission_setup import build_units
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_EPI, ALIAS_VF
from tnfr.research.floor_emission import run_floor_emission
from tnfr.types import require_finite_real_scalar_epi

PAIR = nx.path_graph(2)
STEP = 0.02


def _run(graph, **options):
    options.setdefault("floor", model.FLOOR)
    options.setdefault("boost", model.BOOST)
    options.setdefault("step", STEP)
    return run_floor_emission(graph, **options)


def _forms(graph, nodes):
    return [
        get_attr(graph.nodes[node], ALIAS_EPI, 0.0, conv=require_finite_real_scalar_epi)
        for node in nodes
    ]


def _history(graph, node):
    return list(graph.nodes[node].get("glyph_history", ()))


def test_events_follow_the_exact_model_of_a_pair():
    start = (model.RAISED - 0.3, model.RAISED)
    result = _run(build_units(PAIR, 0.5, forms=start), horizon=3.5)
    expected, _state = model.FloorEmissionModel(PAIR, 0.5).run(start, 6)

    assert len(result.events) == 6
    for event, (clock, targets) in zip(result.events, expected):
        assert event.targets == targets
        assert event.time == pytest.approx(clock, abs=1e-7)
        raised = [place for place, _unit in enumerate(result.units) if place in targets]
        for place in raised:
            assert event.forms_before[place] == pytest.approx(model.FLOOR, abs=1e-11)
            assert event.forms_after[place] == pytest.approx(model.RAISED, abs=1e-11)


def test_units_at_one_floor_emit_in_one_atomic_stage():
    graph = build_units(PAIR, 0.5)
    result = _run(graph, horizon=2.5)
    period = 1.5 * np.log(1.0 / (1.0 - model.RATIO))

    assert [event.targets for event in result.events] == [(0, 1), (0, 1)]
    assert [event.time for event in result.events] == pytest.approx(
        [period, 2.0 * period], abs=1e-7
    )
    assert _history(graph, 0) == _history(graph, 1) == ["AL", "AL"]


def test_the_graph_holds_the_final_state_and_only_emissions_ran():
    graph = build_units(PAIR, 0.5, forms=(model.RAISED - 0.3, model.RAISED))
    result = _run(graph, horizon=3.5)

    assert graph.graph["_t"] == result.end_time == 3.5
    assert _forms(graph, result.units) == list(result.forms)
    assert _forms(graph, [("sink", 0), ("sink", 1)]) == [model.SINK, model.SINK]
    for unit in result.units:
        assert _history(graph, unit) == ["AL"] * 3
        assert get_attr(graph.nodes[unit], ALIAS_VF, 0.0) == 1.0
    for sink in (("sink", 0), ("sink", 1)):
        assert _history(graph, sink) == []
    # The stored pressure is the refreshed form row at the final forms.
    first, second = result.forms
    assert get_attr(graph.nodes[0], ALIAS_DNFR, 0.0) == pytest.approx(
        (model.SINK + 0.5 * second) / 1.5 - first, abs=1e-12
    )
    assert result.steps <= result.evaluations


def test_a_run_continues_from_the_committed_state():
    start = (model.RAISED - 0.3, model.RAISED)
    whole = _run(build_units(PAIR, 0.5, forms=start), horizon=3.0)
    graph = build_units(PAIR, 0.5, forms=start)
    first = _run(graph, horizon=1.25)
    second = _run(graph, horizon=1.75)

    assert second.start_time == first.end_time == 1.25
    assert [event.time for event in first.events + second.events] == pytest.approx(
        [event.time for event in whole.events], abs=1e-8
    )
    assert second.forms == pytest.approx(whole.forms, abs=1e-8)


def test_max_events_stops_after_the_requested_stage():
    graph = build_units(PAIR, 0.5, forms=(model.RAISED - 0.3, model.RAISED))
    result = _run(graph, horizon=3.5, max_events=2)
    assert len(result.events) == 2
    assert result.end_time == result.events[-1].time < 3.5
    assert graph.graph["_t"] == result.end_time


def test_a_rise_other_than_the_declared_boost_restores_the_graph():
    start = (model.RAISED - 0.3, model.RAISED)
    graph = build_units(PAIR, 0.5, forms=start)
    graph.graph["GLYPH_FACTORS"] = {"AL_boost": 0.4}
    with pytest.raises(RuntimeError, match="declared boost"):
        _run(graph, horizon=3.5)

    assert _forms(graph, (0, 1)) == list(start)
    assert "_t" not in graph.graph
    assert _history(graph, 0) == _history(graph, 1) == []


@pytest.mark.parametrize(
    "change, options, error",
    [
        ({"DNFR_WEIGHTS": {"phase": 0.5, "epi": 0.5}}, {}, ValueError),
        ({"GAMMA": {"type": "kuramoto_linear", "beta": 0.1}}, {}, ValueError),
        ({}, {"floor": {0: model.FLOOR}}, ValueError),
        ({}, {"floor": model.RAISED + 0.1}, ValueError),
        ({}, {"horizon": True}, TypeError),
        ({}, {"step": 0.0}, ValueError),
        ({}, {"boost": -0.5}, ValueError),
        ({}, {"tolerance": float("nan")}, ValueError),
        ({}, {"max_events": 0}, ValueError),
    ],
)
def test_invalid_preparations_are_rejected_before_any_write(change, options, error):
    graph = build_units(PAIR, 0.5, forms=(model.RAISED - 0.3, model.RAISED))
    graph.graph.update(change)
    options.setdefault("horizon", 1.0)
    with pytest.raises(error):
        _run(graph, **options)
    assert _forms(graph, (0, 1)) == [model.RAISED - 0.3, model.RAISED]
    assert "_t" not in graph.graph


def test_a_graph_without_units_or_with_directed_support_is_rejected():
    held = build_units(PAIR, 0.5)
    for node in held:
        held.nodes[node][ALIAS_VF[0]] = 0.0
    with pytest.raises(ValueError, match="positive capacity"):
        _run(held, horizon=1.0)
    with pytest.raises(TypeError, match="undirected"):
        _run(build_units(PAIR, 0.5).to_directed(), horizon=1.0)
