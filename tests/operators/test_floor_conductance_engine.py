"""The conductance law executed by the research law of the engine.

Conductances flow with the forms on the shared RK4 kernel, the default
pressure is refreshed from the trial conductances and the capacity of each
unit follows its total conductance. The expected values come from the
numerical model, which advances the same equations in plain arithmetic and
runs no engine code.
"""

import warnings

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_conductance_model as law
from tests.operators import _floor_emission_model as model
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_EPI, ALIAS_VF
from tnfr.constants.canonical import EN_MIX_FACTOR
from tnfr.research.floor_emission import (
    ConductanceLaw,
    prepare_floor_units,
    run_floor_emission,
)
from tnfr.types import require_finite_real_scalar_epi

RATE = 0.2
PAIR_FORMS = (0.35, 0.075)


def _units(support, coupling, forms, reception=None):
    return prepare_floor_units(
        support,
        coupling=coupling,
        sink=model.SINK,
        forms=forms,
        boost=model.BOOST,
        reception=reception,
    )


def _run(graph, horizon, gain=0.8, reception=None, **options):
    options.setdefault("conductance", ConductanceLaw(rate=RATE, gain=gain))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return run_floor_emission(
            graph,
            floor=model.FLOOR,
            boost=model.BOOST,
            horizon=horizon,
            step=0.02,
            reception=reception,
            **options,
        )


def _compare(support, coupling, forms, horizon, gain=0.8, reception=None):
    graph = _units(support, coupling, forms, reception)
    result = _run(graph, horizon, gain=gain, reception=reception)

    matrix = nx.to_numpy_array(support)
    numeric = law.ConductanceModel(
        matrix, rate=RATE, gain=gain, row="sum", mix=reception or 0.0
    )
    record, shapes, held = numeric.run(
        np.array(forms, dtype=float), coupling * matrix, horizon
    )

    assert len(result.events) == len(record) >= 4
    assert [event.targets for event in result.events] == [
        units for _clock, units in record
    ]
    assert [event.time for event in result.events] == pytest.approx(
        [clock for clock, _units in record], abs=1e-8
    )
    assert result.forms == pytest.approx(shapes, abs=1e-8)
    assert len(result.pairs) == support.number_of_edges()
    for (left, right), value in zip(result.pairs, result.conductances):
        assert value == pytest.approx(held[left, right], abs=1e-9)
        assert graph[left][right]["weight"] == value
    # The capacity of a unit is its total conductance: unit rate, unit sink.
    for unit in result.units:
        total = sum(data["weight"] for data in graph[unit].values())
        assert get_attr(graph.nodes[unit], ALIAS_VF, 0.0) == pytest.approx(
            total, abs=1e-12
        )
    return graph, result


def test_a_pair_grows_its_relation_in_the_engine_as_in_the_numerical_model():
    graph, result = _compare(nx.path_graph(2), 0.0, PAIR_FORMS, 4.0)
    assert result.conductance == ConductanceLaw(rate=RATE, gain=0.8)
    assert result.pairs == ((0, 1),)
    assert result.conductances[0] > 0.05
    assert result.events[0].conductances[0] < result.conductances[0]
    assert graph[0][("sink", 0)]["weight"] == 1.0


def test_the_law_runs_with_reception_in_the_engine():
    _graph, result = _compare(
        nx.path_graph(2), 0.05, PAIR_FORMS, 4.0, reception=EN_MIX_FACTOR
    )
    assert all(len(event.receivers) == 1 for event in result.events)


@pytest.mark.slow
@pytest.mark.parametrize(
    "support, coupling, forms, gain",
    [
        (nx.cycle_graph(5), 0.2, tuple(law.rotation(5, 2, 0.2)), 0.8),
        (nx.complete_graph(4), 0.05, (0.375, 0.2, 0.075, -0.05), 0.5),
    ],
)
def test_a_ring_and_a_complete_support_follow_the_numerical_model(
    support, coupling, forms, gain
):
    _compare(support, coupling, forms, 4.0, gain=gain)


def test_a_failed_stage_restores_conductances_and_capacities():
    graph = _units(nx.path_graph(2), 0.1, PAIR_FORMS)
    graph.graph["GLYPH_FACTORS"] = {"AL_boost": 0.4}
    with pytest.raises(RuntimeError, match="declared boost"):
        _run(graph, 4.0)

    assert graph[0][1]["weight"] == 0.1
    for unit, form in zip((0, 1), PAIR_FORMS):
        assert get_attr(graph.nodes[unit], ALIAS_VF, 0.0) == pytest.approx(1.1)
        assert (
            get_attr(
                graph.nodes[unit], ALIAS_EPI, 0.0, conv=require_finite_real_scalar_epi
            )
            == form
        )
    assert "_t" not in graph.graph


def test_invalid_conductance_preparations_are_rejected():
    for law_value in ((0.2, 0.8), ConductanceLaw(rate=0.0, gain=0.8)):
        with pytest.raises((TypeError, ValueError)):
            _run(_units(nx.path_graph(2), 0.1, PAIR_FORMS), 1.0, conductance=law_value)

    negative = _units(nx.path_graph(2), 0.1, PAIR_FORMS)
    negative[0][1]["weight"] = -0.1
    with pytest.raises(ValueError, match="conductance"):
        _run(negative, 1.0)

    # A vanishing conductance is a potential relation only under a law, and
    # only between two units.
    potential = _units(nx.path_graph(2), 0.0, PAIR_FORMS)
    with pytest.raises(ValueError, match="conductance"):
        _run(potential, 1.0, conductance=None)
    unsunk = _units(nx.path_graph(2), 0.1, PAIR_FORMS)
    unsunk[0][("sink", 0)]["weight"] = 0.0
    with pytest.raises(ValueError, match="two units"):
        _run(unsunk, 1.0)
