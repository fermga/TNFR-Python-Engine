"""Relations and events under the floor on pressure, in the research law.

The research law runs the conductance law and the holding event with a
floor that reads the pressure of a unit, and the registered Coherence stage
moves two units that emitted together. The numerical model gives the
expected values of the runs and executes no engine code.
"""

import math
import warnings

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_conductance_model as law
from tests.operators import _floor_emission_model as model
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_EPI
from tnfr.constants.canonical import COHERENCE_RETENTION, DELTA_PHI_MAX
from tnfr.operators.coherence import Coherence
from tnfr.operators.network_stage import execute_pointwise_stage
from tnfr.research.floor_emission import (
    ConductanceLaw,
    commit_floor_pressures,
    prepare_floor_units,
    run_floor_emission,
    set_capacity_by_total_conductance,
    write_floor_pressures,
)

QUARTER = DELTA_PHI_MAX / (2.0 * math.pi)
PAIR = law.complete(2)


def _pair(coupling, forms, rates):
    graph = prepare_floor_units(
        nx.path_graph(2),
        coupling=coupling,
        sink=model.SINK,
        forms=list(forms),
        boost=model.BOOST,
    )
    graph.graph["RANDOM_SEED"] = 3
    set_capacity_by_total_conductance(graph, dict(zip((0, 1), rates)))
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
            pressure=1.0,
            **options,
        )


def test_the_research_law_moves_a_relation_under_the_floor_on_pressure():
    """Two unequal units whose conductance follows the law, at a gain of four."""
    rates, forms, horizon = (1.0, 0.9), (model.RAISED, model.RAISED), 8.0
    numeric = law.ConductanceModel(
        PAIR, rate=0.5, gain=4.0, row="sum", share=1.0, intrinsic=rates
    )
    record, shapes, held = numeric.run(np.array(forms), 0.3 * PAIR, horizon)

    graph = _pair(0.3, forms, rates)
    result = _run(graph, horizon, conductance=ConductanceLaw(rate=0.5, gain=4.0))

    assert len(result.events) == len(record) >= 8
    for event, (clock, units) in zip(result.events, record):
        assert event.time == pytest.approx(clock, abs=1e-8)
        assert event.targets == units
    assert result.forms == pytest.approx(shapes, abs=1e-8)
    assert result.conductances[0] == pytest.approx(held[0, 1], abs=1e-9)
    assert any(len(event.targets) == 2 for event in result.events)


def test_the_research_law_holds_a_slower_unit_under_the_floor_on_pressure():
    """A slowdown beyond the tolerance of the floor at a weak coupling."""
    rates, forms, horizon = (1.0, 0.85), (model.RAISED, model.RAISED), 6.0
    numeric = law.ConductanceModel(
        PAIR,
        rate=0.0,
        gain=0.0,
        row="sum",
        share=1.0,
        window=QUARTER,
        intrinsic=rates,
    )
    record, shapes, _held = numeric.run(np.array(forms), 0.1 * PAIR, horizon)

    result = _run(_pair(0.1, forms, rates), horizon, holding=QUARTER)

    assert len(result.events) == len(record) >= 6
    for event, (clock, units) in zip(result.events, record):
        assert event.time == pytest.approx(clock, abs=1e-8)
        assert event.targets == units
    assert result.forms == pytest.approx(shapes, abs=1e-8)
    taken = [units for _clock, units in numeric.taken]
    assert [event.held for event in result.events if event.held] == taken
    assert len(taken) >= len(record) - 2


def test_the_registered_coherence_draws_two_units_that_emitted_together():
    """One stage on both units, without a pressure refresh, carried into form."""
    coupling, apart = 0.3, 0.02
    forms = (model.RAISED + apart, model.RAISED)
    graph = _pair(coupling, forms, (1.0, 1.0))
    written = write_floor_pressures(graph)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        execute_pointwise_stage(graph, Coherence(), (0, 1), require_exact_operator=True)
    moves = commit_floor_pressures(graph, written)
    assert set(moves) == {0, 1}
    after = [get_attr(graph.nodes[unit], ALIAS_EPI, 0.0) for unit in (0, 1)]
    keep = COHERENCE_RETENTION
    mean = (keep + coupling) / (1.0 + coupling)
    narrow = (keep * (1.0 + 2.0 * coupling) - coupling) / (1.0 + coupling)
    height = sum(forms) / 2.0 - model.SINK
    assert sum(after) / 2.0 - model.SINK == pytest.approx(mean * height, rel=1e-12)
    assert after[0] - after[1] == pytest.approx(narrow * apart, rel=1e-9)
