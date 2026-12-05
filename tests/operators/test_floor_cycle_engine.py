"""The cycle of Emission, Coherence and Dissonance in the research law.

With a declared ``cycle`` the research law executes the registered Coherence
(IL) on every unit that emits, and the registered Dissonance (OZ) on each
unit related to an emitter that stands outside its gate, when the live
grammar admits it. The exact model gives the expected events, the units
that the grammar refuses and the rule that refuses each, and runs no engine
code.
"""

import math
import warnings

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_emission_model as model
from tests.operators._floor_cycle_model import CycleModel
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_EPI
from tnfr.constants.canonical import (
    COHERENCE_RETENTION,
    DISSONANCE_AMPLIFICATION,
    EN_MIX_FACTOR,
    VAL_SCALE_FACTOR,
)
from tnfr.operators.dissonance import Dissonance
from tnfr.operators.grammar import validate_candidate
from tnfr.research.floor_emission import (
    ConductanceLaw,
    prepare_floor_units,
    run_floor_emission,
    set_capacity_by_total_conductance,
)

KEEP = COHERENCE_RETENTION
DEBT = "_grammar_u2_debt"


def _start(size, seed):
    spread = np.random.default_rng(seed).uniform(0.02, 0.98, size)
    return (model.FLOOR + model.BOOST * spread).tolist()


def _units(support, coupling, forms, rates=None):
    graph = prepare_floor_units(
        support, coupling=coupling, sink=model.SINK, forms=forms, boost=model.BOOST
    )
    if rates is not None:
        set_capacity_by_total_conductance(graph, dict(zip(support, rates)))
    return graph


def _run(graph, horizon, **options):
    options.setdefault("pressure", 1.0)
    options.setdefault("cycle", KEEP)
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


LEAD = [model.RAISED, model.RAISED - 0.3 * model.BOOST]
STEPS = [model.FLOOR + model.BOOST * share for share in (0.4, 1.0, 0.7)]
CASES = [
    # support, coupling, forms, events, rates
    (nx.empty_graph(1), 0.0, [model.RAISED], 5, None),
    (nx.path_graph(2), 0.1, LEAD, 9, None),
    (nx.path_graph(2), 0.3, [model.RAISED, model.RAISED - 0.45 * model.BOOST], 5, None),
    (nx.star_graph(4), 0.3, _start(5, 2), 9, None),
    (nx.star_graph(4), 0.3, _start(5, 1), 9, None),
    (nx.cycle_graph(6), 0.3, _start(6, 2), 8, None),
    (nx.path_graph(3), 0.25, STEPS, 10, (1.0, 0.9, 1.1)),
]


@pytest.mark.parametrize("support, coupling, forms, events, rates", CASES)
def test_the_cycle_in_the_research_law_follows_the_exact_model(
    support, coupling, forms, events, rates
):
    weighted = support.copy()
    nx.set_edge_attributes(weighted, coupling, "weight")
    exact = CycleModel(weighted, keep=KEEP, intrinsic=rates)
    record, state = exact.run(forms, events)

    graph = _units(support, coupling, forms, rates)
    assert graph.graph["GRAMMAR_REJECTION_MODE"] == "raise"
    result = _run(graph, record[-1][0] + 0.004)

    assert result.cycle == KEEP and len(result.events) == len(record)
    for event, (clock, targets, dissonant, refused) in zip(result.events, record):
        assert event.time == pytest.approx(clock, abs=1e-7)
        assert event.targets == targets
        # What the live grammar admitted and what it refused, with its rule.
        assert event.dissonant == dissonant
        assert event.refused == refused
        assert [stage.glyph for stage in event.coherences] == ["IL"]
        assert event.coherences[0].nodes_processed == len(targets)
        assert [stage.glyph for stage in event.dissonances] == ["OZ"] * bool(dissonant)
        for unit, _rules in refused:
            place = result.units.index(unit)
            assert event.forms_after[place] == event.forms_before[place]
    assert result.events[-1].forms_after == pytest.approx(state, abs=1e-7)

    # The grammar state of each unit is the one that the model kept.
    for place, unit in enumerate(support):
        history = list(graph.nodes[unit]["glyph_history"])
        assert history == exact.history[place][-len(history) :]
        assert graph.nodes[unit].get(DEBT, 0) == exact.debt[place]


def test_the_stages_of_the_cycle_write_reciprocal_factors_and_nothing_else():
    """One event of a pair apart: Coherence on the emitter, Dissonance on the other."""
    graph = _units(nx.path_graph(2), 0.1, LEAD)
    first = _run(graph, 0.6, max_events=1).events[0]
    assert (first.targets, first.dissonant) == ((1,), ())
    assert first.refused == ((0, ("U4a",)),)
    assert not validate_candidate(graph, 0, Dissonance.glyph).allowed

    before = {unit: get_attr(graph.nodes[unit], ALIAS_EPI, 0.0) for unit in graph}
    second = _run(graph, 0.6, max_events=1).events[0]
    assert (second.targets, second.dissonant, second.refused) == ((0,), (1,), ())
    assert KEEP * DISSONANCE_AMPLIFICATION == pytest.approx(1.0)

    # The held sinks keep their forms, and each unit moved by its own write.
    for unit in (0, 1):
        sink = ("sink", unit)
        assert get_attr(graph.nodes[sink], ALIAS_EPI, 0.0) == before[sink]
    raised = second.forms_before[0] + model.BOOST
    rest = (model.SINK + 0.1 * second.forms_before[1]) / 1.1
    settled = rest + KEEP * (raised - rest)
    assert second.forms_after[0] == pytest.approx(settled, abs=1e-12)
    rest = (model.SINK + 0.1 * settled) / 1.1
    moved = rest + (second.forms_before[1] - rest) / KEEP
    assert second.forms_after[1] == pytest.approx(moved, abs=1e-12)
    # The stored pressure is the pressure of the forms after the event.
    for unit, form, other in ((0, settled, moved), (1, moved, settled)):
        pressure = (model.SINK + 0.1 * other) / 1.1 - form
        assert get_attr(graph.nodes[unit], ALIAS_DNFR, 0.0) == pytest.approx(pressure)
    assert graph.graph.get("_oz_propagation_events") in (None, [])


def test_the_cycle_runs_under_the_floor_on_form_with_the_period_of_its_own_ratio():
    """A unit alone: Emission and Coherence are the Emission of a smaller ratio."""
    graph = _units(nx.empty_graph(1), 0.0, [model.RAISED])
    result = _run(graph, 2.2, pressure=None)
    spans = np.diff([event.time for event in result.events])
    assert len(spans) >= 3
    assert spans == pytest.approx(math.log(KEEP / (1.0 - model.RATIO)), abs=1e-7)
    height = result.events[-1].forms_after[0] - model.SINK
    assert height == pytest.approx(KEEP * (model.RAISED - model.SINK), abs=1e-12)


def test_the_cycle_rejects_what_it_excludes_and_a_factor_without_rhythm():
    pair = nx.path_graph(2)
    for options in (
        {"reception": EN_MIX_FACTOR},
        {"holding": 0.25},
        {"consensus": 0.5},
        {"exchange": VAL_SCALE_FACTOR},
        {"conductance": ConductanceLaw(rate=0.5, gain=1.0)},
        {"cycle": 1.0},
        {"cycle": 0.0},
        {"cycle": True},
        # The registered factor leaves no rhythm below a sink ratio of 0.2415.
        {"cycle": 1.0 - model.RATIO},
    ):
        graph = _units(pair, 0.3, LEAD)
        with pytest.raises((TypeError, ValueError)):
            _run(graph, 1.0, **options)
        forms = [get_attr(graph.nodes[unit], ALIAS_EPI, 0.0) for unit in (0, 1)]
        assert forms == LEAD and "glyph_history" not in graph.nodes[0]
    assert 1.0 - KEEP == pytest.approx(1.0 / (math.pi + 1.0))
