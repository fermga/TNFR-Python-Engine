"""The holding event in the research law, and the registered Resonance stage.

The research law executes the holding event as the registered Reception at a
mix of one, with the emitters as explicit sources, on the units inside the
window. The exact and the numerical model give the expected values and run
no engine code.

The last tests execute the registered Resonance stage on a receiver of the
set. They record what that stage does there: it is the evidence for leaving
its capacity rise outside the set.
"""

import math
import warnings

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_conductance_model as law
from tests.operators import _floor_emission_model as model
from tnfr.alias import get_attr, set_attr
from tnfr.constants.aliases import ALIAS_EPI, ALIAS_THETA, ALIAS_VF
from tnfr.constants.canonical import (
    COUPLING_FINE,
    COUPLING_GENTLE,
    COUPLING_MODERATE,
    DELTA_PHI_MAX,
    EN_MIX_FACTOR,
    VF_MAX_CANONICAL,
)
from tnfr.dynamics.dnfr import default_compute_delta_nfr
from tnfr.errors import TNFRValueError
from tnfr.operators.emission import Emission
from tnfr.operators.network_stage import execute_neighbor_stage, execute_pointwise_stage
from tnfr.operators.resonance import Resonance
from tnfr.research.floor_emission import (
    ConductanceLaw,
    prepare_floor_units,
    run_floor_emission,
    set_capacity_by_total_conductance,
)

QUARTER = DELTA_PHI_MAX / (2.0 * math.pi)


def _units(support, coupling, forms, reception=None, sink=model.SINK):
    return prepare_floor_units(
        support,
        coupling=coupling,
        sink=sink,
        forms=forms,
        boost=model.BOOST,
        reception=reception,
    )


def _run(graph, horizon, **options):
    options.setdefault("holding", QUARTER)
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


def _history(graph, node):
    return "".join(graph.nodes[node].get("glyph_history", ()))


@pytest.mark.parametrize(
    "support, coupling, start, reception, rates, events",
    [
        (nx.path_graph(2), 0.3, (0.1, 1.0), None, None, 6),
        (nx.path_graph(2), 0.3, (0.45, 1.0), EN_MIX_FACTOR, None, 6),
        (nx.path_graph(2), 0.1, (1.0, 1.0), None, (1.0, 0.85), 6),
        (nx.complete_graph(4), 0.2, (0.9, 0.3, 0.55, 0.1), EN_MIX_FACTOR, None, 10),
        (nx.star_graph(3), 0.2, (0.5, 0.9, 0.6, 0.3), EN_MIX_FACTOR, None, 10),
        (
            nx.cycle_graph(6),
            0.4,
            (0.9, 0.3, 0.55, 0.1, 0.7, 0.2),
            EN_MIX_FACTOR,
            None,
            14,
        ),
    ],
)
def test_the_research_law_with_holding_follows_the_exact_model(
    support, coupling, start, reception, rates, events
):
    forms = [model.FLOOR + model.BOOST * share for share in start]
    exact = model.FloorEmissionModel(
        support,
        coupling,
        mix=reception or 0.0,
        intrinsic=1.0 if rates is None else rates,
        window=QUARTER,
    )
    state, clock, expected = np.array(forms), 0.0, []
    for _ in range(events):
        elapsed, targets, state = exact.event(state)
        clock += elapsed
        expected.append((clock, targets, exact.receivers, exact.adopters, state.copy()))

    engine = _units(support, coupling, forms, reception)
    if rates is not None:
        set_capacity_by_total_conductance(engine, dict(zip(support, rates)))
    configured = dict(engine.graph["GLYPH_FACTORS"])
    result = _run(engine, expected[-1][0] + 0.004, reception=reception)

    assert result.holding == QUARTER
    assert engine.graph["GLYPH_FACTORS"] == configured
    assert len(result.events) == len(expected)
    for event, (clock, targets, receivers, taken, after) in zip(
        result.events, expected
    ):
        assert event.time == pytest.approx(clock, abs=1e-7)
        assert event.targets == targets
        assert event.receivers == receivers
        assert event.held == taken
        assert event.forms_after == pytest.approx(after, abs=1e-7)
        mixes = {unit in taken for unit in receivers}
        assert len(event.receptions) >= len(mixes)
    held = sum(len(event.held) for event in result.events)
    assert (held == 0) == (start == (0.45, 1.0))
    # Every stage was an Emission or a Reception; the history keeps the last ones.
    words = "".join(_history(engine, node) for node in support)
    assert {words[place : place + 2] for place in range(0, len(words), 2)} == {
        "AL",
        "EN",
    }


def test_holding_runs_with_the_conductance_law_as_in_the_numerical_model():
    support, forms = nx.path_graph(2), (0.35, 0.33)
    graph = _units(support, 0.05, forms)
    result = _run(graph, 6.0, conductance=ConductanceLaw(rate=0.2, gain=0.8))

    matrix = nx.to_numpy_array(support)
    numeric = law.ConductanceModel(
        matrix, rate=0.2, gain=0.8, row="sum", window=QUARTER
    )
    record, shapes, held = numeric.run(np.array(forms), 0.05 * matrix, 6.0)

    assert [event.targets for event in result.events] == [
        units for _clock, units in record
    ]
    assert [event.time for event in result.events] == pytest.approx(
        [clock for clock, _units in record], abs=1e-8
    )
    assert [event.held for event in result.events if event.held] == [
        units for _clock, units in numeric.taken
    ]
    assert result.events[0].held == (0,)
    assert all(event.targets == (0, 1) for event in result.events[1:])
    assert result.forms == pytest.approx(shapes, abs=1e-8)
    assert result.conductances[0] == pytest.approx(held[0, 1], abs=1e-9)
    # Equal forms carry no difference: the relation of the held pair decays.
    assert result.conductances[0] < result.events[1].conductances[0] < 0.05


def test_invalid_holding_is_rejected_and_a_failed_run_restores_the_graph():
    forms = [model.FLOOR + 0.45 * model.BOOST, model.RAISED]
    for bad in (0.0, 0.6, -0.25, True):
        with pytest.raises((TypeError, ValueError)):
            _run(_units(nx.path_graph(2), 0.3, forms), 2.0, holding=bad)

    bare = _units(nx.path_graph(2), 0.3, forms)
    bare.remove_edge(1, ("sink", 1))
    set_capacity_by_total_conductance(bare, {0: 1.0, 1: 1.0})
    with pytest.raises(ValueError, match="held neighbor"):
        _run(bare, 2.0)

    high = _units(nx.path_graph(2), 0.3, forms, sink=model.FLOOR + 0.01)
    with pytest.raises(ValueError, match="rest form"):
        _run(high, 2.0)

    # A receiver outside the window meets a mix other than the declared one.
    engine = _units(nx.path_graph(2), 0.3, forms, reception=0.5)
    configured = dict(engine.graph["GLYPH_FACTORS"])
    with pytest.raises(RuntimeError, match="declared mix"):
        _run(engine, 2.0, reception=0.25)
    assert engine.graph["GLYPH_FACTORS"] == configured
    assert _history(engine, 0) == _history(engine, 1) == ""
    assert "_t" not in engine.graph


def _after_an_emission(sink, receiver_angle, factors=(), sink_phase=None):
    """A pair in which unit 0 just rose and unit 1 stands at ``receiver_angle``.

    The stored phase of each unit is written from the angle of its form.
    """
    floor, raised = sink + model.BOOST, sink + 2.0 * model.BOOST
    span = raised - sink
    receiver = sink + span * 0.5**receiver_angle
    graph = _units(nx.path_graph(2), 0.3, (floor, receiver), sink=sink)
    graph.graph["GLYPH_FACTORS"].update(factors)
    execute_pointwise_stage(
        graph,
        Emission(),
        (0,),
        compute_delta_nfr=default_compute_delta_nfr,
        require_exact_operator=True,
    )
    for unit in (0, 1):
        form = get_attr(graph.nodes[unit], ALIAS_EPI, 0.0)
        angle = math.log(span / (form - sink)) / math.log(2.0)
        set_attr(graph.nodes[unit], ALIAS_THETA, 2.0 * math.pi * (angle % 1.0))
    if sink_phase is not None:
        for unit in (0, 1):
            set_attr(graph.nodes[("sink", unit)], ALIAS_THETA, sink_phase)
    return graph, raised, receiver


def _resonate(graph):
    return execute_neighbor_stage(
        graph,
        Resonance(),
        (1,),
        compute_delta_nfr=default_compute_delta_nfr,
        require_exact_operator=True,
    )


def _state(graph, node):
    data = graph.nodes[node]
    return tuple(
        get_attr(data, alias, 0.0) for alias in (ALIAS_EPI, ALIAS_VF, ALIAS_THETA)
    )


def test_the_registered_resonance_stage_rejects_a_form_that_would_change_sign():
    """With the zero of form between sink and raised form the stage refuses."""
    graph, _raised, receiver = _after_an_emission(
        model.SINK, 0.85, {"RA_epi_diff": 1.0}, sink_phase=math.pi
    )
    assert receiver < 0.0 < get_attr(graph.nodes[0], ALIAS_EPI, 0.0)
    before = _state(graph, 1)
    with pytest.raises(TNFRValueError, match="nonzero_epi_sign_would_flip"):
        _resonate(graph)
    assert _state(graph, 1) == before


def test_the_registered_resonance_stage_reads_every_neighbor_inside_its_gate():
    """A sink whose stored phase is compatible enters the mean."""
    graph, raised, _receiver = _after_an_emission(0.0, 0.85, {"RA_epi_diff": 1.0})
    _resonate(graph)
    assert _state(graph, 1)[0] == pytest.approx(0.5 * raised, abs=1e-12)

    # Outside the quarter turn of the emitter only the sink is read.
    graph, _raised, _receiver = _after_an_emission(
        0.0, 0.5, {"RA_epi_diff": 1.0}, sink_phase=math.pi
    )
    capacity = _state(graph, 1)[1]
    _resonate(graph)
    assert _state(graph, 1)[:2] == (0.0, capacity)


def test_the_registered_resonance_stage_takes_the_form_and_raises_the_capacity():
    """Factor one, phase written from form, sink half a turn from the gate."""
    graph, raised, receiver = _after_an_emission(
        0.0, 0.85, {"RA_epi_diff": 1.0}, sink_phase=math.pi
    )
    _form, capacity, phase = _state(graph, 1)
    _resonate(graph)
    form, raised_capacity, moved = _state(graph, 1)
    assert form == pytest.approx(raised, abs=1e-12)
    assert raised_capacity == pytest.approx(capacity * (1.0 + COUPLING_FINE), rel=1e-12)
    assert moved == pytest.approx(
        phase + COUPLING_GENTLE * (2.0 * math.pi - phase), abs=1e-12
    )
    assert _history(graph, 1) == "RA"

    # From inside the configured capacity rails the rise stops at the ceiling.
    # A prepared graph declares none, so the registered one is declared here.
    assert graph.graph["VF_MAX"] == math.inf
    ceiling = graph.graph["VF_MAX"] = VF_MAX_CANONICAL
    set_attr(graph.nodes[1], ALIAS_VF, 0.99 * ceiling)
    assert 0.99 * ceiling * (1.0 + COUPLING_FINE) > ceiling
    _resonate(graph)
    assert _state(graph, 1)[1] == ceiling

    # The registered default factor moves the form by a sixth of the gap.
    graph, raised, receiver = _after_an_emission(0.0, 0.85, sink_phase=math.pi)
    _resonate(graph)
    assert _state(graph, 1)[0] == pytest.approx(
        receiver + COUPLING_MODERATE * (raised - receiver), abs=1e-12
    )


def test_the_capacity_rise_of_resonance_makes_the_events_of_a_held_pair_accumulate():
    """Each taking multiplies the rate of the slower unit, with nothing to bound it."""
    gain = 1.0 + COUPLING_FINE
    rates = [1.0, 0.9]
    state = np.array([model.RAISED, model.RAISED])
    spans = []
    for _ in range(120):
        pair = model.FloorEmissionModel(
            nx.path_graph(2), 1e-6, intrinsic=tuple(rates), window=QUARTER
        )
        elapsed, targets, state = pair.event(state)
        assert len(targets) == 1 and pair.adopters == (1 - targets[0],)
        assert rates[targets[0]] > rates[pair.adopters[0]]
        rates[pair.adopters[0]] *= gain
        spans.append(elapsed)

    assert spans[-1] == pytest.approx(spans[-3] / gain, rel=1e-4)
    fall = math.log(1.0 / (1.0 - model.RATIO))
    assert spans[-1] < fall * gain**-55
    # Every later span is shorter by the same factor: the event times converge.
    assert sum(spans) + spans[-1] / (1.0 - gain**-0.5) < 2.0 * fall / (
        0.9 * (1.0 - 1.0 / gain)
    )
