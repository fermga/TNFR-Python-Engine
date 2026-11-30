"""Source selection, public Dissonance propagation and the receiver's native action."""

import logging
import math
from fractions import Fraction

import pytest

from tests.operators.test_dissonance_arrival_growth import FORMS, GAIN, _prepare_oz
from tests.operators.test_emission_episode_admission import _form
from tests.operators.test_emission_triple_mutation import NODES, START_WORD, A, B, C
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_SI, ALIAS_THETA, ALIAS_VF
from tnfr.dynamics.selectors import DefaultGlyphSelector, apply_native_operator_batch
from tnfr.metrics.sense_index import compute_Si, get_Si_weights
from tnfr.operators import Dissonance
from tnfr.operators._phase_gate import resolve_u3_phase_neighbors
from tnfr.operators.grammar_debt import read_grammar_state
from tnfr.operators.network_stage import TWO_PHASE_JACOBI, execute_dissonance_stage

LOG = logging.getLogger(__name__)


def _prepare_offer(source_capacity):
    graph = _prepare_oz(1 / 2, source_capacity)
    graph.nodes[C].update(nu_f=1.0, delta_nfr=1 / 32)
    history = graph.graph["history"]
    history["since_EN"][C] = 0
    assert all(
        history[key] == dict.fromkeys(NODES, 0) for key in ("since_EN", "since_AL")
    )
    assert graph.graph["RANDOM_SEED"] == 43
    return graph


def _check_receiver_visit(graph, delivered, source_capacity, source_glyph, expected):
    history = graph.graph["history"]
    edges = tuple(graph.edges(data="weight"))
    source_pressure = float(GAIN / 2)
    magnitude = float((GAIN - 1) / 4)
    pre_pressure = 1 / 32 + (magnitude if delivered else 0)
    receipts = graph.nodes[C].get("_oz_propagation", [])
    assert receipts == (
        [
            dict(
                from_node=A,
                magnitude=magnitude,
                phase_weight=1.0,
                coupling_weight=1.0,
            )
        ]
        if delivered
        else []
    )
    assert not graph.nodes[B].get("_oz_propagation")
    pressures = tuple(get_attr(graph.nodes[n], ALIAS_DNFR) for n in NODES)
    assert pressures == (source_pressure, 0, pre_pressure)
    maximum = max(map(abs, pressures))
    assert maximum == source_pressure
    relative_pressure = pre_pressure / maximum
    assert tuple(_form(graph, n) for n in NODES) == FORMS
    assert read_grammar_state(graph.nodes[A]).history == (*START_WORD, "OZ")
    assert read_grammar_state(graph.nodes[A]).u2_debt == 1
    assert read_grammar_state(graph.nodes[C]).history == ("AL", "IL")
    assert all(
        history[key] == dict.fromkeys(NODES, 0) for key in ("since_AL", "since_EN")
    )
    prior_receipts = [dict(event) for event in receipts]
    phase_gate = resolve_u3_phase_neighbors(
        graph.graph,
        get_attr(graph.nodes[C], ALIAS_THETA),
        graph[C],
        phase_getter=lambda n: get_attr(graph.nodes[n], ALIAS_THETA),
        operator_code="RA",
    )
    assert phase_gate.neighbors == (A,)

    compute_Si(graph, inplace=True, n_jobs=1)
    alpha, beta, gamma = get_Si_weights(graph)
    sense = get_attr(graph.nodes[C], ALIAS_SI)
    assert sense == pytest.approx(
        alpha / 6 + beta * 2 / 3 + gamma * (1 - relative_pressure),
        abs=2**-50,
        rel=0,
    )
    decisions, epi_trace = [], []
    apply_native_operator_batch(
        graph, history, decision_trace=decisions, epi_trace=epi_trace
    )
    assert tuple(choice.node for choice in decisions) == NODES
    for choice, glyph in zip(decisions, (source_glyph, "IL", expected), strict=True):
        assert choice.selector_evaluated and choice.lag_reason is None
        assert choice.since_al == choice.since_en == 1
        assert choice.selection.kind == "default"
        assert choice.selection.base_candidate == choice.requested_glyph == glyph
        assert choice.grammar_decision.allowed
        assert choice.grammar_decision.outcome == "accepted"
        assert choice.post_gate_glyph == choice.applied_glyph == glyph
        assert choice.status == "applied"
    assert graph.nodes[C].get("_oz_propagation", []) == prior_receipts
    assert all(not graph.nodes[n].get("_oz_propagation") for n in (A, B))
    receiver = decisions[2].selection
    assert receiver.normalized_metrics[:2] == (sense, relative_pressure)
    # Snapshot normalization precedes A's direct pressure update during dispatch.
    assert decisions[0].selection.normalized_metrics[1] == 1
    thresholds = dict(receiver.thresholds)
    assert thresholds["si_lo"] < sense < thresholds["si_hi"]
    assert thresholds["dnfr_hi"] == 0.133
    assert (relative_pressure > thresholds["dnfr_hi"]) is delivered

    (batch,) = epi_trace
    assert batch.completed and batch.available and batch.clock_preserved
    assert graph.graph["_t"] == 1 and tuple(graph.edges(data="weight")) == edges
    assert all(dispatch.returned for dispatch in batch.dispatches)
    assert tuple(item.glyph for item in batch.dispatches) == (
        source_glyph,
        "IL",
        expected,
    )
    assert batch.dispatches[2].before.exact_epi == FORMS
    assert batch.exact_outside_dispatch_variation == (0, 0, 0)
    assert read_grammar_state(graph.nodes[A]).history == (
        *START_WORD,
        "OZ",
        source_glyph,
    )
    assert read_grammar_state(graph.nodes[B]).history == ("AL", "IL", "IL")
    assert read_grammar_state(graph.nodes[C]).history == ("AL", "IL", expected)
    assert tuple(get_attr(graph.nodes[n], ALIAS_THETA) for n in NODES) == (
        0,
        2 * math.pi / 3,
        0,
    )
    assert (_form(graph, A), _form(graph, B)) == FORMS[:2]
    assert (
        get_attr(graph.nodes[A], ALIAS_VF),
        get_attr(graph.nodes[B], ALIAS_VF),
    ) == (source_capacity, 6)
    assert get_attr(graph.nodes[B], ALIAS_DNFR) == 0
    source_after = get_attr(graph.nodes[A], ALIAS_DNFR)
    factors = graph.graph["GLYPH_FACTORS"]
    eta, jitter = factors["NAV_eta"], factors["NAV_jitter"]
    if source_glyph == "OZ":
        assert source_after == float(GAIN * (GAIN / 2))
        assert read_grammar_state(graph.nodes[A]).u2_debt == 2
        if delivered:
            assert (
                pre_pressure / source_after < thresholds["dnfr_hi"] < relative_pressure
            )
    else:
        assert abs(source_after - ((1 - eta) * source_pressure + eta * 2)) <= jitter
    form, capacity, pressure = (
        _form(graph, C),
        get_attr(graph.nodes[C], ALIAS_VF),
        get_attr(graph.nodes[C], ALIAS_DNFR),
    )
    if delivered:
        assert (form, capacity) == (FORMS[2], 1)
        assert abs(pressure - ((1 - eta) * pre_pressure + eta)) <= jitter
        assert pressure > pre_pressure
    else:
        mix = factors["RA_epi_diff"]
        assert form == (1 - mix) * float(FORMS[2]) + mix * float(FORMS[0])
        assert capacity == 1 + factors["RA_vf_amplification"]
        assert pressure == pre_pressure
    LOG.info(
        "OZ delivered=%s, max pressure=%s, C relative pressure=%s, Si=%s, "
        "C executed=%s, C final form/capacity/pressure=%s, A final pressure=%s",
        delivered,
        maximum,
        relative_pressure,
        sense,
        expected,
        (form, capacity, pressure),
        source_after,
    )
    return source_after


def test_frequency_weighted_arrival_switches_native_resonance_to_transition():
    source_pressures = []
    for delivered, expected in ((False, "RA"), (True, "NAV")):
        graph = _prepare_offer(2)
        Dissonance()(
            graph,
            A,
            propagate_to_network=delivered,
            propagation_mode="frequency_weighted",
        )
        source_after = _check_receiver_visit(graph, delivered, 2, "NAV", expected)
        source_pressures.append(source_after)
    assert source_pressures[0] == source_pressures[1]


def _run_source_offer(graph, *, delivered):
    compute_Si(graph, inplace=True, n_jobs=1)
    alpha, beta, _ = get_Si_weights(graph)
    sense = get_attr(graph.nodes[A], ALIAS_SI)
    assert sense == pytest.approx(
        alpha * get_attr(graph.nodes[A], ALIAS_VF) / 6 + beta * 2 / 3, abs=2**-50, rel=0
    )
    selector = graph.graph["glyph_selector"]
    assert type(selector) is DefaultGlyphSelector
    selector.prepare(graph, NODES)
    try:
        proposal = selector.select(graph, A)
    finally:
        selector.clear()

    # This offered occasion interprets only an OZ request as permission to dispatch.
    stage = None
    if proposal == "OZ":
        stage = execute_dissonance_stage(
            graph,
            Dissonance(),
            (A,),
            propagate_to_network=delivered,
            propagation_mode="frequency_weighted",
            require_exact_operator=True,
            validate_preconditions=True,
        )
    return sense, proposal, stage


@pytest.mark.parametrize(
    ("source_capacity", "expected_proposal"), [(0.5, "OZ"), (2, "NAV")]
)
def test_source_selection_controls_single_target_dissonance_offer(
    source_capacity, expected_proposal
):
    graph = _prepare_offer(source_capacity)
    before = tuple(read_grammar_state(graph.nodes[n]) for n in NODES)
    assert tuple(state.history for state in before) == (
        START_WORD,
        ("AL", "IL"),
        ("AL", "IL"),
    )
    assert all(state.u2_debt == 0 for state in before)
    edges = tuple(graph.edges(data="weight"))
    assert len(edges) == 3 and all(weight == 1 for _, _, weight in edges)
    capacities = tuple(get_attr(graph.nodes[n], ALIAS_VF) for n in NODES)
    assert capacities == (source_capacity, 6, 1)
    assert (
        min(capacities[0], capacities[2]) / max(capacities[0], capacities[2]) == 1 / 2
    )
    phases = tuple(get_attr(graph.nodes[n], ALIAS_THETA) for n in NODES)
    assert phases == (0, 2 * math.pi / 3, 0)
    pressures = tuple(get_attr(graph.nodes[n], ALIAS_DNFR) for n in NODES)
    assert pressures == (1 / 2, 0, 1 / 32)
    assert pressures[0] / max(map(abs, pressures)) == 1
    assert not any(graph.nodes[n].get("_oz_propagation") for n in NODES)
    assert graph.graph["_t"] == 1

    sense, proposal, stage = _run_source_offer(graph, delivered=True)
    assert proposal == expected_proposal
    after = tuple(read_grammar_state(graph.nodes[n]) for n in NODES)
    actual_pressures = tuple(get_attr(graph.nodes[n], ALIAS_DNFR) for n in NODES)
    arrivals = graph.nodes[C].get("_oz_propagation", [])
    if expected_proposal == "OZ":
        assert sense < 0.25
        assert stage and (stage.schedule, stage.glyph, stage.nodes_processed) == (
            TWO_PHASE_JACOBI,
            "OZ",
            1,
        )
        magnitude = float((GAIN - 1) / 4)
        assert actual_pressures == (float(GAIN / 2), 0, pressures[2] + magnitude)
        assert arrivals == [
            dict(
                from_node=A, magnitude=magnitude, phase_weight=1.0, coupling_weight=1.0
            )
        ]
        assert after[0].history == (*START_WORD, "OZ")
        assert (
            after[0].u2_debt == 1
            and after[0].operator_step == before[0].operator_step + 1
        )
    else:
        assert 0.25 < sense < 0.5
        assert stage is None and not arrivals
        assert actual_pressures == pressures and after[0] == before[0]
    assert after[1:] == before[1:]
    assert not any(graph.nodes[n].get("_oz_propagation") for n in (A, B))
    assert tuple(_form(graph, n) for n in NODES) == FORMS
    assert tuple(get_attr(graph.nodes[n], ALIAS_VF) for n in NODES) == capacities
    assert tuple(get_attr(graph.nodes[n], ALIAS_THETA) for n in NODES) == phases
    assert tuple(graph.edges(data="weight")) == edges
    assert graph.graph["_t"] == 1
    assert all(
        graph.graph["history"][key] == dict.fromkeys(NODES, 0)
        for key in ("since_EN", "since_AL")
    )
    LOG.info(
        "A capacity=%s, Si=%s, requested=%s, A final pressure=%s, C final pressure=%s, "
        "C receipts=%s",
        source_capacity,
        sense,
        proposal,
        actual_pressures[0],
        actual_pressures[2],
        arrivals,
    )


@pytest.mark.parametrize(
    ("delivered", "receiver_glyph"), [(False, "RA"), (True, "NAV")]
)
def test_source_selected_dissonance_changes_next_native_action(
    delivered, receiver_glyph
):
    graph = _prepare_offer(1 / 2)
    baseline = Fraction(get_attr(graph.nodes[C], ALIAS_DNFR))
    source_pressure = Fraction(get_attr(graph.nodes[A], ALIAS_DNFR))
    assert (baseline, source_pressure) == (Fraction(1, 32), Fraction(1, 2))
    # The off request remains RA at equality; the on request needs a strict crossing.
    maximum = GAIN * source_pressure
    arrival = (GAIN - 1) * source_pressure / 2
    boundary = Fraction(0.133) * maximum
    assert boundary - arrival < baseline <= boundary

    assert read_grammar_state(graph.nodes[A]).history == START_WORD
    assert read_grammar_state(graph.nodes[A]).u2_debt == 0
    sense, proposal, stage = _run_source_offer(graph, delivered=delivered)
    assert sense < 0.25 and proposal == "OZ"
    assert stage and (stage.schedule, stage.glyph, stage.nodes_processed) == (
        TWO_PHASE_JACOBI,
        "OZ",
        1,
    )
    _check_receiver_visit(graph, delivered, 1 / 2, "OZ", receiver_glyph)
