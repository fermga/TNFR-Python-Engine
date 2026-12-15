"""Does a fresh OZ contribution open a receiver decision at matched pressure?"""

import logging
import math

import pytest

from tests.operators.test_dissonance_arrival_growth import FORMS, GAIN
from tests.operators.test_dissonance_arrival_selection import _prepare_offer
from tests.operators.test_emission_episode_admission import _form
from tests.operators.test_emission_triple_mutation import NODES, START_WORD, A, B, C
from tests.operators.test_reciprocal_dissonance_renewal import _checkpoint
from tnfr import operators
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_SI, ALIAS_THETA, ALIAS_VF
from tnfr.dynamics.selectors import DefaultGlyphSelector
from tnfr.metrics.sense_index import compute_Si, get_Si_weights
from tnfr.operators import Dissonance, dissonance_selection
from tnfr.operators.dissonance_selection import execute_dissonance_arrival_decision
from tnfr.operators.grammar_debt import read_grammar_state
from tnfr.operators.network_stage import (
    TWO_PHASE_JACOBI,
    _detached_stage_graph,
    execute_dissonance_stage,
)
from tnfr.operators.preconditions import OperatorPreconditionError
from tnfr.types import Glyph

LOG = logging.getLogger(__name__)
MAGNITUDE = float((GAIN - 1) / 4)
MATCHED_PRESSURE = 1 / 32 + MAGNITUDE
OZ_EVENT = dict(from_node=A, magnitude=MAGNITUDE, phase_weight=1.0, coupling_weight=1.0)


def _primitives(graph):
    return tuple(
        (
            _form(graph, node),
            get_attr(graph.nodes[node], ALIAS_VF),
            get_attr(graph.nodes[node], ALIAS_THETA),
            get_attr(graph.nodes[node], ALIAS_DNFR),
        )
        for node in NODES
    )


def _assert_clock_and_waits(graph):
    assert graph.graph["_t"] == 1
    for counter in ("since_AL", "since_EN"):
        assert graph.graph["history"][counter] == dict.fromkeys(NODES, 0)


@pytest.fixture
def stage_cuts(monkeypatch):
    """Passively copy the graph when the real source stage returns in each arm."""
    cuts = []
    execute = dissonance_selection.execute_dissonance_stage

    def observe(graph, *args, **kwargs):
        stage = execute(graph, *args, **kwargs)
        cuts.append(_detached_stage_graph(graph))
        return stage

    monkeypatch.setattr(dissonance_selection, "execute_dissonance_stage", observe)
    return cuts


def test_fresh_arrival_opens_one_decision_at_matched_receiver_pressure(stage_cuts):
    control = _prepare_offer(1 / 2)
    control.nodes[C]["delta_nfr"] = MATCHED_PRESSURE
    delivered = _prepare_offer(1 / 2)
    for graph, enabled in ((control, False), (delivered, True)):
        assert not graph.nodes[C].get("_oz_propagation")
        decision = execute_dissonance_arrival_decision(
            graph, A, C, propagate_to_network=enabled
        )
        stage = decision.source_stage
        assert decision.source_proposal == "OZ"
        assert (stage.schedule, stage.glyph, stage.nodes_processed) == (
            TWO_PHASE_JACOBI,
            "OZ",
            1,
        )
        source = read_grammar_state(graph.nodes[A])
        assert source.history == (*START_WORD, "OZ") and source.u2_debt == 1
        assert read_grammar_state(graph.nodes[B]).history == ("AL", "IL")
        receiver = read_grammar_state(graph.nodes[C])
        pressure = get_attr(graph.nodes[C], ALIAS_DNFR)
        if enabled:
            assert stage.dissonance_contributions == (decision.arrival,)
            assert (decision.arrival.source, decision.arrival.neighbor) == (A, C)
            assert decision.arrival.event() == OZ_EVENT
            assert graph.nodes[C]["_oz_propagation"] == [OZ_EVENT]
            assert decision.receiver_proposal == decision.receiver_applied == "NAV"
            assert receiver.history == ("AL", "IL", "NAV") and receiver.u2_debt == 0
            factors = graph.graph["GLYPH_FACTORS"]
            midpoint = (1 - factors["NAV_eta"]) * MATCHED_PRESSURE + factors["NAV_eta"]
            assert abs(pressure - midpoint) <= factors["NAV_jitter"]
            assert pressure > MATCHED_PRESSURE
        else:
            assert decision.arrival is None and stage.dissonance_contributions == ()
            assert not graph.nodes[C].get("_oz_propagation")
            assert (
                decision.receiver_proposal is None and decision.receiver_applied is None
            )
            assert receiver.history == ("AL", "IL") and receiver.u2_debt == 0
            assert pressure == MATCHED_PRESSURE
        assert not any(graph.nodes[node].get("_oz_propagation") for node in (A, B))
        _assert_clock_and_waits(graph)

        before_reads = _checkpoint(graph)
        for _ in range(2):
            assert decision.source_stage == stage
            assert decision.receiver_applied == ("NAV" if enabled else None)
            if decision.arrival is not None:
                assert decision.arrival.event() == graph.nodes[C]["_oz_propagation"][0]
        assert _checkpoint(graph) == before_reads
        LOG.info(
            "delivery=%s, receiver returned=%s, final pressure=%s",
            enabled,
            decision.receiver_applied,
            pressure,
        )

    assert len(stage_cuts) == 2
    expected = tuple(
        zip(
            FORMS,
            (0.5, 6, 1),
            (0, 2 * math.pi / 3, 0),
            (float(GAIN / 2), 0, MATCHED_PRESSURE),
            strict=True,
        )
    )
    assert _primitives(stage_cuts[0]) == _primitives(stage_cuts[1]) == expected
    for graph, cut in zip((control, delivered), stage_cuts, strict=True):
        assert _primitives(graph)[:2] == expected[:2]
        assert _primitives(graph)[2][:3] == expected[2][:3]
        assert read_grammar_state(cut.nodes[C]).history == ("AL", "IL")
        _assert_clock_and_waits(cut)
        compute_Si(cut, inplace=True, n_jobs=1)
        alpha, beta, gamma = get_Si_weights(cut)
        relative_pressure = MATCHED_PRESSURE / float(GAIN / 2)
        sense = get_attr(cut.nodes[C], ALIAS_SI)
        assert sense == pytest.approx(
            alpha / 6 + 2 * beta / 3 + gamma * (1 - relative_pressure),
            rel=0,
            abs=2**-50,
        )
        assert 0.25 < sense < 0.5 and relative_pressure > 0.133
        assert DefaultGlyphSelector().select(cut, C) == "NAV"
        LOG.info("receiver cut: relative pressure=%s, Si=%s", relative_pressure, sense)


def test_old_matching_ledger_entry_cannot_open_receiver_offer():
    graph = _prepare_offer(1 / 2)
    graph.nodes[C].update(delta_nfr=MATCHED_PRESSURE, _oz_propagation=[OZ_EVENT.copy()])
    decision = execute_dissonance_arrival_decision(
        graph, A, C, propagate_to_network=False
    )
    assert decision.source_stage.nodes_processed == 1
    assert decision.source_stage.dissonance_contributions == ()
    assert decision.arrival is None and decision.receiver_proposal is None
    assert decision.receiver_applied is None
    assert graph.nodes[C]["_oz_propagation"] == [OZ_EVENT]
    assert get_attr(graph.nodes[C], ALIAS_DNFR) == MATCHED_PRESSURE
    assert read_grammar_state(graph.nodes[C]).history == ("AL", "IL")


def test_source_proposes_transition_and_no_stage_runs(stage_cuts):
    graph = _prepare_offer(2)
    before = _primitives(graph)
    decision = execute_dissonance_arrival_decision(graph, A, C)
    assert decision.source_proposal == "NAV" and decision.source_stage is None
    assert decision.arrival is None and decision.receiver_proposal is None
    assert decision.receiver_applied is None and not stage_cuts
    assert read_grammar_state(graph.nodes[A]).history == START_WORD
    assert read_grammar_state(graph.nodes[C]).history == ("AL", "IL")
    assert _primitives(graph) == before
    _assert_clock_and_waits(graph)


def test_arrival_can_open_a_decision_with_an_unexecuted_resonance_proposal():
    graph = _prepare_offer(1 / 2)
    graph.nodes[C]["delta_nfr"] = 0.0
    decision = execute_dissonance_arrival_decision(graph, A, C)
    assert decision.arrival.event() == OZ_EVENT
    assert decision.receiver_proposal == "RA" and decision.receiver_applied is None
    assert read_grammar_state(graph.nodes[A]).history == (*START_WORD, "OZ")
    assert read_grammar_state(graph.nodes[C]).history == ("AL", "IL")
    assert get_attr(graph.nodes[C], ALIAS_DNFR) == MAGNITUDE


def test_rejected_source_stage_supplies_no_arrival(stage_cuts):
    graph = _prepare_offer(1 / 2)
    graph.graph["OZ_MIN_EPI"] = 0.3
    before = _primitives(graph)
    with pytest.raises(OperatorPreconditionError, match="Configured EPI floor not met"):
        execute_dissonance_arrival_decision(graph, A, C)
    assert not stage_cuts and not graph.nodes[C].get("_oz_propagation")
    assert _primitives(graph) == before
    assert read_grammar_state(graph.nodes[A]).history == START_WORD
    assert read_grammar_state(graph.nodes[C]).history == ("AL", "IL")
    _assert_clock_and_waits(graph)


def _assert_committed_source_without_nav(graph):
    assert graph.nodes[C]["_oz_propagation"] == [OZ_EVENT]
    source = read_grammar_state(graph.nodes[A])
    assert source.history == (*START_WORD, "OZ") and source.u2_debt == 1
    for peer in (B, C):
        state = read_grammar_state(graph.nodes[peer])
        assert state.history == ("AL", "IL") and state.u2_debt == 0
    assert get_attr(graph.nodes[A], ALIAS_DNFR) == float(GAIN / 2)
    assert get_attr(graph.nodes[C], ALIAS_DNFR) == MATCHED_PRESSURE
    assert "_rng_jitter_progress" not in graph.nodes[C]
    _assert_clock_and_waits(graph)


def test_receiver_pressure_ceiling_rejects_nav_on_committed_cut(stage_cuts):
    graph = _prepare_offer(1 / 2)
    graph.graph["NAV_MAX_DNFR"] = 0.1
    assert get_attr(graph.nodes[C], ALIAS_DNFR) < 0.1 < MATCHED_PRESSURE
    with pytest.raises(
        OperatorPreconditionError, match="too high for stable transition"
    ):
        execute_dissonance_arrival_decision(graph, A, C)
    (cut,) = stage_cuts
    assert _primitives(graph) == _primitives(cut)
    _assert_committed_source_without_nav(graph)


def test_receiver_failure_after_mutation_retains_only_the_committed_source(monkeypatch):
    graph = _prepare_offer(1 / 2)
    apply = operators.apply_glyph
    changed = []

    def fail_after_nav(current, node, glyph, **kwargs):
        result = apply(current, node, glyph, **kwargs)
        if node == C and glyph == "NAV":
            changed.append(get_attr(current.nodes[node], ALIAS_DNFR))
            raise RuntimeError("injected after receiver NAV")
        return result

    monkeypatch.setattr(operators, "apply_glyph", fail_after_nav)
    with pytest.raises(RuntimeError, match="injected after receiver NAV"):
        execute_dissonance_arrival_decision(graph, A, C)
    assert len(changed) == 1 and changed[0] > MATCHED_PRESSURE
    _assert_committed_source_without_nav(graph)


def test_standalone_stage_receipts_are_opt_in_with_unchanged_delivery():
    stages = []
    for options in ({}, {"capture_contributions": True}):
        graph = _prepare_offer(1 / 2)
        stage = execute_dissonance_stage(
            graph,
            Dissonance(),
            (A,),
            propagate_to_network=True,
            propagation_mode="frequency_weighted",
            **options,
        )
        _assert_committed_source_without_nav(graph)
        stages.append(stage)
    default, captured = stages
    assert default == captured and default.dissonance_contributions == ()
    (arrival,) = captured.dissonance_contributions
    assert (arrival.source, arrival.neighbor, arrival.event()) == (A, C, OZ_EVENT)


def test_fresh_arrival_for_another_receiver_opens_no_decision():
    graph = _prepare_offer(1 / 2)
    decision = execute_dissonance_arrival_decision(graph, A, B)
    (committed,) = decision.source_stage.dissonance_contributions
    assert (committed.source, committed.neighbor, committed.event()) == (A, C, OZ_EVENT)
    assert decision.arrival is None and decision.receiver_proposal is None
    assert decision.receiver_applied is None
    assert not graph.nodes[B].get("_oz_propagation")
    _assert_committed_source_without_nav(graph)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("lifecycle", "requires the exact two-phase OZ stage"),
        ("registry", "canonical direct OZ operation"),
    ],
)
def test_standalone_capture_refuses_custom_dissonance_before_dispatch(
    monkeypatch, override, message
):
    graph = _prepare_offer(1 / 2)
    before = _primitives(graph)

    def unexpected_dispatch(*args, **kwargs):
        pytest.fail("A capture requiring the exact OZ stage executed the override")

    if override == "registry":
        monkeypatch.setitem(operators.GLYPH_OPERATIONS, Glyph.OZ, unexpected_dispatch)
    else:
        monkeypatch.setattr(Dissonance, "_execute", unexpected_dispatch)
    with pytest.raises(ValueError, match=message):
        execute_dissonance_stage(graph, Dissonance(), (A,), capture_contributions=True)
    assert _primitives(graph) == before
    assert read_grammar_state(graph.nodes[A]).history == START_WORD
    assert not graph.nodes[C].get("_oz_propagation")
