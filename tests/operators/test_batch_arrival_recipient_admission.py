"""Boundaries of a local opportunity supplied by a completed native batch."""

import pytest

from tests.operators.test_dissonance_arrival_selection import _prepare_offer
from tests.operators.test_dissonance_resonance_dispatch_order import (
    A,
    B,
    C,
    _state,
    _waits,
)
from tnfr.dynamics import _operator_form_history
from tnfr.operators import dissonance_selection
from tnfr.operators.dissonance_selection import execute_batch_arrival_decision
from tnfr.operators.grammar_debt import reset_grammar_state_from_history
from tnfr.operators.grammar_types import StructuralGrammarError
from tnfr.operators.preconditions import OperatorPreconditionError


def _observe_receiver(monkeypatch):
    cuts = []
    measure = dissonance_selection._measured_default_proposal

    def observe(graph, node, **kwargs):
        cuts.append((node, _state(graph)))
        return measure(graph, node, **kwargs)

    monkeypatch.setattr(dissonance_selection, "_measured_default_proposal", observe)
    return cuts


def test_two_distinct_recipients_leave_the_batch_without_a_local_offer(monkeypatch):
    graph = _prepare_offer(0.5)
    graph.nodes[B]["theta"] = 0.0
    graph.graph["OZ_MIN_PROPAGATION"] = 0.01
    cuts = _observe_receiver(monkeypatch)
    initial = _state(graph)
    decisions = []
    outcome = execute_batch_arrival_decision(graph, decision_trace=decisions)

    assert {c.neighbor for c in outcome.contributions} == {B, C}
    assert len(outcome.contributions) == 2
    assert all(c.source == A and c.magnitude > 0 for c in outcome.contributions)
    assert [d.applied_glyph for d in decisions] == ["OZ", "IL", "RA"]
    assert outcome.receiver is outcome.receiver_selection is None
    assert outcome.receiver_proposal is outcome.receiver_applied is None
    assert not cuts
    after = _state(graph)
    for d in decisions:
        assert after[d.node]["history"] == initial[d.node]["history"] + (
            d.applied_glyph,
        )


def test_two_sources_one_recipient_open_only_one_measured_decision(monkeypatch):
    graph = _prepare_offer(0.5)
    # A and B are each close enough in phase to C, but not to each other.
    graph.nodes[A]["theta"] = -1.0
    graph.nodes[B].update(theta=1.0, nu_f=0.5, delta_nfr=0.5)
    graph.nodes[C]["nu_f"] = 6.0
    graph.graph["OZ_MIN_PROPAGATION"] = 0.001
    cuts = _observe_receiver(monkeypatch)
    decisions = []
    outcome = execute_batch_arrival_decision(graph, decision_trace=decisions)

    assert [d.applied_glyph for d in decisions] == ["OZ", "OZ", "IL"]
    assert [(c.source, c.neighbor) for c in outcome.contributions] == [(A, C), (B, C)]
    assert len(graph.nodes[C]["_oz_propagation"]) == 2
    assert outcome.receiver == C and outcome.receiver_proposal == "IL"
    assert outcome.receiver_applied is None
    assert cuts == [(C, _state(graph))]


def test_batch_failure_after_a_delivery_prevents_the_closing_offer(monkeypatch):
    graph = _prepare_offer(0.5)
    # IL cannot initiate a zero-form site without a prior operator (U1a).
    graph.nodes[B].update(EPI=0.0, glyph_history=[])
    reset_grammar_state_from_history(graph.nodes[B])
    before = _state(graph)
    cuts = _observe_receiver(monkeypatch)
    decisions = []
    with pytest.raises(StructuralGrammarError) as rejection:
        execute_batch_arrival_decision(graph, decision_trace=decisions)
    after = _state(graph)
    assert rejection.value.rule == "U1a" and rejection.value.candidate == "IL"
    assert [d.status for d in decisions] == ["applied", "failed", "not_reached"]
    assert not cuts and after[A]["history"] == before[A]["history"] + ("OZ",)
    assert after[B] == before[B]
    assert after[C]["history"] == before[C]["history"]
    assert after[C]["pressure"] > before[C]["pressure"] and len(after[C]["inbox"]) == 1


@pytest.mark.parametrize("late_failure", [False, True], ids=["ceiling", "after-write"])
def test_failed_receiver_leaves_the_completed_batch_intact(monkeypatch, late_failure):
    graph = _prepare_offer(0.5)
    cuts = _observe_receiver(monkeypatch)
    decisions = []
    written = []
    if late_failure:
        finish = _operator_form_history.finish_native_form_history

        def fail_after_nav(data, before):
            result = finish(data, before)
            if data is graph.nodes[C] and _state(graph)[C]["history"][-1] == "NAV":
                written.append(_state(graph)[C])
                raise RuntimeError("injected after receiver NAV")
            return result

        monkeypatch.setattr(
            _operator_form_history, "finish_native_form_history", fail_after_nav
        )
        expected = pytest.raises(RuntimeError, match="injected after receiver NAV")
    else:
        graph.graph["NAV_MAX_DNFR"] = 0.1
        expected = pytest.raises(OperatorPreconditionError, match="too high")
    with expected:
        execute_batch_arrival_decision(graph, decision_trace=decisions)

    (cut,) = cuts
    node, post_batch = cut
    assert node == C and _state(graph) == post_batch
    assert [d.applied_glyph for d in decisions] == ["OZ", "IL", "RA"]
    assert post_batch[C]["history"] == ("AL", "IL", "RA")
    assert len(post_batch[C]["inbox"]) == 1 and post_batch[C]["pressure"] > 0.1
    assert all(
        counts == dict.fromkeys((A, B, C), 1) for counts in _waits(graph).values()
    )
    if late_failure:
        assert len(written) == 1
        assert written[0]["pressure"] != post_batch[C]["pressure"]
        assert written[0]["history"] == post_batch[C]["history"] + ("NAV",)
    assert "_rng_jitter_progress" not in graph.nodes[C]
