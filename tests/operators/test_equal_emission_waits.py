"""Equal Emission waits across completed and interrupted native pair visits."""

import pytest

from tests.operators import test_waiting_emission_batch_ownership as ownership
from tnfr.dynamics.selectors import DefaultGlyphSelector, apply_native_operator_batch
from tnfr.operators.grammar_debt import (
    read_grammar_state,
    reset_grammar_state_from_history,
)
from tnfr.operators.grammar_types import StructuralGrammarError


def _pair(al_limit, en_waits):
    graph, last, first = ownership._pair()
    graph.graph.update(glyph_selector=DefaultGlyphSelector(), AL_MAX_LAG=al_limit)
    memory = graph.graph["history"]
    memory["since_AL"].update({first: 0, last: 0})
    memory["since_EN"].update({first: en_waits[0], last: en_waits[1]})
    return graph, first, last, memory


def test_reception_and_abstention_preserve_the_common_emission_wait():
    graph, first, last, memory = _pair(al_limit=1, en_waits=(2, 3))
    initial = ("AL", "IL")
    decisions = []
    apply_native_operator_batch(graph, memory, decision_trace=decisions)
    skipped, received = decisions
    assert (skipped.node, received.node) == (first, last)
    assert (skipped.since_al, skipped.since_en) == (1, 3)
    assert skipped.selector_evaluated and skipped.lag_reason is None
    assert skipped.requested_glyph == "ZHIR" and skipped.status == "abstained"
    assert skipped.applied_glyph is None
    assert (received.since_al, received.since_en) == (1, 4)
    assert received.selector_evaluated is False and received.lag_reason == "en_lag"
    assert received.requested_glyph == received.applied_glyph == "EN"
    assert read_grammar_state(graph.nodes[first]).history == initial
    assert read_grammar_state(graph.nodes[last]).history == (*initial, "EN")
    assert memory["since_AL"] == {first: 1, last: 1}
    assert memory["since_EN"] == {first: 3, last: 0}
    assert graph.graph["_t"] == 1.0

    decisions = []
    apply_native_operator_batch(graph, memory, decision_trace=decisions)
    assert [row.node for row in decisions] == [first, last]
    assert [row.since_en for row in decisions] == [4, 1]
    for row in decisions:
        assert row.since_al == 2 and row.lag_reason == "al_lag"
        assert row.selector_evaluated is False and row.status == "applied"
        assert row.requested_glyph == row.applied_glyph == "AL"
        assert row.grammar_decision.outcome == "accepted"
    assert read_grammar_state(graph.nodes[first]).history == (*initial, "AL")
    assert read_grammar_state(graph.nodes[last]).history == (*initial, "EN", "AL")
    assert memory["since_AL"] == {first: 0, last: 0}
    assert memory["since_EN"] == {first: 3, last: 1}
    assert graph.graph["_t"] == 1.0


def test_interrupted_due_visit_can_leave_only_the_first_wait_reset():
    graph, first, last, memory = _pair(al_limit=0, en_waits=(0, 0))
    debt_word = ("AL", "IL", "OZ", "OZ", "OZ")
    graph.nodes[last]["glyph_history"] = list(debt_word)
    reset_grammar_state_from_history(graph.nodes[last])
    decisions = []
    with pytest.raises(StructuralGrammarError, match="destabilizer debt"):
        apply_native_operator_batch(graph, memory, decision_trace=decisions)

    emitted, refused = decisions
    assert (emitted.node, refused.node) == (first, last)
    for row in decisions:
        assert (row.since_al, row.since_en) == (1, 1)
        assert row.requested_glyph == "AL" and row.lag_reason == "al_lag"
        assert row.selector_evaluated is False
    assert emitted.applied_glyph == "AL" and emitted.status == "applied"
    assert refused.applied_glyph is None and refused.failure_stage == "grammar"
    assert refused.grammar_decision.outcome == "rejected"
    assert read_grammar_state(graph.nodes[first]).history == ("AL", "IL", "AL")
    assert read_grammar_state(graph.nodes[last]).history == debt_word
    assert memory["since_AL"] == {first: 0, last: 1}
    assert memory["since_EN"] == {first: 1, last: 1}
    assert graph.graph["_t"] == 1.0
