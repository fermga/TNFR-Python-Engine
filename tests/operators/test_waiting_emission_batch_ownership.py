"""Who owns the wait counts and a peer's committed prefix at an AL refusal?"""

from fractions import Fraction

import pytest

from tests.operators import test_emission_episode_admission as admission
from tnfr.dynamics.selectors import apply_native_operator_batch
from tnfr.errors import TNFRValueError
from tnfr.operators import apply_glyph_with_grammar, execute_emission_episode
from tnfr.operators.grammar_debt import (
    read_grammar_state,
    reset_grammar_state_from_history,
)
from tnfr.operators.grammar_types import StructuralGrammarError


def _pair(*, peer_first=True):
    graph = admission._graph()
    peer, emitter = admission.NODES if peer_first else reversed(admission.NODES)
    graph.graph.update(_t=1.0, AL_MAX_LAG=2, EN_MAX_LAG=3)
    graph.graph["GLYPH_FACTORS"]["EN_mix"] = 0.5
    memory = graph.graph["history"]
    memory["since_AL"][emitter] = 2
    memory["since_EN"].update(dict.fromkeys(graph, 3))
    for node, epi, pressure in ((emitter, 0.25, 0.25), (peer, 0.125, 0.0)):
        data = graph.nodes[node]
        data.update(EPI=epi, nu_f=1.0, delta_nfr=pressure, glyph_history=["AL", "IL"])
        reset_grammar_state_from_history(data)
    return graph, emitter, peer


def test_peer_acts_before_the_waiting_al_resets_only_its_own_lag():
    graph, emitter, peer = _pair()
    memory = graph.graph["history"]
    decisions = []
    apply_native_operator_batch(graph, memory, decision_trace=decisions)
    reception, emission = decisions
    assert (reception.node, emission.node) == (peer, emitter)
    assert (reception.applied_glyph, emission.applied_glyph) == ("EN", "AL")
    assert (emission.lag_reason, emission.since_al, emission.since_en) == (
        "al_lag",
        3,
        4,
    )
    assert admission._form(graph, peer) == Fraction(3, 16)
    assert admission._form(graph, emitter) == Fraction(3, 8)
    assert memory["since_AL"] == {peer: 1, emitter: 0}
    assert memory["since_EN"] == {peer: 0, emitter: 3}
    assert graph.graph["_t"] == 1.0


@pytest.mark.parametrize("peer_first", [True, False])
def test_due_al_refusal_keeps_the_visit_counts_and_only_the_returned_peer(
    peer_first,
):
    graph, emitter, peer = _pair(peer_first=peer_first)
    # A supported legacy word can carry debt above the current U2 capacity.
    graph.nodes[emitter]["glyph_history"] = ["AL", "IL", "OZ", "OZ", "OZ"]
    reset_grammar_state_from_history(graph.nodes[emitter])
    emitter_before = read_grammar_state(graph.nodes[emitter])
    peer_before = read_grammar_state(graph.nodes[peer])
    memory = graph.graph["history"]
    decisions = []
    with pytest.raises(StructuralGrammarError, match="destabilizer debt"):
        apply_native_operator_batch(graph, memory, decision_trace=decisions)

    by_node = {decision.node: decision for decision in decisions}
    emission, reception = by_node[emitter], by_node[peer]
    assert emission.requested_glyph == "AL" and emission.lag_reason == "al_lag"
    assert emission.failure_stage == "grammar" and emission.applied_glyph is None
    assert emission.grammar_decision.outcome == "rejected"
    assert read_grammar_state(graph.nodes[emitter]) == emitter_before
    assert admission._form(graph, emitter) == Fraction(1, 4)
    assert reception.requested_glyph == "EN" and reception.lag_reason == "en_lag"
    if peer_first:
        assert reception.applied_glyph == "EN"
        assert admission._form(graph, peer) == Fraction(3, 16)
        assert read_grammar_state(graph.nodes[peer]).history == (
            *peer_before.history,
            "EN",
        )
    else:
        assert reception.status == "not_reached" and reception.grammar_decision is None
        assert admission._form(graph, peer) == Fraction(1, 8)
        assert read_grammar_state(graph.nodes[peer]) == peer_before
    assert memory["since_AL"] == {peer: 1, emitter: 3}
    assert memory["since_EN"] == {peer: 0 if peer_first else 4, emitter: 4}
    assert graph.graph["_t"] == 1.0


@pytest.mark.parametrize("supply_peer", [False, True])
def test_refused_hold_preserves_its_entry_state_after_a_separately_supplied_en(
    supply_peer,
):
    graph, emitter, peer = _pair()
    graph.nodes[emitter]["EPI"] = 0.375
    if supply_peer:
        apply_glyph_with_grammar(graph, peer, "EN")
    assert admission._form(graph, peer) == (
        Fraction(1, 4) if supply_peer else Fraction(1, 8)
    )
    before = admission._state(graph)
    with pytest.raises(TNFRValueError, match="AL requires latent state"):
        execute_emission_episode(graph, (emitter,), duration=0.5, method="euler")
    assert admission._state(graph) == before
    assert graph.graph["history"]["since_AL"] == {peer: 0, emitter: 2}
    assert graph.graph["history"]["since_EN"] == {peer: 3, emitter: 3}


def test_admitted_al_with_positive_boost_can_fail_after_the_peer_receives():
    graph, emitter, peer = _pair()
    graph.graph["CLIP_MODE"] = "soft"
    graph.graph["GLYPH_FACTORS"]["AL_boost"] = 0.001
    graph.nodes[emitter]["EPI"] = -0.99
    graph.nodes[peer]["EPI"] = 0.99
    emitter_word = read_grammar_state(graph.nodes[emitter])
    memory = graph.graph["history"]
    decisions = []
    with pytest.raises(TNFRValueError, match="must not decrease EPI"):
        apply_native_operator_batch(graph, memory, decision_trace=decisions)

    reception, emission = decisions
    assert reception.applied_glyph == "EN" and admission._form(graph, peer) == 0.0
    assert emission.grammar_decision.outcome == "accepted"
    assert emission.failure_stage == "dispatch" and emission.applied_glyph is None
    assert admission._form(graph, emitter) == -0.99
    assert read_grammar_state(graph.nodes[emitter]) == emitter_word
    assert memory["since_AL"] == {peer: 1, emitter: 3}
    assert memory["since_EN"] == {peer: 0, emitter: 4}
