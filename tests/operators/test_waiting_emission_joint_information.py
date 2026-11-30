"""Joint row coverage and live peer admission for a local waiting request."""

from copy import deepcopy
from fractions import Fraction

import networkx as nx
import pytest

from tests.operators import test_emission_episode_admission as admission
from tests.operators import test_waiting_emission_replacement as replacement
from tnfr.dynamics.selectors import apply_native_operator_batch
from tnfr.operators import apply_glyph_with_grammar
from tnfr.operators.emission_episode import _admit_emission_episode
from tnfr.operators.grammar_debt import reset_grammar_state_from_history
from tnfr.operators.grammar_types import StructuralGrammarError

A, B = admission.NODES


def _check_a_only(graph, covered):
    """Read the held AL's own admission without integrating or granting a request."""

    def preflight():
        return _admit_emission_episode(
            graph, (A,), duration=0.5, method="euler", n_jobs=1, window=None
        )

    if covered:
        _, _, _, proposals, rates, _, _ = preflight()
        assert dict(zip(graph, rates, strict=True)) == {A: Fraction(1, 4), B: 0}
        assert len(proposals) == 1 and proposals[0].node == A
        assert proposals[0].payload.epi_after == Fraction(3, 8)
    else:
        with pytest.raises(ValueError, match="unowned nonzero form row"):
            preflight()


@pytest.mark.parametrize("peer_glyph", ["IL", "EN"])
@pytest.mark.parametrize("peer_pressure", [0.0, 0.25])
def test_peer_flow_and_peer_request_are_independent_of_the_emitter(
    peer_glyph, peer_pressure
):
    baseline = replacement._pair("IL")
    graph = deepcopy(baseline)
    memory = graph.graph["history"]
    graph.nodes[B]["delta_nfr"] = peer_pressure
    if peer_glyph == "EN":
        memory["since_EN"][B] = graph.graph["EN_MAX_LAG"]
    assert graph.nodes[A] == baseline.nodes[A]
    assert all(
        lags[A] == baseline.graph["history"][key][A] for key, lags in memory.items()
    )
    _check_a_only(graph, covered=peer_pressure == 0)

    trace = []
    apply_native_operator_batch(graph, memory, decision_trace=trace)
    assert [(d.node, d.requested_glyph, d.applied_glyph) for d in trace] == [
        (A, "AL", "AL"),
        (B, peer_glyph, peer_glyph),
    ]
    assert trace[0].lag_reason == "al_lag" and trace[0].since_al == 3
    assert trace[1].grammar_decision.outcome == "accepted"
    assert admission._form(graph, B) == (
        Fraction(1, 4) if peer_glyph == "EN" else Fraction(1, 8)
    )


@pytest.mark.parametrize("has_word", [True, False], ids=["with-word", "empty-word"])
def test_same_peer_en_request_and_coverage_can_have_opposite_grammar_outcomes(has_word):
    graph = replacement._pair("EN")
    graph.nodes[B]["EPI"] = 0.0
    if not has_word:
        graph.nodes[B]["glyph_history"] = []
        reset_grammar_state_from_history(graph.nodes[B])
    _check_a_only(graph, covered=True)
    memory = graph.graph["history"]
    trace = []
    if has_word:
        apply_native_operator_batch(graph, memory, decision_trace=trace)
    else:
        with pytest.raises(StructuralGrammarError, match="requires a generator"):
            apply_native_operator_batch(graph, memory, decision_trace=trace)
    emitter, peer = trace
    assert emitter.node == A and emitter.applied_glyph == "AL"
    assert peer.node == B and peer.lag_reason == "en_lag"
    assert peer.requested_glyph == peer.post_gate_glyph == "EN"
    if has_word:
        assert (
            peer.grammar_decision.outcome == "accepted" and peer.applied_glyph == "EN"
        )
        assert admission._form(graph, B) == Fraction(3, 16)
    else:
        assert (
            peer.grammar_decision.outcome == "rejected" and peer.applied_glyph is None
        )
        assert {v[0] for v in peer.grammar_decision.violations} == {"U1a"}
        assert admission._form(graph, B) == 0


@pytest.mark.parametrize("retention", [0.0, 0.5])
def test_supplied_peer_coherence_can_establish_emitter_only_coverage(retention):
    prepared = replacement._pair("IL")
    graph = nx.Graph()
    graph.graph.update(prepared.graph)
    graph.add_nodes_from((node, prepared.nodes[node]) for node in (B, A))
    graph.add_edges_from(prepared.edges(data=True))
    graph.nodes[B]["delta_nfr"] = 0.25
    graph.graph["GLYPH_FACTORS"]["IL_dnfr_factor"] = retention
    emitter = deepcopy(graph.nodes[A])
    memory = deepcopy(graph.graph["history"])
    native = deepcopy(graph)
    _check_a_only(graph, covered=False)

    # Isolate the peer-first cut using a real, explicitly supplied local IL.
    apply_glyph_with_grammar(graph, B, "IL")
    assert graph.nodes[A] == emitter
    assert graph.graph["_t"] == 1 and graph.graph["history"] == memory
    assert graph.nodes[B]["glyph_history"][-1] == "IL"
    assert admission._form(graph, B) == Fraction(1, 8)
    assert graph.nodes[B]["delta_nfr"] == 0.25 * retention
    _check_a_only(graph, covered=retention == 0)

    # A's native AL leaves B untouched after the returned IL on this branch.
    decisions = []
    apply_native_operator_batch(
        native, native.graph["history"], decision_trace=decisions
    )
    assert [(d.node, d.requested_glyph, d.applied_glyph) for d in decisions] == [
        (B, "IL", "IL"),
        (A, "AL", "AL"),
    ]
    assert (
        decisions[0].selector_evaluated
        and decisions[0].grammar_decision.outcome == "accepted"
    )
    assert decisions[1].lag_reason == "al_lag"
    assert native.graph["_t"] == 1
    assert native.nodes[B]["delta_nfr"] == graph.nodes[B]["delta_nfr"]
    assert admission._form(native, B) == admission._form(graph, B)
