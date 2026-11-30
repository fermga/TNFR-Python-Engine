"""Can a fresh joint Coherence return initiate the pair's next held Emission?"""

from fractions import Fraction

import pytest

from tests.operators import test_emission_floor_visit as floor
from tests.operators import test_resonance_local_opportunity as local
from tests.operators.test_emission_episode_admission import _form
from tnfr.operators import (
    execute_emission_episode,
    execute_native_waiting_emission,
    execute_resonance_local_opportunity,
)
from tnfr.operators.grammar_debt import read_grammar_state
from tnfr.utils._structural_signature import structural_proof_signature

A, C = floor.PEER, floor.RESONATOR


def _state(graph):
    return structural_proof_signature(
        (graph.graph, tuple(graph.nodes(data=True)), tuple(graph.edges(data=True))),
        opaque_references=(graph,),
    )


def _assert_initial_episode_only(graph):
    assert graph.graph["_t"] == local.CLOCK
    assert all(
        graph.nodes[n]["_structural_lineage"]["activation_count"] == 1 for n in graph
    )


def test_fresh_joint_coherence_and_waiting_request_do_not_start_a_joint_hold():
    graph = local._pair()
    assert graph.graph["history"]["since_AL"] == dict.fromkeys(graph, 0)
    crossing = execute_resonance_local_opportunity(graph, horizon=local.HORIZON)
    assert crossing.owner == C and crossing.crossing.resonance.glyph == "RA"
    returned = local._visit(graph)
    assert all(
        row.selector_evaluated and row.requested_glyph == row.applied_glyph == "IL"
        for row in returned.values()
    )
    assert local._word(graph, A) == floor.PEER_WORD
    assert local._word(graph, C) == floor.RESONATOR_WORD
    memory = graph.graph["history"]
    assert memory["since_AL"] == {A: 1, C: 2} and memory["since_EN"] == {A: 1, C: 1}
    _assert_initial_episode_only(graph)

    # An idle read sees the same terminal words as the completed visit.
    # No further glyph was dispatched while the retained report was read.
    cut = _state(graph)
    assert tuple(returned[n].applied_glyph for n in graph) == tuple(
        local._word(graph, n)[-1] for n in graph
    )
    assert _state(graph) == cut

    rate = Fraction(graph.nodes[C]["nu_f"]) * Fraction(graph.nodes[C]["delta_nfr"])
    duration = Fraction(graph.graph["GLYPH_FACTORS"]["AL_boost"]) / rate
    assert rate == floor.RESONATOR_RATE
    assert duration == Fraction(2**51, 1170698040742801)
    assert Fraction(float(duration)) != duration
    with pytest.raises(
        ValueError, match="waiting AL duration must be exactly representable"
    ):
        execute_native_waiting_emission(graph)

    assert local._word(graph, A) == (*floor.PEER_WORD, "IL")
    assert local._word(graph, C) == floor.RESONATOR_WORD
    assert graph.nodes[A]["delta_nfr"] == 1 / 16
    assert graph.nodes[C]["delta_nfr"] == 1 / 64
    assert _form(graph, A) == floor.PEER_AT_ENTRY
    assert _form(graph, C) == floor.RESONATOR_AT_ENTRY
    assert memory["since_AL"] == {A: 2, C: 3} and memory["since_EN"] == {A: 2, C: 2}
    _assert_initial_episode_only(graph)


def test_dyadic_single_member_offer_still_leaves_the_peer_row_unowned():
    graph = floor._acquire_cut()
    assert Fraction(graph.nodes[A]["nu_f"]) * Fraction(
        graph.nodes[A]["delta_nfr"]
    ) == Fraction(1, 2)
    before = _state(graph)
    with pytest.raises(ValueError, match="unowned nonzero form row"):
        execute_emission_episode(graph, (C,), duration=0.25, method="euler", n_jobs=1)
    assert _state(graph) == before
    _assert_initial_episode_only(graph)


def test_reversing_the_waiting_offer_returns_a_point_emission_before_refusal():
    graph = floor._acquire_cut(source_first=True)
    assert tuple(graph) == (C, A)
    with pytest.raises(ValueError, match="requires a waiting-driven AL request"):
        execute_native_waiting_emission(graph)

    assert local._word(graph, C) == (*floor.RESONATOR_WORD, "AL")
    assert local._word(graph, A) == floor.PEER_WORD
    assert _form(graph, C) == floor.RESONATOR_AT_ENTRY + Fraction(1, 32)
    assert _form(graph, A) == floor.PEER_AT_ENTRY
    assert graph.nodes[A]["delta_nfr"] == 1 / 8
    assert graph.nodes[C]["delta_nfr"] == 1 / 64
    memory = graph.graph["history"]
    assert memory["since_AL"] == {A: 2, C: 0} and memory["since_EN"] == {A: 2, C: 2}
    _assert_initial_episode_only(graph)


def test_three_completed_visits_preserve_the_difference_modulo_three():
    graph = floor._acquire_cut()
    memory = graph.graph["history"]
    initial_steps = {n: read_grammar_state(graph.nodes[n]).operator_step for n in graph}
    cases = (
        (("IL", "AL"), (None, "al_lag"), (2, 3), (2, 0), 2),
        (("AL", "IL"), ("al_lag", None), (3, 1), (0, 1), 3),
        (("EN", "EN"), ("en_lag", "en_lag"), (1, 2), (1, 2), 0),
    )
    for glyphs, reasons, incremented, exit_waits, en_exit in cases:
        decisions = local._visit(graph)
        for index, n in enumerate((A, C)):
            row = decisions[n]
            assert row.requested_glyph == row.applied_glyph == glyphs[index]
            assert row.since_al == incremented[index]
            assert row.lag_reason == reasons[index]
            assert row.selector_evaluated is (reasons[index] is None)
        actual = (memory["since_AL"][A], memory["since_AL"][C])
        assert actual == exit_waits and (actual[1] - actual[0]) % 3 == 1
        assert memory["since_EN"] == {A: en_exit, C: en_exit}
        _assert_initial_episode_only(graph)

    assert local._word(graph, A)[-3:] == ("IL", "AL", "EN")
    assert local._word(graph, C)[-3:] == ("AL", "IL", "EN")
    for n in graph:
        assert read_grammar_state(graph.nodes[n]).operator_step == initial_steps[n] + 3
