"""Compare two realizations from one prestate, without installing a scheduler."""

from copy import deepcopy
from fractions import Fraction

import pytest

from tests.operators import test_emission_episode_admission as admission
from tests.operators import test_waiting_emission_handoff as handoff
from tnfr.alias import get_attr_str
from tnfr.constants.aliases import ALIAS_SOURCE_GLYPH
from tnfr.dynamics.selectors import apply_native_operator_batch
from tnfr.operators import apply_glyph_with_grammar
from tnfr.operators.emission_episode import execute_emission_episode
from tnfr.operators.grammar_debt import read_grammar_state

EMITTER, PEER = admission.NODES


def _pair(peer_glyph, prior_count=0):
    graph = handoff._pair()
    graph.nodes[EMITTER].update(EPI=0.25, epi_time_history=[(1.0, 0.25)])
    graph.nodes[PEER].update(EPI=0.125, delta_nfr=0.0)
    graph.graph["GLYPH_FACTORS"]["EN_mix"] = 0.5
    if peer_glyph == "EN":
        graph.graph["history"]["since_EN"][PEER] = graph.graph["EN_MAX_LAG"]
    if prior_count:
        graph.nodes[EMITTER].update(
            _emission_activated=True,
            _structural_lineage={"activation_count": prior_count},
        )
    return graph


def _hold(graph, duration):
    return execute_emission_episode(
        graph, (EMITTER,), duration=float(duration), method="euler"
    )


@pytest.mark.parametrize(
    "peer_glyph,prior_count,native_peer,held_peer",
    [
        ("IL", 0, Fraction(1, 8), Fraction(1, 8)),
        ("IL", 3, Fraction(1, 8), Fraction(1, 8)),
        ("EN", 0, Fraction(1, 4), Fraction(3, 16)),
    ],
)
def test_one_waiting_request_compared_before_dispatch(
    peer_glyph, prior_count, native_peer, held_peer
):
    direct = _pair(peer_glyph, prior_count)
    held = deepcopy(direct)
    before = read_grammar_state(direct.nodes[EMITTER])
    data = direct.nodes[EMITTER]
    gain = Fraction(direct.graph["GLYPH_FACTORS"]["AL_boost"])
    rate = Fraction(data["nu_f"] * data["delta_nfr"])
    duration = gain / rate
    assert duration == Fraction(1, 2)

    decisions, batches = [], []
    apply_native_operator_batch(
        direct, direct.graph["history"], decision_trace=decisions, epi_trace=batches
    )
    (batch,) = batches
    assert batch.completed and batch.clock_preserved and batch.final.exact_time == 1
    assert [(row.node, row.applied_glyph) for row in decisions] == [
        (EMITTER, "AL"),
        (PEER, peer_glyph),
    ]
    assert decisions[0].lag_reason == "al_lag"
    assert all(row.grammar_decision.outcome == "accepted" for row in decisions)
    assert batch.dispatches[1].before.exact_epi == (Fraction(3, 8), Fraction(1, 8))
    assert batch.final.exact_epi == (Fraction(3, 8), native_peer)

    # Keep the peer action at its actual decision time. Supply it explicitly
    # on this copy, where the emitter has yet to begin its hold.
    assert held.graph["_t"] == 1 and admission._form(held, EMITTER) == Fraction(1, 4)
    apply_glyph_with_grammar(held, PEER, peer_glyph)
    assert held.graph["_t"] == 1 and admission._form(held, PEER) == held_peer
    episode = _hold(held, duration)
    assert episode.exact_rates == (rate, 0)
    assert episode.exact_epi_after == (Fraction(3, 8), held_peer)
    assert episode.start_time == 1 and episode.final_time == Fraction(3, 2)

    for node, glyph in ((EMITTER, "AL"), (PEER, peer_glyph)):
        assert read_grammar_state(direct.nodes[node]) == read_grammar_state(
            held.nodes[node]
        )
        for graph in (direct, held):
            assert get_attr_str(graph.nodes[node], ALIAS_SOURCE_GLYPH) == glyph
    after = read_grammar_state(held.nodes[EMITTER])
    assert after.operator_step == before.operator_step + 1
    assert after.history == (*before.history, "AL")
    assert direct.graph["history"]["since_AL"][EMITTER] == 0
    assert held.graph["history"]["since_AL"][EMITTER] == 2
    assert data.get("_structural_lineage", {}).get("activation_count", 0) == prior_count
    assert (
        held.nodes[EMITTER]["_structural_lineage"]["activation_count"]
        == prior_count + 1
    )
    assert tuple(data["epi_time_history"]) == ()
    assert tuple(held.nodes[EMITTER]["epi_time_history"]) == (
        (1.0, Fraction(1, 4)),
        (1.5, Fraction(3, 8)),
    )

    if peer_glyph == "IL":
        # Offer one native visit to each actual successor at its own clock.
        for graph, expected_glyph, lag in ((direct, "IL", 1), (held, "AL", 3)):
            following = []
            clock = graph.graph["_t"]
            apply_native_operator_batch(
                graph, graph.graph["history"], decision_trace=following
            )
            first = following[0]
            assert first.node == EMITTER and first.since_al == lag
            assert (first.lag_reason == "al_lag") is (expected_glyph == "AL")
            assert first.selector_evaluated is (expected_glyph == "IL")
            assert first.requested_glyph == first.applied_glyph == expected_glyph
            assert graph.graph["_t"] == clock


def test_moving_reception_to_completion_restores_peer_form_at_a_later_time():
    held = _pair("EN")
    episode = _hold(held, Fraction(1, 2))
    assert episode.exact_epi_after == (Fraction(3, 8), Fraction(1, 8))
    # Moving the supplied read from 1 to 3/2 is a different timing policy.
    apply_glyph_with_grammar(held, PEER, "EN")
    assert held.graph["_t"] == Fraction(3, 2)
    assert admission._form(held, PEER) == Fraction(1, 4)
