"""One due Emission after an actual native peer, with one completion and reset."""

from copy import deepcopy
from fractions import Fraction

import pytest

from tests.operators import test_emission_episode_admission as admission
from tests.operators import test_waiting_emission_batch_ownership as ownership
from tnfr.alias import get_attr_str, set_attr_str
from tnfr.constants.aliases import ALIAS_SOURCE_GLYPH
from tnfr.dynamics.selectors import DefaultGlyphSelector, apply_native_operator_batch
from tnfr.operators import execute_native_waiting_emission
from tnfr.operators.grammar_debt import (
    read_grammar_state,
    reset_grammar_state_from_history,
)
from tnfr.operators.grammar_types import StructuralGrammarError


def _pair(peer_glyph="EN"):
    graph, emitter, peer = ownership._pair()
    graph.graph["glyph_selector"] = DefaultGlyphSelector()
    graph.nodes[emitter]["epi_time_history"] = [(1.0, 0.25)]
    if peer_glyph == "IL":
        graph.graph["history"]["since_EN"][peer] = 0
        graph.nodes[peer].update(Si=1.0, delta_nfr=0.25)
        graph.graph["GLYPH_FACTORS"]["IL_dnfr_factor"] = 0.0
    return graph, emitter, peer


@pytest.mark.parametrize(
    "peer_glyph,prior_count,peer_form",
    [("EN", 0, Fraction(3, 16)), ("IL", 3, Fraction(1, 8))],
)
def test_last_due_al_replaces_the_jump_and_consumes_one_native_visit(
    peer_glyph, prior_count, peer_form
):
    graph, emitter, peer = _pair(peer_glyph)
    if prior_count:
        graph.nodes[emitter].update(
            _emission_activated=True,
            _structural_lineage={"activation_count": prior_count},
        )
    direct = deepcopy(graph)
    before = {node: read_grammar_state(graph.nodes[node]) for node in graph}
    decisions = []
    apply_native_operator_batch(
        direct, direct.graph["history"], decision_trace=decisions
    )
    assert [(row.node, row.applied_glyph) for row in decisions] == [
        (peer, peer_glyph),
        (emitter, "AL"),
    ]
    assert decisions[1].lag_reason == "al_lag"
    assert direct.graph["_t"] == 1
    assert tuple(direct.nodes[emitter]["epi_time_history"]) == ()

    episode = execute_native_waiting_emission(graph, method="euler")
    assert episode.nodes == (peer, emitter) and episode.targets == (emitter,)
    assert episode.start_time == 1 and episode.final_time == graph.graph["_t"] == 1.5
    assert episode.exact_rates == (0, Fraction(1, 4))
    assert episode.effective_boosts == (Fraction(1, 8),)
    assert episode.exact_epi_before == (peer_form, Fraction(1, 4))
    assert episode.exact_epi_after == (peer_form, Fraction(3, 8))
    for node, glyph, form in (
        (peer, peer_glyph, peer_form),
        (emitter, "AL", Fraction(3, 8)),
    ):
        state = read_grammar_state(graph.nodes[node])
        assert state == read_grammar_state(direct.nodes[node])
        assert state.operator_step == before[node].operator_step + 1
        assert state.history == (*before[node].history, glyph)
        assert admission._form(graph, node) == admission._form(direct, node) == form
    counts = graph.graph["history"]
    assert (
        counts["since_AL"]
        == direct.graph["history"]["since_AL"]
        == {peer: 1, emitter: 0}
    )
    assert (
        counts["since_EN"]
        == direct.graph["history"]["since_EN"]
        == {
            peer: 0 if peer_glyph == "EN" else 1,
            emitter: 3,
        }
    )
    assert (
        graph.nodes[emitter]["_structural_lineage"]["activation_count"]
        == prior_count + 1
    )
    assert (
        direct.nodes[emitter].get("_structural_lineage", {}).get("activation_count", 0)
        == prior_count
    )
    assert "_emission_activated" not in graph.nodes[peer]
    assert tuple(graph.nodes[emitter]["epi_time_history"]) == (
        (1.0, 0.25),
        (1.5, 0.375),
    )


@pytest.mark.parametrize(
    "failure,reason",
    [
        ("peer_flow", "unowned nonzero"),
        ("ceiling", "requires latent state"),
        ("inexact_duration", "duration must be exactly representable"),
        ("rounded_clock", "endpoint must be exactly representable"),
        ("grammar", "destabilizer debt"),
    ],
)
def test_refusal_from_the_final_member_keeps_only_the_returned_peer(failure, reason):
    peer_glyph = "IL" if failure == "peer_flow" else "EN"
    graph, emitter, peer = _pair(peer_glyph)
    if failure == "peer_flow":
        graph.graph["GLYPH_FACTORS"]["IL_dnfr_factor"] = 0.5
    elif failure == "ceiling":
        graph.nodes[emitter]["EPI"] = 0.375
    elif failure == "inexact_duration":
        graph.nodes[emitter]["delta_nfr"] = 0.375
    elif failure == "rounded_clock":
        graph.graph["_t"] = float(2**51)
        graph.graph["GLYPH_FACTORS"]["AL_boost"] = 0.1875
        # h = (3/16) / (1/4) is exact, but this clock advances by one.
        assert (graph.graph["_t"] + 0.75) - graph.graph["_t"] == 1
    else:
        graph.nodes[emitter]["glyph_history"] = ["AL", "IL", "OZ", "OZ", "OZ"]
        reset_grammar_state_from_history(graph.nodes[emitter])
    initial_epi = admission._form(graph, emitter)
    start = graph.graph["_t"]
    graph.nodes[emitter]["epi_time_history"] = [(start, initial_epi)]
    initial_word = read_grammar_state(graph.nodes[emitter])
    with pytest.raises(
        StructuralGrammarError if failure == "grammar" else ValueError, match=reason
    ):
        execute_native_waiting_emission(graph, method="euler")
    assert graph.graph["_t"] == start
    assert read_grammar_state(graph.nodes[emitter]) == initial_word
    assert admission._form(graph, emitter) == initial_epi
    assert "_structural_lineage" not in graph.nodes[emitter]
    assert graph.nodes[emitter]["epi_time_history"] == [(start, initial_epi)]
    assert read_grammar_state(graph.nodes[peer]).history == ("AL", "IL", peer_glyph)
    assert graph.graph["history"]["since_AL"] == {peer: 1, emitter: 3}
    assert graph.graph["history"]["since_EN"] == {
        peer: 1 if peer_glyph == "IL" else 0,
        emitter: 4,
    }
    if peer_glyph == "IL":
        assert graph.nodes[peer]["delta_nfr"] == 0.125
    else:
        assert admission._form(graph, peer) == (Fraction(1, 8) + initial_epi) / 2


def test_exact_rate_times_duration_can_match_a_point_gain_below_form_precision():
    graph, emitter, peer = _pair()
    gain = 2.0**-56
    graph.graph["GLYPH_FACTORS"]["AL_boost"] = gain
    graph.nodes[emitter]["delta_nfr"] = gain
    direct = deepcopy(graph)
    apply_native_operator_batch(direct, direct.graph["history"])
    episode = execute_native_waiting_emission(graph)
    assert episode.exact_rates == (0, Fraction(1, 2**56))
    assert episode.effective_boosts == (gain,)
    assert episode.exact_rates[1] * (episode.final_time - episode.start_time) == gain
    assert (
        episode.exact_epi_before
        == episode.exact_epi_after
        == (
            Fraction(3, 16),
            Fraction(1, 4),
        )
    )
    assert admission._form(direct, emitter) == admission._form(graph, emitter)
    assert graph.graph["_t"] == 2.0 and direct.graph["_t"] == 1.0
    assert graph.nodes[emitter]["_structural_lineage"]["activation_count"] == 1
    assert graph.graph["history"]["since_AL"] == {peer: 1, emitter: 0}


def test_abstained_peer_records_its_reason_but_cannot_open_the_held_episode():
    graph, emitter, peer = _pair()
    graph.graph["history"]["since_EN"][peer] = 0
    graph.nodes[peer]["Si"] = 0.0
    direct = deepcopy(graph)
    decisions = []
    apply_native_operator_batch(
        direct, direct.graph["history"], decision_trace=decisions
    )
    assert (decisions[0].requested_glyph, decisions[0].status) == ("ZHIR", "abstained")
    words = {node: read_grammar_state(graph.nodes[node]) for node in graph}
    with pytest.raises(ValueError, match="returned peer action"):
        execute_native_waiting_emission(graph)
    assert graph.graph["_t"] == 1.0
    assert graph.nodes[emitter]["epi_time_history"] == [(1.0, 0.25)]
    assert all("_emission_activated" not in graph.nodes[node] for node in graph)
    assert {node: read_grammar_state(graph.nodes[node]) for node in graph} == words
    memory = graph.graph["history"]
    assert (
        memory["mutation_abstentions"]
        == direct.graph["history"]["mutation_abstentions"]
    )
    assert memory["since_AL"] == {peer: 1, emitter: 3}
    assert memory["since_EN"] == {peer: 1, emitter: 4}


def test_peer_grammar_refusal_does_not_manufacture_a_completed_prefix():
    graph, emitter, peer = _pair()
    graph.nodes[peer].update(EPI=0.0, glyph_history=[])
    reset_grammar_state_from_history(graph.nodes[peer])
    words = {node: read_grammar_state(graph.nodes[node]) for node in graph}
    with pytest.raises(StructuralGrammarError, match="requires a generator"):
        execute_native_waiting_emission(graph)
    assert graph.graph["_t"] == 1.0
    assert [admission._form(graph, node) for node in graph] == [0, Fraction(1, 4)]
    assert {node: read_grammar_state(graph.nodes[node]) for node in graph} == words
    assert all("_structural_lineage" not in graph.nodes[node] for node in graph)
    assert graph.graph["history"]["since_AL"] == {peer: 1, emitter: 3}
    assert graph.graph["history"]["since_EN"] == {peer: 4, emitter: 4}


def test_only_the_first_member_is_due_so_only_its_ordinary_jump_returns():
    graph, emitter, peer = _pair()
    graph.graph["history"]["since_AL"].update({peer: 2, emitter: 1})
    before = read_grammar_state(graph.nodes[emitter])
    with pytest.raises(ValueError, match="waiting-driven AL"):
        execute_native_waiting_emission(graph)
    assert read_grammar_state(graph.nodes[peer]).history == ("AL", "IL", "AL")
    assert read_grammar_state(graph.nodes[emitter]) == before
    assert graph.graph["_t"] == 1.0
    assert admission._form(graph, peer) == Fraction(1, 4)
    assert graph.nodes[emitter]["epi_time_history"] == [(1.0, 0.25)]
    assert all("_structural_lineage" not in graph.nodes[node] for node in graph)
    assert graph.graph["history"]["since_AL"] == {peer: 0, emitter: 2}
    assert graph.graph["history"]["since_EN"] == {peer: 3, emitter: 4}


def test_an_immediate_second_batch_cannot_consume_the_same_wait_twice():
    graph, emitter, peer = _pair("IL")
    execute_native_waiting_emission(graph)
    before = read_grammar_state(graph.nodes[emitter])
    samples = tuple(graph.nodes[emitter]["epi_time_history"])
    with pytest.raises(ValueError, match="waiting-driven AL"):
        execute_native_waiting_emission(graph)
    assert graph.graph["_t"] == 1.5
    assert graph.nodes[emitter]["_structural_lineage"]["activation_count"] == 1
    assert graph.graph["history"]["since_AL"] == {peer: 2, emitter: 1}
    assert graph.graph["history"]["since_EN"] == {peer: 2, emitter: 4}
    assert read_grammar_state(graph.nodes[peer]).history == ("AL", "IL", "IL", "IL")
    assert read_grammar_state(graph.nodes[emitter]) == before
    assert tuple(graph.nodes[emitter]["epi_time_history"]) == samples


@pytest.mark.parametrize(
    "corruption",
    [
        "clear_lag",
        "replace_mapping",
        "equal_bool",
        "node_storage",
        "source_glyph",
        "peer_lineage",
        "en_limit",
        "latent_ceiling",
    ],
)
def test_corruption_at_the_held_endpoint_restores_the_native_peer_prefix(corruption):
    graph, emitter, peer = _pair()
    storage = graph.nodes[emitter]
    original_word = read_grammar_state(storage)
    original_source = get_attr_str(storage, ALIAS_SOURCE_GLYPH, None)
    history = graph.graph["history"]
    since_al, since_en = history["since_AL"], history["since_EN"]
    endpoints = []

    class AlterCompletion:
        def before_operator(self, graph, node):
            pass

        def after_operator(self, graph, node, operator):
            if operator == "emission" and node == emitter:
                endpoints.append((graph.graph["_t"], admission._form(graph, node)))
                if corruption == "clear_lag":
                    graph.graph["history"]["since_AL"][node] = 0
                elif corruption == "replace_mapping":
                    graph.graph["history"]["since_AL"] = dict(since_al)
                elif corruption == "equal_bool":
                    graph.graph["history"]["since_AL"][peer] = True
                elif corruption == "node_storage":
                    graph._node[node] = dict(graph.nodes[node])
                elif corruption == "source_glyph":
                    set_attr_str(graph.nodes[node], ALIAS_SOURCE_GLYPH, "EN")
                elif corruption == "peer_lineage":
                    graph.nodes[peer]["_structural_lineage"] = {"activation_count": 1}
                elif corruption == "latent_ceiling":
                    graph.graph["EPI_LATENT_MAX"] = 0.375
                else:
                    graph.graph["EN_MAX_LAG"] = 12

    graph.graph["integrity_monitor"] = AlterCompletion()
    with pytest.raises((ValueError, RuntimeError)):
        execute_native_waiting_emission(graph)
    assert endpoints == [(1.5, Fraction(3, 8))]
    assert graph.graph["_t"] == 1.0
    assert admission._form(graph, peer) == Fraction(3, 16)
    assert read_grammar_state(graph.nodes[peer]).history == ("AL", "IL", "EN")
    assert admission._form(graph, emitter) == Fraction(1, 4)
    assert read_grammar_state(graph.nodes[emitter]) == original_word
    assert graph.nodes[emitter] is storage
    assert get_attr_str(storage, ALIAS_SOURCE_GLYPH, None) == original_source
    assert get_attr_str(graph.nodes[peer], ALIAS_SOURCE_GLYPH) == "EN"
    assert graph.graph["EN_MAX_LAG"] == 3
    assert graph.graph["EPI_LATENT_MAX"] == 0.5
    assert all("_structural_lineage" not in graph.nodes[node] for node in graph)
    assert graph.nodes[emitter]["epi_time_history"] == [(1.0, 0.25)]
    assert graph.graph["history"] is history
    assert history["since_AL"] is since_al and history["since_EN"] is since_en
    assert since_al == {peer: 1, emitter: 3}
    assert since_en == {peer: 0, emitter: 4}
    assert type(since_al[peer]) is int


def test_shared_al_and_en_memory_is_rejected_before_either_visit():
    graph, _, _ = _pair()
    history = graph.graph["history"]
    shared = history["since_AL"]
    history["since_EN"] = shared
    before = admission._state(graph)
    with pytest.raises(ValueError, match="distinct lag memory"):
        execute_native_waiting_emission(graph)
    assert admission._state(graph) == before
    assert history["since_AL"] is history["since_EN"] is shared


def test_first_visit_binds_new_counters_even_when_both_members_are_due():
    graph, emitter, peer = _pair()
    del graph.graph["history"]
    del graph.graph["glyph_selector"]
    graph.graph["AL_MAX_LAG"] = 0
    episode = execute_native_waiting_emission(graph)
    assert episode.targets == (emitter,)
    assert episode.start_time == 1 and episode.final_time == 1.5
    assert episode.exact_epi_before == (Fraction(1, 4), Fraction(1, 4))
    assert episode.exact_epi_after == (Fraction(1, 4), Fraction(3, 8))
    assert read_grammar_state(graph.nodes[peer]).history == ("AL", "IL", "AL")
    assert read_grammar_state(graph.nodes[emitter]).history == ("AL", "IL", "AL")
    assert "_structural_lineage" not in graph.nodes[peer]
    assert graph.nodes[emitter]["_structural_lineage"]["activation_count"] == 1
    assert graph.graph["history"]["since_AL"] == {peer: 0, emitter: 0}
    assert graph.graph["history"]["since_EN"] == {peer: 1, emitter: 1}


@pytest.mark.parametrize("table", ["since_AL", "since_EN"])
def test_custom_wait_storage_is_rejected_before_reading_or_visiting(table):
    graph, emitter, peer = _pair()
    history = graph.graph["history"]
    calls = []

    class ClockChangingCounts(dict):
        def get(self, key, default=None):
            calls.append(("get", key))
            graph.graph["_t"] += 1
            return super().get(key, default)

        def __setitem__(self, key, value):
            calls.append(("set", key))
            graph.graph["_t"] += 1
            return super().__setitem__(key, value)

    history[table] = ClockChangingCounts(history[table])
    words = {node: read_grammar_state(graph.nodes[node]) for node in graph}
    with pytest.raises((TypeError, ValueError), match="dict|mapping"):
        execute_native_waiting_emission(graph)
    assert calls == []
    assert graph.graph["_t"] == 1.0
    assert {node: read_grammar_state(graph.nodes[node]) for node in graph} == words
    assert history["since_AL"] == {peer: 0, emitter: 2}
    assert history["since_EN"] == {peer: 3, emitter: 3}
