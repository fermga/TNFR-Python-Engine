"""Separate an offered native visit from elapsed flow after a waiting Emission."""

from copy import deepcopy
from fractions import Fraction

import pytest

from tests.operators import test_emission_episode_admission as admission
from tests.operators.test_native_waiting_emission import _pair
from tnfr.dynamics._mutation_occurrence import (
    admit_native_mutation_occurrence,
    consumed_mutation_intervals,
    native_mutation_occurrence_policy,
)
from tnfr.dynamics.selectors import apply_native_operator_batch
from tnfr.operators import (
    build_operator_event_schedule,
    execute_native_waiting_emission,
    execute_operator_event_schedule,
)
from tnfr.operators._mutation_gate import (
    mutation_trigger_certificate,
    validate_mutation_runtime_gate,
)
from tnfr.operators.grammar_debt import read_grammar_state
from tnfr.operators.grammar_dynamics import validate_candidate


@pytest.mark.parametrize(
    "first_peer,peer_form,peer_en_count",
    [("EN", Fraction(3, 16), 0), ("IL", Fraction(1, 8), 1)],
)
def test_completed_waiting_emission_with_and_without_an_offered_visit(
    first_peer, peer_form, peer_en_count
):
    idle, emitter, peer = _pair(first_peer)
    assert not mutation_trigger_certificate(
        idle.nodes[emitter], idle.graph
    ).threshold_gate_satisfied
    episode = execute_native_waiting_emission(idle, method="euler")
    assert episode.exact_epi_after == (peer_form, Fraction(3, 8))
    assert episode.final_time == idle.graph["_t"] == 1.5
    assert read_grammar_state(idle.nodes[peer]).history == ("AL", "IL", first_peer)
    assert read_grammar_state(idle.nodes[emitter]).history == ("AL", "IL", "AL")
    assert idle.graph["history"]["since_AL"] == {peer: 1, emitter: 0}
    assert idle.graph["history"]["since_EN"] == {peer: peer_en_count, emitter: 3}
    assert "_structural_lineage" not in idle.nodes[peer]
    lineage = deepcopy(idle.nodes[emitter]["_structural_lineage"])
    assert lineage["activation_count"] == 1
    endpoint = admission._state(idle)
    offered = deepcopy(idle)
    assert admission._state(offered) == endpoint

    # The two samples satisfy the signed-rate, capacity and unused-interval
    # checks. Reading these gates does not supply a request or run grammar.
    gate = validate_mutation_runtime_gate(idle.nodes[emitter], idle.graph)
    assert (
        gate.threshold.depi_dt == Fraction(1, 4) > gate.threshold.xi == Fraction(1, 8)
    )
    occurrence = admit_native_mutation_occurrence(
        idle.nodes[emitter],
        gate.threshold.certificate,
        native_mutation_occurrence_policy(idle.graph),
    )
    assert occurrence.interval == ("epi_time_history", 1.0, 1.5)
    assert occurrence.previously_consumed is False and occurrence.reason is None
    candidate = validate_candidate(idle, emitter, "ZHIR")
    assert not candidate.allowed and any(v.rule == "U4b" for v in candidate.violations)

    decisions = []
    apply_native_operator_batch(
        offered, offered.graph["history"], decision_trace=decisions
    )
    peer_decision, emitter_decision = decisions
    assert (peer_decision.node, emitter_decision.node) == (peer, emitter)
    assert peer_decision.selector_evaluated is True and peer_decision.lag_reason is None
    assert peer_decision.selection.kind == "default"
    assert (peer_decision.since_al, peer_decision.since_en) == (2, peer_en_count + 1)
    peer_word = ("AL", "IL", first_peer)
    if first_peer == "EN":
        assert peer_decision.requested_glyph == "ZHIR"
        assert (
            peer_decision.status == "abstained" and peer_decision.applied_glyph is None
        )
        assert peer_decision.mutation_certificate.observed_depi_dt == 0
        assert (
            peer_decision.mutation_abstention_reason == "observed_threshold_not_crossed"
        )
    else:
        assert peer_decision.requested_glyph == peer_decision.applied_glyph == "IL"
        assert peer_decision.status == "applied"
        peer_word += ("IL",)
    assert read_grammar_state(offered.nodes[peer]).history == peer_word
    assert admission._form(offered, peer) == peer_form

    assert (emitter_decision.since_al, emitter_decision.since_en) == (1, 4)
    assert (
        emitter_decision.selector_evaluated is False
        and emitter_decision.selection is None
    )
    assert emitter_decision.lag_reason == "en_lag"
    assert emitter_decision.requested_glyph == emitter_decision.applied_glyph == "EN"
    assert emitter_decision.mutation_certificate is None
    assert emitter_decision.physical_history_invalidated is True
    assert read_grammar_state(offered.nodes[emitter]).history == (
        "AL",
        "IL",
        "AL",
        "EN",
    )
    assert admission._form(offered, emitter) == (Fraction(3, 8) + peer_form) / 2
    assert offered.graph["history"]["since_AL"] == {peer: 2, emitter: 1}
    assert offered.graph["history"]["since_EN"] == {peer: peer_en_count + 1, emitter: 0}
    assert tuple(offered.nodes[emitter]["epi_time_history"]) == ()
    assert consumed_mutation_intervals(offered.nodes[emitter]) == ()
    assert offered.nodes[emitter]["_structural_lineage"] == lineage
    assert "_structural_lineage" not in offered.nodes[peer]
    assert offered.graph["_t"] == idle.graph["_t"]
    if first_peer == "IL":
        _check_flow_without_native_visit(idle, emitter, peer)
    assert admission._state(idle) == endpoint


def _check_flow_without_native_visit(endpoint, emitter, peer):
    flow_only = deepcopy(endpoint)
    schedule = build_operator_event_schedule((), start_time=1.5, flow_durations=(0.25,))
    receipt = execute_operator_event_schedule(
        flow_only, schedule, method="euler", n_jobs=1, include_stage_certificates=True
    )
    assert receipt.events == ()
    assert receipt.all_positive_flow_intervals_binary64_held_pressure_identified is True
    assert receipt.final_time == flow_only.graph["_t"] == 1.75
    assert admission._form(flow_only, peer) == Fraction(1, 8)
    assert admission._form(flow_only, emitter) == Fraction(7, 16)
    for node in endpoint:
        actual, before = flow_only.nodes[node], endpoint.nodes[node]
        assert read_grammar_state(actual) == read_grammar_state(before)
        assert actual.get("_structural_lineage") == before.get("_structural_lineage")
        assert consumed_mutation_intervals(actual) == ()
    for key in ("since_AL", "since_EN"):
        assert flow_only.graph["history"][key] == endpoint.graph["history"][key]
    gate = validate_mutation_runtime_gate(flow_only.nodes[emitter], flow_only.graph)
    occurrence = admit_native_mutation_occurrence(
        flow_only.nodes[emitter],
        gate.threshold.certificate,
        native_mutation_occurrence_policy(flow_only.graph),
    )
    assert gate.threshold.depi_dt == Fraction(1, 4)
    assert occurrence.interval == ("epi_time_history", 1.5, 1.75)
    assert occurrence.previously_consumed is False and occurrence.reason is None
