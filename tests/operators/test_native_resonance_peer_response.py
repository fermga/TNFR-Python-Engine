"""Peer responses to the form and capacity changes of an actual native RA."""

import json

from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tests.operators import test_reciprocal_ra_request_origin as origin
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_SI, ALIAS_THETA, ALIAS_VF
from tnfr.dynamics.selectors import apply_native_operator_batch
from tnfr.metrics.sense_index import compute_Si
from tnfr.operators import (
    ReceptionCompatibilityPolicy,
    execute_eligible_reception_stage,
    observe_reception_compatibility,
)
from tnfr.operators.grammar_debt import read_grammar_state
from tnfr.operators.native_emission_window import execute_native_emission_window
from tnfr.operators.preconditions.reception import validate_reception_strict

PAIR = renewal.PAIR
A, B = PAIR
POLICY = ReceptionCompatibilityPolicy(max_phase_gap=0, max_relative_capacity_gap=9 / 16)


def _after_resonance(mix, amplification, initial_peer_lag):
    graph = origin._off_chart(extra_coherence=True)
    _, _, _, first_senses = origin._boundary(graph)
    graph.graph["GLYPH_FACTORS"].update(
        RA_epi_diff=mix, RA_vf_amplification=amplification, EN_mix=0.5
    )
    assert (graph.graph["AL_MAX_LAG"], graph.graph["EN_MAX_LAG"]) == (5, 3)
    if initial_peer_lag:
        graph.graph["history"]["since_EN"] = {B: initial_peer_lag}
    initial_access = observe_reception_compatibility(graph, B, POLICY)
    assert initial_access.candidates == (A,) and not initial_access.eligible
    assert initial_access.candidate_capacities == (0.5,)
    assert initial_access.target_capacity == 2
    outcome = execute_native_emission_window(
        graph,
        PAIR,
        duration=1,
        method="euler",
        n_jobs=1,
        selector_acceleration_source="emission_interior",
    )
    assert not outcome.executed and outcome.selected_targets == ()
    source = outcome.source_result
    assert source.episode_result.exact_epi_after == (25 / 128, 7 / 16)
    assert source.episode_result.flow_result.pressure_refresh_callback_invocations == 0
    assert source.native_batch.completed and source.native_batch.clock_preserved
    donor = 25 / 128 + mix * (7 / 16 - 25 / 128)
    first, peer = source.native_batch.dispatches
    assert first.returned and (first.node, first.glyph) == (A, "RA")
    assert first.before.exact_epi == (25 / 128, 7 / 16)
    assert first.after.exact_epi == (donor, 7 / 16)
    assert peer.returned and (peer.node, peer.glyph) == (B, "IL")
    assert peer.exact_increment == (0, 0)
    for row, glyph, ratio, sense in zip(
        source.native_decisions, ("RA", "IL"), (1 / 8, 1), first_senses, strict=True
    ):
        assert row.selector_evaluated and row.lag_reason is None
        assert row.applied_glyph == row.requested_glyph == glyph
        assert row.selection.normalized_metrics == (sense, ratio, 0)
    assert source.native_decisions[1].since_en == initial_peer_lag + 1
    assert renewal._forms(graph) == (donor, 7 / 16)
    assert renewal._values(graph, ALIAS_VF) == (0.5 * (1 + amplification), 2)
    assert renewal._values(graph, ALIAS_DNFR) == (1 / 64, 1 / 16)
    assert renewal._values(graph, ALIAS_THETA) == (0, 0)
    assert tuple(graph.edges(data=True)) == ((A, B, {"weight": 1.0}),)
    assert read_grammar_state(graph.nodes[A]).history[-2:] == ("AL", "RA")
    assert read_grammar_state(graph.nodes[B]).history[-2:] == ("AL", "IL")
    return graph


def _native_peer_response(mix, initial_peer_lag):
    graph = _after_resonance(mix, amplification=1, initial_peer_lag=initial_peer_lag)
    # The second ordinary batch runs at the same structural time. Refresh Si
    # from the actual state and retain the source episode's solver diagnostics.
    compute_Si(graph, inplace=True, n_jobs=1)
    senses = renewal._values(graph, ALIAS_SI)
    donor, peer_form = renewal._forms(graph)
    validate_reception_strict(graph, B)
    before = read_grammar_state(graph.nodes[B])
    decisions, evidence = [], []
    apply_native_operator_batch(
        graph, graph.graph["history"], decision_trace=decisions, epi_trace=evidence
    )
    (batch,) = evidence
    assert batch.completed and batch.available and batch.clock_preserved
    assert batch.initial.exact_time == batch.final.exact_time == 1
    assert batch.exact_outside_dispatch_variation == (0, 0)
    first, peer = batch.dispatches
    assert first.returned and (first.node, first.glyph) == (A, "IL")
    assert first.exact_increment == (0, 0)
    assert peer.returned and peer.node == B
    assert peer.before.exact_epi == (donor, peer_form)
    row_a, row_b = decisions
    assert row_a.selector_evaluated and row_a.lag_reason is None
    assert row_a.requested_glyph == row_a.applied_glyph == "IL"
    assert row_a.selection.normalized_metrics[:2] == (senses[0], 1 / 4)
    assert row_b.applied_glyph == row_b.requested_glyph == peer.glyph
    assert row_b.since_en == initial_peer_lag + 2
    after = read_grammar_state(graph.nodes[B])
    assert after.operator_step == before.operator_step + 1
    assert after.history[-2:] == ("IL", peer.glyph)
    final_forms = renewal._forms(graph)
    assert peer.after.exact_epi == batch.final.exact_epi == final_forms
    assert final_forms[0] == donor
    if initial_peer_lag == 2:
        assert row_b.lag_reason == "en_lag" and row_b.selector_evaluated is False
        assert row_b.selection is None and peer.glyph == "EN"
        assert final_forms[1] == (donor + peer_form) / 2
        assert graph.graph["history"]["since_EN"][B] == 0
        assert renewal._values(graph, ALIAS_DNFR) == (1 / 128, 1 / 16)
    else:
        assert row_b.lag_reason is None and row_b.selector_evaluated
        assert row_b.selection.normalized_metrics[:2] == (senses[1], 1)
        assert peer.glyph == "IL" and peer.exact_increment == (0, 0)
        assert graph.graph["history"]["since_EN"][B] == 3
        assert renewal._values(graph, ALIAS_DNFR) == (1 / 128, 1 / 32)
    return {
        "ra_mix": mix,
        "donor_form": donor,
        "receiver_form_before": peer_form,
        "receiver_form_after": final_forms[1],
        "refreshed_si": senses,
        "second_donor_selector_inputs": row_a.selection.normalized_metrics,
        "second_peer_selector_inputs": (
            row_b.selection.normalized_metrics if row_b.selector_evaluated else None
        ),
        "final_pressure": renewal._values(graph, ALIAS_DNFR),
        "initial_peer_lag": initial_peer_lag,
        "second_peer_lag": row_b.since_en,
        "second_lag_reason": row_b.lag_reason,
        "second_requests": [row.requested_glyph for row in decisions],
        "receiver_history": after.history,
    }


def test_waiting_reception_transmits_resonance_form(record_property):
    rows = [_native_peer_response(mix, initial_peer_lag=2) for mix in (1 / 4, 1 / 2)]
    assert rows[0]["refreshed_si"] == rows[1]["refreshed_si"]
    assert tuple(row["donor_form"] for row in rows) == (131 / 512, 81 / 256)
    assert tuple(row["receiver_form_after"] for row in rows) == (355 / 1024, 193 / 512)
    record_property("waiting_reception", json.dumps(rows))


def test_not_yet_due_peer_coherence_ignores_resonance_form(record_property):
    rows = [_native_peer_response(mix, initial_peer_lag=1) for mix in (1 / 4, 1 / 2)]
    assert rows[0]["refreshed_si"] == rows[1]["refreshed_si"]
    assert tuple(row["donor_form"] for row in rows) == (131 / 512, 81 / 256)
    assert tuple(row["receiver_form_after"] for row in rows) == (7 / 16, 7 / 16)
    record_property("peer_coherence", json.dumps(rows))


def test_resonance_amplification_controls_peer_reception(record_property):
    rows = []
    for amplification, expected_gap in ((0.5, 5 / 8), (1, 1 / 2)):
        graph = _after_resonance(0.5, amplification, initial_peer_lag=0)
        assert renewal._forms(graph) == (81 / 256, 7 / 16)
        before = read_grammar_state(graph.nodes[B])
        result = execute_eligible_reception_stage(
            graph, B, POLICY, execution_kwargs={"track_sources": False}
        )
        decision = result.compatibility
        assert decision.node == B and decision.candidates == (A,)
        assert decision.candidate_phases == (decision.target_phase,) == (0,)
        assert decision.target_capacity == 2
        (capacity_a,) = decision.candidate_capacities
        assert (2 - capacity_a) / 2 == expected_gap
        after = read_grammar_state(graph.nodes[B])
        if expected_gap > POLICY.max_relative_capacity_gap:
            assert not result.executed and result.stage_result is None
            assert decision.selected_sources == ()
            assert decision.reason == "no_compatible_sources"
            assert before == after
            assert renewal._forms(graph) == (81 / 256, 7 / 16)
        else:
            assert result.executed and result.stage_result.nodes_processed == 1
            (reading,) = result.stage_result.reception_observations
            assert reading.node == B and reading.source_nodes == (A,)
            assert reading.neighbor_epi_values == (81 / 256,)
            assert (reading.target_epi_before, reading.target_epi_after) == (
                7 / 16,
                193 / 512,
            )
            assert reading.source_selection_origin == "compatibility_policy"
            assert reading.compatibility_decision == decision
            assert decision.selected_sources == (A,) and decision.reason == "selected"
            assert after.history[-2:] == ("IL", "EN")
            assert after.operator_step == before.operator_step + 1
            assert renewal._forms(graph) == (81 / 256, 193 / 512)
        assert graph.graph["_t"] == 1
        assert renewal._values(graph, ALIAS_DNFR) == (1 / 64, 1 / 16)
        rows.append(
            {
                "ra_amplification": amplification,
                "receiver_capacity": decision.target_capacity,
                "donor_capacity": capacity_a,
                "relative_capacity_gap": expected_gap,
                "sources": decision.selected_sources,
                "reason": decision.reason,
                "receiver_history": after.history,
                "final_forms": renewal._forms(graph),
            }
        )
    record_property("capacity_compatibility", json.dumps(rows))
