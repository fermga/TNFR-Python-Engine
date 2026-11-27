"""Trace the receiver's own memory into its next native operator decision."""

import json
from dataclasses import asdict

from tests.operators import test_local_reception_identification as identification
from tests.operators import test_native_reception_crossing as crossing
from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_SI, ALIAS_THETA, ALIAS_VF


def test_receiver_wait_and_crossing_memory(record_property):
    a, b = crossing.PAIR
    observations = {}
    for label, form, pressure, initial_count in (
        ("crossing_near_wait", 3 / 16, 1 / 16, 2),
        ("crossing_fresh_wait", 3 / 16, 1 / 16, 0),
        ("waiting_matched", 5 / 16, 1 / 32, 3),
    ):
        graph = identification._prepare(
            b_form=form, b_pressure=pressure, b_since_en=initial_count
        )
        first, _ = identification._step(graph, 1)
        source = first.window.source_result
        source_ra, first_b = source.native_decisions
        assert source_ra.applied_glyph == "RA" and source_ra.node == a
        assert first_b.node == b and first_b.since_en == initial_count + 1
        assert source.episode_result.exact_epi_after == (195 / 1024, 7 / 16)
        material_forms = (643 / 2048, 1539 / 4096)
        assert renewal._forms(graph) == material_forms
        assert renewal._values(graph, ALIAS_VF) == (3 / 2, 4)
        assert renewal._values(graph, ALIAS_DNFR) == (1 / 256, 1 / 32)
        assert renewal._values(graph, ALIAS_THETA) == (0, 0)
        assert graph.graph["_t"] == 1
        if label == "waiting_matched":
            assert first.reason == "competing_native_action" and first.reception is None
            assert first_b.applied_glyph == "EN" and first_b.lag_reason == "en_lag"
            assert (
                not first_b.selector_evaluated and first_b.physical_history_invalidated
            )
            first_event = source.native_batch.dispatches[1]
            assert first_event.before.exact_epi == (material_forms[0], 7 / 16)
            assert first_event.after.exact_epi == material_forms
            first_word = ("IL", "AL", "EN")
            count = 0
        else:
            assert first.reason == "newly_compatible" and first.reception.executed
            assert first_b.applied_glyph == "IL" and first_b.selector_evaluated
            assert first_b.lag_reason is None
            (receipt,) = first.reception.stage_result.reception_observations
            assert (receipt.node, receipt.source_nodes) == (b, (a,))
            assert receipt.source_selection_origin == "compatibility_policy"
            assert (receipt.target_epi_before, receipt.target_epi_after) == (
                7 / 16,
                material_forms[1],
            )
            first_word = ("IL", "AL", "IL", "EN")
            count = initial_count + 1
        before = crossing._state(graph, b)
        assert before.history == first_word and before.operator_step == len(first_word)
        assert before.prior_coherence and before.u2_debt == 0
        lags = graph.graph["history"]
        assert (lags["since_AL"][b], lags["since_EN"][b]) == (1, count)
        assert graph.nodes[b]["epi_time_history"] == ()

        second, _ = identification._step(graph, 1 / 4)
        assert second.reason == "no_resonance" and second.reception is None
        source = second.window.source_result
        episode = source.episode_result
        held = (323 / 1024, 1667 / 4096)
        assert (episode.start_time, episode.final_time) == (1, 5 / 4)
        assert (
            episode.exact_epi_before == material_forms
            and episode.exact_epi_after == held
        )
        assert source.selector_observation.exact_interior_accelerations == (0, 0)
        a_row, row = source.native_decisions
        assert a_row.applied_glyph == "IL" and row.node == b
        assert (row.since_al, row.since_en, row.en_max) == (2, count + 1, 3)
        expected = "EN" if label == "crossing_near_wait" else "IL"
        assert row.requested_glyph == row.applied_glyph == expected
        assert (
            row.grammar_decision.allowed and row.grammar_decision.selected == expected
        )
        event = source.native_batch.dispatches[1]
        assert event.before.exact_epi == held
        if expected == "EN":
            assert row.lag_reason == "en_lag" and not row.selector_evaluated
            assert row.selection is None and row.physical_history_invalidated
            assert event.after.exact_epi == (held[0], 2959 / 8192)
            assert graph.nodes[b]["epi_time_history"] == ()
            assert graph.graph["history"]["since_EN"][b] == 0
            selection = None
        else:
            assert row.lag_reason is None and row.selector_evaluated
            choice = row.selection
            assert choice.acceleration_source == "emission_interior"
            assert choice.normalized_metrics == (
                renewal._values(graph, ALIAS_SI)[1],
                1,
                0,
            )
            assert choice.base_candidate == choice.soft_filter_candidate == "IL"
            assert (
                event.after.exact_epi == held and not row.physical_history_invalidated
            )
            assert tuple(graph.nodes[b]["epi_time_history"])[-1] == (5 / 4, held[1])
            assert graph.graph["history"]["since_EN"][b] == count + 1
            selection = {
                "normalized_metrics": choice.normalized_metrics,
                "base": choice.base_candidate,
                "hysteresis": choice.hysteresis_candidate,
                "score": choice.score,
                "override": choice.override_candidate,
                "soft_filter": choice.soft_filter_candidate,
                "acceleration_source": choice.acceleration_source,
            }
        after = crossing._state(graph, b)
        assert after.history == first_word + ("AL", expected)
        assert after.operator_step == before.operator_step + 2
        assert after.prior_coherence and after.u2_debt == 0
        observations[label] = {
            "first_reason": first.reason,
            "first_native_glyph": first_b.applied_glyph,
            "first_material_forms": material_forms,
            "first_grammar": asdict(before),
            "first_committed_en_count": count,
            "next_held_endpoints": held,
            "next_sense": renewal._values(graph, ALIAS_SI),
            "next_en_count_consumed": row.since_en,
            "next_lag_reason": row.lag_reason,
            "next_selector_evaluated": row.selector_evaluated,
            "next_selection": selection,
            "next_grammar_decision": asdict(row.grammar_decision),
            "next_requested": row.requested_glyph,
            "next_applied": row.applied_glyph,
            "next_grammar": asdict(after),
            "next_forms": renewal._forms(graph),
            "next_pressures": renewal._values(graph, ALIAS_DNFR),
        }
    mature, fresh, waiting = observations.values()
    assert mature["next_sense"] == fresh["next_sense"] == waiting["next_sense"]
    assert fresh["next_selection"] == waiting["next_selection"]
    assert mature["next_pressures"] == (1 / 512, 1 / 32)
    assert fresh["next_pressures"] == waiting["next_pressures"] == (1 / 512, 1 / 64)
    record_property("receiver_memory", json.dumps(observations))
