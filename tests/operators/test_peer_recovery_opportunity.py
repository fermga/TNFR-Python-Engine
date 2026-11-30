"""Does a peer's actual Reception open a return occasion for its source?"""

import json
import math
from fractions import Fraction

from tests.operators import test_native_reception_crossing as crossing
from tests.operators import test_reception_return_timing as timing
from tnfr.operators import ReceptionCompatibilityPolicy, execute_native_reception_return

A, B = crossing.PAIR
OLD_FORM = Fraction(7, 16)
DONOR = Fraction(1285, 4096)
RECEIVED = Fraction(3077, 8192)
DELAY = Fraction(507, 1024)


def _check_first_window(first, eta):
    source = first.window.source_result
    episode = source.episode_result
    batch = source.native_batch
    assert not first.window.executed
    assert tuple(episode.nodes) == (A, B)
    assert (episode.start_time, episode.final_time) == (0, 1)
    assert episode.flow_result.pressure_refresh_callback_invocations == 0
    assert episode.exact_epi_before == (3 / 16, 3 / 16)
    held = (389 / 2048, OLD_FORM)
    assert episode.exact_epi_after == batch.initial.exact_epi == held
    assert batch.completed and batch.clock_preserved
    for row, event, node, glyph in zip(
        source.native_decisions, batch.dispatches, (A, B), ("RA", "IL"), strict=True
    ):
        assert row.node == event.node == node
        assert row.selector_evaluated and row.lag_reason is None
        assert row.status == "applied" and event.returned
        assert row.applied_glyph == row.requested_glyph == event.glyph == glyph
        assert row.grammar_decision.allowed and row.grammar_decision.selected == glyph
        assert row.since_al == row.since_en == 1
    ra, il = batch.dispatches
    assert ra.before.exact_epi == held
    assert ra.after.exact_epi == il.before.exact_epi == (DONOR, OLD_FORM)
    assert il.after.exact_epi == batch.final.exact_epi == (DONOR, OLD_FORM)

    for reading, capacity in ((first.before, 5 / 8), (first.after, 5 / 4)):
        assert reading.node == B and reading.candidates == (A,)
        assert reading.target_capacity == 4
        assert reading.candidate_capacities == (capacity,)
        assert reading.target_phase == 0 and reading.candidate_phases == (0,)
        gap = (4 - capacity) / 4
        assert reading.selected_sources == ((A,) if gap <= eta else ())


def test_peer_recovery_opportunity_at_both_compatibility_boundaries(record_property):
    cases = (
        (math.nextafter(11 / 16, 0), "not_compatible"),
        (11 / 16, "newly_compatible"),
        (math.nextafter(27 / 32, 0), "newly_compatible"),
        (27 / 32, "already_compatible"),
    )
    observations = []
    for eta, reason in cases:
        graph = timing._pair()
        policy = ReceptionCompatibilityPolicy(
            max_phase_gap=0, max_relative_capacity_gap=eta
        )
        result = execute_native_reception_return(
            graph, policy, initial_duration=1, method="euler", n_jobs=1
        )
        first = result.first
        assert first.reason == reason
        _check_first_window(first, eta)
        expected_a = ("IL", "AL", "RA")
        expected_b = ("IL", "AL", "IL")
        visits = 1
        if reason == "newly_compatible":
            reading = timing._received(first)
            assert reading.neighbor_epi_values == (DONOR,)
            assert reading.target_epi_before == result.reference_epi == OLD_FORM
            assert reading.target_epi_after == RECEIVED < OLD_FORM
            assert result.reason == "returned" and result.receiver == B
            assert result.duration == DELAY == (OLD_FORM - RECEIVED) / Fraction(1, 8)
            # Checks actual source/peer decisions, exact return clock and the absence
            # of a new compatibility crossing at the second native batch.
            second = result.continuation
            timing._endpoint(graph, second, DELAY, OLD_FORM)
            assert second.before.candidate_capacities == (5 / 4,)
            assert second.after.candidate_capacities == (5 / 2,)
            assert second.before.target_capacity == second.after.target_capacity == 4
            assert second.before.selected_sources == (A,)
            assert second.after.selected_sources == (A,)
            episode = second.window.source_result.episode_result
            assert episode.exact_epi_before == (DONOR, RECEIVED)
            expected_a += ("AL", "RA")
            expected_b += ("EN", "AL", "IL")
            visits = 2
        else:
            assert first.reception is None and result.continuation is None
            assert result.reason == "no_crossing" and result.duration is None
            assert graph.graph["_t"] == 1
        words = tuple(crossing._state(graph, node).history for node in (A, B))
        assert words == (expected_a, expected_b)
        for name in ("since_AL", "since_EN"):
            assert graph.graph["history"][name] == {A: visits, B: visits}
        observations.append(
            (eta.hex(), first.reason, result.reason, graph.graph["_t"], words)
        )
    record_property("peer_recovery_opportunities", json.dumps(observations))
