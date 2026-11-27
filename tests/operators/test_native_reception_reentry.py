"""Can focused Silence and Coherence renew a previously received interaction?"""

import json
import math
from fractions import Fraction

import pytest

from tests.operators import test_native_reception_continuation as continuation
from tests.operators import test_native_reception_crossing as crossing
from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_SI, ALIAS_THETA, ALIAS_VF
from tnfr.metrics.sense_index import compute_Si, get_Si_weights
from tnfr.operators import Coherence, Silence, observe_reception_compatibility
from tnfr.operators.al_sha_stage_proposals import _LATENCY_KEYS
from tnfr.operators.network_stage import TWO_PHASE_JACOBI, execute_pointwise_stage

A, B = PAIR = crossing.PAIR
START = (323 / 1024, 771 / 2048)
DURATION = 1 / 4
RETENTION = 1 - 1 / (4 * math.pi)


def _history(graph, node, word):
    state = crossing._state(graph, node)
    window = graph.graph["GLYPH_HYSTERESIS_WINDOW"]
    assert state.operator_step == len(word)
    assert state.history == word[-window:]
    assert state.prior_coherence and state.u2_debt == 0


def _incoming(graph, capacity, eligible):
    decision = observe_reception_compatibility(graph, B, crossing.POLICY)
    assert decision.candidates == (A,) and decision.candidate_capacities == (capacity,)
    assert decision.target_capacity == 4
    assert decision.target_phase == 0 and decision.candidate_phases == (0,)
    assert decision.selected_sources == ((A,) if eligible else ())
    return decision


def _intervene(graph, silence, coherence):
    assert graph.graph["GLYPH_FACTORS"]["SHA_vf_factor"] == RETENTION
    word = ("IL", "AL", "RA")
    capacity, pressure = 3 / 2, 1 / 128
    gap_trace = [crossing._gap(_incoming(graph, capacity, True), A)]
    stages = (Silence(),) * (3 if silence else 0) + (
        (Coherence(),) if coherence else ()
    )
    for index, operator in enumerate(stages, start=1):
        is_silence = operator.glyph.value == "SHA"
        options = {} if is_silence else {"phase_locking_coefficient": 0.0}
        result = execute_pointwise_stage(
            graph, operator, (A,), require_exact_operator=True, **options
        )
        assert (result.schedule, result.glyph, result.nodes_processed) == (
            TWO_PHASE_JACOBI,
            operator.glyph.value,
            1,
        )
        if is_silence:
            # Each staged product rounds before the next operator reads it.
            capacity *= RETENTION
            assert all(key in graph.nodes[A] for key in _LATENCY_KEYS)
            assert graph.nodes[A]["latent"] is True
            assert graph.nodes[A]["preserved_epi"] == START[0]
        else:
            pressure /= 2
        word += (operator.glyph.value,)
        _history(graph, A, word)
        _history(graph, B, ("IL", "AL", "IL", "EN"))
        assert renewal._forms(graph) == START
        assert renewal._values(graph, ALIAS_VF) == (capacity, 4)
        assert renewal._values(graph, ALIAS_DNFR) == (pressure, 1 / 32)
        assert renewal._values(graph, ALIAS_THETA) == (0, 0)
        assert graph.graph["_t"] == 1
        for counter in ("since_AL", "since_EN"):
            assert graph.graph["history"][counter] == {A: 1, B: 1}
        gap_trace.append(
            crossing._gap(_incoming(graph, capacity, not silence or index < 3), A)
        )
    return capacity, pressure, word, gap_trace


@pytest.mark.parametrize(
    ("silence", "coherence", "glyph"),
    (
        pytest.param(False, False, "IL", id="neither"),
        pytest.param(True, False, "NAV", id="silence"),
        pytest.param(False, True, "IL", id="coherence"),
        pytest.param(True, True, "RA", id="both"),
    ),
)
def test_reception_reentry_after_focused_operators(
    silence, coherence, glyph, record_property
):
    graph = continuation._successor(received=True)
    capacity, pressure, word, gap_trace = _intervene(graph, silence, coherence)
    before = _incoming(graph, capacity, not silence)
    compute_Si(graph, inplace=True, n_jobs=1)
    senses = renewal._values(graph, ALIAS_SI)
    alpha, beta, gamma = get_Si_weights(graph)
    ratios = (pressure / (1 / 32), 1)
    assert senses == renewal._close(
        (alpha * capacity / 4 + beta + gamma * (1 - ratios[0]), alpha + beta)
    )
    result = continuation._window(graph, DURATION)
    source = result.window.source_result
    episode = source.episode_result
    rates = (capacity * pressure, 1 / 8)
    endpoints = (START[0] + DURATION * rates[0], 835 / 2048)
    assert (episode.start_time, episode.final_time) == (1, 5 / 4)
    assert episode.exact_epi_before == START and episode.exact_rates == rates
    assert episode.exact_epi_after == endpoints == source.native_batch.initial.exact_epi
    assert episode.flow_result.pressure_refresh_callback_invocations == 0
    # The represented secant and held rate can differ after endpoint rounding.
    secants = tuple(
        (Fraction(end) - start) / Fraction(DURATION)
        for end, start in zip(endpoints, map(Fraction, START), strict=True)
    )
    assert source.selector_observation.exact_observed_rates == secants
    assert source.selector_observation.exact_interior_accelerations == (0, 0)
    assert source.native_batch.completed and source.native_batch.clock_preserved
    assert not result.window.executed and result.window.selected_targets == ()
    assert tuple(row.node for row in source.native_decisions) == PAIR
    for row, event, expected, sense, ratio in zip(
        source.native_decisions,
        source.native_batch.dispatches,
        (glyph, "IL"),
        senses,
        ratios,
        strict=True,
    ):
        assert (
            row.selector_evaluated
            and row.lag_reason is None
            and row.status == "applied"
        )
        assert (row.since_al, row.since_en) == (2, 2)
        assert row.requested_glyph == row.applied_glyph == expected
        assert (event.node, event.glyph, event.returned) == (row.node, expected, True)
        assert row.selection.normalized_metrics == (sense, ratio, 0)
        assert row.selection.acceleration_source == "emission_interior"
        assert (
            row.selection.base_candidate == row.selection.override_candidate == expected
        )
        assert row.selection.soft_filter_candidate == expected
    a_end, b_end = endpoints
    peer_word = ("IL", "AL", "IL", "EN", "AL", "IL")
    reception_record = None
    if glyph == "RA":
        capacity *= 2
        after = _incoming(graph, capacity, True)
        assert result.reason == "newly_compatible"
        assert result.before == before and result.after == after
        reception = result.reception
        assert reception.executed and reception.compatibility == after
        (reading,) = reception.stage_result.reception_observations
        assert reading.node == B and reading.source_nodes == (A,)
        assert reading.source_selection_origin == "compatibility_policy"
        a_end = (a_end + b_end) / 2
        assert reading.neighbor_epi_values == (a_end,)
        final_b = (a_end + b_end) / 2
        assert (reading.target_epi_before, reading.target_epi_after) == (b_end, final_b)
        reception_record = {
            "target": reading.node,
            "sources": reading.source_nodes,
            "origin": reading.source_selection_origin,
            "source_forms": reading.neighbor_epi_values,
            "target_before": reading.target_epi_before,
            "target_after": reading.target_epi_after,
        }
        assert graph.nodes[B]["epi_time_history"] == ()
        peer_word += ("EN",)
    else:
        after = _incoming(graph, capacity, not silence)
        assert result.reason == "no_resonance" and result.reception is None
        assert result.before is result.after is None
        pressure = (pressure + capacity) / 2 if glyph == "NAV" else pressure / 2
        final_b = b_end
        assert tuple(graph.nodes[B]["epi_time_history"])[-1] == (5 / 4, b_end)
    _history(graph, A, word + ("AL", glyph))
    _history(graph, B, peer_word)
    assert source.native_batch.final.exact_epi == (a_end, b_end)
    assert renewal._forms(graph) == (a_end, final_b)
    assert renewal._values(graph, ALIAS_VF) == (capacity, 4)
    assert renewal._values(graph, ALIAS_DNFR) == (pressure, 1 / 64)
    assert renewal._values(graph, ALIAS_THETA) == (0, 0)
    assert tuple(graph.edges(data="weight")) == ((A, B, 1),)
    assert graph.graph["_t"] == 5 / 4
    for node in PAIR:
        assert all(key not in graph.nodes[node] for key in _LATENCY_KEYS)
        assert graph.nodes[node]["_structural_lineage"]["activation_count"] == 2
    for counter in ("since_AL", "since_EN"):
        assert graph.graph["history"][counter] == {A: 2, B: 2}
    record_property(
        "reentry",
        json.dumps(
            {
                "supplied": word[3:],
                "gap_after_each_intervention": gap_trace,
                "sense": senses,
                "held_rates": list(map(float, episode.exact_rates)),
                "observed_rates": list(
                    map(float, source.selector_observation.exact_observed_rates)
                ),
                "flow_endpoints": list(map(float, episode.exact_epi_after)),
                "normalized_pressures": [
                    row.selection.normalized_metrics[1]
                    for row in source.native_decisions
                ],
                "native": [row.applied_glyph for row in source.native_decisions],
                "state_before_ra_check": before.selected_sources,
                "selected_at_end": after.selected_sources,
                "reason": result.reason,
                "final_gap": crossing._gap(after, A),
                "forms": renewal._forms(graph),
                "capacities": renewal._values(graph, ALIAS_VF),
                "pressures": renewal._values(graph, ALIAS_DNFR),
                "reception": reception_record,
                "histories": {
                    node: crossing._state(graph, node).history for node in PAIR
                },
                "activation_counts": {
                    node: graph.nodes[node]["_structural_lineage"]["activation_count"]
                    for node in PAIR
                },
                "native_counters": {
                    counter: graph.graph["history"][counter]
                    for counter in ("since_AL", "since_EN")
                },
                "time": graph.graph["_t"],
            }
        ),
    )
