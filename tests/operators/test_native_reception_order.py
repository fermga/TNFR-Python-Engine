"""Test the order of the two supplied interventions before a second Reception."""

import json

from tests.operators import test_native_reception_continuation as continuation
from tests.operators import test_native_reception_crossing as crossing
from tests.operators import test_native_reception_reentry as reentry
from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_SI, ALIAS_THETA, ALIAS_VF
from tnfr.metrics.sense_index import compute_Si, get_Si_weights
from tnfr.operators import Coherence, Silence
from tnfr.operators.al_sha_stage_proposals import _LATENCY_KEYS
from tnfr.operators.grammar_patterns import recognize_il_sequences
from tnfr.operators.network_stage import TWO_PHASE_JACOBI, execute_pointwise_stage
from tnfr.types import Glyph


def test_reception_reentry_with_coherence_before_silence(recwarn, record_property):
    graph = continuation._successor(received=True)
    a, b = crossing.PAIR
    word = crossing._state(graph, a).history
    peer_word = crossing._state(graph, b).history
    recwarn.clear()
    first_pattern = len(graph.graph.get("recognized_coherence_patterns", ()))
    capacity = 3 / 2
    gaps = []
    for index, operator in enumerate((Coherence(), Silence(), Silence(), Silence())):
        options = {"phase_locking_coefficient": 0.0} if index == 0 else {}
        stage = execute_pointwise_stage(
            graph, operator, (a,), require_exact_operator=True, **options
        )
        assert (stage.schedule, stage.nodes_processed, stage.glyph) == (
            TWO_PHASE_JACOBI,
            1,
            operator.glyph.value,
        )
        if index:
            capacity *= reentry.RETENTION
            assert (
                graph.nodes[a]["latent"] is True
                and graph.nodes[a]["preserved_epi"] == reentry.START[0]
            )
        word += (stage.glyph,)
        reentry._history(graph, a, word)
        reentry._history(graph, b, peer_word)
        before = reentry._incoming(graph, capacity, index < 3)
        gaps.append(crossing._gap(before, a))
        assert renewal._forms(graph) == reentry.START
        assert renewal._values(graph, ALIAS_VF) == (capacity, 4)
        assert renewal._values(graph, ALIAS_DNFR) == (1 / 256, 1 / 32)
        assert graph.graph["_t"] == 1

    compute_Si(graph, inplace=True, n_jobs=1)
    alpha, beta, gamma = get_Si_weights(graph)
    senses = renewal._values(graph, ALIAS_SI)
    assert senses == renewal._close(
        (alpha * capacity / 4 + beta + gamma * 7 / 8, alpha + beta)
    )
    result = continuation._window(graph, reentry.DURATION)
    source = result.window.source_result
    episode = source.episode_result
    rates = (capacity / 256, 1 / 8)
    x = reentry.START[0] + rates[0] / 4
    y = 835 / 2048
    donor = (x + y) / 2
    assert (episode.start_time, episode.final_time) == (1, 5 / 4)
    assert episode.exact_rates == rates and episode.exact_epi_after == (x, y)
    assert episode.flow_result.pressure_refresh_callback_invocations == 0
    assert source.selector_observation.exact_interior_accelerations == (0, 0)
    assert source.native_batch.completed and not result.window.executed
    assert source.native_batch.final.exact_epi == (donor, y)
    assert tuple(row.applied_glyph for row in source.native_decisions) == ("RA", "IL")
    for row, event, sense, ratio in zip(
        source.native_decisions,
        source.native_batch.dispatches,
        senses,
        (1 / 8, 1),
        strict=True,
    ):
        assert row.selector_evaluated and row.lag_reason is None
        assert row.requested_glyph == row.applied_glyph == event.glyph
        assert event.node == row.node and event.returned
        assert (row.since_al, row.since_en) == (2, 2)
        assert row.selection.normalized_metrics == (sense, ratio, 0)
    after = reentry._incoming(graph, 2 * capacity, True)
    assert result.reason == "newly_compatible" and (result.before, result.after) == (
        before,
        after,
    )
    assert result.reception.executed and result.reception.compatibility == after
    (reading,) = result.reception.stage_result.reception_observations
    assert (reading.node, reading.source_nodes, reading.neighbor_epi_values) == (
        b,
        (a,),
        (donor,),
    )
    assert reading.source_selection_origin == "compatibility_policy"
    assert (reading.target_epi_before, reading.target_epi_after) == (y, (y + donor) / 2)
    assert renewal._forms(graph) == (donor, reading.target_epi_after)
    assert renewal._values(graph, ALIAS_DNFR) == (1 / 256, 1 / 64)
    assert renewal._values(graph, ALIAS_VF) == (2 * capacity, 4)
    assert renewal._values(graph, ALIAS_THETA) == (0, 0)
    assert graph.graph["_t"] == 5 / 4
    word += ("AL", "RA")
    assert word == ("IL", "AL", "RA", "IL", "SHA", "SHA", "SHA", "AL", "RA")
    reentry._history(graph, a, word)
    reentry._history(graph, b, peer_word + ("AL", "IL", "EN"))
    for node in crossing.PAIR:
        assert all(key not in graph.nodes[node] for key in _LATENCY_KEYS)
        assert graph.nodes[node]["_structural_lineage"]["activation_count"] == 2
    for counter in ("since_AL", "since_EN"):
        assert graph.graph["history"][counter] == {a: 2, b: 2}

    # Trace classification is independent of which stages recorded pattern telemetry.
    trace_patterns = recognize_il_sequences(tuple(Glyph(code) for code in word))
    names = [item["pattern_name"] for item in trace_patterns]
    assert names == ["resonance_consolidation", "coherence_silence_info"]
    assert trace_patterns[1]["severity"] == "info"
    entries = graph.graph.get("recognized_coherence_patterns", ())[first_pattern:]
    reported = [item["pattern_name"] for item in entries if item["node"] == a]
    assert (
        "coherence_silence_info" in reported and "resonance_consolidation" in reported
    )
    messages = [str(item.message) for item in recwarn]
    assert "silence_coherence_antipattern" not in reported
    assert not any(
        "silence_coherence_antipattern" in message
        or "coherence_silence_info" in message
        for message in messages
    )
    record_property(
        "ordered_reentry",
        json.dumps(
            {
                "source_word": word,
                "trace_patterns": names,
                "runtime_patterns": reported,
                "warnings": messages,
                "capacity_gaps": gaps,
                "sense": senses,
                "held_rates": list(map(float, episode.exact_rates)),
                "flow_endpoints": list(map(float, episode.exact_epi_after)),
                "requested": [row.requested_glyph for row in source.native_decisions],
                "reason": result.reason,
                "target": reading.node,
                "sources": reading.source_nodes,
                "forms": renewal._forms(graph),
                "capacities": renewal._values(graph, ALIAS_VF),
                "pressures": renewal._values(graph, ALIAS_DNFR),
                "peer_word": crossing._state(graph, b).history,
                "time": graph.graph["_t"],
            }
        ),
    )
