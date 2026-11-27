"""Continuation of a unit pair after its first native Resonance–Reception entry."""

import json

import pytest

from tests.operators import test_native_reception_crossing as crossing
from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_SI, ALIAS_THETA, ALIAS_VF
from tnfr.errors import TNFRValueError
from tnfr.metrics.sense_index import compute_Si, get_Si_weights
from tnfr.operators import (
    execute_native_emission_with_reception_crossing,
    observe_reception_compatibility,
)
from tnfr.operators.native_emission_window import execute_native_emission_window

PAIR = crossing.PAIR


def _compatible_pair(graph):
    assert renewal._values(graph, ALIAS_VF) == (3 / 2, 4)
    assert renewal._values(graph, ALIAS_THETA) == (0, 0)
    assert tuple(graph.edges(data="weight")) == ((*PAIR, 1),)
    for target, peer in (PAIR, PAIR[::-1]):
        decision = observe_reception_compatibility(graph, target, crossing.POLICY)
        assert decision.selected_sources == (peer,)


def _successor(*, received):
    graph, a, b = crossing._prepare(3 / 4)
    if received:
        result = crossing._run(graph)
        assert result.reason == "newly_compatible" and result.reception.executed
        first = result.window
    else:
        first = execute_native_emission_window(
            graph,
            PAIR,
            duration=1,
            method="euler",
            n_jobs=1,
            selector_acceleration_source="emission_interior",
        )
    assert crossing._check_window(first, a, b, "RA", 3 / 4) == 323 / 1024
    assert renewal._forms(graph) == (323 / 1024, 771 / 2048 if received else 7 / 16)
    assert renewal._values(graph, ALIAS_DNFR) == (1 / 128, 1 / 32)
    assert crossing._state(graph, a).history == ("IL", "AL", "RA")
    assert crossing._state(graph, b).history == ("IL", "AL", "IL") + (
        ("EN",) if received else ()
    )
    if received:
        assert graph.nodes[b]["epi_time_history"] == ()
    else:
        assert tuple(graph.nodes[b]["epi_time_history"])[-1] == (1, 7 / 16)
    for counter in ("since_EN", "since_AL"):
        assert graph.graph["history"][counter] == {a: 1, b: 1}
    assert graph.graph["_t"] == 1
    _compatible_pair(graph)
    return graph


def _observe_sense(graph, *, refresh):
    alpha, beta, gamma = get_Si_weights(graph)
    if refresh:
        compute_Si(graph, inplace=True, n_jobs=1)
        expected_a = alpha * 3 / 8 + beta + 3 * gamma / 4
    else:
        expected_a = alpha * 3 / 16 + beta + 7 * gamma / 8
    assert renewal._values(graph, ALIAS_SI) == renewal._close(
        (expected_a, alpha + beta)
    )


def _window(graph, duration):
    return execute_native_emission_with_reception_crossing(
        graph, crossing.POLICY, duration=duration, method="euler", n_jobs=1
    )


def _refusal(graph, duration, projected_b):
    _observe_sense(graph, refresh=True)
    before = renewal._checkpoint(graph)
    with pytest.raises(TNFRValueError, match="AL precondition failed: EPI=") as exc:
        _window(graph, duration)
    assert exc.value.context == {"epi": projected_b, "epi_threshold": 1 / 2}
    assert renewal._checkpoint(graph) == before
    return {"projected_B": projected_b, "time": graph.graph["_t"], "preserved": True}


def _accepted(graph, duration, index, glyphs, endpoints, *, refresh=True):
    _observe_sense(graph, refresh=refresh)
    start = graph.graph["_t"]
    initial = renewal._forms(graph)
    pressure = renewal._values(graph, ALIAS_DNFR)
    senses = renewal._values(graph, ALIAS_SI)
    prior = tuple(crossing._state(graph, node) for node in PAIR)
    result = _window(graph, duration)
    assert result.reason == "no_resonance" and result.reception is None
    assert result.before is result.after is None
    assert not result.window.executed and result.window.selected_targets == ()
    source = result.window.source_result
    episode = source.episode_result
    rates = (3 * pressure[0] / 2, 4 * pressure[1])
    assert (episode.start_time, episode.final_time) == (start, start + duration)
    assert (episode.exact_epi_before, episode.exact_rates) == (initial, rates)
    assert episode.exact_epi_after == endpoints == source.native_batch.initial.exact_epi
    assert episode.flow_result.pressure_refresh_callback_invocations == 0
    assert source.selector_observation.exact_interior_accelerations == (0, 0)
    assert source.native_batch.completed and source.native_batch.clock_preserved
    assert tuple(r.node for r in source.native_decisions) == PAIR
    assert tuple(
        (event.node, event.glyph, event.returned)
        for event in source.native_batch.dispatches
    ) == tuple((node, glyph, True) for node, glyph in zip(PAIR, glyphs, strict=True))

    forced = glyphs == ("EN", "EN")
    window = graph.graph["GLYPH_HYSTERESIS_WINDOW"]
    for i, row in enumerate(source.native_decisions):
        glyph = glyphs[i]
        assert (
            row.status == "applied"
            and row.requested_glyph == row.applied_glyph == glyph
        )
        assert (row.since_al, row.since_en, row.al_max, row.en_max) == (
            index,
            index,
            5,
            3,
        )
        if forced:
            assert not row.selector_evaluated and row.selection is None
            assert row.lag_reason == "en_lag"
        else:
            assert row.selector_evaluated and row.lag_reason is None
            selection = row.selection
            assert (
                selection.kind == "parametric"
                and selection.hysteresis_candidate is None
            )
            assert selection.acceleration_source == "emission_interior"
            assert selection.acceleration_window == (start, start + duration)
            assert selection.normalized_metrics == (senses[i], (1 / 4, 1)[i], 0)
            assert selection.base_candidate == selection.override_candidate == glyph
            assert selection.soft_filter_candidate == glyph
            if glyph == "NAV":
                assert 0.33 < selection.score < 0.66
        state = crossing._state(graph, row.node)
        assert state.operator_step == prior[i].operator_step + 2
        assert state.history == (prior[i].history + ("AL", glyph))[-window:]
        assert graph.graph["history"]["since_AL"][row.node] == index
        assert graph.graph["history"]["since_EN"][row.node] == (0 if forced else index)

    _compatible_pair(graph)
    assert graph.graph["_t"] == start + duration
    final_forms = renewal._forms(graph)
    assert source.native_batch.final.exact_epi == final_forms
    return {
        "time": start + duration,
        "sense": senses,
        "native_glyphs": glyphs,
        "lag_reasons": [row.lag_reason for row in source.native_decisions],
        "flow_endpoints": endpoints,
        "final_forms": final_forms,
        "pressures": renewal._values(graph, ALIAS_DNFR),
        "crossing_reason": result.reason,
    }


def test_received_pair_continues_without_reentry(record_property):
    graph = _successor(received=True)
    endpoints = (83 / 256, 963 / 2048)
    row = _accepted(graph, 3 / 4, 2, ("IL", "IL"), endpoints)
    assert row["final_forms"] == endpoints and row["pressures"] == (1 / 256, 1 / 64)
    refusal = _refusal(graph, 3 / 4, 1059 / 2048)
    record_property(
        "received_continuation", json.dumps({"accepted": row, "refusal": refusal})
    )


def test_unreceived_pair_refuses_same_duration(record_property):
    graph = _successor(received=False)
    refusal = _refusal(graph, 3 / 4, 17 / 32)
    record_property("unreceived_refusal", json.dumps(refusal))


def test_equal_short_duration_admits_both_histories(record_property):
    results = {}
    for received in (True, False):
        graph = _successor(received=received)
        b_endpoints = (
            (835 / 2048, 867 / 2048, 883 / 2048)
            if received
            else (15 / 32, 31 / 64, 63 / 128)
        )
        a_endpoints = (163 / 512, 655 / 2048, 1313 / 4096)
        rows = []
        for index, endpoints in enumerate(
            zip(a_endpoints, b_endpoints, strict=True), start=2
        ):
            glyphs = ("EN", "EN") if index == 4 else ("IL", "IL")
            row = _accepted(graph, 1 / 4, index, glyphs, endpoints)
            if index < 4:
                assert row["final_forms"] == endpoints
            rows.append(row)
        assert [row["pressures"] for row in rows] == [
            (1 / 256, 1 / 64),
            (1 / 512, 1 / 128),
            (1 / 512, 1 / 128),
        ]
        # Native Reception applies A first. B then reads A's updated form.
        expected = (
            (3079 / 8192, 6611 / 16384) if received else (3329 / 8192, 7361 / 16384)
        )
        assert rows[-1]["final_forms"] == expected
        results["received" if received else "ordinary"] = rows
    record_property("common_short_continuations", json.dumps(results))


def test_retained_sense_changes_native_action(record_property):
    graph = _successor(received=True)
    endpoints = (83 / 256, 963 / 2048)
    row = _accepted(graph, 3 / 4, 2, ("NAV", "IL"), endpoints, refresh=False)
    assert row["final_forms"] == endpoints and row["pressures"] == (193 / 256, 1 / 64)
    record_property("retained_sense", json.dumps(row))
