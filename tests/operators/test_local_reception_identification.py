"""Can A identify a crossing-driven Reception on B under one window law?"""

import json
from dataclasses import asdict

from tests.operators import test_native_reception_continuation as continuation
from tests.operators import test_native_reception_crossing as crossing
from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tnfr.alias import get_attr, set_vf
from tnfr.constants.aliases import (
    ALIAS_D2EPI,
    ALIAS_DEPI,
    ALIAS_DNFR,
    ALIAS_DSI,
    ALIAS_EPI,
    ALIAS_SI,
    ALIAS_THETA,
    ALIAS_VF,
)
from tnfr.dynamics.selectors import ParametricGlyphSelector
from tnfr.metrics.sense_index import compute_Si, get_Si_weights
from tnfr.types import require_finite_real_scalar_epi

A, B = crossing.PAIR


def _prepare(
    *,
    b_form,
    b_pressure,
    b_since_en=0,
    a_capacity=3 / 4,
    b_capacity=4,
    a_form=3 / 16,
    a_pressure=1 / 256,
    a_since_en=0,
):
    graph = renewal._prepare((a_form, b_form), (a_pressure, b_pressure), capacity=0.5)
    set_vf(graph, A, a_capacity)
    set_vf(graph, B, b_capacity)
    graph.graph.update(
        glyph_selector=ParametricGlyphSelector(),
        history={"since_EN": {A: a_since_en, B: b_since_en}},
        NATIVE_ZHIR_OCCURRENCE_POLICY="consume_timestamped_interval",
        NATIVE_ZHIR_ABSTENTION_POLICY="skip",
        ZHIR_THRESHOLD_XI=1.0,
        NAV_RANDOM=False,
        NAV_STRICT=False,
    )
    graph.graph["GLYPH_FACTORS"].update(EN_mix=0.5, NAV_eta=0.5, NAV_jitter=0.0)
    return graph


def _local_view(graph):
    """Only the stated member projection, including its own entries in lag memory."""
    data = graph.nodes[A]
    return {
        "time": graph.graph["_t"],
        "form": require_finite_real_scalar_epi(
            get_attr(data, ALIAS_EPI, strict=True, conv=lambda value: value)
        ),
        "capacity": get_attr(data, ALIAS_VF, strict=True),
        "pressure": get_attr(data, ALIAS_DNFR, strict=True),
        "phase": get_attr(data, ALIAS_THETA, strict=True),
        "sense": get_attr(data, ALIAS_SI, strict=True),
        "sense_memory": {
            key: data[key] for key in ("_prev_Si", *ALIAS_DSI) if key in data
        },
        "form_diagnostics": (get_attr(data, ALIAS_DEPI), get_attr(data, ALIAS_D2EPI)),
        "form_samples": {
            key: tuple(data[key])
            for key in ("epi_time_history", "epi_history", "_epi_history")
            if key in data
        },
        "grammar": asdict(crossing._state(graph, A)),
        "lags": tuple(
            graph.graph["history"].get(key, {}).get(A, 0)
            for key in ("since_AL", "since_EN")
        ),
    }


def _step(graph, duration):
    compute_Si(graph, inplace=True, n_jobs=1)
    before = _local_view(graph)
    result = continuation._window(graph, duration)
    source = result.window.source_result
    episode = source.episode_result
    a_row, b_row = source.native_decisions
    assert (a_row.node, b_row.node) == (A, B)
    assert source.native_batch.completed and source.native_batch.clock_preserved
    assert episode.flow_result.pressure_refresh_callback_invocations == 0
    assert not result.window.executed and result.window.selected_targets == ()
    for row, event in zip(
        source.native_decisions, source.native_batch.dispatches, strict=True
    ):
        assert row.status == "applied" and row.requested_glyph == row.applied_glyph
        assert event.returned and (event.node, event.glyph) == (
            row.node,
            row.applied_glyph,
        )
    selection = a_row.selection
    assert a_row.selector_evaluated == (selection is not None)
    if selection is not None:
        assert selection.acceleration_source == "emission_interior"
        assert selection.normalized_metrics[0] == before["sense"]
        assert selection.normalized_metrics[2] == 0
    return result, {
        "before": before,
        "held_endpoint": float(episode.exact_epi_after[0]),
        "selection": selection.normalized_metrics if selection is not None else None,
        "glyph": a_row.applied_glyph,
        "lag": a_row.lag_reason,
        "after": _local_view(graph),
    }


def _occurrence(graph, outcome):
    """The observer labels B independently of A's observation projection."""
    _, b_row = outcome.window.source_result.native_decisions
    receipt = outcome.reception
    if receipt is not None:
        assert receipt.executed and receipt.compatibility == outcome.after
        assert (
            outcome.before.selected_sources == ()
            and outcome.after.selected_sources == (A,)
        )
        (reading,) = receipt.stage_result.reception_observations
        assert reading.node == B and reading.source_nodes == (A,)
        assert reading.source_selection_origin == "compatibility_policy"
        assert reading.target_epi_after == renewal._forms(graph)[1]
    return {
        "reason": outcome.reason,
        "crossing_receipt": receipt is not None,
        "peer_glyph": b_row.applied_glyph,
        "peer_lag": b_row.lag_reason,
        "peer_form": renewal._forms(graph)[1],
        "peer_pressure": renewal._values(graph, ALIAS_DNFR)[1],
        "peer_history": crossing._state(graph, B).history,
    }


def test_peer_reception_views_under_one_law(record_property):
    rows = {}
    labels = {}
    for arm, form, pressure, lag in (
        ("crossing", 3 / 16, 1 / 16, 0),
        ("waiting_same", 3 / 16, 1 / 16, 3),
        ("waiting_matched", 5 / 16, 1 / 32, 3),
    ):
        graph = _prepare(b_form=form, b_pressure=pressure, b_since_en=lag)
        pair = []
        audits = []
        for duration in (1, 1 / 4, 1 / 4, 1 / 4):
            result, trace = _step(graph, duration)
            pair.append(trace)
            audits.append(_occurrence(graph, result))
        first, second, third, fourth = pair
        event = audits[0]
        assert (
            first["held_endpoint"] == 195 / 1024
            and first["after"]["form"] == 643 / 2048
        )
        assert event["peer_form"] == 1539 / 4096
        assert event["crossing_receipt"] == (arm == "crossing")
        assert event["reason"] == (
            "newly_compatible" if arm == "crossing" else "competing_native_action"
        )
        assert (event["peer_glyph"], event["peer_lag"]) == (
            ("IL", None) if arm == "crossing" else ("EN", "en_lag")
        )
        assert event["peer_history"] == (
            ("IL", "AL", "IL", "EN") if arm == "crossing" else ("IL", "AL", "EN")
        )
        assert event["peer_pressure"] == (1 / 16 if arm == "waiting_same" else 1 / 32)
        assert [row["glyph"] for row in pair] == ["RA", "IL", "IL", "EN"]
        assert [row["lag"] for row in pair] == [None, None, None, "en_lag"]
        assert first["selection"][1] == (1 / 8 if arm == "waiting_matched" else 1 / 16)
        refreshed_ratio = 1 / 16 if arm == "waiting_same" else 1 / 8
        assert second["selection"][1] == third["selection"][1] == refreshed_ratio
        assert fourth["selection"] is None
        assert (
            fourth["held_endpoint"] == 2593 / 8192 and fourth["after"]["time"] == 7 / 4
        )
        assert fourth["after"]["form"] == (
            6567 / 16384 if arm == "waiting_same" else 6119 / 16384
        )
        assert fourth["after"]["lags"] == (4, 0)
        assert [item["reason"] for item in audits[1:]] == ["no_resonance"] * 3
        assert [item["peer_glyph"] for item in audits[1:]] == [
            "IL",
            "IL",
            "EN" if arm == "crossing" else "IL",
        ]
        rows[arm] = pair
        labels[arm] = audits

    received = rows["crossing"]
    same = rows["waiting_same"]
    matched = rows["waiting_matched"]
    assert received[0] == same[0]
    assert received[1]["before"]["sense"] != same[1]["before"]["sense"]
    assert received[0]["after"]["sense"] != matched[0]["after"]["sense"]
    # Equality includes own retained samples/diagnostics, not the old graph-wide
    # readings that an external recorder could still keep from before the refresh.
    assert received[1:] == matched[1:]
    record_property("local_views", json.dumps({"member": rows, "audit": labels}))


def test_pressure_change_requires_a_compatibility_crossing(record_property):
    graph = _prepare(b_form=1 / 8, b_pressure=1 / 16, b_capacity=5)
    first, prior = _step(graph, 1)
    initial = _occurrence(graph, first)
    assert first.before.selected_sources == first.after.selected_sources == ()
    assert initial["reason"] == "not_compatible" and not initial["crossing_receipt"]
    assert initial["peer_glyph"] == "IL" and initial["peer_form"] == 7 / 16
    assert prior["after"]["form"] == 643 / 2048
    second, current = _step(graph, 1 / 4)
    later = _occurrence(graph, second)
    assert prior["glyph"] == current["glyph"] == "RA"
    assert (prior["selection"][1], current["selection"][1]) == (1 / 16, 1 / 8)
    alpha, beta, gamma = get_Si_weights(graph)
    assert current["selection"][0] == renewal._close(
        alpha * 3 / 10 + beta + gamma * 7 / 8
    )
    assert later["reason"] == "newly_compatible" and later["crossing_receipt"]
    assert later["peer_glyph"] == "IL" and later["peer_lag"] is None
    assert current["after"]["form"] == 811 / 2048 and later["peer_form"] == 1787 / 4096
    assert current["after"]["time"] == 5 / 4
    record_property(
        "pressure_control",
        json.dumps({"member": [prior, current], "audit": [initial, later]}),
    )
