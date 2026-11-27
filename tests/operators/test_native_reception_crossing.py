"""Occurrence of peer Reception at a fresh native Resonance crossing."""

import json

import pytest

from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tests.operators import test_reciprocal_ra_request_origin as origin
from tnfr.alias import set_vf
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_VF
from tnfr.operators import (
    ReceptionCompatibilityPolicy,
    execute_native_emission_with_reception_crossing,
    observe_reception_compatibility,
)
from tnfr.operators.grammar_debt import read_grammar_state
from tnfr.operators.native_emission_window import execute_native_emission_window

PAIR = renewal.PAIR
POLICY = ReceptionCompatibilityPolicy(
    max_phase_gap=0, max_relative_capacity_gap=11 / 16
)


def _prepare(capacity, *, reverse=False):
    source, peer = reversed(PAIR) if reverse else PAIR
    pressures = {source: 1 / 128, peer: 1 / 16}
    graph = renewal._prepare(
        (3 / 16,) * 2, tuple(pressures[node] for node in PAIR), capacity=0.5
    )
    set_vf(graph, source, capacity)
    set_vf(graph, peer, 4)
    origin._boundary(graph)
    graph.graph["GLYPH_FACTORS"].update(
        RA_epi_diff=0.5, RA_vf_amplification=1.0, EN_mix=0.5
    )
    return graph, source, peer


def _run(graph):
    return execute_native_emission_with_reception_crossing(
        graph, POLICY, duration=1, method="euler", n_jobs=1
    )


def _state(graph, node):
    return read_grammar_state(graph.nodes[node])


def _gap(read, source):
    assert read.candidates == (source,) and read.candidate_phases == (0,)
    assert read.target_phase == 0 and read.target_capacity == 4
    return (4 - read.candidate_capacities[0]) / 4


def _check_window(window, source, peer, glyph, capacity):
    result = window.source_result
    assert not window.executed and window.selected_targets == ()
    assert result.episode_result.flow_result.pressure_refresh_callback_invocations == 0
    assert result.native_batch.completed and result.native_batch.clock_preserved
    assert tuple(row.node for row in result.native_decisions) == PAIR
    requested = {source: glyph, peer: "IL"}
    for row, event in zip(
        result.native_decisions, result.native_batch.dispatches, strict=True
    ):
        assert row.selector_evaluated and row.lag_reason is None
        assert row.requested_glyph == row.applied_glyph == requested[row.node]
        assert (event.node, event.glyph, event.returned) == (
            row.node,
            row.applied_glyph,
            True,
        )
    own_endpoint = 3 / 16 + capacity / 128
    endpoints = dict(zip(PAIR, result.episode_result.exact_epi_after, strict=True))
    assert (endpoints[source], endpoints[peer]) == (own_endpoint, 7 / 16)
    donor_form = (own_endpoint + 7 / 16) / 2 if glyph == "RA" else own_endpoint
    forms = dict(zip(PAIR, result.native_batch.final.exact_epi, strict=True))
    assert (forms[source], forms[peer]) == (donor_form, 7 / 16)
    return donor_form


def _compare(capacity, glyph, old_gap, new_gap, reason, *, reverse=False):
    graph, source, peer = _prepare(capacity, reverse=reverse)
    before = observe_reception_compatibility(graph, peer, POLICY)
    assert _gap(before, source) == old_gap
    outcome = _run(graph)
    donor_form = _check_window(outcome.window, source, peer, glyph, capacity)
    after = observe_reception_compatibility(graph, peer, POLICY)
    assert _gap(after, source) == new_gap
    assert outcome.reason == reason
    assert _state(graph, source).history == ("IL", "AL", glyph)
    if glyph == "RA":
        assert outcome.before == before and outcome.after == after
    else:
        assert outcome.before is None and outcome.after is None
    if reason == "newly_compatible":
        reception = outcome.reception
        assert reception.executed and reception.compatibility == after
        (reading,) = reception.stage_result.reception_observations
        assert reading.node == peer and reading.source_nodes == (source,)
        assert reading.source_selection_origin == "compatibility_policy"
        assert reading.neighbor_epi_values == (donor_form,)
        peer_form = (7 / 16 + donor_form) / 2
        assert (reading.target_epi_before, reading.target_epi_after) == (
            7 / 16,
            peer_form,
        )
        assert _state(graph, peer).history == ("IL", "AL", "IL", "EN")
        assert graph.nodes[peer]["epi_time_history"] == ()
    else:
        assert outcome.reception is None
        peer_form = 7 / 16
        assert _state(graph, peer).history == ("IL", "AL", "IL")
        assert tuple(graph.nodes[peer]["epi_time_history"])[-1] == (1, peer_form)
    observed = dict(zip(PAIR, renewal._forms(graph), strict=True))
    assert (observed[source], observed[peer]) == (donor_form, peer_form)
    pressures = dict(zip(PAIR, renewal._values(graph, ALIAS_DNFR), strict=True))
    assert pressures[peer] == 1 / 32
    assert pressures[source] == (1 / 128 if glyph == "RA" else 1 / 256)
    assert graph.graph["_t"] == 1 and graph.graph["history"]["since_EN"][peer] == 1
    peer_state = _state(graph, peer)
    # Re-reading the same result exercises a passive report. It cannot add EN.
    if outcome.reception is not None:
        assert (
            outcome.reception.executed
            and outcome.reception.stage_result.nodes_processed == 1
        )
    assert observe_reception_compatibility(graph, peer, POLICY) == after
    assert _state(graph, peer) == peer_state
    return {
        "source": source,
        "peer": peer,
        "entry_capacity": capacity,
        "native_glyph": glyph,
        "capacity_gap": [old_gap, new_gap],
        "selected_before": before.selected_sources,
        "selected_after": after.selected_sources,
        "reason": reason,
        "peer_form": peer_form,
        "peer_history": peer_state.history,
    }


def test_reception_crossing_histories_under_one_law(record_property):
    cases = (
        (3 / 4, "RA", 13 / 16, 5 / 8, "newly_compatible"),
        (5 / 4, "RA", 11 / 16, 3 / 8, "already_compatible"),
        (1 / 2, "RA", 7 / 8, 3 / 4, "not_compatible"),
        (3 / 2, "IL", 5 / 8, 5 / 8, "no_resonance"),
    )
    rows = [_compare(*case) for case in cases]
    assert [item["peer_form"] for item in rows] == [771 / 2048, 7 / 16, 7 / 16, 7 / 16]
    record_property("crossing_histories", json.dumps(rows))


def test_receiver_order_and_ordinary_window(record_property):
    reversed_case = _compare(
        3 / 4, "RA", 13 / 16, 5 / 8, "newly_compatible", reverse=True
    )
    graph, source, peer = _prepare(3 / 4)
    window = execute_native_emission_window(
        graph,
        PAIR,
        duration=1,
        method="euler",
        n_jobs=1,
        selector_acceleration_source="emission_interior",
    )
    assert _check_window(window, source, peer, "RA", 3 / 4) == 323 / 1024
    assert observe_reception_compatibility(graph, peer, POLICY).selected_sources == (
        source,
    )
    assert _state(graph, peer).history == ("IL", "AL", "IL")
    assert renewal._forms(graph) == (323 / 1024, 7 / 16)
    assert tuple(graph.nodes[peer]["epi_time_history"])[-1] == (1, 7 / 16)

    competing, _, peer = _prepare(3 / 4)
    competing.graph["history"]["since_EN"] = {peer: 3}
    result = _run(competing)
    assert result.reason == "competing_native_action" and result.reception is None
    decisions = result.window.source_result.native_decisions
    assert tuple(row.applied_glyph for row in decisions) == ("RA", "EN")
    assert decisions[1].lag_reason == "en_lag" and decisions[1].since_en == 4
    assert competing.graph["history"]["since_EN"][peer] == 0
    assert _state(competing, peer).history == ("IL", "AL", "EN")
    assert renewal._forms(competing) == (323 / 1024, 771 / 2048)
    assert renewal._values(competing, ALIAS_DNFR) == (1 / 128, 1 / 16)
    assert competing.nodes[peer]["epi_time_history"] == ()
    record_property(
        "ordering_and_default",
        json.dumps(
            {
                "reversed": reversed_case,
                "ordinary_peer_history": _state(graph, peer).history,
                "native_peer_reception": _state(competing, peer).history,
            }
        ),
    )


def test_refused_reception_preserves_native_actions(record_property):
    graph, source, peer = _prepare(3 / 4)
    graph.graph["EPI_SATURATION_MAX"] = 7 / 16
    with pytest.raises(ValueError, match="EN precondition failed: EPI"):
        _run(graph)
    assert graph.graph["_t"] == 1
    assert renewal._forms(graph) == (323 / 1024, 7 / 16)
    assert renewal._values(graph, ALIAS_VF) == (3 / 2, 4)
    assert renewal._values(graph, ALIAS_DNFR) == (1 / 128, 1 / 32)
    assert _state(graph, source).history == ("IL", "AL", "RA")
    assert _state(graph, peer).history == ("IL", "AL", "IL")
    assert graph.graph["history"]["since_EN"][peer] == 1
    assert tuple(graph.nodes[peer]["epi_time_history"])[-1] == (1, 7 / 16)
    record_property(
        "refused_reception",
        json.dumps(
            {
                "forms": renewal._forms(graph),
                "peer_history": _state(graph, peer).history,
            }
        ),
    )


def test_unclosed_pair_rejects_before_emission():
    graph, source, peer = _prepare(3 / 4)
    graph.add_edge(peer, "extra", weight=1.0)
    with pytest.raises(ValueError):
        _run(graph)
    assert graph.graph["_t"] == 0
    assert _state(graph, source).history == _state(graph, peer).history == ("IL",)
