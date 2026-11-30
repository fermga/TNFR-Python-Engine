"""Test whether one lateral edge opens a fresh recipient action at fixed population."""

import json
import math
from dataclasses import asdict
from unittest.mock import patch

import pytest

from tests.operators.test_batch_arrival_recipient_action import _snapshot
from tests.operators.test_dissonance_arrival_selection import _prepare_offer
from tests.operators.test_order_dependent_receiver_action import INITIAL_PRESSURE
from tests.operators.test_selected_dissonance_dispatch_slot import GAIN, A, B, C
from tnfr.metrics.sense_index import get_Si_weights
from tnfr.operators import dissonance_selection


def _comparison_arm(closed, record_property):
    graph = _prepare_offer(0.75)
    graph.nodes[C]["delta_nfr"] = INITIAL_PRESSURE
    if not closed:
        graph.remove_edge(A, B)

    entry = _snapshot(graph)
    edges = tuple(graph.edges(data="weight"))
    neighbors = {n: tuple(graph[n]) for n in graph}
    weights = get_Si_weights(graph)
    factors = graph.graph["GLYPH_FACTORS"]
    decisions, reads = [], []
    result = None
    measure = dissonance_selection._measured_default_proposal

    def observe(live, node, **kwargs):
        reads.append((node, _snapshot(live)))
        return measure(live, node, **kwargs)

    try:
        with patch.object(dissonance_selection, "_measured_default_proposal", observe):
            result = dissonance_selection.execute_batch_arrival_decision(
                graph, decision_trace=decisions
            )
    finally:
        after = _snapshot(graph)
        record_property(
            "triangle" if closed else "path",
            json.dumps(
                dict(
                    edges=edges,
                    neighbors=neighbors,
                    weights=weights,
                    entry=entry,
                    decisions=[asdict(d) for d in decisions],
                    local_reads=reads,
                    result=None if result is None else asdict(result),
                    exit=after,
                )
            ),
        )
    assert tuple(graph) == (A, B, C)
    assert neighbors == {
        A: (B, C) if closed else (C,),
        B: (A, C) if closed else (C,),
        C: (B, A),
    }
    assert all(w == 1.0 for _, _, w in edges)
    assert tuple(graph.edges(data="weight")) == edges
    assert {n: tuple(graph[n]) for n in graph} == neighbors
    state = entry["state"]
    assert tuple(state[n]["capacity"] for n in graph) == (0.75, 6.0, 1.0)
    assert tuple(state[n]["pressure"] for n in graph) == (0.5, 0.0, INITIAL_PRESSURE)
    assert tuple(state[n]["phase"] for n in graph) == (0.0, 2 * math.pi / 3, 0.0)
    assert all(not row["inbox"] for row in state.values())

    if closed:
        ((recipient, cut),) = reads
        assert recipient == C
    else:
        assert reads == []
        cut = after
    assert entry["clock"] == cut["clock"] == after["clock"] == 1
    assert all(counts == dict.fromkeys(graph, 0) for counts in entry["waits"].values())
    assert all(counts == dict.fromkeys(graph, 1) for counts in cut["waits"].values())
    assert cut["waits"] == after["waits"]

    alpha, beta, gamma = weights
    coherence = {A: 2 / 3 if closed else 1.0, B: 1 / 3, C: 2 / 3}
    glyphs = {A: "OZ" if closed else "NAV", B: "IL", C: "RA"}
    nodes = cut["state"]
    assert tuple(d.node for d in decisions) == tuple(graph)
    for d in decisions:
        n = d.node
        before = state[n]
        sel = d.selection
        relative = abs(before["pressure"]) / 0.5
        predicted = (
            alpha * before["capacity"] / 6
            + beta * coherence[n]
            + gamma * (1 - relative)
        )
        si, dnfr, _ = sel.normalized_metrics
        assert dnfr == relative and si == pytest.approx(predicted, rel=0, abs=2**-50)
        assert sel.kind == "default" and d.selector_evaluated and d.lag_reason is None
        assert d.since_al == d.since_en == 1
        assert sel.base_candidate == d.requested_glyph == glyphs[n]
        assert d.grammar_decision.allowed and d.grammar_decision.outcome == "accepted"
        assert (
            d.post_gate_glyph == d.applied_glyph == glyphs[n] and d.status == "applied"
        )
        assert nodes[n]["step"] == before["step"] + 1
        assert nodes[n]["history"] == before["history"] + (glyphs[n],)
    source = decisions[0].selection
    thresholds = dict(source.thresholds)
    assert (thresholds["si_lo"], thresholds["si_hi"], thresholds["dnfr_hi"]) == (
        0.25,
        0.5,
        0.133,
    )
    assert (source.normalized_metrics[0] <= thresholds["si_lo"]) == closed

    mix = factors["RA_epi_diff"]
    assert nodes[C]["epi"] == (1 - mix) * state[C]["epi"] + mix * state[A]["epi"]
    assert nodes[C]["capacity"] == 1 + factors["RA_vf_amplification"]
    assert (
        nodes[B]["pressure"] == 0.0 and not nodes[A]["inbox"] and not nodes[B]["inbox"]
    )
    assert after["state"][A] == nodes[A] and after["state"][B] == nodes[B]
    if closed:
        (delivery,) = result.contributions
        magnitude = (GAIN / 2 - 0.5) * 0.75
        assert magnitude > 0.05 and (delivery.source, delivery.neighbor) == (A, C)
        assert delivery.magnitude == magnitude
        assert delivery.phase_weight == delivery.coupling_weight == 1.0
        assert nodes[C]["inbox"] == (delivery.event(),)
        assert nodes[A]["pressure"] == GAIN / 2 and nodes[A]["debt"] == 1
        assert nodes[C]["pressure"] == INITIAL_PRESSURE + magnitude
        selection = result.receiver_selection
        assert result.receiver == C and selection.kind == "default"
        assert (
            selection.base_candidate
            == result.receiver_proposal
            == result.receiver_applied
            == "NAV"
        )
        si, dnfr, _ = selection.normalized_metrics
        assert (
            dnfr == nodes[C]["pressure"] / nodes[A]["pressure"] > thresholds["dnfr_hi"]
        )
        assert si == pytest.approx(
            alpha * nodes[C]["capacity"] / 6 + beta * (2 / 3) + gamma * (1 - dnfr),
            rel=0,
            abs=2**-50,
        )
        assert thresholds["si_lo"] < si < thresholds["si_hi"]
        before_nav, after_nav = nodes[C], after["state"][C]
    else:
        assert result.contributions == () and result.receiver is None
        assert (
            result.receiver_selection
            is result.receiver_proposal
            is result.receiver_applied
            is None
        )
        assert not nodes[C]["inbox"] and nodes[C]["pressure"] == INITIAL_PRESSURE
        before_nav, after_nav = state[A], nodes[A]
    eta = factors["NAV_eta"]
    base = (1 - eta) * before_nav["pressure"] + eta * before_nav["capacity"]
    assert abs(after_nav["pressure"] - base) <= factors["NAV_jitter"]
    assert after_nav["pressure"] > before_nav["pressure"]
    assert after_nav == {
        **before_nav,
        "pressure": after_nav["pressure"],
        "history": before_nav["history"] + ("NAV",),
        "step": before_nav["step"] + 1,
    }
    return entry, weights, source.normalized_metrics[0]


def test_lateral_edge_controls_recipient_opportunity(record_property):
    triangle, weights, triangle_si = _comparison_arm(True, record_property)
    path, path_weights, path_si = _comparison_arm(False, record_property)
    assert triangle == path and weights == path_weights
    assert path_si - triangle_si == pytest.approx(weights[1] / 3, rel=0, abs=2**-50)
