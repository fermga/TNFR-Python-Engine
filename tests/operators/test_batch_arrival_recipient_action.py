"""Compare one freshly delivered signal with an indistinguishable stored receipt."""

import json
from copy import deepcopy
from dataclasses import asdict
from unittest.mock import patch

import pytest

from tests.operators.test_dissonance_resonance_dispatch_order import (
    GAIN,
    A,
    B,
    C,
    _ordered_triangle,
    _state,
    _waits,
)
from tests.operators.test_order_dependent_receiver_action import INITIAL_PRESSURE
from tnfr.metrics.sense_index import get_Si_weights
from tnfr.operators import dissonance_selection


def _snapshot(graph):
    return dict(
        state=deepcopy(_state(graph)), waits=_waits(graph), clock=graph.graph["_t"]
    )


def _run(record_property, label, order, peer_pressure, spent=None):
    graph = _ordered_triangle(order)
    graph.nodes[B]["delta_nfr"] = peer_pressure
    graph.nodes[C]["delta_nfr"] = INITIAL_PRESSURE
    factors = graph.graph["GLYPH_FACTORS"]
    scale = 1 + factors["RA_vf_amplification"]
    magnitude = ((GAIN - 1) / 2) * (0.5 / (1.0 if order[0] == A else scale))
    fresh = spent is None
    if not fresh:
        assert spent["magnitude"] == magnitude
        graph.nodes[C]["delta_nfr"] += magnitude
        graph.nodes[C]["_oz_propagation"] = [deepcopy(spent)]

    entry = _snapshot(graph)
    decisions, reads = [], []
    result = None
    reread = None
    measure = dissonance_selection._measured_default_proposal

    def observe(live, node, **kwargs):
        reads.append((node, _snapshot(live)))
        return measure(live, node, **kwargs)

    try:
        # The fresh local read begins after the genuine batch has completed.
        with patch.object(dissonance_selection, "_measured_default_proposal", observe):
            result = dissonance_selection.execute_batch_arrival_decision(
                graph, propagate_to_network=fresh, decision_trace=decisions
            )
        after = _snapshot(graph)
        # Re-read the already consumed observation and the stored inbox on this same graph.
        record = asdict(result)
        event = deepcopy(graph.nodes[C]["_oz_propagation"][0])
        reread = asdict(result)
        assert record == reread and _snapshot(graph) == after
    finally:
        record_property(
            label,
            json.dumps(
                dict(
                    order=order,
                    fresh=fresh,
                    entry=entry,
                    local_reads=reads,
                    decisions=[asdict(d) for d in decisions],
                    result=None if result is None else asdict(result),
                    reread=reread,
                    exit=_snapshot(graph),
                )
            ),
        )

    if fresh:
        ((measured_node, cut),) = reads
        assert measured_node == C
    else:
        assert not reads
        cut = after
    assert cut["clock"] == after["clock"] == entry["clock"] == 1
    assert all(counts == dict.fromkeys(order, 0) for counts in entry["waits"].values())
    assert all(counts == dict.fromkeys(order, 1) for counts in cut["waits"].values())
    assert cut["waits"] == after["waits"]
    assert tuple(d.node for d in decisions) == order
    assert len(entry["state"][C]["inbox"]) == (0 if fresh else 1)
    maximum = max(abs(row["pressure"]) for row in entry["state"].values())
    for decision in decisions:
        glyph = {A: "OZ", B: "IL", C: "RA"}[decision.node]
        assert decision.selector_evaluated and decision.lag_reason is None
        assert (decision.since_al, decision.since_en) == (1, 1)
        assert decision.requested_glyph == decision.applied_glyph == glyph
        assert decision.grammar_decision.allowed and decision.status == "applied"
        old = entry["state"][decision.node]
        new = cut["state"][decision.node]
        assert (
            decision.selection.normalized_metrics[1] == abs(old["pressure"]) / maximum
        )
        assert new["step"] == old["step"] + 1
        assert new["history"] == old["history"] + (glyph,)

    assert event == dict(
        from_node=A, magnitude=magnitude, phase_weight=1.0, coupling_weight=1.0
    )
    nodes, final = cut["state"], after["state"]
    assert nodes[C]["inbox"] == final[C]["inbox"] == (event,)
    assert nodes[C]["pressure"] == INITIAL_PRESSURE + magnitude
    assert nodes[C]["capacity"] == scale
    assert nodes[A]["pressure"] == GAIN / 2 and nodes[A]["debt"] == 1
    assert nodes[B]["pressure"] == peer_pressure / 2
    assert not nodes[A]["inbox"] and not nodes[B]["inbox"]
    assert final[A] == nodes[A] and final[B] == nodes[B]
    if not fresh:
        assert result.contributions == ()
        assert result.receiver is result.receiver_selection is None
        assert result.receiver_proposal is result.receiver_applied is None
        assert after == cut
        return cut, after, event

    (delivery,) = result.contributions
    assert (delivery.source, delivery.neighbor, delivery.event()) == (A, C, event)
    assert result.receiver == delivery.neighbor
    glyph = "NAV" if order[0] == A else "RA"
    assert result.receiver_proposal == result.receiver_applied == glyph
    selection = result.receiver_selection
    assert selection.kind == "default" and selection.base_candidate == glyph
    si, relative, _ = selection.normalized_metrics
    assert relative == nodes[C]["pressure"] / nodes[A]["pressure"]
    alpha, beta, gamma = get_Si_weights(graph)
    assert si == pytest.approx(
        alpha * scale / nodes[B]["capacity"] + beta * (2 / 3) + gamma * (1 - relative),
        rel=0,
        abs=2**-50,
    )
    thresholds = dict(selection.thresholds)
    assert thresholds["si_lo"] < si < thresholds["si_hi"]
    assert thresholds["dnfr_hi"] == 0.133
    assert (relative > thresholds["dnfr_hi"]) == (glyph == "NAV")
    old, new = nodes[C], final[C]
    expected = {**old, "step": old["step"] + 1, "history": old["history"] + (glyph,)}
    if glyph == "NAV":
        eta = factors["NAV_eta"]
        base = (1 - eta) * old["pressure"] + eta * old["capacity"]
        assert abs(new["pressure"] - base) <= factors["NAV_jitter"]
        assert new["pressure"] > old["pressure"]
        expected.update(pressure=new["pressure"])
    else:
        mix = factors["RA_epi_diff"]
        expected.update(
            epi=(1 - mix) * old["epi"] + mix * nodes[A]["epi"], capacity=scale * scale
        )
        assert expected["epi"] < old["epi"] and expected["capacity"] > old["capacity"]
    assert new == expected
    return cut, after, event


def test_batch_delivery_opens_one_recipient_action(record_property):
    for order in ((A, B, C), (C, B, A)):
        label = f"{order[0]}_first"
        _, _, spent = _run(record_property, f"{label}_primary", order, 0.0)
        delivered, acted, _ = _run(record_property, f"{label}_fresh", order, 0.75)
        held, silent, _ = _run(record_property, f"{label}_spent", order, 0.75, spent)
        # Equal pressure, EPI, phase, capacity, words, inbox, waits and clock.
        assert delivered == held == silent
        assert acted["state"][C] != silent["state"][C]
