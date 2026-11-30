"""Does the strength of two real OZ receipts change C's next native action?"""

import json
from contextlib import nullcontext
from dataclasses import asdict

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
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_SI
from tnfr.dynamics import selectors
from tnfr.errors import TNFRValueError
from tnfr.metrics.sense_index import compute_Si, get_Si_weights
from tnfr.operators import Dissonance
from tnfr.operators.network_stage import TWO_PHASE_JACOBI, execute_dissonance_stage
from tnfr.operators.preconditions import OperatorPreconditionError
from tnfr.utils.cache import cached_node_list

INITIAL_PRESSURE = 5 / 512
RECEIVER_FIRST = (C, B, A)


def _offer_receiver_first(graph):
    # The native batch reads tuple(graph). Reordering only the outer node
    # dictionary gives both live successors the same supplied opportunity.
    # Removing and re-adding nodes through Graph would remove their edges.
    before = _state(graph)
    history = graph.graph["history"]
    waits = _waits(graph)
    clock = graph.graph["_t"]
    neighbors = {n: tuple(graph[n].items()) for n in graph}
    stores = {n: graph.nodes[n] for n in graph}
    for n in RECEIVER_FIRST:
        graph._node[n] = graph._node.pop(n)
    assert tuple(graph) == cached_node_list(graph) == RECEIVER_FIRST
    assert all(graph.nodes[n] is stores[n] for n in graph)
    assert {n: tuple(graph[n].items()) for n in graph} == neighbors
    assert graph.graph["history"] is history and _waits(graph) == waits
    assert _state(graph) == before and graph.graph["_t"] == clock


def _visit(graph, mode, visit, monkeypatch, record_property, label):
    entry = _state(graph)
    order = tuple(graph)
    compute_Si(graph, inplace=True, n_jobs=1)
    senses = {n: get_attr(graph.nodes[n], ALIAS_SI, strict=True) for n in graph}
    decisions, slots = [], []
    direct = selectors.apply_glyph

    def dispatch(live, node, glyph, *, window):
        slot = dict(node=node, glyph=glyph, entry=_state(live))
        slots.append(slot)
        try:
            if glyph != "OZ":
                return direct(live, node, glyph, window=window)
            stage = execute_dissonance_stage(
                live,
                Dissonance(),
                (node,),
                window=window,
                validate_preconditions=True,
                require_exact_operator=True,
                capture_contributions=True,
                propagate_to_network=True,
                propagation_mode=mode,
            )
            slot["stage"] = asdict(stage)
        finally:
            slot["exit"] = _state(live)

    expected = (
        pytest.raises((OperatorPreconditionError, TNFRValueError), match="overload")
        if visit == 2
        else nullcontext()
    )
    try:
        with monkeypatch.context() as patch, expected:
            patch.setattr(selectors, "apply_glyph", dispatch)
            selectors.apply_native_operator_batch(
                graph, graph.graph["history"], decision_trace=decisions
            )
    finally:
        after = _state(graph)
        waits = _waits(graph)
        record_property(
            label,
            json.dumps(
                dict(
                    order=order,
                    entry=entry,
                    senses=senses,
                    slots=slots,
                    decisions=[asdict(d) for d in decisions],
                    exit=after,
                    waits=waits,
                    clock=graph.graph["_t"],
                )
            ),
        )
    assert graph.graph["_t"] == 1
    assert tuple(s["node"] for s in slots) == tuple(d.node for d in decisions) == order
    assert all(values == dict.fromkeys(order, visit) for values in waits.values())
    maximum = max(abs(row["pressure"]) for row in entry.values())
    assert maximum == entry[A]["pressure"]
    relative = entry[C]["pressure"] / maximum
    alpha, beta, gamma = get_Si_weights(graph)
    assert senses[C] == pytest.approx(
        alpha * (entry[C]["capacity"] / entry[B]["capacity"])
        + beta * (2 / 3)
        + gamma * (1 - relative),
        rel=0,
        abs=2**-50,
    )
    for d in decisions:
        assert d.selector_evaluated and d.selection.kind == "default"
        assert d.lag_reason is None and d.since_al == d.since_en == visit
        assert d.selection.base_candidate == d.requested_glyph == d.post_gate_glyph
        assert d.grammar_decision.allowed and d.grammar_decision.outcome == "accepted"
        if visit == 2 and d.node == A:
            assert d.status == "failed" and d.failure_stage == "dispatch"
            assert d.applied_glyph is None and "overload" in d.failure_message
        else:
            assert d.status == "applied" and d.applied_glyph == d.requested_glyph
    by_node = {d.node: d for d in decisions}
    metrics = by_node[C].selection
    assert metrics.normalized_metrics[:2] == (senses[C], relative)
    thresholds = dict(metrics.thresholds)
    assert thresholds["si_lo"] < senses[C] < thresholds["si_hi"]
    assert thresholds["dnfr_hi"] == 0.133
    assert by_node[A].requested_glyph == "OZ" and by_node[B].applied_glyph == "IL"
    return entry, after, by_node, {s["node"]: s for s in slots}


def _trajectory(mode, order, monkeypatch, record_property):
    graph = _ordered_triangle(order)
    graph.nodes[C]["delta_nfr"] = INITIAL_PRESSURE
    factors = graph.graph["GLYPH_FACTORS"]
    label = f"{mode}_{order[0]}_first"
    initial, successor, first, slots = _visit(
        graph, mode, 1, monkeypatch, record_property, f"{label}_visit1"
    )
    assert first[C].applied_glyph == "RA"
    scale = 1 + factors["RA_vf_amplification"]
    at_source = slots[A]["entry"][C]
    assert at_source["capacity"] == (1.0 if order[0] == A else scale)
    increment = (GAIN - 1) / 2
    magnitude = increment
    if mode == "frequency_weighted":
        magnitude *= 0.5 / at_source["capacity"]
    assert magnitude > 0.05
    event = dict(
        from_node=A, magnitude=magnitude, phase_weight=1.0, coupling_weight=1.0
    )
    stage = slots[A]["stage"]
    assert (stage["schedule"], stage["glyph"], stage["nodes_processed"]) == (
        TWO_PHASE_JACOBI,
        "OZ",
        1,
    )
    (delivery,) = stage["dissonance_contributions"]
    assert (delivery["source"], delivery["neighbor"], delivery["magnitude"]) == (
        A,
        C,
        magnitude,
    )
    assert slots[A]["exit"][C] == {
        **at_source,
        "pressure": INITIAL_PRESSURE + magnitude,
        "inbox": (event,),
    }
    assert successor[A]["pressure"] == GAIN / 2 and successor[A]["debt"] == 1
    assert not successor[A]["inbox"] and not successor[B]["inbox"]
    assert successor[C]["inbox"] == (event,)
    assert successor[C]["pressure"] == INITIAL_PRESSURE + magnitude
    assert successor[C]["capacity"] == scale

    _offer_receiver_first(graph)
    entry, after, second, slots = _visit(
        graph, mode, 2, monkeypatch, record_property, f"{label}_visit2"
    )
    assert entry == successor == slots[C]["entry"]
    receiver = second[C]
    predicted = "RA" if mode == "frequency_weighted" and order[0] == C else "NAV"
    assert (receiver.selection.normalized_metrics[1] > 0.133) == (predicted == "NAV")
    assert receiver.applied_glyph == slots[C]["glyph"] == predicted
    old, new = entry[C], slots[C]["exit"][C]
    expected = {
        **old,
        "history": old["history"] + (predicted,),
        "step": old["step"] + 1,
    }
    if predicted == "RA":
        mix = factors["RA_epi_diff"]
        expected.update(
            epi=(1 - mix) * old["epi"] + mix * entry[A]["epi"],
            capacity=old["capacity"] * scale,
        )
        assert expected["epi"] < old["epi"] and expected["capacity"] > old["capacity"]
    else:
        eta = factors["NAV_eta"]
        base = (1 - eta) * old["pressure"] + eta * old["capacity"]
        assert abs(new["pressure"] - base) <= factors["NAV_jitter"]
        assert new["pressure"] > old["pressure"]
        expected.update(pressure=new["pressure"])
    assert new == expected == after[C]
    assert entry[A] == after[A] and "stage" not in slots[A]
    assert slots[A]["entry"] == slots[A]["exit"] == after
    assert after[B]["history"] == entry[B]["history"] + ("IL",)
    return initial, successor, after


def test_received_strength_changes_action_at_equal_opportunity(
    monkeypatch, record_property
):
    ordered = (A, B, C)
    runs = {
        (mode, order): _trajectory(mode, order, monkeypatch, record_property)
        for mode in ("frequency_weighted", "phase_weighted")
        for order in (ordered, RECEIVER_FIRST)
    }
    initial, larger, _ = runs["frequency_weighted", ordered]
    _, smaller, _ = runs["frequency_weighted", RECEIVER_FIRST]
    assert all(states[0] == initial for states in runs.values())
    assert larger[A] == smaller[A] and larger[B] == smaller[B]
    assert larger[C]["pressure"] > smaller[C]["pressure"]
    assert {
        **larger[C],
        "pressure": smaller[C]["pressure"],
        "inbox": smaller[C]["inbox"],
    } == smaller[C]
    assert runs["phase_weighted", ordered] == runs["phase_weighted", RECEIVER_FIRST]
