"""Compare native visit orders when a selected OZ meets a neighbor's RA."""

import json
from dataclasses import asdict

import networkx as nx

from tests.operators import test_dissonance_arrival_selection as triangle
from tests.operators.test_recovered_pair_partner_relay import _read_nodes
from tests.operators.test_selected_dissonance_dispatch_slot import GAIN, A, B, C, _waits
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_EPI_KIND
from tnfr.dynamics import selectors
from tnfr.metrics.sense_index import compute_Si
from tnfr.operators import Dissonance
from tnfr.operators.network_stage import TWO_PHASE_JACOBI, execute_dissonance_stage
from tnfr.utils.cache import GRAPH_RUNTIME_CACHE_KEYS


def _state(graph):
    rows = _read_nodes(graph)
    for node, row in rows.items():
        row["kind"] = get_attr(graph.nodes[node], ALIAS_EPI_KIND, strict=True, conv=str)
    return rows


def _ordered_triangle(order):
    prepared = triangle._prepare_offer(0.5)
    graph = nx.Graph()
    # Each arm owns its fresh preparation. Reuse its persistent settings and
    # node data, allowing the new graph to build its own iteration caches.
    graph.graph.update(
        (key, value)
        for key, value in prepared.graph.items()
        if key not in GRAPH_RUNTIME_CACHE_KEYS
    )
    graph.add_nodes_from((n, prepared.nodes[n]) for n in order)
    for left, right in ((A, B), (B, C), (A, C)):
        graph.add_edge(left, right, **prepared[left][right])
    assert tuple(graph) == order
    assert graph.number_of_edges() == prepared.number_of_edges() == 3
    assert all(
        list(graph[n].items()) == list(prepared[n].items()) for n in triangle.NODES
    )
    assert _state(graph) == _state(prepared)
    return graph


def _visit(mode, order, monkeypatch, record_property):
    graph = _ordered_triangle(order)
    entry = _state(graph)
    history = graph.graph["history"]
    compute_Si(graph, inplace=True, n_jobs=1)
    decisions, slots = [], []
    ordinary = selectors.apply_glyph

    def dispatch(live, node, glyph, *, window):
        slot = dict(node=node, glyph=glyph, entry=_state(live))
        slots.append(slot)
        try:
            if glyph != "OZ":
                return ordinary(live, node, glyph, window=window)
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

    try:
        with monkeypatch.context() as patch:
            patch.setattr(selectors, "apply_glyph", dispatch)
            selectors.apply_native_operator_batch(
                graph, history, decision_trace=decisions
            )
    finally:
        after = _state(graph)
        waits = _waits(graph)
        record_property(
            f"{mode}_{order[0]}_first",
            json.dumps(
                dict(
                    mode=mode,
                    order=order,
                    entry=entry,
                    exit=after,
                    slots=slots,
                    decisions=[asdict(d) for d in decisions],
                    waits=waits,
                    clock=graph.graph["_t"],
                )
            ),
        )

    assert graph.graph["_t"] == 1
    assert all(counts == dict.fromkeys(order, 1) for counts in waits.values())
    assert tuple(d.node for d in decisions) == tuple(s["node"] for s in slots) == order
    glyphs = {A: "OZ", B: "IL", C: "RA"}
    for d in decisions:
        expected = glyphs[d.node]
        assert d.selector_evaluated and d.lag_reason is None
        assert d.selection.base_candidate == d.requested_glyph == expected
        assert d.grammar_decision.allowed and d.grammar_decision.outcome == "accepted"
        assert (
            d.post_gate_glyph == d.applied_glyph == expected and d.status == "applied"
        )
        assert (d.since_al, d.since_en) == (1, 1)

    source = slots[order.index(A)]
    receiver = slots[order.index(C)]
    stage = source["stage"]
    assert (stage["schedule"], stage["glyph"], stage["nodes_processed"]) == (
        TWO_PHASE_JACOBI,
        "OZ",
        1,
    )
    factors = graph.graph["GLYPH_FACTORS"]
    capacity = 1 + factors["RA_vf_amplification"]
    capacity_at_oz = 1.0 if order[0] == A else capacity
    assert source["entry"][C]["capacity"] == capacity_at_oz
    assert source["entry"][C]["pressure"] == 1 / 32
    assert source["entry"][A]["phase"] == source["entry"][C]["phase"] == 0.0
    assert source["entry"][A]["pressure"] == source["entry"][A]["capacity"] == 0.5
    frequency_weight = 0.5 / capacity_at_oz if mode == "frequency_weighted" else 1.0
    magnitude = (GAIN * 0.5 - 0.5) * frequency_weight
    assert magnitude > 0.05
    event = dict(
        from_node=A, magnitude=magnitude, phase_weight=1.0, coupling_weight=1.0
    )
    assert len(stage["dissonance_contributions"]) == 1
    contribution = stage["dissonance_contributions"][0]
    assert (
        contribution["source"],
        contribution["neighbor"],
        contribution["magnitude"],
    ) == (
        A,
        C,
        magnitude,
    )
    assert source["exit"][C] == {
        **source["entry"][C],
        "inbox": (event,),
        "pressure": 1 / 32 + magnitude,
    }
    assert source["exit"][B] == source["entry"][B]
    assert (
        receiver["entry"][C]["inbox"]
        == receiver["exit"][C]["inbox"]
        == ((event,) if order[0] == A else ())
    )
    mix = factors["RA_epi_diff"]
    terminal = {
        n: {
            **entry[n],
            "history": entry[n]["history"] + (glyphs[n],),
            "step": entry[n]["step"] + 1,
        }
        for n in order
    }
    terminal[A].update(pressure=GAIN / 2, debt=1)
    terminal[C].update(
        epi=(1 - mix) * (11 / 32) + mix / 4,
        capacity=capacity,
        pressure=1 / 32 + magnitude,
        inbox=(event,),
    )
    assert after == terminal
    return entry, {d.node: d.selection.normalized_metrics for d in decisions}, after


def test_dissonance_delivery_after_neighbor_resonance(monkeypatch, record_property):
    standard, reverse = triangle.NODES, triangle.NODES[::-1]
    runs = {}
    for mode in ("frequency_weighted", "phase_weighted"):
        for order in (standard, reverse):
            runs[mode, order] = _visit(mode, order, monkeypatch, record_property)
    inputs = runs["frequency_weighted", standard][:2]
    assert all(run[:2] == inputs for run in runs.values())
    assert runs["phase_weighted", standard][2] == runs["phase_weighted", reverse][2]
    assert [result[2][C]["inbox"][0]["magnitude"] for result in runs.values()] == [
        0.07957747154594769,
        0.07653234624319159,
        0.15915494309189537,
        0.15915494309189537,
    ]
    first = runs["frequency_weighted", standard][2]
    last = runs["frequency_weighted", reverse][2]
    assert first[A] == last[A] and first[B] == last[B]
    assert last[C]["pressure"] < first[C]["pressure"]
    assert {
        **first[C],
        "pressure": last[C]["pressure"],
        "inbox": last[C]["inbox"],
    } == last[C]
