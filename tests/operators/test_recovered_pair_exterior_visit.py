"""The exterior's first ordinary visit after either active pair contact."""

import json
from dataclasses import asdict
from math import isclose

from tests.operators import test_recovered_pair_contact as ports
from tests.operators import test_recovered_pair_outgoing_contact as outgoing
from tests.operators.test_emission_episode_admission import _form
from tests.operators.test_reciprocal_dissonance_renewal import PAIR
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_SI, ALIAS_THETA, ALIAS_VF
from tnfr.dynamics.selectors import apply_native_operator_batch
from tnfr.glyph_history import ensure_history
from tnfr.metrics.sense_index import compute_Si, get_Si_weights
from tnfr.operators.grammar_debt import read_grammar_state
from tnfr.operators.network_stage import _detached_stage_graph


def _node_state(graph, node):
    data = graph.nodes[node]
    return dict(
        epi=_form(graph, node),
        pressure=get_attr(data, ALIAS_DNFR, strict=True),
        capacity=get_attr(data, ALIAS_VF, strict=True),
        phase=get_attr(data, ALIAS_THETA, strict=True),
        grammar_step=read_grammar_state(data).operator_step,
        stored_si=next((float(data[key]) for key in ALIAS_SI if key in data), None),
    )


def _visit(source, roles, contact, fresh, record_property):
    graph = _detached_stage_graph(source)
    exterior = ports.EXTERNAL
    order = tuple(graph)
    assert order == (*PAIR, exterior)
    history = ensure_history(graph)
    before = {n: _node_state(graph, n) for n in order}
    receiver = before[exterior]
    assert receiver["grammar_step"] == 0 and receiver["stored_si"] is None
    assert receiver["epi"] == 3 / 8 and receiver["capacity"] == 0.5
    input_pressure = receiver["pressure"]
    receipts = tuple(dict(ev) for ev in graph.nodes[exterior]["_oz_propagation"])
    assert len(receipts) == 1 and receipts[0]["magnitude"] == input_pressure
    clock = graph.graph["_t"]
    row = dict(
        roles=roles,
        contact=contact,
        fresh_si=fresh,
        order=order,
        entry=before,
        entry_wait={
            k: dict(dict.get(history, k, {})) for k in ("since_AL", "since_EN")
        },
        receipt=receipts[0],
        clock=clock,
    )
    decisions = []
    try:
        if fresh:
            compute_Si(graph, inplace=True, n_jobs=1)
        apply_native_operator_batch(graph, history, decision_trace=decisions)
    finally:
        row.update(
            decisions=[asdict(choice) for choice in decisions],
            exit={n: _node_state(graph, n) for n in order},
            exit_clock=graph.graph["_t"],
        )
        record_property(f"visit_{roles[0]}_{contact}_{int(fresh)}", json.dumps(row))

    assert tuple(choice.node for choice in decisions) == order
    assert all(choice.status == "applied" for choice in decisions)
    received = decisions[-1]
    assert received.selector_evaluated and received.lag_reason is None
    assert received.selection.kind == "default"
    sense, normalized_pressure, _ = received.selection.normalized_metrics
    ratio = input_pressure / max(abs(v["pressure"]) for v in before.values())
    assert normalized_pressure == ratio
    cuts = dict(received.selection.thresholds)
    expected = "NAV" if fresh else "IL"
    if fresh:
        alpha, beta, gamma = get_Si_weights(graph)
        max_v = max(v["capacity"] for v in before.values())
        predicted = alpha * receiver["capacity"] / max_v + beta + gamma * (1 - ratio)
        assert isclose(sense, predicted, rel_tol=0.0, abs_tol=2**-50)
        assert cuts["si_lo"] < sense < cuts["si_hi"] and ratio > cuts["dnfr_hi"]
    else:
        assert sense == cuts["si_hi"] == 0.5
    assert received.selection.base_candidate == received.requested_glyph == expected
    assert (
        received.grammar_decision.allowed
        and received.grammar_decision.outcome == "accepted"
    )
    assert received.post_gate_glyph == received.applied_glyph == expected
    assert tuple(graph.nodes[exterior]["_oz_propagation"]) == receipts
    after = row["exit"][exterior]
    assert after["grammar_step"] == 1 and graph.graph["_t"] == clock
    assert all(after[k] == receiver[k] for k in ("epi", "capacity", "phase"))
    final_pressure = after["pressure"]
    factors = graph.graph["GLYPH_FACTORS"]
    if fresh:
        eta = factors["NAV_eta"]
        center = (1 - eta) * input_pressure + eta * receiver["capacity"]
        assert abs(final_pressure - center) <= factors["NAV_jitter"]
    else:
        assert final_pressure == input_pressure * factors["IL_dnfr_factor"]
    return received.applied_glyph, input_pressure, final_pressure


def test_two_active_contacts_at_the_next_exterior_visit(record_property):
    orientations = []
    for mirror in (False, True):
        recovered, roles = ports._recovered_pair(mirror)
        readings = {False: [], True: []}
        for contact in roles:
            source = outgoing._outgoing_graph(
                recovered, roles, contact, True, record_property
            )
            for fresh, rows in readings.items():
                rows.append(_visit(source, roles, contact, fresh, record_property))
        for low_high in readings.values():
            (low_glyph, low_in, low_out), (high_glyph, high_in, high_out) = low_high
            assert low_glyph == high_glyph and low_out < high_out
            assert isclose(
                high_out - low_out, (high_in - low_in) / 2, rel_tol=0, abs_tol=2**-52
            )
        orientations.append(readings)
    assert orientations[0] == orientations[1]
