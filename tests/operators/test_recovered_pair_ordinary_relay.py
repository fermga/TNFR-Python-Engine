"""Two ordinary all-node visits after the recovered pair's shared Coherence."""

import json
from dataclasses import asdict
from math import isclose

from tests.operators import test_recovered_pair_contact as ports
from tests.operators import test_recovered_pair_partner_relay as relay
from tests.operators.test_reciprocal_dissonance_renewal import PAIR
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_SI
from tnfr.dynamics.selectors import apply_native_operator_batch
from tnfr.glyph_history import ensure_history
from tnfr.metrics.sense_index import compute_Si, get_Si_weights


def _visit(graph, history, number, sender, roles, record_property):
    order = (*PAIR, ports.EXTERNAL)
    assert tuple(graph) == order
    before = relay._read_nodes(graph)
    clock = graph.graph["_t"]
    weights = get_Si_weights(graph)
    decisions = []
    row = dict(
        visit=number,
        roles_low_high=roles,
        sender=sender,
        clock=clock,
        order=order,
        entry=before,
        weights=weights,
    )
    try:
        compute_Si(graph, inplace=True, n_jobs=1)
        fresh = {
            node: get_attr(graph.nodes[node], ALIAS_SI, strict=True) for node in order
        }
        row["fresh_si"] = fresh
        apply_native_operator_batch(graph, history, decision_trace=decisions)
    finally:
        after = relay._read_nodes(graph)
        # Each source has exactly one dispatch slot per visit. Recipients'
        # existing inboxes also contain messages from the shared preparation.
        receipts = []
        for node in order:
            start = len(before[node]["inbox"])
            for event in after[node]["inbox"][start:]:
                receipts.append((number, order.index(event["from_node"]), node, event))
        receipts.sort(key=lambda receipt: receipt[:2])
        row.update(
            exit_clock=graph.graph["_t"],
            decisions=[asdict(d) for d in decisions],
            exit=after,
            new_receipts=receipts,
        )
        record_property(f"ordinary_{roles[0]}_{sender}_{number}", json.dumps(row))

    assert row["exit_clock"] == clock
    assert tuple(d.node for d in decisions) == order
    max_pressure = max(abs(v["pressure"]) for v in before.values())
    max_capacity = max(v["capacity"] for v in before.values())
    assert max_capacity == 2.0
    if number == 1:
        assert before[roles[1]]["pressure"] == max_pressure
    else:
        assert before[ports.EXTERNAL]["pressure"] == max_pressure
    alpha, beta, gamma = weights
    factors = graph.graph["GLYPH_FACTORS"]
    for index, d in enumerate(decisions):
        node = d.node
        old, new = before[node], after[node]
        assert old["phase"] == 0
        assert new["inbox"][: len(old["inbox"])] == old["inbox"]
        assert d.index == index and d.status == "applied"
        assert d.selector_evaluated and d.lag_reason is None
        assert (d.since_al, d.since_en) == (number, number)
        assert (d.al_max, d.en_max) == (5, 3)
        assert d.since_al <= d.al_max and d.since_en <= d.en_max
        assert d.selection.kind == "default"
        sense, pressure_ratio, _ = d.selection.normalized_metrics
        assert (
            sense == fresh[node]
            and pressure_ratio == abs(old["pressure"]) / max_pressure
        )
        prediction = (
            alpha * old["capacity"] / max_capacity + beta + gamma * (1 - pressure_ratio)
        )
        assert isclose(sense, prediction, rel_tol=0.0, abs_tol=2**-50)
        cuts = dict(d.selection.thresholds)
        if node == ports.EXTERNAL:
            expected = "NAV"
            assert (
                cuts["si_lo"] < sense < cuts["si_hi"]
                and pressure_ratio > cuts["dnfr_hi"]
            )
            eta = factors["NAV_eta"]
            center = (1 - eta) * old["pressure"] + eta * old["capacity"]
            assert abs(new["pressure"] - center) <= factors["NAV_jitter"]
        else:
            expected = "IL"
            assert sense >= cuts["si_hi"]
            assert new["pressure"] == factors["IL_dnfr_factor"] * old["pressure"]
        assert d.selection.base_candidate == d.requested_glyph == expected
        assert d.grammar_decision.allowed and d.grammar_decision.outcome == "accepted"
        assert d.post_gate_glyph == d.applied_glyph == expected
        assert new["history"][-1] == expected and new["step"] == old["step"] + 1
        assert all(new[k] == old[k] for k in ("epi", "capacity", "phase"))
    return receipts


def test_two_ordinary_visits_for_the_recovered_pair(record_property):
    for mirror in (False, True):
        recovered, roles = ports._recovered_pair(mirror)
        for sender, partner in zip(roles, roles[::-1], strict=True):
            graph = relay._common_state(recovered, roles, sender, record_property)
            history = ensure_history(graph)
            initial = relay._read_nodes(graph)[ports.EXTERNAL]
            (first,) = initial["inbox"]
            assert (
                first["from_node"] == sender
                and first["magnitude"] == initial["pressure"]
            )
            receipts = []
            for number in (1, 2):
                receipts.extend(
                    _visit(graph, history, number, sender, roles, record_property)
                )
            internal = [
                (v, i)
                for v, i, n, e in receipts
                if n == sender and e["from_node"] == partner
            ]
            external = [
                (v, i)
                for v, i, n, e in receipts
                if n == ports.EXTERNAL and e["from_node"] == sender
            ]
            ordered_relay = any(
                first_slot < second_slot
                for first_slot in internal
                for second_slot in external
            )
            record_property(
                f"verdict_{roles[0]}_{sender}",
                json.dumps(
                    dict(
                        internal=internal,
                        exterior=external,
                        ordered_relay=ordered_relay,
                    )
                ),
            )
            assert not receipts and not ordered_relay
