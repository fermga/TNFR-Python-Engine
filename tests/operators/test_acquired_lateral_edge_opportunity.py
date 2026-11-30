"""Can an ordinary Coupling create the lateral edge that opens a receiver action?"""

import json
import math
from dataclasses import asdict
from unittest.mock import patch

import pytest

from tests.operators.test_batch_arrival_recipient_action import _snapshot
from tests.operators.test_dissonance_arrival_selection import _prepare_offer
from tests.operators.test_order_dependent_receiver_action import INITIAL_PRESSURE
from tests.operators.test_selected_dissonance_dispatch_slot import GAIN, A, B, C
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_SI
from tnfr.metrics.sense_index import compute_Si, get_Si_weights
from tnfr.operators import Coupling, dissonance_selection
from tnfr.operators.network_stage import TWO_PHASE_JACOBI, execute_coupling_stage


def _arm(label, peer_form, allow_links, record_property):
    graph = _prepare_offer(17 / 32)
    graph.remove_edge(A, B)
    graph.nodes[B].update(EPI=peer_form, theta=math.pi / 12)
    graph.nodes[C]["delta_nfr"] = INITIAL_PRESSURE
    graph.graph.update(
        UM_SYNC_VF=True,
        UM_BIDIRECTIONAL=True,
        UM_STABILIZE_DNFR=True,
        UM_FUNCTIONAL_LINKS=allow_links,
    )
    assert tuple(graph) == (A, B, C)
    assert graph.graph.get("_node_sample") is None
    assert graph.graph.get("UM_CANDIDATE_COUNT", 0) == 0
    alpha, beta, gamma = get_Si_weights(graph)
    factors = graph.graph["GLYPH_FACTORS"]
    threshold = graph.graph["UM_COMPAT_THRESHOLD"]
    decisions, reads = [], []
    entry = _snapshot(graph)
    record = dict(
        entry=entry, path=tuple(graph.edges(data="weight")), allow_links=allow_links
    )
    measure = dissonance_selection._measured_default_proposal

    def observe(live, node, **kwargs):
        reads.append((node, _snapshot(live)))
        return measure(live, node, **kwargs)

    result = None
    try:
        compute_Si(graph, inplace=True, n_jobs=1)
        senses = {
            node: get_attr(graph.nodes[node], ALIAS_SI, strict=True) for node in graph
        }
        # Ideal score for the only nonneighbor, using the measured pre-UM Si.
        epi_similarity = 1 - abs(1 / 4 - peer_form) / (1 / 4 + peer_form + 1e-9)
        affinity = (
            0.5 * (11 / 12)
            + 0.25 * epi_similarity
            + 0.25 * (1 - abs(senses[A] - senses[B]))
        )
        record.update(
            initial_si=senses, predicted_affinity=affinity, threshold=threshold
        )
        stage = execute_coupling_stage(
            graph, Coupling(), (A,), validate_preconditions=True
        )
        post = _snapshot(graph)
        edges = tuple(graph.edges(data="weight"))
        record.update(um=asdict(stage), post_um=post, post_um_edges=edges)
        # The control removes only link proposals during the supplied UM.
        graph.graph["UM_FUNCTIONAL_LINKS"] = True
        linked = allow_links and peer_form == 1 / 4
        assert (stage.schedule, stage.glyph, stage.nodes_processed) == (
            TWO_PHASE_JACOBI,
            "UM",
            1,
        )
        assert graph.has_edge(A, B) == linked
        assert tuple(graph[C]) == (B, A)
        assert graph[A][C]["weight"] == graph[B][C]["weight"] == 1.0
        assert graph.number_of_edges() == 2 + int(linked)
        assert senses[A] == pytest.approx(
            alpha * (17 / 32) / 6 + beta, rel=0, abs=2**-50
        )
        assert senses[B] == pytest.approx(
            alpha + beta * (11 / 12) + gamma, rel=0, abs=2**-50
        )
        assert threshold == pytest.approx(math.pi / (math.pi + 1), rel=0, abs=2**-50)
        assert (affinity >= threshold) == (peer_form == 1 / 4)
        if linked:
            assert graph[A][B]["weight"] == pytest.approx(affinity, rel=0, abs=2**-50)

        sync, relief = factors["UM_vf_sync"], factors["UM_dnfr_reduction"]
        assert sync == 1 / (4 * math.pi) and relief == 1 / (2 * math.pi)
        vf = 17 / 32 + sync * (1 - 17 / 32)
        pressure = 0.5 * (1 - relief)
        initial, prepared = entry["state"], post["state"]
        assert prepared[A] == {
            **initial[A],
            "capacity": vf,
            "pressure": pressure,
            "history": initial[A]["history"] + ("UM",),
            "step": initial[A]["step"] + 1,
        }
        assert prepared[B] == initial[B] and prepared[C] == initial[C]
        assert entry["clock"] == post["clock"] == 1 and entry["waits"] == post["waits"]
        with patch.object(dissonance_selection, "_measured_default_proposal", observe):
            result = dissonance_selection.execute_batch_arrival_decision(
                graph, decision_trace=decisions
            )
    finally:
        after = _snapshot(graph)
        record.update(
            final=after,
            final_edges=tuple(graph.edges(data="weight")),
            local_reads=reads,
            decisions=[asdict(d) for d in decisions],
            result=None if result is None else asdict(result),
        )
        record_property(label, json.dumps(record))

    assert tuple(graph.edges(data="weight")) == edges
    if linked:
        ((node, cut),) = reads
        assert node == C
    else:
        assert not reads
        cut = after
    assert cut["clock"] == after["clock"] == 1
    assert all(h == dict.fromkeys(graph, 1) for h in cut["waits"].values())
    assert after["waits"] == cut["waits"]
    first = {A: "OZ" if linked else "NAV", B: "IL", C: "RA"}
    assert tuple(d.node for d in decisions) == tuple(graph)
    for d in decisions:
        n = d.node
        old, new = prepared[n], cut["state"][n]
        assert d.selector_evaluated and d.lag_reason is None
        assert d.since_al == d.since_en == 1
        assert d.selection.kind == "default" and d.selection.base_candidate == first[n]
        assert d.requested_glyph == d.applied_glyph == first[n]
        assert d.grammar_decision.allowed and d.status == "applied"
        assert d.selection.normalized_metrics[1] == abs(old["pressure"]) / pressure
        assert (
            new["history"] == old["history"] + (first[n],)
            and new["step"] == old["step"] + 1
        )
    source = decisions[0].selection
    source_si = alpha * vf / 6 + beta * (23 / 24 if linked else 1)
    assert source.normalized_metrics[0] == pytest.approx(source_si, rel=0, abs=2**-50)
    assert dict(source.thresholds)["si_lo"] == 0.25
    assert (source_si <= 0.25) == linked

    nodes = cut["state"]
    mix = factors["RA_epi_diff"]
    assert nodes[C]["epi"] == (1 - mix) * prepared[C]["epi"] + mix * (
        (1 / 4 + peer_form) / 2
    )
    assert nodes[C]["capacity"] == 1 + factors["RA_vf_amplification"]
    assert nodes[C]["phase"] == pytest.approx(
        factors["RA_phase_coupling"] * math.pi / 24, rel=0, abs=2**-50
    )
    assert after["state"][A] == nodes[A] and after["state"][B] == nodes[B]
    assert not nodes[A]["inbox"] and not nodes[B]["inbox"]
    if linked:
        local_jump = GAIN * pressure - pressure
        contribution = local_jump * vf
        assert (
            local_jump * graph[A][B]["weight"] * (5 / 6) * (vf / 6)
            < 0.05
            < contribution
        )
        (delivery,) = result.contributions
        assert (delivery.source, delivery.neighbor, delivery.magnitude) == (
            A,
            C,
            contribution,
        )
        assert nodes[C]["inbox"] == (delivery.event(),)
        assert nodes[C]["pressure"] == INITIAL_PRESSURE + contribution
        assert (
            result.receiver == C
            and result.receiver_proposal == result.receiver_applied == "NAV"
        )
        si, dnfr, _ = result.receiver_selection.normalized_metrics
        assert dnfr == nodes[C]["pressure"] / nodes[A]["pressure"] > 0.133
        assert 0.25 < si < 0.5
        before_nav, after_nav = nodes[C], after["state"][C]
    else:
        assert (
            result.contributions == ()
            and result.receiver is result.receiver_selection is None
        )
        assert result.receiver_proposal is result.receiver_applied is None
        assert nodes[C]["pressure"] == INITIAL_PRESSURE and not nodes[C]["inbox"]
        before_nav, after_nav = prepared[A], nodes[A]
    eta = factors["NAV_eta"]
    nav_base = (1 - eta) * before_nav["pressure"] + eta * before_nav["capacity"]
    assert abs(after_nav["pressure"] - nav_base) <= factors["NAV_jitter"]
    assert after_nav == {
        **before_nav,
        "pressure": after_nav["pressure"],
        "step": before_nav["step"] + 1,
        "history": before_nav["history"] + ("NAV",),
    }
    return entry, post, edges, affinity, source.normalized_metrics[0]


def test_coupling_creates_lateral_edge_and_recipient_opportunity(record_property):
    compatible = _arm("compatible", 1 / 4, True, record_property)
    missed = _arm("lower_affinity", 11 / 32, True, record_property)
    blocked = _arm("links_disabled_during_um", 1 / 4, False, record_property)
    assert compatible[:2] == blocked[:2] and compatible[3] == blocked[3]
    assert missed[2] == blocked[2] and missed[4] == blocked[4]
    for index in (0, 1):
        left, right = compatible[index], missed[index]
        assert left["waits"] == right["waits"] and left["clock"] == right["clock"]
        assert {**left["state"], B: {**left["state"][B], "epi": 11 / 32}} == right[
            "state"
        ]
