"""Can Coupling at the common neighbor expose the distant capacity locally?"""

import json
import math
from dataclasses import asdict
from unittest.mock import patch

import pytest

from tests.operators._coupling_candidate_observation import observe_candidate_pair
from tests.operators._coupling_local_observation import observe_local_information
from tests.operators.test_batch_arrival_recipient_action import _snapshot
from tests.operators.test_coupling_crossing_cuts import PATH, VISITS
from tests.operators.test_dissonance_arrival_selection import _prepare_offer
from tests.operators.test_emission_triple_mutation import NODES, A, B, C
from tnfr.dynamics import selectors
from tnfr.operators import Coupling
from tnfr.operators.dissonance_selection import execute_batch_arrival_decision
from tnfr.operators.network_stage import (
    TWO_PHASE_JACOBI,
    _detached_stage_graph,
    execute_coupling_stage,
)


def _decode(early, before_ra, before_um, after_um, *, rho, phase_gain, sync, push):
    """Invert the two-neighbor rows from local cuts on the admitted short arc."""
    z, q = before_ra["members"][C], before_um["members"][C]
    b = before_ra["members"][B]
    inferred_epi = 2 * (q["epi"] - (1 - rho) * z["epi"]) / rho - b["epi"]
    inferred_phase = (
        2 * (z["phase"] + (q["phase"] - z["phase"]) / phase_gain) - b["phase"]
    )
    estimate = dict(epi=inferred_epi, phase=inferred_phase)
    if sync == 0:
        return dict(**estimate, capacity=None, sense=None, score=None)

    v = q["capacity"]
    w = after_um["members"][C]["capacity"]
    inferred_capacity = 2 * (v + (w - v) / sync) - before_um["members"][B]["capacity"]
    vf_max, pressure_max = early["si_maxima"]
    alpha, beta, gamma = early["si_weights"]
    theta_b = early["members"][B]["phase"]
    theta_c = early["members"][C]["phase"]
    # The distant pressure is a preparation input. C is A's only neighbor.
    inferred_sense = (
        alpha * inferred_capacity / vf_max
        + beta * (1 - abs(inferred_phase - theta_c) / math.pi)
        + gamma * (1 - (1 / 32) / pressure_max)
    )
    proposed_b = theta_b + push * (theta_c - theta_b) / 2
    separation = abs(proposed_b - inferred_phase)
    own_epi = early["members"][B]["epi"]
    score = (
        0.5 * (1 - separation / math.pi)
        + 0.25 * (1 - abs(own_epi - inferred_epi) / (own_epi + inferred_epi + 1e-9))
        + 0.25 * (1 - abs(early["fresh_si"][B] - inferred_sense))
    )
    return dict(
        **estimate, capacity=inferred_capacity, sense=inferred_sense, score=score
    )


def _run(label, source_capacity, sync_enabled, record_property):
    graph = _prepare_offer(source_capacity)
    graph.remove_edge(A, B)
    graph.nodes[A].update(EPI=1 / 4, delta_nfr=1 / 32)
    graph.nodes[B].update(EPI=25 / 64, theta=math.pi / 12, delta_nfr=1 / 2)
    graph.nodes[C].update(EPI=11 / 32, delta_nfr=5 / 512)
    factors = graph.graph["GLYPH_FACTORS"]
    sync = factors["UM_vf_sync"] if sync_enabled else 0
    trace, snapshots, local = [], [], []
    entry = _snapshot(graph)
    record = dict(entry=entry, sync=sync, local=local)
    boundary = selectors._NativeBatchObservation.boundary

    def capture(observer, stage, node=None):
        boundary(observer, stage, node)
        if stage == "post_dispatch":
            snapshots.append(_detached_stage_graph(graph))

    try:
        assert tuple(graph) == NODES and tuple(graph[C]) == (B, A)
        assert tuple(graph.edges(data="weight")) == PATH
        assert graph.graph.get("UM_SYNC_VF", True) is True
        with patch.object(selectors._NativeBatchObservation, "boundary", capture):
            batch = execute_batch_arrival_decision(graph, decision_trace=trace)
        record["batch"] = asdict(batch)
        assert not batch.contributions and batch.receiver is None
        assert tuple((d.node, d.applied_glyph) for d in trace) == VISITS
        assert all(
            d.selector_evaluated
            and d.grammar_decision.allowed
            and d.status == "applied"
            for d in trace
        )
        assert len(snapshots) == len(VISITS)
        for snapshot in snapshots:
            local.append(observe_local_information(_detached_stage_graph(snapshot)))
        before = _snapshot(graph)
        assert tuple(graph.edges(data="weight")) == PATH
        had_sync_flag = "UM_SYNC_VF" in graph.graph
        if not sync_enabled:
            graph.graph["UM_SYNC_VF"] = False
        try:
            step = execute_coupling_stage(
                graph, Coupling(), (C,), validate_preconditions=True
            )
        finally:
            if not sync_enabled:
                if had_sync_flag:
                    graph.graph["UM_SYNC_VF"] = True
                else:
                    del graph.graph["UM_SYNC_VF"]
        record["stage"] = asdict(step)
        assert (step.glyph, step.schedule, step.nodes_processed) == (
            "UM",
            TWO_PHASE_JACOBI,
            1,
        )
        assert tuple(graph.edges(data="weight")) == PATH
        after = _snapshot(graph)
        local.append(observe_local_information(_detached_stage_graph(graph)))
        assert before["clock"] == after["clock"] == entry["clock"] == 1
        assert after["waits"] == before["waits"]
        for node, glyph in VISITS:
            initial = entry["state"][node]
            row, final = before["state"][node], after["state"][node]
            assert row["history"] == initial["history"] + (glyph,)
            assert row["step"] == initial["step"] + 1
            assert final["history"] == row["history"] + (("UM",) if node == C else ())
            assert final["step"] == row["step"] + int(node == C)
            assert final["epi"] == row["epi"] and not final["inbox"]
        estimate = _decode(
            *local,
            rho=factors["RA_epi_diff"],
            phase_gain=factors["RA_phase_coupling"],
            sync=sync,
            push=factors["UM_theta_push"],
        )
        record["estimate"] = estimate
        threshold = graph.graph["UM_COMPAT_THRESHOLD"]
        estimate["eligible"] = (
            None if estimate["score"] is None else estimate["score"] >= threshold
        )
        record["threshold"] = threshold
        # The proposal at the historical cut is opened after the local answer.
        observed = observe_candidate_pair(snapshots[0])
        record["post_a_um"] = observed
        oracle = observed["directions"][B]
        assert oracle["threshold"] == threshold
        assert oracle["grammar_allowed"] and oracle["preconditions_allowed"]
        high = source_capacity == 17 / 32
        assert oracle["admitted"] == high
        assert oracle["score"] == pytest.approx(
            0.7607265811 if high else 0.7566186195, rel=0, abs=1e-9
        )
        early_state = _snapshot(snapshots[0])["state"][A]
        assert estimate["phase"] == pytest.approx(
            early_state["phase"], rel=0, abs=2**-46
        )
        assert estimate["epi"] == pytest.approx(early_state["epi"], rel=0, abs=2**-49)
        if sync_enabled:
            assert local[-1]["members"][C]["capacity"] == pytest.approx(
                1.2177562027368445 if high else 1.2125847178284215, rel=0, abs=2**-49
            )
            assert estimate["capacity"] == pytest.approx(
                early_state["capacity"], rel=0, abs=2**-45
            )
            assert estimate["sense"] == pytest.approx(
                observed["senses"][A], rel=0, abs=2**-46
            )
            assert estimate["score"] == pytest.approx(
                oracle["score"], rel=0, abs=2**-46
            )
            assert estimate["eligible"] == oracle["admitted"]
        else:
            assert (
                local[-1]["members"][C]["capacity"]
                == local[-2]["members"][C]["capacity"]
            )
            assert (
                estimate["capacity"] is estimate["sense"] is estimate["score"] is None
            )
            assert estimate["eligible"] is None
    finally:
        record.update(
            exit=_snapshot(graph),
            edges=tuple(graph.edges(data="weight")),
            decisions=[asdict(d) for d in trace],
        )
        record_property(label, json.dumps(record))
    return local


def test_mediator_um_supplies_a_capacity_readout(record_property):
    high = _run("high", 17 / 32, True, record_property)
    low = _run("low", 13 / 32, True, record_property)
    high_off = _run("high_disabled", 17 / 32, False, record_property)
    low_off = _run("low_disabled", 13 / 32, False, record_property)
    assert high[:-1] == low[:-1] == high_off[:-1] == low_off[:-1]
    assert high_off[-1] == low_off[-1]
    assert high[-1]["members"][C]["capacity"] > low[-1]["members"][C]["capacity"]
