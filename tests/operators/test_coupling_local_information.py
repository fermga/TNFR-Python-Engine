"""Can B recognize a newly admissible UM edge from its local observation?"""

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
from tests.operators.test_emission_triple_mutation import NODES, START_WORD, A, B, C
from tnfr.dynamics import selectors
from tnfr.operators.dissonance_selection import execute_batch_arrival_decision
from tnfr.operators.network_stage import _detached_stage_graph


def _observe_path(label, source_form, expected_scores, record_property):
    graph = _prepare_offer(17 / 32)
    graph.remove_edge(A, B)
    graph.nodes[A].update(EPI=source_form, delta_nfr=1 / 32)
    graph.nodes[B].update(EPI=25 / 64, theta=math.pi / 12, delta_nfr=1 / 2)
    graph.nodes[C].update(EPI=11 / 32, delta_nfr=5 / 512)
    assert tuple(graph) == NODES and tuple(graph[C]) == (B, A)
    captures = [(None, None, _detached_stage_graph(graph))]
    cuts, decisions = [], []
    evidence = dict(initial_a_form=source_form, cuts=cuts)
    boundary = selectors._NativeBatchObservation.boundary

    def capture_return(observer, stage, node=None):
        boundary(observer, stage, node)
        if stage == "post_dispatch":
            glyph = observer.fields[node]["applied_glyph"]
            captures.append((node, glyph, _detached_stage_graph(graph)))

    try:
        with patch.object(
            selectors._NativeBatchObservation, "boundary", capture_return
        ):
            batch = execute_batch_arrival_decision(graph, decision_trace=decisions)
        evidence["batch"] = asdict(batch)
        assert tuple((node, glyph) for node, glyph, _ in captures[1:]) == VISITS
        assert not batch.contributions and batch.receiver is None
        for index, (node, glyph, detached) in enumerate(captures):
            cut = dict(node=node, glyph=glyph, state=_snapshot(detached))
            cuts.append(cut)
            assert tuple(detached.edges(data="weight")) == PATH
            # The local observer receives the retained state before any UM
            # observer refreshes Si. Each can mutate only its own copy.
            cut["local"] = observe_local_information(_detached_stage_graph(detached))
            if index < 2:
                cut["um"] = observe_candidate_pair(detached)

        initial = cuts[0]["state"]["state"]
        assert tuple(initial[n]["epi"] for n in NODES) == (
            source_form,
            25 / 64,
            11 / 32,
        )
        assert tuple(initial[n]["history"] for n in NODES) == (
            START_WORD,
            ("AL", "IL"),
            ("AL", "IL"),
        )
        for index, cut in enumerate(cuts):
            state = cut["state"]
            assert state["clock"] == 1
            assert all(
                waits == dict.fromkeys(NODES, int(index > 0))
                for waits in state["waits"].values()
            )
            for member, choice in VISITS:
                row = state["state"][member]
                visited = member in NODES[:index]
                assert row["history"] == initial[member]["history"] + (
                    (choice,) if visited else ()
                )
                assert row["step"] == initial[member]["step"] + int(visited)
                assert row["debt"] == 0 and not row["inbox"]

        assert tuple(graph.edges(data="weight")) == PATH
        assert _snapshot(graph) == cuts[-1]["state"]
        for (node, glyph), decision in zip(VISITS, decisions, strict=True):
            assert decision.node == node and decision.selector_evaluated
            assert decision.selection.kind == "default" and decision.lag_reason is None
            assert (
                decision.selection.normalized_metrics[0]
                == cuts[0]["um"]["senses"][node]
            )
            assert (
                decision.selection.base_candidate == decision.requested_glyph == glyph
            )
            assert decision.grammar_decision.allowed and decision.status == "applied"
            assert decision.post_gate_glyph == decision.applied_glyph == glyph

        for index, cut in enumerate(cuts[:2]):
            for source, target, predicted in zip(
                (A, B), (B, A), expected_scores, strict=True
            ):
                direction = cut["um"]["directions"][source]
                assert (direction["source"], direction["target"]) == (source, target)
                assert (
                    direction["grammar_allowed"] and direction["preconditions_allowed"]
                )
                assert direction["threshold"] == pytest.approx(
                    math.pi / (math.pi + 1), rel=0, abs=2**-50
                )
                if index == 1:
                    assert direction["score"] == pytest.approx(
                        predicted, rel=0, abs=1e-8
                    )
                expected = index == 1 and source == B and source_form == 1 / 4
                assert (direction["score"] >= direction["threshold"]) == expected
                assert direction["edge_proposed"] == direction["admitted"] == expected
    finally:
        evidence.update(
            captures=[(node, glyph) for node, glyph, _ in captures],
            decisions=[asdict(d) for d in decisions],
            exit=_snapshot(graph),
            edges=tuple(graph.edges(data="weight")),
        )
        record_property(label, json.dumps(evidence))
    return evidence


def test_unique_um_source_and_local_information(record_property):
    unique = _observe_path(
        "unique", 1 / 4, (0.7556963101, 0.7607265811), record_property
    )
    absent = _observe_path(
        "absent", 15 / 64, (0.7496030128, 0.7546332838), record_property
    )
    assert unique["decisions"][1] == absent["decisions"][1]
    for first, second in zip(unique["cuts"][:3], absent["cuts"][:3], strict=True):
        assert first["local"] == second["local"]
    high = unique["cuts"][-1]["local"]["members"][C]["epi"]
    low = absent["cuts"][-1]["local"]["members"][C]["epi"]
    rho = 1 / (2 * math.pi)
    assert high - low == pytest.approx(rho * (1 - rho) / 128, rel=0, abs=2**-50)
    assert high == unique["exit"]["state"][C]["epi"]
    assert low == absent["exit"]["state"][C]["epi"]
