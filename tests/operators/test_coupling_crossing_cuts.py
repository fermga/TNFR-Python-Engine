"""Which native action first makes each orientation of an absent edge eligible?"""

import json
import math
from dataclasses import asdict
from unittest.mock import patch

import pytest

from tests.operators._coupling_candidate_observation import observe_candidate_pair
from tests.operators.test_batch_arrival_recipient_action import _snapshot
from tests.operators.test_dissonance_arrival_selection import _prepare_offer
from tests.operators.test_emission_triple_mutation import NODES, START_WORD, A, B, C
from tnfr.dynamics import selectors
from tnfr.operators.dissonance_selection import execute_batch_arrival_decision
from tnfr.operators.network_stage import _detached_stage_graph

VISITS = ((A, "RA"), (B, "IL"), (C, "RA"))
PATH = ((A, C, 1.0), (B, C, 1.0))
COMMON_FINAL_FORM = 1 / 4 + 1 / (8 * math.pi)


def _observe_batch(label, source_form, mediator_form, record_property):
    graph = _prepare_offer(17 / 32)
    graph.remove_edge(A, B)
    graph.nodes[A].update(EPI=source_form, delta_nfr=1 / 32)
    graph.nodes[B].update(EPI=25 / 64, theta=math.pi / 12, delta_nfr=1 / 2)
    graph.nodes[C].update(EPI=mediator_form, delta_nfr=5 / 512)
    assert tuple(graph) == NODES
    assert tuple(graph[C]) == (B, A)

    captures = [(None, None, _detached_stage_graph(graph))]
    cuts, decisions = [], []
    record = dict(initial_forms=(source_form, 25 / 64, mediator_form), cuts=cuts)
    boundary = selectors._NativeBatchObservation.boundary

    def observe_boundary(observer, stage, node=None):
        boundary(observer, stage, node)
        if stage == "post_dispatch":
            # For these RA/IL visits this follows form-history cleanup. No AL/EN
            # wait reset, Mutation commitment or abstention follows the cut.
            glyph = observer.fields[node]["applied_glyph"]
            captures.append((node, glyph, _detached_stage_graph(graph)))

    try:
        with patch.object(
            selectors._NativeBatchObservation, "boundary", observe_boundary
        ):
            batch = execute_batch_arrival_decision(graph, decision_trace=decisions)
        record["batch"] = asdict(batch)
        assert not batch.contributions and batch.receiver is None
        assert tuple((node, glyph) for node, glyph, _ in captures[1:]) == VISITS
        cuts.extend(
            dict(node=node, glyph=glyph, state=_snapshot(detached))
            for node, glyph, detached in captures
        )
        for cut, (_, _, detached) in zip(cuts, captures, strict=True):
            assert tuple(detached.edges(data="weight")) == PATH
            assert tuple(detached[C]) == (B, A)
            cut.update(observe_candidate_pair(detached))
        assert _snapshot(graph) == cuts[-1]["state"]
        assert tuple(graph.edges(data="weight")) == PATH
        for (node, glyph), decision in zip(VISITS, decisions, strict=True):
            assert decision.node == node and decision.selector_evaluated
            assert decision.selection.kind == "default" and decision.lag_reason is None
            assert decision.selection.normalized_metrics[0] == cuts[0]["senses"][node]
            assert (
                decision.selection.base_candidate == decision.requested_glyph == glyph
            )
            assert decision.post_gate_glyph == decision.applied_glyph == glyph
            assert decision.grammar_decision.allowed and decision.status == "applied"
    finally:
        record.update(
            captures=[(node, glyph) for node, glyph, _ in captures],
            decisions=[asdict(d) for d in decisions],
            exit=_snapshot(graph),
            edges=tuple(graph.edges(data="weight")),
        )
        record_property(label, json.dumps(record))
    return cuts


def _check_cuts(cuts, expected_scores):
    initial = cuts[0]["state"]["state"]
    assert tuple(initial[n]["history"] for n in NODES) == (
        START_WORD,
        ("AL", "IL"),
        ("AL", "IL"),
    )
    for index, (cut, expected) in enumerate(zip(cuts, expected_scores, strict=True)):
        assert cut["state"]["clock"] == 1
        assert all(
            counters == dict.fromkeys(NODES, int(index > 0))
            for counters in cut["state"]["waits"].values()
        )
        for node, glyph in VISITS:
            row = cut["state"]["state"][node]
            seen = node in NODES[:index]
            assert row["history"] == initial[node]["history"] + (
                (glyph,) if seen else ()
            )
            assert row["step"] == initial[node]["step"] + int(seen)
            assert row["debt"] == 0 and not row["inbox"]
        for source, target, expected_score in zip(
            (A, B), (B, A), expected, strict=True
        ):
            direction = cut["directions"][source]
            assert (direction["source"], direction["target"]) == (source, target)
            assert direction["grammar_allowed"] and direction["preconditions_allowed"]
            assert direction["threshold"] == pytest.approx(math.pi / (1 + math.pi))
            assert direction["score"] == pytest.approx(expected_score, rel=0, abs=1e-8)
            above = expected_score >= direction["threshold"]
            assert direction["edge_proposed"] == above
            assert direction["admitted"] == above


def test_first_crossing_and_possible_initiators(record_property):
    scores = (
        (0.7480889452, 0.7531192162),
        (0.7665854631, 0.7716157341),
        (0.7656745326, 0.7707048035),
        (0.7655710372, 0.7702010119),
    )
    gained = _observe_batch("acquired", 1 / 4, 1 / 2, record_property)
    _check_cuts(gained, scores)
    entry_advantage = 0.7659173802374358 - 0.7480889451737478
    already_entry = tuple(score + entry_advantage for score in scores[0])
    already = _observe_batch(
        "already_eligible", COMMON_FINAL_FORM, COMMON_FINAL_FORM, record_property
    )
    _check_cuts(already, (already_entry, *scores[1:]))
    for first, second in zip(gained[1:], already[1:], strict=True):
        assert first["senses"] == second["senses"]
        for source in (A, B):
            left, right = first["directions"][source], second["directions"][source]
            assert left["proposed_phases"] == right["proposed_phases"]
            for field in ("source_form", "target_form", "score"):
                assert left[field] == pytest.approx(right[field], rel=0, abs=2**-50)
    assert (
        gained[-1]["state"]["state"][C]["epi"]
        != already[-1]["state"]["state"][C]["epi"]
    )
