"""Can one native batch make a previously ineligible ordinary UM link eligible?"""

import json
import math
from dataclasses import asdict

import pytest

from tests.operators.test_batch_arrival_recipient_action import _snapshot
from tests.operators.test_dissonance_arrival_selection import _prepare_offer
from tests.operators.test_emission_triple_mutation import NODES, START_WORD, A, B, C
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_SI
from tnfr.metrics.sense_index import compute_Si
from tnfr.operators import Coupling, dissonance_selection
from tnfr.operators._phase_gate import resolve_u3_phase_limits
from tnfr.operators.network_stage import TWO_PHASE_JACOBI, execute_coupling_stage


def _fresh_senses(graph):
    compute_Si(graph, inplace=True, n_jobs=1)
    return {n: get_attr(graph.nodes[n], ALIAS_SI, strict=True) for n in graph}


def _candidate(graph, cut, senses):
    state = cut["state"]
    assert tuple(graph[A]) == (C,) and tuple(graph[B]) == (C,)
    assert tuple(graph[C]) == (B, A) and tuple(graph) == NODES
    a, b, c = (state[node]["phase"] for node in NODES)
    _, limit = resolve_u3_phase_limits(graph.graph, operator_code="UM")
    assert abs(a - c) <= limit and abs(a - b) <= limit
    # The two existing compatible endpoints lie on this short arc. B is the
    # only nonneighbor and receives no phase update in this UM proposal.
    push = graph.graph["GLYPH_FACTORS"]["UM_theta_push"]
    displacement = push * (c - a) / 2
    return dict(
        phase_limit=limit,
        proposed_phases={A: a + displacement, B: b, C: c - displacement},
        phase_strength=1 - abs(a + displacement - b) / math.pi,
        sense_similarity=1 - abs(senses[A] - senses[B]),
    )


def _affinity(candidate, source_form, peer_form):
    similarity = 1 - abs(source_form - peer_form) / (
        abs(source_form) + abs(peer_form) + 1e-9
    )
    return (
        0.5 * candidate["phase_strength"]
        + 0.25 * similarity
        + 0.25 * candidate["sense_similarity"]
    )


@pytest.mark.parametrize("relay_form", [1 / 2, 1 / 4], ids=["changed", "matched"])
def test_native_batch_changes_ordinary_um_eligibility(relay_form, record_property):
    graph = _prepare_offer(17 / 32)
    graph.remove_edge(A, B)
    graph.nodes[A]["delta_nfr"] = 1 / 32
    graph.nodes[B].update(EPI=25 / 64, theta=math.pi / 12, delta_nfr=1 / 2)
    graph.nodes[C].update(EPI=relay_form, delta_nfr=5 / 512)
    entry = _snapshot(graph)
    path = tuple(graph.edges(data="weight"))
    threshold = graph.graph["UM_COMPAT_THRESHOLD"]
    record = dict(relay_form=relay_form, entry=entry, path=path, threshold=threshold)
    decisions = []
    try:
        assert path == ((A, C, 1.0), (B, C, 1.0))
        assert graph.graph.get("_node_sample") is None
        assert graph.graph.get("UM_CANDIDATE_COUNT", 0) == 0
        assert all(
            graph.graph.get(key, True) is True
            for key in (
                "UM_BIDIRECTIONAL",
                "UM_SYNC_VF",
                "UM_STABILIZE_DNFR",
                "UM_FUNCTIONAL_LINKS",
            )
        )
        initial = entry["state"]
        assert tuple(initial[n]["history"] for n in NODES) == (
            START_WORD,
            ("AL", "IL"),
            ("AL", "IL"),
        )
        assert tuple(initial[n]["phase"] for n in NODES) == (0, math.pi / 12, 0)
        assert tuple(initial[n]["epi"] for n in NODES) == (1 / 4, 25 / 64, relay_form)
        assert tuple(initial[n]["capacity"] for n in NODES) == (17 / 32, 6, 1)
        assert tuple(initial[n]["pressure"] for n in NODES) == (1 / 32, 1 / 2, 5 / 512)
        initial_si = _fresh_senses(graph)
        before = _candidate(graph, entry, initial_si)
        initial_score = _affinity(before, initial[A]["epi"], initial[B]["epi"])
        record.update(
            initial_si=initial_si, initial_candidate=before, initial_score=initial_score
        )
        assert before["proposed_phases"] == {n: initial[n]["phase"] for n in NODES}
        assert threshold == pytest.approx(math.pi / (math.pi + 1), rel=0, abs=2**-50)
        assert initial_score == pytest.approx(0.7480889451737478, rel=0, abs=2**-48)
        assert initial_score < threshold

        batch = dissonance_selection.execute_batch_arrival_decision(
            graph, decision_trace=decisions
        )
        successor = _snapshot(graph)
        rows = successor["state"]
        record.update(batch=asdict(batch), post_batch=successor)
        assert not batch.contributions and batch.receiver is None
        assert (
            batch.receiver_selection
            is batch.receiver_proposal
            is batch.receiver_applied
            is None
        )
        assert tuple(graph.edges(data="weight")) == path
        assert tuple(d.node for d in decisions) == NODES
        for choice, glyph in zip(decisions, ("RA", "IL", "RA"), strict=True):
            node = choice.node
            assert choice.selector_evaluated and choice.lag_reason is None
            assert choice.since_al == choice.since_en == 1
            assert choice.selection.kind == "default"
            assert choice.selection.normalized_metrics[0] == initial_si[node]
            assert choice.selection.base_candidate == choice.requested_glyph == glyph
            assert (
                choice.grammar_decision.allowed
                and choice.grammar_decision.outcome == "accepted"
            )
            assert choice.applied_glyph == choice.post_gate_glyph == glyph
            assert choice.status == "applied"
            assert rows[node]["history"] == initial[node]["history"] + (glyph,)
            assert rows[node]["step"] == initial[node]["step"] + 1
            assert rows[node]["debt"] == initial[node]["debt"] == 0
            assert not initial[node]["inbox"] and not rows[node]["inbox"]
        for name in ("since_AL", "since_EN"):
            assert entry["waits"][name] == dict.fromkeys(NODES, 0)
            assert successor["waits"][name] == dict.fromkeys(NODES, 1)

        mix = graph.graph["GLYPH_FACTORS"]["RA_epi_diff"]
        expected_form = (1 - mix) * initial[A]["epi"] + mix * relay_form
        assert rows[A]["epi"] == pytest.approx(expected_form, rel=0, abs=2**-50)
        assert rows[B]["epi"] == initial[B]["epi"]
        assert tuple(rows[n]["phase"] for n in NODES) == pytest.approx(
            (0, math.pi / 12, 1 / 96), rel=0, abs=2**-50
        )
        successor_si = _fresh_senses(graph)
        candidate = _candidate(graph, successor, successor_si)
        score = _affinity(candidate, rows[A]["epi"], rows[B]["epi"])
        fixed_form_score = _affinity(candidate, initial[A]["epi"], rows[B]["epi"])
        record.update(
            final_si=successor_si,
            final_candidate=candidate,
            final_score=score,
            final_score_with_entry_form=fixed_form_score,
        )
        expected_link = relay_form == 1 / 2
        expected_score = 0.7655710371707345 if expected_link else 0.7477426021070466
        assert score == pytest.approx(expected_score, rel=0, abs=2**-48)
        assert (score >= threshold) == expected_link
        assert fixed_form_score < threshold

        stage = execute_coupling_stage(
            graph, Coupling(), (A,), validate_preconditions=True
        )
        post = _snapshot(graph)
        record.update(um=asdict(stage), post_um=post)
        assert (stage.schedule, stage.glyph, stage.nodes_processed) == (
            TWO_PHASE_JACOBI,
            "UM",
            1,
        )
        assert graph[A][C]["weight"] == graph[B][C]["weight"] == 1.0
        assert graph.number_of_edges() == 2 + int(expected_link)
        assert graph.has_edge(A, B) == expected_link
        if expected_link:
            assert graph[A][B]["weight"] == pytest.approx(score, rel=0, abs=2**-50)
        for node in NODES:
            final = post["state"][node]
            extra = ("UM",) if node == A else ()
            assert final["phase"] == pytest.approx(
                candidate["proposed_phases"][node], rel=0, abs=2**-50
            )
            assert final["epi"] == rows[node]["epi"]
            assert final["history"] == rows[node]["history"] + extra
            assert final["step"] == rows[node]["step"] + len(extra)
            assert final["debt"] == 0 and not final["inbox"]
        assert post["waits"] == successor["waits"]
        assert entry["clock"] == successor["clock"] == post["clock"] == 1
    finally:
        record.update(
            decisions=[asdict(d) for d in decisions],
            exit=_snapshot(graph),
            exit_edges=tuple(graph.edges(data="weight")),
        )
        record_property("acquired_eligibility", json.dumps(record))
