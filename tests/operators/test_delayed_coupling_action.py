"""Can the bounded local-memory policy open a real UM and abstain on both controls?"""

import json
import math
from dataclasses import asdict
from unittest.mock import patch

import pytest

from tests.operators._coupling_candidate_observation import observe_candidate_pair
from tests.operators.test_batch_arrival_recipient_action import _snapshot
from tests.operators.test_coupling_crossing_cuts import PATH, VISITS
from tests.operators.test_dissonance_arrival_selection import _prepare_offer
from tests.operators.test_emission_triple_mutation import NODES, A, B, C
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_SI
from tnfr.dynamics import selectors
from tnfr.operators.network_stage import TWO_PHASE_JACOBI, _detached_stage_graph
from tnfr.research.delayed_coupling import run_delayed_coupling

NONFORM = 0.5586653477122829
SAMPLE = "_delayed_coupling_sample"


def _run(label, initial_a, initial_c, use_memory, record_property):
    graph = _prepare_offer(17 / 32)
    graph.remove_edge(A, B)
    graph.nodes[A].update(EPI=initial_a, delta_nfr=1 / 32)
    graph.nodes[B].update(EPI=25 / 64, theta=math.pi / 12, delta_nfr=1 / 2)
    graph.nodes[C].update(EPI=initial_c, delta_nfr=5 / 512)
    entry = _snapshot(graph)
    assert tuple(graph) == NODES and tuple(graph.edges(data="weight")) == PATH
    assert all(SAMPLE not in graph.nodes[node] for node in NODES)
    cuts = []
    evidence = dict(entry=entry, use_memory=use_memory, nonform=NONFORM, cuts=cuts)
    native_boundary = selectors._NativeBatchObservation.boundary

    def observe(observer, phase, node=None):
        native_boundary(observer, phase, node)
        if phase == "post_dispatch":
            details = observer.fields[node]
            cuts.append(
                dict(
                    node=node,
                    glyph=details["applied_glyph"],
                    selection=asdict(details["selection"]),
                    grammar=asdict(details["grammar_decision"]),
                    stored_si={
                        n: get_attr(graph.nodes[n], ALIAS_SI, strict=True)
                        for n in graph
                    },
                    state=_snapshot(graph),
                    samples={
                        n: tuple(graph.nodes[n][SAMPLE])
                        for n in graph
                        if SAMPLE in graph.nodes[n]
                    },
                    edges=tuple(graph.edges(data="weight")),
                )
            )

    try:
        # The diagnostic observer reads the committed slot. It leaves the
        # production dispatcher, selectors, memory writes and UM path intact.
        with patch.object(selectors._NativeBatchObservation, "boundary", observe):
            result = run_delayed_coupling(
                graph, nonform=NONFORM, observe_memory=use_memory
            )
        evidence["result"] = asdict(result)
        assert tuple((cut["node"], cut["glyph"]) for cut in cuts) == VISITS
        assert tuple(result.visits) == VISITS
        assert not result.batch.contributions and result.batch.receiver is None
        samples = {A: (C, initial_c, initial_a), B: (C, initial_c, 25 / 64)}
        for cut in cuts:
            assert cut["samples"] == (samples if use_memory else {})
            assert cut["edges"] == PATH
            assert cut["selection"]["selected"] == cut["glyph"]
            assert (
                cut["grammar"]["allowed"] and cut["grammar"]["selected"] == cut["glyph"]
            )
        for idx, (node, glyph) in enumerate(VISITS):
            previous = entry if idx == 0 else cuts[idx - 1]["state"]
            now = cuts[idx]["state"]
            assert now["clock"] == 1
            for member in NODES:
                before = previous["state"][member]
                after = now["state"][member]
                extra = (glyph,) if member == node else ()
                assert after["history"] == before["history"] + extra
                assert after["step"] == before["step"] + len(extra)
                assert after["debt"] == 0 and not after["inbox"]

        final = _snapshot(graph)
        post_c = cuts[-1]["state"]
        coupled = label == "acquired"
        status = {
            "acquired": "coupled",
            "matched": "below_threshold",
            "masked": "memory_disabled",
            "expired": "edge_unavailable",
        }
        assert result.status == status[label]
        expected_c = 0.3409457873780663 if label == "expired" else 0.3412071636420923
        assert post_c["state"][C]["epi"] == expected_c
        if use_memory:
            assert (result.source, result.neighbor) == (B, C)
            assert result.prior_form == initial_c
            assert result.current_form == post_c["state"][C]["epi"]
            assert result.inferred_form == pytest.approx(
                cuts[0]["state"]["state"][A]["epi"], rel=0, abs=2**-49
            )
            expected_score = {
                "acquired": 0.760726581072398,
                "matched": 0.7547255228019385,
                "expired": 0.7592262694854333,
            }[label]
            assert result.score == pytest.approx(expected_score, rel=0, abs=2**-49)
            assert result.threshold == pytest.approx(
                0.7585469929947761, rel=0, abs=2**-50
            )
            assert (result.score >= result.threshold) == (label != "matched")
        else:
            assert result.prior_form is None and result.inferred_form is None
            assert result.score is None
        assert graph.has_edge(A, B) == coupled
        assert graph.number_of_edges() == 2 + int(coupled)
        assert graph[A][C]["weight"] == graph[B][C]["weight"] == 1.0
        if coupled:
            stage = result.stage
            assert (stage.glyph, stage.schedule, stage.nodes_processed) == (
                "UM",
                TWO_PHASE_JACOBI,
                1,
            )
            assert result.edge_weight == graph[A][B]["weight"]
            assert result.edge_weight == pytest.approx(0.7593118589, rel=0, abs=1e-8)
            assert result.edge_weight >= result.threshold
            assert result.edge_weight < result.score
        else:
            assert result.stage is None and result.edge_weight is None
            assert final == post_c
            assert {
                n: get_attr(graph.nodes[n], ALIAS_SI, strict=True) for n in graph
            } == cuts[-1]["stored_si"]
        if label == "expired":
            now = observe_candidate_pair(_detached_stage_graph(graph))
            evidence["present_um"] = now
            b_direction = now["directions"][B]
            assert (
                b_direction["grammar_allowed"] and b_direction["preconditions_allowed"]
            )
            assert not b_direction["admitted"] and not b_direction["edge_proposed"]
            assert b_direction["score"] == pytest.approx(0.7578115473, rel=0, abs=1e-8)
            assert b_direction["score"] < result.threshold <= result.score
        assert final["clock"] == 1 and final["waits"] == post_c["waits"]
        for node in NODES:
            previous = post_c["state"][node]
            row = final["state"][node]
            extra = ("UM",) if node == B and coupled else ()
            assert row["history"] == previous["history"] + extra
            assert row["step"] == previous["step"] + len(extra)
            assert row["epi"] == previous["epi"]
            assert row["debt"] == 0 and not row["inbox"]
        assert all(SAMPLE not in graph.nodes[node] for node in NODES)
    finally:
        evidence.update(
            exit=_snapshot(graph),
            exit_edges=tuple(graph.edges(data="weight")),
            residual_samples={
                n: graph.nodes[n][SAMPLE] for n in graph if SAMPLE in graph.nodes[n]
            },
        )
        record_property(label, json.dumps(evidence))
    return cuts


def test_delayed_coupling_action_and_abstentions(record_property):
    positive = _run("acquired", 1 / 4, 11 / 32, True, record_property)
    _run(
        "matched", 15 / 64, float.fromhex("0x1.61411cd31417fp-2"), True, record_property
    )
    masked = _run("masked", 1 / 4, 11 / 32, False, record_property)
    assert [cut["state"] for cut in positive] == [cut["state"] for cut in masked]
    _run("expired", 63 / 256, 11 / 32, True, record_property)
