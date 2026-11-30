"""Can a leaf's own Resonance occasion ordinary Coupling at batch return?"""

import json
import math
from dataclasses import asdict
from unittest.mock import patch

import pytest

from tests.operators.test_acquired_coupling_eligibility import (
    _affinity,
    _candidate,
    _fresh_senses,
)
from tests.operators.test_batch_arrival_recipient_action import _snapshot
from tests.operators.test_coupling_crossing_cuts import PATH, VISITS
from tests.operators.test_dissonance_arrival_selection import _prepare_offer
from tests.operators.test_emission_triple_mutation import NODES, START_WORD, A, B, C
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_SI
from tnfr.dynamics import selectors
from tnfr.operators import _coupling_stage_kernel as kernel
from tnfr.operators.network_stage import TWO_PHASE_JACOBI, _detached_stage_graph
from tnfr.research import resonance_coupling as law


def _stored_senses(graph):
    return {n: get_attr(graph.nodes[n], ALIAS_SI, strict=True) for n in graph}


def _run(label, relay_form, enabled, status, expected_score, record_property):
    graph = _prepare_offer(17 / 32)
    graph.remove_edge(A, B)
    graph.nodes[A].update(EPI=1 / 4, delta_nfr=1 / 32)
    graph.nodes[B].update(EPI=25 / 64, theta=math.pi / 12, delta_nfr=1 / 2)
    graph.nodes[C].update(EPI=relay_form, delta_nfr=5 / 512)
    entry = _snapshot(graph)
    threshold = graph.graph["UM_COMPAT_THRESHOLD"]
    requested = expected_score is not None
    creates = requested and expected_score >= threshold
    cuts, scored, calls = [], [], []
    evidence = dict(
        entry=entry,
        enabled=enabled,
        cuts=cuts,
        stages=calls,
        candidates=scored,
        predicted_score=expected_score,
        threshold=threshold,
    )
    boundary = selectors._NativeBatchObservation.boundary
    execute = law.execute_coupling_stage
    link_weight = kernel._link_weight

    def observe_visit(observer, phase, node=None):
        boundary(observer, phase, node)
        if phase == "post_dispatch":
            details = observer.fields[node]
            cuts.append(
                dict(
                    node=node,
                    glyph=details["applied_glyph"],
                    selection=asdict(details["selection"]),
                    grammar=asdict(details["grammar_decision"]),
                    state=_snapshot(graph),
                    edges=tuple(graph.edges(data="weight")),
                    stored_si=_stored_senses(graph),
                )
            )

    def observe_score(candidate, phases):
        score = link_weight(candidate, phases)
        scored.append(
            dict(candidate=asdict(candidate), phases=dict(phases), score=score)
        )
        return score

    def observe_stage(live, operator, targets, **kwargs):
        assert live is graph
        call = dict(
            targets=tuple(targets),
            strict=kwargs.get("validate_preconditions"),
            partner=kwargs.get("potential_partner"),
            visits_completed=len(cuts),
            senses=_stored_senses(live),
            before=_snapshot(live),
        )
        calls.append(call)
        # Refresh on a private copy solely to verify the inputs the live kernel used.
        detached = _detached_stage_graph(live)
        call["verified_senses"] = _fresh_senses(detached)
        rows = call["before"]["state"]
        model = _candidate(detached, call["before"], call["verified_senses"])
        call["affinity_from_inputs"] = _affinity(model, rows[A]["epi"], rows[B]["epi"])
        stage = execute(live, operator, targets, **kwargs)
        call["committed"] = asdict(stage)
        return stage

    try:
        assert tuple(graph) == NODES and tuple(graph[C]) == (B, A)
        assert tuple(graph.edges(data="weight")) == PATH
        assert graph.graph["GRAMMAR_CANON"]["enabled"] is True
        assert graph.graph["GRAMMAR_REJECTION_MODE"] == "raise"
        assert graph.graph["VALIDATE_OPERATOR_PRECONDITIONS"] is True
        assert threshold == pytest.approx(math.pi / (1 + math.pi), rel=0, abs=2**-50)
        assert tuple(entry["state"][n]["history"] for n in NODES) == (
            START_WORD,
            ("AL", "IL"),
            ("AL", "IL"),
        )
        with (
            patch.object(selectors._NativeBatchObservation, "boundary", observe_visit),
            patch.object(law, "execute_coupling_stage", observe_stage),
            patch.object(kernel, "_link_weight", observe_score),
        ):
            result = law.run_resonance_coupling(graph, response_enabled=enabled)

        evidence["result"] = asdict(result)
        assert (
            tuple((cut["node"], cut["glyph"]) for cut in cuts)
            == result.visits
            == VISITS
        )
        assert not result.batch.contributions and result.batch.receiver is None
        for index, (cut, (node, glyph)) in enumerate(zip(cuts, VISITS, strict=True)):
            previous = entry if index == 0 else cuts[index - 1]["state"]
            assert cut["state"]["state"][node]["history"] == previous["state"][node][
                "history"
            ] + (glyph,)
            assert cut["selection"]["selected"] == glyph
            assert cut["grammar"]["selected"] == glyph and cut["grammar"]["allowed"]
            assert cut["edges"] == PATH and cut["state"]["clock"] == entry["clock"] == 1
        returned, final = cuts[-1]["state"], _snapshot(graph)
        expected_leaf_form = 1 / 4 + (relay_form - 1 / 4) / (2 * math.pi)
        after_ra = cuts[0]["state"]["state"][A]["epi"]
        assert after_ra == pytest.approx(expected_leaf_form, rel=0, abs=2**-50)
        assert (after_ra != entry["state"][A]["epi"]) == (relay_form != 1 / 4)
        assert returned["state"][A]["epi"] == after_ra
        assert returned["state"][B]["epi"] == entry["state"][B]["epi"]
        # C changes its form under RA even in the silent flat-leaf case.
        assert returned["state"][C]["epi"] != cuts[1]["state"]["state"][C]["epi"]
        assert result.status == status
        assert result.requests == ((A,) if requested else ())
        assert result.source == (A if requested else None)
        assert result.edge_created is creates
        assert len(calls) == len(scored) == int(requested)
        assert graph.has_edge(A, B) == creates and graph.number_of_edges() == 2 + int(
            creates
        )
        assert graph[A][C]["weight"] == graph[B][C]["weight"] == 1.0
        assert returned["waits"] == final["waits"] and final["clock"] == 1
        for node in NODES:
            held, row = returned["state"][node], final["state"][node]
            extra = ("UM",) if requested and node == A else ()
            assert row["history"] == held["history"] + extra
            assert row["step"] == held["step"] + len(extra)
            assert row["epi"] == held["epi"] and not row["inbox"]
        if requested:
            (call,), (candidate,) = calls, scored
            assert (
                call["targets"] == (A,)
                and call["partner"] is None
                and call["strict"] is True
            )
            assert call["visits_completed"] == 3 and call["before"] == returned
            assert call["senses"] == call["verified_senses"]
            read = candidate["candidate"]
            assert (read["source"], read["target"]) == (A, B)
            assert (read["si_source"], read["si_target"]) == (
                call["senses"][A],
                call["senses"][B],
            )
            stage = result.stage
            assert call["committed"] == asdict(stage)
            assert (stage.glyph, stage.schedule, stage.nodes_processed) == (
                "UM",
                TWO_PHASE_JACOBI,
                1,
            )
            assert candidate["score"] == pytest.approx(expected_score, rel=0, abs=2e-12)
            assert candidate["score"] == pytest.approx(
                call["affinity_from_inputs"], rel=0, abs=2**-50
            )
            assert (candidate["score"] >= threshold) == creates
            if creates:
                assert graph[A][B]["weight"] == candidate["score"]
            assert final["state"][A]["phase"] != returned["state"][A]["phase"]
        else:
            assert result.stage is None and final == returned
        return cuts
    finally:
        evidence.update(
            exit=_snapshot(graph), exit_edges=tuple(graph.edges(data="weight"))
        )
        record_property(label, json.dumps(evidence))


def test_leaf_resonance_occasions_one_coupling_request(record_property):
    strong = _run(
        "strong", 1 / 2, True, "executed", 0.7655710371707345, record_property
    )
    _run("flat", 1 / 4, True, "no_request", None, record_property)
    _run("weak", 11 / 32, True, "executed", 0.7546818841619862, record_property)
    masked = _run("masked", 1 / 2, False, "disabled", None, record_property)
    assert strong == masked
