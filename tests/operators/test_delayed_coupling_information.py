"""Can a previous neighbor EPI distinguish earlier UM eligibility at equal final reads?"""

import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree

import pytest

from tests.operators._coupling_candidate_observation import observe_candidate_pair
from tests.operators._coupling_local_observation import observe_local_information
from tests.operators.test_batch_arrival_recipient_action import _snapshot
from tests.operators.test_coupling_crossing_cuts import PATH, VISITS
from tests.operators.test_dissonance_arrival_selection import _prepare_offer
from tests.operators.test_emission_triple_mutation import NODES, A, B, C
from tnfr.dynamics import selectors
from tnfr.operators.dissonance_selection import execute_batch_arrival_decision
from tnfr.operators.network_stage import _detached_stage_graph

REFERENCE = (
    Path(__file__).resolve().parents[2]
    / "artifacts/coupling-local-information-20261130/result.xml"
)
REFERENCE_SHA = "da08eed87b04df0b2df080cc5363a49bafbd1d3397b85280c1a30c965e10805e"
INITIAL_C = float.fromhex("0x1.61411cd31417fp-2")
RHO = 1 / (2 * math.pi)


def _reference():
    if not REFERENCE.is_file():
        pytest.skip(
            "The retained local coupling reference is absent from this checkout."
        )
    raw = REFERENCE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == REFERENCE_SHA
    (value,) = ElementTree.fromstring(raw).findall(".//property[@name='unique']")
    return json.loads(value.attrib["value"])


def _decode(before_c, after_c, own_form, nonform, threshold):
    """Recover the earlier missing form on the unclipped two-input RA row."""
    recovered = 2 * (after_c - (1 - RHO) * before_c) / RHO - own_form
    similarity = 1 - abs(own_form - recovered) / (abs(own_form) + abs(recovered) + 1e-9)
    score = nonform + similarity / 4
    return dict(
        c_before=before_c,
        c_after=after_c,
        own_form=own_form,
        inferred_a=recovered,
        inferred_score=score,
        margin=score - threshold,
        above_threshold=score >= threshold,
    )


def test_delayed_coupling_information(record_property):
    retained = _reference()
    prior = retained["cuts"]
    prior_um = prior[1]["um"]
    reference_b = prior_um["directions"][B]
    separation = reference_b["separation"]
    sense_gap = abs(prior_um["senses"][B] - prior_um["senses"][A])
    nonform = 0.5 * (1 - separation / math.pi) + 0.25 * (1 - sense_gap)
    threshold = reference_b["threshold"]
    assert nonform == pytest.approx(0.5586653477122829, rel=0, abs=2**-50)

    graph = _prepare_offer(17 / 32)
    graph.remove_edge(A, B)
    graph.nodes[A].update(EPI=15 / 64, delta_nfr=1 / 32)
    graph.nodes[B].update(EPI=25 / 64, theta=math.pi / 12, delta_nfr=1 / 2)
    graph.nodes[C].update(EPI=INITIAL_C, delta_nfr=5 / 512)
    assert tuple(graph) == NODES and tuple(graph[C]) == (B, A)
    captures = [(None, None, _detached_stage_graph(graph))]
    decisions, cuts = [], []
    record = dict(
        reference_sha256=REFERENCE_SHA,
        separation=separation,
        sense_gap=sense_gap,
        nonform=nonform,
        threshold=threshold,
        cuts=cuts,
    )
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
        record["batch"] = asdict(batch)
        assert tuple((n, g) for n, g, _ in captures[1:]) == VISITS
        assert not batch.contributions and batch.receiver is None
        for node, glyph, detached in captures:
            assert tuple(detached.edges(data="weight")) == PATH
            local = observe_local_information(_detached_stage_graph(detached))
            cut = dict(node=node, glyph=glyph, state=_snapshot(detached))
            # Compare the same JSON representation as the retained JUnit record.
            cut["local"] = json.loads(json.dumps(local))
            cuts.append(cut)

        assert cuts[-1]["local"] == prior[-1]["local"]
        assert cuts[-1]["local"]["members"][C]["epi"] == 0.3412071636420923
        assert cuts[2]["local"]["members"][C]["epi"] == INITIAL_C
        assert prior[2]["local"]["members"][C]["epi"] == 11 / 32
        decoded = []
        for path in (prior, cuts):
            at_b = path[2]["local"]["members"]
            final = path[-1]["local"]["members"]
            assert at_b[B]["epi"] == final[B]["epi"] == 25 / 64
            decoded.append(
                _decode(
                    at_b[C]["epi"], final[C]["epi"], final[B]["epi"], nonform, threshold
                )
            )
        record["decoded_reference"], record["decoded_new"] = decoded

        # Open the single reserved source pair only after fixing both predictions.
        observed = observe_candidate_pair(captures[1][2])
        record["post_a_um"] = observed
        source_b = observed["directions"][B]
        assert observed["senses"] == prior_um["senses"]
        assert source_b["separation"] == separation
        assert source_b["threshold"] == threshold
        for direction, predicted in zip(
            (observed["directions"][A], source_b), (0.74969525, 0.75472552), strict=True
        ):
            assert direction["score"] == pytest.approx(predicted, rel=0, abs=1e-8)
            assert direction["grammar_allowed"] and direction["preconditions_allowed"]
            assert not direction["edge_proposed"] and not direction["admitted"]
        for prediction, reading in zip(decoded, (reference_b, source_b), strict=True):
            assert prediction["inferred_a"] == pytest.approx(
                reading["target_form"], rel=0, abs=2**-49
            )
            assert prediction["inferred_score"] == pytest.approx(
                reading["score"], rel=0, abs=2**-49
            )
            assert prediction["above_threshold"] == reading["admitted"]
        assert decoded[0]["margin"] > 0.002 and decoded[1]["margin"] < -0.003

        assert tuple(graph.edges(data="weight")) == PATH
        assert _snapshot(graph) == cuts[-1]["state"]
        for cut, old in zip(cuts, prior, strict=True):
            assert cut["state"]["clock"] == old["state"]["clock"] == 1
            assert cut["state"]["waits"] == old["state"]["waits"]
            for node in NODES:
                row = cut["state"]["state"][node]
                previous = old["state"]["state"][node]
                assert tuple(row["history"]) == tuple(previous["history"])
                assert row["step"] == previous["step"] and row["debt"] == 0
                assert not row["inbox"]
        for choice, (node, glyph) in zip(decisions, VISITS, strict=True):
            assert choice.node == node and choice.selector_evaluated
            assert choice.selection.kind == "default" and choice.lag_reason is None
            assert choice.grammar_decision.allowed and choice.status == "applied"
            assert choice.requested_glyph == choice.applied_glyph == glyph
    finally:
        record.update(
            captures=[(node, glyph) for node, glyph, _ in captures],
            decisions=[asdict(d) for d in decisions],
            exit=_snapshot(graph),
            edges=tuple(graph.edges(data="weight")),
        )
        record_property("delayed_information", json.dumps(record))
