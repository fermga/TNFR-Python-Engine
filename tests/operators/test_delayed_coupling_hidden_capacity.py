"""Can B's entire declared history hide a change in a remote UM decision?"""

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
from tests.operators.test_delayed_coupling_action import NONFORM, SAMPLE
from tests.operators.test_dissonance_arrival_selection import _prepare_offer
from tests.operators.test_emission_triple_mutation import NODES, A, B, C
from tnfr.dynamics import selectors
from tnfr.dynamics.native_operator_observation import NativeOperatorDecision
from tnfr.operators.network_stage import _detached_stage_graph
from tnfr.research.delayed_coupling import run_delayed_coupling

ROOT = Path(__file__).resolve().parents[2] / "artifacts"
LOCAL_SHA = "da08eed87b04df0b2df080cc5363a49bafbd1d3397b85280c1a30c965e10805e"
ACTION_SHA = "423f2f1d2fd3634769051d9a6597016888018e3692bac26ec2eae2f23416331e"


def _read_reference(directory, digest, label):
    path = ROOT / directory / "result.xml"
    if not path.is_file():
        pytest.skip(f"Retained local reference is absent: {path}")
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest
    (entry,) = ElementTree.fromstring(raw).findall(f".//property[@name='{label}']")
    return json.loads(entry.attrib["value"])


def _json(value):
    """Compare detached records to the representation stored by JUnit."""
    return json.loads(json.dumps(value))


def _references():
    local = _read_reference("coupling-local-information-20261130", LOCAL_SHA, "unique")
    action = _read_reference("delayed-coupling-action-20261130", ACTION_SHA, "acquired")
    assert local["cuts"][0]["state"] == action["entry"]
    for cut, slot, decision in zip(
        local["cuts"][1:], action["cuts"], local["decisions"], strict=True
    ):
        assert (cut["node"], cut["glyph"]) == (slot["node"], slot["glyph"])
        assert cut["state"] == slot["state"]
        assert slot["selection"] == decision["selection"]
        assert slot["grammar"] == decision["grammar_decision"]
        assert slot["edges"] == _json(PATH)
        for n in (B, C):
            assert slot["stored_si"][n] == cut["local"]["members"][n]["stored_si"]
    assert action["nonform"] == NONFORM and action["use_memory"]
    assert local["batch"] == action["result"]["batch"]
    assert local["cuts"][1]["um"]["directions"][B]["admitted"]
    assert action["result"]["status"] == "coupled"
    return local, action


def _reference_a_si(cut):
    # A has just one neighbor and all phases lie on the same short arc.
    state = cut["state"]["state"]
    row = state[A]
    alpha, beta, gamma = cut["local"]["si_weights"]
    vfmax, dnfrmax = cut["local"]["si_maxima"]
    return (
        alpha * row["capacity"] / vfmax
        + beta * (1 - abs(row["phase"] - state[C]["phase"]) / math.pi)
        + gamma * (1 - abs(row["pressure"]) / dnfrmax)
    )


def test_identical_local_histories_with_different_remote_capacity(record_property):
    local, action = _references()
    graph = _prepare_offer(13 / 32)
    graph.remove_edge(A, B)
    graph.nodes[A]["delta_nfr"] = 1 / 32
    graph.nodes[B].update(EPI=25 / 64, theta=math.pi / 12, delta_nfr=1 / 2)
    graph.nodes[C].update(EPI=11 / 32, delta_nfr=5 / 512)
    assert tuple(graph) == NODES and tuple(graph.edges(data="weight")) == PATH
    captures = [(None, None, _detached_stage_graph(graph))]
    cuts = []
    evidence = dict(
        local_sha=LOCAL_SHA, action_sha=ACTION_SHA, nonform=NONFORM, cuts=cuts
    )
    boundary = selectors._NativeBatchObservation.boundary

    def capture(observer, phase, node=None):
        boundary(observer, phase, node)
        if phase == "post_dispatch":
            captures.append(
                (
                    node,
                    observer.fields[node]["applied_glyph"],
                    _detached_stage_graph(graph),
                )
            )
            if node == C:
                # B's earlier slot is complete. Use its actual decision fields,
                # materialized as the selector itself emits them on batch return.
                evidence["b_decision"] = _json(
                    asdict(NativeOperatorDecision(**observer.fields[B]))
                )

    try:
        with patch.object(selectors._NativeBatchObservation, "boundary", capture):
            result = run_delayed_coupling(graph, nonform=NONFORM)
        evidence["result"] = _json(asdict(result))
        assert tuple((n, glyph) for n, glyph, _ in captures[1:]) == VISITS
        assert evidence["b_decision"] == local["decisions"][1]
        for index, ((node, glyph, detached), retained) in enumerate(
            zip(captures, local["cuts"], strict=True)
        ):
            state = _json(_snapshot(detached))
            samples = {
                n: list(detached.nodes[n][SAMPLE])
                for n in detached
                if SAMPLE in detached.nodes[n]
            }
            cut = dict(node=node, glyph=glyph, state=state, samples=samples)
            cuts.append(cut)
            assert tuple(detached.edges(data="weight")) == PATH
            assert samples == (action["cuts"][index - 1]["samples"] if index else {})
            cut["local"] = _json(
                observe_local_information(_detached_stage_graph(detached))
            )
            assert cut["local"] == retained["local"]
            # All structural and grammatical rows, including the remote row,
            # match apart from A's capacity. The declared local view above
            # separately includes measured indices and population summaries.
            for n in NODES:
                reference_row = retained["state"]["state"][n]
                actual_row = state["state"][n]
                if n == A:
                    if index == 0:
                        assert (
                            reference_row["capacity"] == 17 / 32
                            and actual_row["capacity"] == 13 / 32
                        )
                    else:
                        assert actual_row["capacity"] == pytest.approx(
                            (13 / 32) * (1 + 1 / (8 * math.pi)), rel=0, abs=2**-50
                        )
                    assert {
                        **actual_row,
                        "capacity": reference_row["capacity"],
                    } == reference_row
                else:
                    assert actual_row == reference_row
            assert state["waits"] == retained["state"]["waits"]
            assert state["clock"] == retained["state"]["clock"] == 1
            if index in (1, 3):
                cut["um"] = observe_candidate_pair(detached)

        alpha = local["cuts"][1]["local"]["si_weights"][0]
        si_drop = alpha * (1 + 1 / (8 * math.pi)) * (1 / 8) / 6
        evidence["predicted_si_drop"] = si_drop
        ref_early = local["cuts"][1]["um"]
        assert _reference_a_si(local["cuts"][1]) == pytest.approx(
            ref_early["senses"][A], rel=0, abs=2**-50
        )
        for index, ref_weight in (
            (1, ref_early["directions"][B]["score"]),
            (3, action["result"]["edge_weight"]),
        ):
            retained = local["cuts"][index]
            actual = cuts[index]["um"]
            assert actual["senses"][A] == pytest.approx(
                _reference_a_si(retained) - si_drop, rel=0, abs=2**-50
            )
            assert {n: actual["senses"][n] for n in (B, C)} == retained["local"][
                "fresh_si"
            ]
            reading = actual["directions"][B]
            assert reading["grammar_allowed"] and reading["preconditions_allowed"]
            assert not reading["admitted"] and not reading["edge_proposed"]
            assert reading["score"] == pytest.approx(
                ref_weight - si_drop / 4, rel=0, abs=2**-50
            )
            assert reading["score"] < reading["threshold"] <= ref_weight

        ref_result = action["result"]
        for key in (
            "batch",
            "visits",
            "source",
            "neighbor",
            "prior_form",
            "current_form",
            "inferred_form",
            "score",
            "threshold",
        ):
            assert evidence["result"][key] == ref_result[key]
        assert result.score >= result.threshold and result.status == "edge_unavailable"
        assert result.stage is None and result.edge_weight is None
        assert tuple(graph.edges(data="weight")) == PATH
        assert _json(_snapshot(graph)) == cuts[-1]["state"]
        assert all(SAMPLE not in graph.nodes[n] for n in NODES)
    finally:
        evidence.update(
            captures=[(n, g) for n, g, _ in captures],
            exit=_snapshot(graph),
            exit_edges=tuple(graph.edges(data="weight")),
            residual_samples={
                n: graph.nodes[n][SAMPLE] for n in NODES if SAMPLE in graph.nodes[n]
            },
        )
        record_property("hidden_capacity", json.dumps(evidence))
