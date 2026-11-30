"""Read the four-support record independently of the engine and its producer."""

from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import pytest

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "artifacts/acquired-triangle-robustness-20261130"
PINNED = {
    "protocol.json": "0bd609da18dc569b3f752a0d2f8ed24ce4ea6b1c0f7edf84bcf02eb1ce8d5b1c",
    "source.zip": "38ac55793d2d81e086a096a9a6e7f5b14e17550fe3a334ad7f58d0a701bb9746",
    "result.xml": "d4b39e08a1e37d064f7a76968b32500949f1f1fa091cd44aab07b22c87ad7b64",
}
A, B, C = "core", "peer", "pressure_peer"
CUTS = {"intact": (), "loss_ab": (A, B), "loss_bc": (B, C), "loss_ac": (A, C)}
TRIANGLE = {frozenset(pair) for pair in ((A, B), (A, C), (B, C))}


def _authenticated(name, *, directory=EVIDENCE):
    path = directory / name
    if not path.is_file():
        pytest.skip(f"Local four-support evidence is unavailable: {name}")
    data = path.read_bytes()
    assert sha256(data).hexdigest() == PINNED[name], f"Digest mismatch: {name}"
    return data


def _edge_weights(edges):
    weights = {frozenset((u, v)): w for u, v, w in edges}
    assert len(weights) == len(edges) and all(len(edge) == 2 for edge in weights)
    return weights


def _separation(theta, phi):
    return abs(math.remainder(theta - phi, math.tau))


def _verify_resonance(read, before, after):
    node = before["node"]
    rows = before["state"]["state"]
    x = rows[node]["epi"]
    phase = rows[node]["phase"]
    assert read["node"] == node and read["target_epi"] == x
    assert read["target_phase"] == phase
    neighbors = [
        n
        for n in before["support"]["neighbors"][node]
        if _separation(rows[n]["phase"], phase) <= read["effective_limit"]
    ]
    assert read["neighbors"] == neighbors
    assert read["phases"] == [rows[n]["phase"] for n in neighbors]
    forms = [rows[n]["epi"] for n in neighbors]
    assert read["participant_forms"] == forms
    # This preparation uses hard clipping on [-1, 1] and rho = 1/(2 pi).
    expected = x if not forms else x + (math.fsum(forms) / len(forms) - x) / math.tau
    expected = min(1.0, max(-1.0, expected))
    assert after["state"]["state"][node]["epi"] == pytest.approx(
        expected, abs=2e-14, rel=0
    )


def _verify_um(arm, requests):
    response = arm["response"]
    calls = arm["um_calls"]
    assert len(calls) == int(len(requests) == 1)
    if not calls:
        assert response["status"] == (
            "ambiguous_requests" if requests else "no_request"
        )
        assert response["stage"] is None and not arm["proposals"] and not arm["scores"]
        return
    (call,) = calls
    assert call["targets"] == requests and call["strict"] is True
    assert call["explicit_partner"] is None and call["functional_links"] is True
    if response["status"] != "executed":
        assert response["status"] in ("grammar_rejected", "precondition_rejected")
        assert response["stage"] is None and "stage" not in call
        assert arm["exit_support"]["edges"] == call["support"]["edges"]
        return
    stage = response["stage"]
    assert stage == call["stage"] and stage["glyph"] == "UM"
    assert stage["nodes_processed"] == 1 and stage["schedule"] == "two_phase_jacobi"
    (proposal,) = arm["proposals"]
    (local,) = proposal["target_proposals"]
    assert [local["node"]] == requests == proposal["targets"]
    existing = _edge_weights(call["support"]["edges"])
    added = {}
    rows = call["before"]["nodal"]["state"]
    phases = {n: data["phase"] for n, data in rows.items()}
    for update in proposal["node_updates"]:
        if update["theta_after"] is not None:
            phases[update["node"]] = update["theta_after"]
    scores = iter(arm["scores"])
    for candidate in local["link_candidates"]:
        u, v = candidate["source"], candidate["target"]
        assert u == local["node"]
        xi, xj = (rows[n]["epi"] for n in (u, v))
        si, sj = (call["before"]["senses"][n] for n in (u, v))
        assert (xi, xj, si, sj) == tuple(
            candidate[k] for k in ("epi_source", "epi_target", "si_source", "si_target")
        )
        separation = _separation(phases[u], phases[v])
        if separation > local["effective_phase_limit"]:
            continue
        measured = next(scores)
        assert measured["candidate"] == candidate
        assert all(measured["phases"][n] == phases[n] for n in (u, v))
        phase = 1.0 - separation / math.pi
        score = (
            0.5 * phase
            + 0.25 * (1.0 - abs(xi - xj) / (abs(xi) + abs(xj) + 1e-9))
            + 0.25 * (1.0 - abs(si - sj))
        )
        assert measured["weight"] == pytest.approx(score, abs=2e-14, rel=0)
        edge = frozenset((u, v))
        if (
            measured["weight"] >= local["compatibility_threshold"]
            and edge not in existing
        ):
            added[edge] = measured["weight"]
    assert next(scores, None) is None
    proposed = _edge_weights(
        [(e["left"], e["right"], e["weight"]) for e in proposal["edges"]]
    )
    assert added == proposed
    assert _edge_weights(arm["exit_support"]["edges"]) == existing | proposed
    assert response["edge_created"] is bool(added)


def _verify_arm(name, prep, arm, comparison, prediction):
    acquisition = prep["acquired_support"]
    missing = frozenset(CUTS[name])
    assert frozenset(arm["removed"] or ()) == missing
    assert arm["entry"] == prep["common"]
    entry = arm["entry_support"]
    assert entry["nodes"] == acquisition["nodes"] == [A, B, C]
    assert entry["version"] > acquisition["version"]
    assert entry["edges"] == [
        row for row in acquisition["edges"] if frozenset(row[:2]) != missing
    ]
    assert entry["neighbors"] == {
        n: [v for v in neighbors if frozenset((n, v)) != missing]
        for n, neighbors in acquisition["neighbors"].items()
    }
    cuts = arm["native_cuts"]
    decisions = arm["decisions"]
    assert [(r["node"], r["cut"]) for r in cuts] == [
        (n, side) for n in entry["nodes"] for side in ("dispatch", "post_dispatch")
    ]
    bits = dict.fromkeys(
        (n for n in entry["nodes"] if len(entry["neighbors"][n]) == 1), False
    )
    reads = iter(arm["ra_reads"])
    visits = []
    for left, right, decision in zip(cuts[::2], cuts[1::2], decisions, strict=True):
        node = left["node"]
        glyph = decision["applied_glyph"]
        assert decision["node"] == node
        visits.append([node, glyph])
        if decision["status"] == "applied" and glyph == "RA":
            _verify_resonance(next(reads), left, right)
            if node in bits:
                bits[node] = (
                    left["state"]["state"][node]["epi"]
                    != right["state"]["state"][node]["epi"]
                )
    if arm["response"]["batch"]["receiver_applied"] != "RA":
        assert next(reads, None) is None
    assert arm["leaf_bits"] == bits
    requests = [n for n in entry["nodes"] if bits.get(n)]
    assert (
        arm["response"]["requests"] == requests and arm["response"]["visits"] == visits
    )
    _verify_um(arm, requests)
    if comparison is None:
        return
    assert comparison["prediction_matched"] is (requests == prediction)
    before = _edge_weights(entry["edges"])
    after = _edge_weights(arm["exit_support"]["edges"])
    assert comparison["triangle_present"] is (set(after) == TRIANGLE)
    assert comparison["missing_edge_present"] is (missing in after)
    assert comparison["missing_edge_weight"] == after.get(missing)
    assert comparison["surviving_weights_preserved"] is all(
        after.get(k) == w for k, w in before.items()
    )
    supports = [r["support"] for r in cuts] + [
        call["support"] for call in arm["um_calls"]
    ]
    stationary = all(
        s[k] == entry[k] for s in supports for k in ("edges", "nodes", "neighbors")
    )
    assert comparison["native_support_held"] is stationary
    acquired = (
        stationary
        and any(
            frozenset((e["left"], e["right"])) == missing
            for stage in arm["proposals"]
            for e in stage["edges"]
        )
        and arm["response"]["status"] == "executed"
        and missing in after
    )
    assert comparison["missing_edge_created_by_um"] is acquired
    t = arm["entry"]["nodal"]["clock"]
    assert comparison["clock_held"] is (
        all(s["state"]["clock"] == t for s in cuts)
        and arm["exit"]["nodal"]["clock"] == t
    )


def test_retained_triangle_protocol_and_responses():
    protocol = _authenticated("protocol.json")
    declaration = json.loads(protocol)
    assert declaration["node_visit_order"] == [A, B, C]
    assert [arm["id"] for arm in declaration["arms"]] == list(CUTS)
    with ZipFile(BytesIO(_authenticated("source.zip"))) as archive:
        manifest = json.loads(archive.read("SOURCE_MANIFEST.json"))["files"]
        assert manifest["protocol.json"] == PINNED["protocol.json"]
        assert archive.read("protocol.json") == protocol
        assert "tests/operators/test_acquired_triangle_robustness.py" in manifest
        assert "src/tnfr/research/resonance_coupling.py" in manifest
        for member, digest in manifest.items():
            assert sha256(archive.read(member)).hexdigest() == digest, member
    (case,) = ElementTree.fromstring(_authenticated("result.xml")).findall(
        ".//testcase"
    )
    assert case.get("name") == "test_acquired_triangle_single_edge_losses"
    items = case.findall("./properties/property")
    props = {p.attrib["name"]: json.loads(p.attrib["value"]) for p in items}
    assert len(props) == len(items)
    recorded = [name for name in props if name in CUTS]
    assert list(CUTS)[: len(recorded)] == recorded
    failed = any(case.find(tag) is not None for tag in ("failure", "error", "skipped"))
    completed = [
        name
        for name in recorded
        if "response" in props[name] and "exit_support" in props[name]
    ]
    assert completed == recorded[: len(completed)]
    if completed:
        prep = props["preparation"]
        acquired = _edge_weights(prep["acquired_support"]["edges"])
        known = declaration["known_reference"]
        assert acquired == {
            frozenset((A, B)): known["original_acquired_ab"],
            frozenset((A, C)): 1.0,
            frozenset((B, C)): 1.0,
        }
        assert prep["prior_control_xml_sha256"] == known["sha256"]
    for protocol_arm in declaration["arms"][: len(completed)]:
        name = protocol_arm["id"]
        prediction = [
            declaration["labels"][label] for label in protocol_arm["predicted_requests"]
        ]
        _verify_arm(
            name,
            props["preparation"],
            props[name],
            props.get("comparison", {}).get(name),
            prediction,
        )
    if failed:
        pytest.skip(
            f"Authenticated technical stop. Verified completed prefix {completed}; remaining arms have no full evaluation"
        )
    assert recorded == list(CUTS)
    assert completed == recorded and set(props["comparison"]) == set(CUTS)


def test_missing_record_and_changed_bytes_have_distinct_outcomes(tmp_path):
    with pytest.raises(pytest.skip.Exception, match="unavailable"):
        _authenticated("result.xml", directory=tmp_path)
    (tmp_path / "result.xml").write_bytes(b"<testsuite/>")
    with pytest.raises(AssertionError, match="Digest mismatch"):
        _authenticated("result.xml", directory=tmp_path)


def test_resonance_reader_detects_a_changed_post_dispatch_form():
    rows = {A: {"epi": 0.25, "phase": 0.0}, B: {"epi": 0.75, "phase": 0.0}}
    left = {"node": A, "state": {"state": rows}, "support": {"neighbors": {A: [B]}}}
    read = {
        "node": A,
        "target_epi": 0.25,
        "target_phase": 0.0,
        "effective_limit": 0.1,
        "neighbors": [B],
        "phases": [0.0],
        "participant_forms": [0.75],
    }
    post = {"epi": 0.25 + 0.5 / math.tau}
    right = {"state": {"state": {A: post}}}
    _verify_resonance(read, left, right)
    post["epi"] = 0.25
    with pytest.raises(AssertionError):
        _verify_resonance(read, left, right)
