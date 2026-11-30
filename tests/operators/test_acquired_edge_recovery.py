"""Can a leaf re-form a removed edge under the same one-shot response law?"""

import subprocess
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import pytest

from tests.operators.test_coupling_crossing_cuts import PATH, VISITS
from tests.operators.test_emission_triple_mutation import A, B, C, NODES
from tnfr.operators.network_stage import TWO_PHASE_JACOBI
from tnfr.utils.io import json_loads

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "artifacts/acquired-edge-recovery-20261130"
REFERENCE_SHA = "bad8b04d13ce1d6cef8b60f150cf452dbcff99f084f9f4bebf78343a52d565c6"
ARCHIVE_SHA = "a8f712d42c1de0b128719c408fdd5ebe2ed944effa5103ebcbbebb1d7e8258bc"


CONTROLS = ROOT / "artifacts/acquired-edge-recovery-controls-20261130"
CONTROLS_SHA = "0c794cd555e0b3afd737dd37ffce44c1d6b502d1b54b85fc468b55c3c7183c8e"
CONTROLS_ARCHIVE_SHA = (
    "f319af1e1fc70f671b9f0f1323a62e914744b16beb40ff33748ea24659b77bb7"
)


def _authenticated(path, digest):
    if not path.is_file():
        pytest.skip(f"Retained recovery evidence is absent: {path}")
    data = path.read_bytes()
    assert (
        sha256(data).hexdigest() == digest
    ), f"Retained recovery digest differs: {path}"
    return data


def _check_step(before, after, suffix, window):
    assert after["history"] == (before["history"] + suffix)[-window:]
    assert after["step"] == before["step"] + len(suffix)


def _check_trace(record, enabled, window):
    """Check fresh and retained data in their common JSON representation."""
    response = record["response"]
    cuts = record["native_cuts"]
    assert [(v["node"], v["cut"]) for v in cuts] == [
        (n, side) for n in NODES for side in ("dispatch", "post_dispatch")
    ]
    assert response["visits"] == [list(v) for v in VISITS]
    assert (
        not response["batch"]["contributions"] and response["batch"]["receiver"] is None
    )
    path_edges = [list(e) for e in PATH]
    assert all(v["support"] == path_edges for v in cuts)
    decisions = record["second_decisions"]
    for choice, (node, glyph) in zip(decisions, VISITS, strict=True):
        assert choice["node"] == node and choice["selector_evaluated"]
        assert choice["lag_reason"] is None and choice["selection"]["kind"] == "default"
        assert (
            choice["selection"]["normalized_metrics"][0] == cuts[0]["stored_si"][node]
        )
        assert (
            choice["selection"]["base_candidate"] == choice["requested_glyph"] == glyph
        )
        assert (
            choice["grammar_decision"]["allowed"] and choice["applied_glyph"] == glyph
        )
    assert [(v["node"], v["neighbors"]) for v in record["ra_reads"]] == [
        (A, [C]),
        (C, [B, A]),
    ]
    assert cuts[0]["state"]["state"][A]["epi"] == pytest.approx(
        0.2897887357729738, rel=0, abs=2e-14
    )
    assert cuts[1]["state"]["state"][A]["epi"] == pytest.approx(
        0.31919729024738713, rel=0, abs=2e-14
    )
    returned = cuts[-1]["state"]
    assert returned["state"][B]["epi"] == 25 / 64
    assert returned["state"][C]["epi"] == pytest.approx(
        0.4555241320318057, rel=0, abs=2e-14
    )
    assert record["exit"]["clock"] == returned["clock"] == 1
    assert record["exit"]["waits"] == returned["waits"]
    assert response["requests"] == ([A] if enabled else [])
    assert response["source"] == (A if enabled else None)
    assert response["edge_created"] is enabled
    edges = {frozenset((u, v)): w for u, v, w in record["exit_edges"]}
    assert len(edges) == len(record["exit_edges"]) == 2 + int(enabled)
    assert (frozenset((A, B)) in edges) is enabled
    assert edges[frozenset((A, C))] == edges[frozenset((B, C))] == 1
    if not enabled:
        assert record["pending_at_return"] is None
        assert response["status"] == "disabled" and response["stage"] is None
        assert not record["um_calls"] and not record["proposals"]
        assert record["exit"] == returned and record["exit_edges"] == path_edges
        return

    assert record["pending_at_return"] == {A: True, B: False}
    assert response["status"] == "executed"
    committed = response["stage"]
    assert (
        committed["glyph"],
        committed["schedule"],
        committed["nodes_processed"],
    ) == ("UM", TWO_PHASE_JACOBI, 1)
    (call,) = record["um_calls"]
    assert call["state"] == returned
    assert (call["fresh_si"][A], call["fresh_si"][B]) == pytest.approx(
        (0.3059114103870269, 0.9275407997336292), rel=0, abs=2e-13
    )
    (stage,) = record["proposals"]
    (target,) = stage["target_proposals"]
    (candidate,) = target["link_candidates"]
    (edge,) = stage["edges"]
    assert target["node"] == A and target["compatible_neighbors"] == [C]
    assert (candidate["source"], candidate["target"]) == (A, B)
    assert (candidate["si_source"], candidate["si_target"]) == (
        call["fresh_si"][A],
        call["fresh_si"][B],
    )
    rows = returned["state"]
    assert (candidate["epi_source"], candidate["epi_target"]) == (
        rows[A]["epi"],
        rows[B]["epi"],
    )
    assert {edge["left"], edge["right"]} == {A, B}
    weight = edges[frozenset((A, B))]
    assert weight == edge["weight"] and weight >= target["compatibility_threshold"]
    assert weight == pytest.approx(call["predicted_from_inputs"], rel=0, abs=2e-14)
    assert weight == pytest.approx(0.7783966355194711, rel=0, abs=2e-13)
    for node in NODES:
        final = record["exit"]["state"][node]
        extra = ["UM"] if node == A else []
        _check_step(rows[node], final, extra, window)
    assert len(rows[A]["history"]) == window and rows[A]["step"] == 7
    assert record["exit"]["state"][A]["step"] == 8
    record["recovered_weight"] = weight


@pytest.fixture(scope="module")
def reference_arm():
    """Read the consumed arm and its source without executing an operator."""
    xml, archive = REFERENCE / "result.xml", REFERENCE / "source-overlay.zip"
    archive_bytes = _authenticated(archive, ARCHIVE_SHA)
    raw = _authenticated(xml, REFERENCE_SHA)
    (case,) = ElementTree.fromstring(raw).findall(".//testcase")
    assert case.get("name") == "test_local_resonance_recovers_the_removed_adjacency"
    (failure,) = case.findall("failure")
    assert (
        '>           assert record["exit"]["state"][node]["history"] == rows[node]["history"] + extra'
        in failure.text
    )
    (property_,) = case.findall("./properties/property")
    assert property_.get("name") == "removed_enabled"
    arm = json_loads(property_.attrib["value"])
    with ZipFile(BytesIO(archive_bytes)) as source:
        manifest = json_loads(source.read("SOURCE_OVERLAY_MANIFEST.json"))
        base = manifest["base"]
        assert base == "f24cb5acfd9bc7013fc819adddbdecbebcba2e08"

        def frozen(path):
            if path in manifest["files"]:
                data = source.read(path)
                assert sha256(data).hexdigest() == manifest["files"][path]
                return data
            assert path not in manifest["deleted"]
            return subprocess.check_output(["git", "show", f"{base}:{path}"], cwd=ROOT)

        # The archived preparation injected the defaults and did not override
        # this key anywhere in the fixture chain or supply a window to UM.
        assert b"GLYPH_HYSTERESIS_WINDOW: int = 7" in frozen(
            "src/tnfr/config/defaults_core.py"
        )
        assert b"inject_defaults(graph)" in frozen(
            "tests/operators/test_emission_episode_admission.py"
        )
        for owner in (
            "test_emission_episode_admission",
            "test_emission_triple_mutation",
            "test_dissonance_arrival_growth",
            "test_dissonance_arrival_selection",
            "test_acquired_edge_form_response",
            "test_acquired_edge_recovery",
        ):
            assert b"GLYPH_HYSTERESIS_WINDOW" not in frozen(
                f"tests/operators/{owner}.py"
            )
    _check_trace(arm, True, 7)
    return arm


@pytest.fixture(scope="module")
def control_arms():
    """Read each later control even when the first archive is unavailable."""
    _authenticated(CONTROLS / "source-overlay.zip", CONTROLS_ARCHIVE_SHA)
    raw = _authenticated(CONTROLS / "result.xml", CONTROLS_SHA)
    (case,) = ElementTree.fromstring(raw).findall(".//testcase")
    assert case.get("name") == "test_local_resonance_recovers_the_removed_adjacency"
    assert all(case.find(tag) is None for tag in ("failure", "error", "skipped"))
    properties = case.findall("./properties/property")
    assert [p.get("name") for p in properties] == [
        "retained_removed_enabled_sha256",
        "removed_disabled",
        "never_created_enabled",
    ]
    assert properties[0].attrib["value"] == REFERENCE_SHA
    records = {}
    for entry, enabled in zip(properties[1:], (False, True), strict=True):
        arm = json_loads(entry.attrib["value"])
        assert arm["execution_window"] == 7
        _check_trace(arm, enabled, 7)
        records[entry.attrib["name"]] = arm
    return records


def test_saved_first_arm_keeps_original_outcome(reference_arm):
    assert reference_arm["response"]["edge_created"]


def test_saved_controls_keep_both_outcomes(control_arms):
    assert not control_arms["removed_disabled"]["response"]["edge_created"]
    assert control_arms["never_created_enabled"]["response"]["edge_created"]


def test_local_resonance_recovers_the_removed_adjacency(reference_arm, control_arms):
    """Compare all three authenticated arms without executing an operator."""
    repaired = reference_arm
    for arm in control_arms.values():
        for key in ("repair_entry", "native_cuts", "ra_reads", "second_decisions"):
            assert arm[key] == repaired[key]
    comparison = control_arms["never_created_enabled"]
    for key in ("um_calls", "proposals", "recovered_weight", "exit", "exit_edges"):
        assert comparison[key] == repaired[key]
    original = next(
        w for u, v, w in repaired["first"]["acquired_edges"] if {u, v} == {A, B}
    )
    assert repaired["recovered_weight"] > original


def test_recovery_evidence_is_optional_and_authenticated(tmp_path):
    path = tmp_path / "result.xml"
    digest = sha256(b"synthetic").hexdigest()
    with pytest.raises(pytest.skip.Exception, match="absent"):
        _authenticated(path, digest)
    path.write_bytes(b"synthetic")
    assert _authenticated(path, digest) == b"synthetic"
    path.write_bytes(b"altered")
    with pytest.raises(AssertionError, match="digest differs"):
        _authenticated(path, digest)


def test_recovery_suffix_retains_window_separately_from_absolute_step():
    previous = {"history": ["AL", "IL", "OZ", "IL", "RA", "IL", "RA"], "step": 7}
    suffix = previous["history"][1:] + ["UM"]
    _check_step(previous, {"history": suffix, "step": 8}, ["UM"], 7)
    for invalid in (
        {"history": previous["history"] + ["UM"], "step": 8},
        {"history": suffix, "step": 7},
    ):
        with pytest.raises(AssertionError):
            _check_step(previous, invalid, ["UM"], 7)
