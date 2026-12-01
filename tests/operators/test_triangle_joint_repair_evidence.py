"""Read the joint repair record independently of the engine and its producer.

The prediction and the decision rule live in ``_triangle_joint_repair_rule``,
which was frozen with the protocol and is compared here with its archived
bytes. The archive and result digests and the verdict are entered once, when
the single attempt completes.
"""

import json
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from xml.etree import ElementTree
from zipfile import ZipFile

import pytest

from tests.operators._triangle_joint_repair_rule import (
    TOL,
    A,
    B,
    C,
    _gap,
    classify,
    predict,
)
from tests.operators.test_acquired_triangle_evidence import (
    CUTS,
    EVIDENCE,
    ROOT,
    _authenticated,
)
from tests.operators.test_triangle_directional_evidence import DIRECTIONAL
from tests.operators.test_triangle_directional_evidence import (
    RESULT_SHA as DIRECTIONAL_SHA,
)
from tnfr.research.frozen_source import working_source_drift

JOINT = EVIDENCE.parent / "acquired-triangle-joint-repair-20261201"
RULE = "tests/operators/_triangle_joint_repair_rule.py"
LAW = "src/tnfr/research/resonance_coupling.py"
PINNED = {
    "protocol.json": "e34049fc117311b47238b48f2a6e72d08b0017d50a23b997acf061112567f5d7",
    "source.zip": "d4f6db98860a9cb81399b233f745c9b4c211508a88b2b277acc5521d3cde4d00",
    "result.xml": "0e479acd0547686dbeca4d71a6e7b12580db307a0feed6778fe126cf5fb02c55",
}
VERDICT = "repaired_as_predicted"


def _retained(name):
    if PINNED[name] is None:
        pytest.skip(f"The joint repair record has no retained {name} yet")
    path = JOINT / name
    if not path.is_file():
        pytest.skip(f"Local joint repair evidence is unavailable: {name}")
    data = path.read_bytes()
    assert sha256(data).hexdigest() == PINNED[name], f"Digest mismatch: {name}"
    return data


def _case(xml):
    (case,) = ElementTree.fromstring(xml).findall(".//testcase")
    rows = case.findall("./properties/property")
    props = {p.attrib["name"]: json.loads(p.attrib["value"]) for p in rows}
    assert len(props) == len(rows)
    failed = any(case.find(tag) is not None for tag in ("error", "failure", "skipped"))
    return props, failed


def _evidence():
    protocol = _retained("protocol.json")
    origin, origin_failed = _case(_authenticated("result.xml"))
    assert not origin_failed and set(CUTS) <= set(origin)
    path = DIRECTIONAL / "result.xml"
    if not path.is_file():
        pytest.skip("Local directional proposal evidence is unavailable")
    data = path.read_bytes()
    assert sha256(data).hexdigest() == DIRECTIONAL_SHA
    directional, directional_failed = _case(data)
    assert not directional_failed
    return json.loads(protocol), origin, directional


def test_protocol_prediction_follows_from_the_two_singleton_records():
    protocol, origin, directional = _evidence()
    prediction = predict(directional)
    declared = protocol["prediction"]
    cut = origin["loss_ac"]["native_cuts"][-1]["state"]["state"]
    assert {n: row["phase"] for n, row in cut.items()} == prediction["phases_before"]
    assert declared["merged_phase"] == pytest.approx(
        {B: prediction["writes"][B]["theta_after"]}, abs=TOL, rel=0
    )
    for leaf in (A, C):
        for key, value in prediction["writes"][leaf].items():
            assert declared["target_writes"][leaf][key] == pytest.approx(
                value, abs=TOL, rel=0
            )
        separation = _gap(
            prediction["writes"][leaf]["theta_after"],
            prediction["writes"][B]["theta_after"],
        )
        assert separation <= prediction["limit"]
    assert declared["ac_gap"] == pytest.approx(prediction["gap"], abs=TOL, rel=0)
    assert declared["ac_weight"] == pytest.approx(prediction["weight"], abs=TOL, rel=0)
    assert prediction["gap"] <= prediction["limit"]
    assert prediction["weight"] >= prediction["threshold"]
    assert protocol["tolerance"] == TOL


def test_retained_joint_repair():
    protocol, origin, directional = _evidence()
    with ZipFile(BytesIO(_retained("source.zip"))) as archive:
        manifest = json.loads(archive.read("SOURCE_MANIFEST.json"))["files"]
        assert archive.read("protocol.json") == _retained("protocol.json")
        for member in (RULE, LAW, protocol["test"].split("::")[0]):
            assert member in manifest
        for member, digest in manifest.items():
            assert sha256(archive.read(member)).hexdigest() == digest, member
        frozen_rule = {RULE: archive.read(RULE)}
    # The rule applied below is the one frozen before the response existed.
    assert working_source_drift(ROOT, frozen_rule) == ()
    report, failed = _case(_retained("result.xml"))
    outcome = classify(predict(directional), origin, report)
    assert outcome["verdict"] == VERDICT, outcome
    if failed:
        assert VERDICT in ("undetermined", "obstructed")
    if VERDICT == "repaired_as_predicted":
        assert all(outcome["checks"].values()) and not failed
        recorded = report["controls"]
        assert set(recorded) >= {"preparation", "intact", "loss_ab", "loss_bc"}
        assert "loss_ac_inputs" in recorded
        assert all(row["max_abs_deviation"] <= TOL for row in recorded.values())


def _synthetic():
    """Hand-made records with the consumed shape; no engine value is used."""
    rows = {
        A: dict(epi=0.25, kind="form", phase=0.0, capacity=1.0, pressure=0.5),
        B: dict(epi=0.5, kind="form", phase=0.2, capacity=2.0, pressure=0.25),
        C: dict(epi=0.75, kind="form", phase=0.1, capacity=1.5, pressure=0.125),
    }
    for row in rows.values():
        row["history"] = ["AL", "IL", "OZ", "IL", "RA", "UM", "RA"]
    state = dict(state=rows, waits={"since_AL": {A: 2}}, clock=1.0)
    support = dict(
        nodes=[A, B, C],
        edges=[[A, B, 0.75], [B, C, 1.0]],
        neighbors={A: [B], B: [C, A], C: [B]},
        version=3,
    )
    senses = {A: 0.25, B: 0.5, C: 0.375}
    response = dict(batch={}, visits=[[A, "RA"]], requests=[A, C])
    inputs = dict(
        removed=[A, C],
        entry_support=support,
        entry={},
        native_cuts=[dict(state=state)],
        ra_reads=[],
        decisions=[],
        leaf_bits={A: True, C: True},
    )
    control = dict(inputs, response={}, exit={}, exit_support=support)
    origin = dict(
        preparation={"common": 1.0},
        intact=control,
        loss_ab=control,
        loss_bc=control,
        loss_ac=dict(inputs, response=dict(response, status="ambiguous_requests")),
    )
    writes = {
        A: dict(theta_after=0.05, vf_after=1.25, dnfr_after=0.4),
        B: dict(theta_after=0.15, vf_after=None, dnfr_after=None),
        C: dict(theta_after=0.125, vf_after=1.75, dnfr_after=0.1),
    }
    prediction = dict(
        phases_before={n: row["phase"] for n, row in rows.items()},
        senses=senses,
        writes=writes,
        weight=0.875,
        threshold=0.75,
    )
    stage = dict(glyph="UM", schedule="two_phase_jacobi", nodes_processed=2)
    after = deepcopy(state)
    for node, row in writes.items():
        later = after["state"][node]
        later["phase"] = row["theta_after"]
        if node != B:
            later.update(capacity=row["vf_after"], pressure=row["dnfr_after"])
            later["history"] = later["history"][1:] + ["UM"]
    candidates = [
        dict(candidate=dict(source=s, target=t), weight=0.875)
        for s, t in ((A, C), (C, A))
    ]
    updates = [dict(node=n, **row) for n, row in writes.items()]
    edge = dict(left=A, right=C, weight=0.875)
    arm = dict(
        inputs,
        response=dict(response, status="executed", source=None, stage=stage),
        um_calls=[
            dict(
                targets=[A, C],
                strict=True,
                explicit_partner=None,
                functional_links=True,
                before=dict(nodal=state, senses=senses),
                support=support,
                stage=stage,
            )
        ],
        proposals=[dict(targets=[A, C], node_updates=updates, edges=[edge])],
        scores=candidates,
        exit=dict(nodal=after),
        exit_support=dict(
            support,
            edges=support["edges"] + [[A, C, 0.875]],
            neighbors={A: [B, C], B: [C, A], C: [B, A]},
        ),
        order_control=[
            dict(
                targets=[A, C],
                reversed_targets=[C, A],
                reversed_node_updates=deepcopy(updates),
                reversed_edges=[dict(edge)],
            )
        ],
    )
    report = dict(
        preparation={"common": 1.0},
        intact=control,
        loss_ab=control,
        loss_bc=control,
        loss_ac=arm,
    )
    return prediction, origin, report


def _verdict(change):
    prediction, origin, report = _synthetic()
    report = deepcopy(report)
    change(report["loss_ac"])
    return classify(prediction, origin, report)["verdict"]


def _unexecuted(arm, **failure):
    del arm["response"]
    arm["exit_support"] = arm["entry_support"]
    if failure:
        arm["failure"] = failure


def test_decision_rule_admits_rounding_within_the_declared_tolerance():
    assert _verdict(lambda arm: None) == "repaired_as_predicted"

    def rounded(arm):
        arm["native_cuts"][-1]["state"]["state"][A]["phase"] += 1e-13
        arm["scores"][1]["weight"] -= 1e-13

    assert _verdict(rounded) == "repaired_as_predicted"


def test_decision_rule_names_obstruction_different_writes_and_order():
    def rejected(arm):
        arm["response"]["status"] = "grammar_rejected"
        arm["exit_support"] = arm["entry_support"]

    def final_gate(arm):
        _unexecuted(
            arm,
            type="TNFRValueError",
            message="Coupling merged phase would violate the final U3 gate",
        )

    def postcondition(arm):
        _unexecuted(
            arm,
            type="RuntimeError",
            message="the requested Coupling did not execute exactly",
        )

    def absent(arm):
        arm["exit_support"] = arm["entry_support"]
        arm["proposals"][0]["edges"].clear()
        arm["order_control"][0]["reversed_edges"].clear()

    def reweighted(arm):
        for row in (arm["proposals"][0], arm["order_control"][0]):
            row["edges" if "edges" in row else "reversed_edges"][0]["weight"] += 1e-9

    def moved_hub(arm):
        arm["exit"]["nodal"]["state"][B]["capacity"] = 2.5

    def reordered_neighbors(arm):
        arm["exit_support"]["neighbors"][A] = [C, B]

    def lower_score(arm):
        arm["scores"][0]["weight"] = 0.875 - 1e-9

    def reversed_edge(arm):
        arm["order_control"][0]["reversed_edges"][0]["weight"] = 0.5

    def reversed_write(arm):
        arm["order_control"][0]["reversed_node_updates"].pop()

    assert [_verdict(c) for c in (rejected, final_gate, postcondition, absent)] == [
        "obstructed"
    ] * 4
    assert {
        _verdict(c) for c in (reweighted, moved_hub, reordered_neighbors, lower_score)
    } == {"repaired_with_different_writes"}
    assert {_verdict(c) for c in (reversed_edge, reversed_write)} == {"order_dependent"}


def test_decision_rule_leaves_missing_or_inconsistent_evidence_undetermined():
    def instrument(arm):
        _unexecuted(arm, type="AttributeError", message="observer failed")

    def input_gate(arm):
        _unexecuted(arm, type="ControlDeviation", message="loss_ac.inputs")

    def silent(arm):
        _unexecuted(arm)

    def gate_without_exit(arm):
        _unexecuted(
            arm,
            type="RuntimeError",
            message="the requested Coupling did not execute exactly",
        )
        del arm["exit_support"]

    def rejected_with_edge(arm):
        arm["response"]["status"] = "precondition_rejected"

    def failed_after_response(arm):
        arm["failure"] = dict(type="KeyError", message="exit")

    def changed_inputs(arm):
        arm["leaf_bits"][C] = False

    def singleton(arm):
        arm["um_calls"][0]["targets"] = [A]

    def no_call(arm):
        arm["um_calls"].clear()

    def unfinished(arm):
        arm["response"]["status"] = "requested"

    def other_requests(arm):
        arm["response"]["requests"] = [A]

    def no_order_row(arm):
        del arm["order_control"]

    def no_reversed_edges(arm):
        del arm["order_control"][0]["reversed_edges"]

    def unavailable_order(arm):
        arm["order_control"][0] = dict(targets=[A, C], unavailable="mirror failed")

    def two_order_rows(arm):
        arm["order_control"].append({})

    changes = (
        instrument,
        input_gate,
        silent,
        gate_without_exit,
        rejected_with_edge,
        failed_after_response,
        changed_inputs,
        singleton,
        no_call,
        unfinished,
        other_requests,
        no_order_row,
        no_reversed_edges,
        unavailable_order,
        two_order_rows,
    )
    assert {change.__name__: _verdict(change) for change in changes} == {
        change.__name__: "undetermined" for change in changes
    }
    prediction, origin, report = _synthetic()
    report["loss_ab"] = dict(report["loss_ab"], exit={"changed": True})
    assert classify(prediction, origin, report)["verdict"] == "undetermined"


def test_stored_booleans_cannot_replace_the_reversed_read():
    def contradict(arm):
        row = arm["order_control"][0]
        row.update(same_node_updates=True, same_edges=True)
        row["reversed_edges"][0]["weight"] = 0.5

    assert _verdict(contradict) == "order_dependent"
