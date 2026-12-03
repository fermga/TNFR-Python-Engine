"""Read the ring loss record independently of the engine and its producer.

The prediction and the decision rule live in ``_ring_loss_rule`` and in the
arithmetic model, both frozen with the protocol and compared here with their
archived bytes. The archive and result digests, the verdicts and whether the
attempt ended with an error were entered once, when the single attempt
completed. Without the local record the two tests of the retained record
skip. The rule is also exercised on hand-made records.
"""

import ast
import json
import math
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

import pytest

from tests.operators import _ring_loss_executed_model as model
from tests.operators import _ring_loss_rule as rule
from tests.operators.test_acquired_triangle_evidence import EVIDENCE, ROOT
from tests.operators.test_triangle_joint_repair_evidence import _case
from tests.operators.test_triangle_joint_repair_evidence import _retained as _joint
from tnfr.research.frozen_source import working_source_drift

RING = EVIDENCE.parent / "ring-loss-response-20261202"
RULE = "tests/operators/_ring_loss_rule.py"
MODEL = "tests/operators/_ring_loss_executed_model.py"
LAW = "src/tnfr/research/resonance_coupling.py"
PINNED = {
    "protocol.json": "656c07cd862eb01bc0f273fac9f27f49cfd95a89a88e6e76185aa1839ff0c196",
    "source.zip": "410be6064d7d323ce407543099dfac95c9dd52a9a65985554b8477bbfaf0af3d",
    "result.xml": "42cfce3cebc3c94345b57ac54c294694d80e8d24bc30147b304af3cea9626581",
}
VERDICT = "as_predicted"
ARM_VERDICTS = {
    "above": "as_predicted",
    "below": "as_predicted",
    "five": "as_predicted",
    "edge_high_out": "as_predicted",
    "edge_high_in": "as_predicted",
    "edge_low_out": "as_predicted",
    "edge_low_in": "as_predicted",
    "outside": "as_predicted",
    "inside": "as_predicted",
    "second_six": "as_predicted",
    "second_seven_low": "as_predicted",
    "second_seven_high": "as_predicted",
}
# Whether the recorded test case carries an error, a failure or a skip.
FAILED = False


def _retained(name):
    if PINNED[name] is None:
        pytest.skip(f"The ring loss record has no retained {name} yet")
    path = RING / name
    if not path.is_file():
        pytest.skip(f"Local ring loss evidence is unavailable: {name}")
    data = path.read_bytes()
    assert sha256(data).hexdigest() == PINNED[name], f"Digest mismatch: {name}"
    return data


def _plain(tree):
    return json.loads(json.dumps(tree, allow_nan=False))


def test_protocol_holds_the_prediction_of_the_frozen_rule():
    protocol = json.loads(_retained("protocol.json"))
    assert protocol["tolerance"] == rule.TOL
    assert protocol["declared_gates"] == _plain(rule.DECLARED_GATES)
    assert protocol["gates"] == _plain(rule.GATES)
    assert [row["id"] for row in protocol["arms"]] == list(rule.ARMS)
    for row in protocol["arms"]:
        declared = rule.arm(row["id"])
        assert row["declaration"] == _plain(declared)
        prediction = _plain(rule.predict(declared))
        assert rule.differences(protocol["prediction"][row["id"]], prediction) == []
        assert rule.differences(prediction, protocol["prediction"][row["id"]]) == []


def test_retained_ring_loss_response():
    protocol = json.loads(_retained("protocol.json"))
    with ZipFile(BytesIO(_retained("source.zip"))) as archive:
        manifest = json.loads(archive.read("SOURCE_MANIFEST.json"))["files"]
        assert archive.read("protocol.json") == _retained("protocol.json")
        for member in (RULE, MODEL, LAW, protocol["test"].split("::")[0]):
            assert member in manifest
        for member, digest in manifest.items():
            assert sha256(archive.read(member)).hexdigest() == digest, member
        frozen = {name: archive.read(name) for name in (RULE, MODEL)}
    # The rule applied below is the one frozen before the response existed.
    assert working_source_drift(ROOT, frozen) == ()
    origin, origin_failed = _case(_joint("result.xml"))
    assert not origin_failed
    report, failed = _case(_retained("result.xml"))
    assert failed is FAILED
    outcome = rule.classify(origin, report)
    assert outcome["verdict"] == VERDICT, outcome
    verdicts = {name: row["verdict"] for name, row in outcome["arms"].items()}
    assert verdicts == ARM_VERDICTS, outcome
    if VERDICT == "as_predicted":
        assert all(outcome["controls"].values())
        assert all(all(row["checks"].values()) for row in outcome["arms"].values())


# The frozen rule on its own -----------------------------------------------------
def test_rule_and_model_read_no_engine_producer_or_file():
    allowed = {"math", "statistics", "tests.operators"}
    for name in (RULE, MODEL):
        tree = ast.parse((ROOT / name).read_bytes())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert {alias.name for alias in node.names} <= allowed, name
            elif isinstance(node, ast.ImportFrom):
                assert node.module in allowed and node.level == 0, name
                if node.module == "tests.operators":
                    assert [a.name for a in node.names] == ["_ring_loss_executed_model"]
            elif isinstance(node, ast.Name):
                assert node.id not in ("open", "exec", "eval", "__import__"), name


def _calls(name):
    sequences = rule.predict(rule.arm(name))["sequences"]
    return {row["label"]: row for sequence in sequences for row in sequence["calls"]}


def _glyphs(row):
    return {node: glyph for node, glyph in row["visits"]}


def _resonant(row):
    return sorted(node for node, glyph in _glyphs(row).items() if glyph == "RA")


def test_declared_arms_realize_the_statements_of_the_program():
    """Each arm against the statement it was declared for, in closed form."""
    kappa, push = model.RA_PHASE, model.UM_PUSH
    low, high = model.band(6, rule.RHO)
    floor = model.intact_floor(rule.RHO)
    capacity = {name: rule.arm(name)["u"] for name in rule.ARMS}
    assert capacity["below"] < floor <= capacity["edge_low_out"] < low
    assert low <= capacity["edge_low_in"] < capacity["outside"]
    assert capacity["outside"] < capacity["edge_high_in"] < high
    assert high <= capacity["edge_high_out"] < capacity["above"]
    assert capacity["inside"] == capacity["outside"]
    assert low <= capacity["second_six"] < high
    for name in ("five", "second_seven_low", "second_seven_high"):
        inside = model.band(rule.arm(name)["n"], rule.RHO)
        assert inside[0] <= capacity[name] < inside[1]
    # Each edge is bracketed within one hundredth of the band's width.
    for name, edge in (
        ("edge_low_out", low),
        ("edge_low_in", low),
        ("edge_high_out", high),
        ("edge_high_in", high),
    ):
        assert abs(capacity[name] - edge) < 0.01 * (high - low)

    # Reserved arm: every relation of the ring, the maxima outside it.
    six, calls = rule.members(rule.arm("outside")), _calls("outside")
    gap = math.tau / 6 * (1 + 2 * kappa + push * (1 - kappa))
    for k in range(6):
        pair = sorted((six[k], six[(k + 1) % 6]))
        intact, answer, after = (
            calls[f"{step}_{k}"] for step in ("intact", "answer", "following")
        )
        assert _resonant(intact) == [] and intact["requests"] == []
        assert _resonant(answer) == pair
        assert sorted(answer["requests"]) == pair and answer["status"] == "executed"
        ((left, right, weight),) = answer["stage"]["edges"]
        assert [left, right] == pair and weight >= model.THRESHOLD
        phases = {node: row["phase"] for node, row in answer["state"].items()}
        assert abs(model.wrap(phases[left] - phases[right])) == pytest.approx(gap)
        assert answer["winding_before"]["status"] == "undefined"
        assert (answer["winding"]["status"], answer["winding"]["winding"]) == (
            "defined",
            1,
        )
        assert _resonant(after) == [] and after["requests"] == []
        assert len(after["edges"]) == 6 and after["status"] == "no_request"

    # The maxima at member m0: its own two relations are answered and not regained.
    calls = _calls("inside")
    for k in range(6):
        answer = calls[f"answer_{k}"]
        assert _glyphs(answer)["m0"] == "IL" and answer["status"] == "executed"
        if k in (0, 5):
            assert len(answer["requests"]) == 1 and "m0" not in answer["requests"]
            assert answer["stage"]["edges"] == [] and len(answer["edges"]) == 5
        else:
            assert len(answer["requests"]) == 2 and len(answer["edges"]) == 6

    # Below the band the intact ring is not silent and the arbitration abstains.
    (only,) = _calls("below").values()
    assert only["requests"] == list(six) and only["status"] == "ambiguous_requests"
    assert only["stage"] is None and len(only["edges"]) == 6

    # Above the band no member answers the loss.
    answer = _calls("above")["answer"]
    assert _resonant(answer) == [] and len(answer["edges"]) == 5

    # Five members: both endpoints request, the stage executes, the pair stays absent.
    answer = _calls("five")["answer"]
    assert answer["requests"] == ["m0", "m4"] and answer["status"] == "executed"
    assert answer["stage"]["edges"] == [] and len(answer["edges"]) == 4
    phases = {node: row["phase"] for node, row in answer["state"].items()}
    assert abs(model.wrap(phases["m0"] - phases["m4"])) > model.LIMIT

    # The two edges of the band, from both sides.
    calls = _calls("edge_high_out")
    assert [_resonant(row) for row in calls.values()] == [[], [], []]
    assert len(calls["following"]["edges"]) == 5
    for name in ("edge_high_in", "edge_low_in"):
        calls = _calls(name)
        assert [_resonant(row) for row in calls.values()] == [[], ["m0", "m5"], []]
        regained = [edge[:2] for edge in calls["answer"]["stage"]["edges"]]
        assert regained == [["m0", "m5"]]
        assert calls["following"]["status"] == "no_request"
    calls = _calls("edge_low_out")
    assert [_resonant(row) for row in calls.values()] == [
        [],
        ["m0", "m5"],
        ["m1", "m4"],
    ]
    assert calls["following"]["requests"] == ["m1", "m4"]
    assert calls["following"]["status"] == "executed"
    assert calls["following"]["stage"]["edges"] == []
    assert len(calls["following"]["edges"]) == 6

    # The same relation lost again.
    six, low, high = (
        _calls(f"second_{name}") for name in ("six", "seven_low", "seven_high")
    )
    for calls, size in ((six, 6), (low, 7), (high, 7)):
        assert len(calls["answer"]["stage"]["edges"]) == 1
        assert len(calls["following"]["edges"]) == size
    assert six["second_answer"]["status"] == "executed"
    assert six["second_answer"]["stage"]["edges"] == []
    assert len(low["second_answer"]["stage"]["edges"]) == 1
    assert len(low["second_following"]["edges"]) == 7
    assert high["second_answer"]["status"] == "no_request"
    assert len(high["second_following"]["edges"]) == 6


def test_every_planned_call_is_predicted_on_an_admitted_support():
    """No predicted sequence ends early, and no stage adds two edges at a node."""
    total = 0
    for name in rule.ARMS:
        prediction = rule.predict(rule.arm(name))
        for steps, sequence in zip(prediction["plan"], prediction["sequences"]):
            planned = [step[1] for step in steps if step[0] == "call"]
            assert [row["label"] for row in sequence["calls"]] == planned
            total += len(planned)
            for row in sequence["calls"]:
                assert rule.admitted(prediction["ring"], row["edges"]), row["label"]
                added = (row["stage"] or {}).get("edges", ())
                ends = [node for edge in added for node in edge[:2]]
                assert len(ends) == len(set(ends)), row["label"]
    assert total == 68


def test_every_predicted_decision_clears_its_cut_by_far_more_than_the_tolerance():
    floors = dict(
        index=4e-4, pressure=1e-2, score=5e-3, snapshot_gap=3e-3, final_gap=5e-2
    )
    for name in rule.ARMS:
        for kind, value in rule.margins(rule.arm(name)).items():
            assert value >= floors[kind], (name, kind, value)
            assert value > 1e9 * rule.TOL


def test_admitted_supports_are_the_declared_ring_with_at_most_one_relation_absent():
    ring = [f"m{k}" for k in range(6)]
    full = [[*sorted((ring[k], ring[(k + 1) % 6])), 1.0] for k in range(6)]
    recreated = [*full[0][:2], 0.8]
    assert rule.admitted(ring, full) and rule.admitted(ring, full[1:])
    assert not rule.admitted(ring, full[2:])
    assert rule.admitted(ring, [recreated, *full[1:]])
    assert not rule.admitted(ring, [[*full[0][:2], 0.7], *full[1:]])
    assert not rule.admitted(ring, [[*full[0][:2], 1.2], *full[1:]])
    assert not rule.admitted(ring, [recreated, [*full[1][:2], 0.8], *full[2:]])
    assert not rule.admitted(ring, [["m0", "m2", 1.0], *full[1:]])
    assert not rule.admitted(ring, [["holder", "m0", 1.0], *full[1:]])
    assert not rule.admitted(ring, [*full, ["m0", "m3", 0.9]])
    assert not rule.admitted(ring, [full[0], *full[:5]])


# Hand-made records ---------------------------------------------------------------
def _triangle_arm(shift):
    """A triangle arm with the consumed shape; no engine value is used."""
    nodes = ["core", "peer", "pressure_peer"]
    rows = {
        node: dict(
            epi=0.25 + 0.125 * k,
            phase=0.1 * k + shift,
            capacity=1.0 + 0.5 * k,
            pressure=0.5 / (k + 1),
            kind="form",
            history=["AL", "IL", "RA"],
            debt=0,
            step=3,
            inbox=[],
            prior_coherence=None,
        )
        for k, node in enumerate(nodes)
    }
    waits = {key: dict.fromkeys(nodes, 1) for key in ("since_AL", "since_EN")}
    nodal = dict(state=rows, waits=waits, clock=1.0)
    support = dict(
        nodes=nodes,
        edges=[["core", "peer", 0.75], ["peer", "pressure_peer", 1.0]],
        neighbors={
            "core": ["peer"],
            "peer": ["core", "pressure_peer"],
            "pressure_peer": ["peer"],
        },
        version=3,
    )
    later = deepcopy(nodal)
    later["state"]["core"]["phase"] += 0.05
    return dict(
        entry=dict(nodal=nodal, senses=dict.fromkeys(nodes, 0.5)),
        entry_support=support,
        response=dict(
            status="executed",
            visits=[[node, "RA"] for node in nodes],
            requests=["core"],
            edge_created=True,
        ),
        scores=[
            dict(candidate=dict(source="core", target="pressure_peer"), weight=0.875)
        ],
        exit=dict(nodal=later, senses=dict.fromkeys(nodes, 0.375)),
        exit_support=dict(
            support,
            edges=support["edges"] + [["core", "pressure_peer", 0.875]],
            neighbors={
                "core": ["peer", "pressure_peer"],
                "peer": ["core", "pressure_peer"],
                "pressure_peer": ["peer", "core"],
            },
            version=4,
        ),
    )


def _origin():
    return {name: _triangle_arm(0.01 * k) for k, name in enumerate(rule.TRIANGLE)}


def _report():
    """What an evaluation that met every prediction would record."""
    report = {}
    for name in rule.ARMS:
        prediction = rule.predict(rule.arm(name))
        report[name] = dict(sequences=prediction["sequences"])
    return _plain(dict(report, controls=_origin()))


def _judged(change=None, name="outside"):
    report = _report()
    if change is not None:
        change(report[name])
    return rule.classify(_origin(), report)


def _sequence(record, label):
    (found,) = (
        sequence
        for sequence in record["sequences"]
        if any(row["label"] == label for row in sequence["calls"])
    )
    return found


def _row(record, label):
    (row,) = (row for row in _sequence(record, label)["calls"] if row["label"] == label)
    return row


def _cut_after(record, label):
    """Drop the calls of a sequence that follow ``label``."""
    sequence = _sequence(record, label)
    position = [row["label"] for row in sequence["calls"]].index(label)
    del sequence["calls"][position + 1 :]
    return sequence


def _failed(outcome, name="outside"):
    return [
        key for key, passed in outcome["arms"][name]["checks"].items() if not passed
    ]


def test_a_record_that_meets_the_prediction_is_read_as_predicted():
    outcome = _judged()
    assert outcome["verdict"] == "as_predicted" and outcome["reason"] is None
    assert list(outcome["arms"]) == list(rule.ARMS)
    assert all(outcome["controls"].values())

    def rounded(record):
        row = _row(record, "answer_0")
        row["state"]["m1"]["phase"] += 1e-13
        row["state"]["m4"]["phase"] += math.tau
        row["stage"]["phases_before"]["m0"] -= math.tau
        row["stage"]["scores"][0][2] -= 1e-13
        row["stage"]["edges"][0][2] += 1e-13
        row["index"]["m2"] += 1e-13
        row["winding"]["margin"] -= 1e-13
        record["sequences"][3]["entry"]["policy"]["index_weights"][2] += 1e-16

    assert _judged(rounded)["verdict"] == "as_predicted"

    def unread_extras(record):
        row = _row(record, "answer_0")
        row["selector_read"] = {"m0": [0.4, 0.1, 0.0]}
        record["sequences"][0]["halt"] = dict(step=["call", "x"], reason="claimed")

    assert _judged(unread_extras)["verdict"] == "as_predicted"


def test_named_gates_tell_where_a_response_differs():
    def other_choice(record):
        _row(record, "answer_0")["visits"][2][1] = "RA"

    def forced(record):
        _row(record, "following_0")["decisions"][0][3] = "en_lag"

    def one_request(record):
        _row(record, "answer_0")["requests"] = ["m0"]

    def other_rule(record):
        _row(record, "answer_0")["arbitration"][0] = True

    def rejected(record):
        row = _row(record, "answer_0")
        row["status"] = "grammar_rejected"
        row["stage"] = dict(targets=["m0", "m1"], rejected=dict(type="x"))

    def reweighted(record):
        _row(record, "answer_0")["stage"]["edges"][0][2] += 1e-9

    def unscored(record):
        _row(record, "answer_0")["stage"]["scores"].pop()

    def moved(record):
        _row(record, "answer_0")["state"]["m3"]["capacity"] += 1e-9

    def later(record):
        _row(record, "answer_0")["clock"] = 1.0

    def unwound(record):
        _row(record, "following_0")["winding"]["winding"] = 0

    def other_index(record):
        _row(record, "intact_0")["index"]["m2"] += 1e-9

    def waited(record):
        _row(record, "following_0")["waits"]["since_EN"]["m1"] += 1

    def reordered(record):
        _row(record, "answer_0")["neighbors"]["m0"].reverse()

    expected = {
        other_choice: ["answer_0:visits"],
        forced: ["following_0:visits"],
        one_request: ["answer_0:requests"],
        other_rule: ["answer_0:requests"],
        rejected: ["answer_0:requests", "answer_0:stage"],
        reweighted: ["answer_0:stage"],
        unscored: ["answer_0:stage"],
        moved: ["answer_0:state"],
        later: ["answer_0:state"],
        unwound: ["following_0:winding"],
        other_index: ["intact_0:index"],
        waited: ["following_0:state"],
        reordered: ["answer_0:state"],
    }
    for change, gates in expected.items():
        outcome = _judged(change)
        assert outcome["verdict"] == "deviates", change.__name__
        assert outcome["reason"] == "outside", change.__name__
        assert _failed(outcome) == gates, change.__name__
        assert outcome["arms"]["outside"]["reason"] == ", ".join(gates)
        others = {
            row["verdict"] for name, row in outcome["arms"].items() if name != "outside"
        }
        assert others == {"as_predicted"}


def _stopped_at(record, label, **failure):
    """Leave ``label`` without a response, as a call that raised does.

    The calls that followed it in its sequence are absent. The sequences that
    follow stay: a declared gate ends its own sequence only.
    """
    sequence = _cut_after(record, label)
    row = sequence["calls"][-1]
    for key in ("index", "visits", "decisions", "requests", "status", "stage"):
        del row[key]
    sequence["failure"] = dict(failure, label=label)


def test_a_declared_gate_is_an_outcome_wherever_it_stops_a_call():
    cases = (
        ("outside", "intact_0"),
        ("outside", "answer_1"),
        ("outside", "following_5"),
        ("above", "answer"),
        ("second_six", "second_answer"),
    )
    for kind, message, condition in rule.DECLARED_GATES:
        text = (message or "U2: debt 3 -> 4") + ": x"
        context = {"failed_condition": condition} if condition else {}
        for name, label in cases:
            outcome = _judged(
                lambda record: _stopped_at(
                    record, label, type=kind, message=text, context=context
                ),
                name,
            )
            row = outcome["arms"][name]
            assert (outcome["verdict"], row["verdict"]) == ("deviates", "deviates")
            assert row["reason"] == f"declared gate at {label}: {text}, calls"
            assert row["checks"]["entries"] is True

    def subclass(record):
        lineage = ["RepeatWindowError", "StructuralGrammarError", "RuntimeError"]
        _stopped_at(record, "answer_1", type=lineage[0], lineage=lineage, message="x")

    assert _judged(subclass)["arms"]["outside"]["verdict"] == "deviates"

    def two_gates(record):
        for label in ("answer_1", "following_4"):
            _stopped_at(record, label, type="StructuralGrammarError", message=label)

    reason = _judged(two_gates)["arms"]["outside"]["reason"]
    assert reason == (
        "declared gate at answer_1: answer_1, "
        "declared gate at following_4: following_4, calls"
    )

    def observer(record):
        _stopped_at(record, "answer_1", type="KeyError", message="'Si'")

    def other_value_error(record):
        _stopped_at(record, "answer_1", type="TNFRValueError", message="Unknown alias")

    def gate_of_another_type(record):
        text = "Coupling merged phase would violate the final U3 gate"
        _stopped_at(record, "answer_1", type="ValueError", message=text)

    def admission(record):
        text = "Expected the declared ring with at most one relation removed"
        _stopped_at(record, "following_1", type="ValueError", message=text)

    def other_condition(record):
        _stopped_at(
            record,
            "answer_1",
            type="TNFRValueError",
            message="resonance",
            context={"failed_condition": "alias"},
        )

    for change in (
        observer,
        other_value_error,
        gate_of_another_type,
        admission,
        other_condition,
    ):
        outcome = _judged(change)
        assert outcome["verdict"] == "undetermined", change.__name__
        assert outcome["arms"]["outside"]["verdict"] == "undetermined"
        assert outcome["reason"] == "an arm has no readable record"


def test_missing_or_inconsistent_records_stay_undetermined():
    def other_preparation(record):
        record["sequences"][3]["entry"]["state"]["m2"]["capacity"] = 0.4

    def other_policy(record):
        record["sequences"][0]["entry"]["policy"]["lag"] = [8, 8]

    def one_sequence_less(record):
        record["sequences"].pop()

    def one_sequence_more(record):
        record["sequences"].append(deepcopy(record["sequences"][0]))

    def truncated(record):
        _cut_after(record, "answer_2")

    def foreign_call(record):
        _row(record, "answer_1")["label"] = "answer_9"

    def no_calls(record):
        record["sequences"][2]["calls"].clear()

    def no_response(record):
        del _row(record, "answer_2")["stage"]

    def not_a_record(record):
        record.clear()

    def not_sequences(record):
        record["sequences"] = ["intact_0"]

    def gate_outside_the_plan(record):
        _stopped_at(record, "answer_1", type="StructuralGrammarError", message="U2")
        record["sequences"][1]["calls"][0]["label"] = "intact"

    changes = (
        other_preparation,
        other_policy,
        one_sequence_less,
        one_sequence_more,
        truncated,
        foreign_call,
        no_calls,
        no_response,
        not_a_record,
        not_sequences,
        gate_outside_the_plan,
    )
    verdicts = {}
    for change in changes:
        outcome = _judged(change)
        verdicts[change.__name__] = (
            outcome["verdict"],
            outcome["arms"]["outside"]["verdict"],
        )
    assert verdicts == {c.__name__: ("undetermined", "undetermined") for c in changes}
    for change in (other_preparation, other_policy):
        reason = _judged(change)["arms"]["outside"]["reason"]
        assert reason == "the arm did not start from the declared preparation"

    report = _report()
    del report["inside"]
    outcome = rule.classify(_origin(), report)
    assert outcome["verdict"] == "undetermined"
    assert outcome["arms"]["inside"]["reason"] == "the arm has no record"
    assert outcome["arms"]["outside"]["verdict"] == "as_predicted"


def test_a_sequence_that_cannot_continue_is_read_from_the_calls_before_it():
    """The support that the last call left says whether the plan could go on."""

    def not_regained(record):
        for label in ("answer", "following"):
            row = _row(record, label)
            row["edges"] = [edge for edge in row["edges"] if edge[:2] != ["m0", "m6"]]
            row["neighbors"]["m0"].remove("m6")
            row["neighbors"]["m6"].remove("m0")
        _row(record, "answer")["stage"]["edges"].clear()
        _cut_after(record, "following")

    outcome = _judged(not_regained, "second_seven_low")
    row = outcome["arms"]["second_seven_low"]
    assert (outcome["verdict"], row["verdict"]) == ("deviates", "deviates")
    assert row["reason"].startswith("answer:stage, answer:state")
    assert row["reason"].endswith(", calls")

    def chord(record):
        row = _row(record, "answer_2")
        row["edges"] = sorted([*row["edges"], ["m2", "m5", 0.8]])
        row["stage"]["edges"].append(["m2", "m5", 0.8])
        _cut_after(record, "answer_2")

    def holder_linked(record):
        row = _row(record, "answer_0")
        row["edges"] = sorted([*row["edges"], ["holder", "m0", 0.8]])
        _cut_after(record, "answer_0")

    def two_weights(record):
        row = _row(record, "intact_4")
        row["edges"][0][2] = 0.9
        row["edges"][1][2] = 0.9
        _cut_after(record, "intact_4")

    for change, label in ((chord, "answer_2"), (holder_linked, "answer_0")):
        outcome = _judged(change)
        row = outcome["arms"]["outside"]
        assert (outcome["verdict"], row["verdict"]) == ("deviates", "deviates"), label
        assert f"{label}:state" in row["reason"] and row["checks"]["calls"] is False
        # The other five sequences are read in full.
        read = {key.split(":")[0] for key in row["checks"]}
        assert sum(name.startswith("following_") for name in read) == 5
    assert _judged(two_weights)["arms"]["outside"]["verdict"] == "deviates"

    def silently_shorter(record):
        _cut_after(record, "following")

    outcome = _judged(silently_shorter, "second_seven_low")
    assert outcome["arms"]["second_seven_low"]["verdict"] == "undetermined"

    def claimed_halt(record):
        sequence = _cut_after(record, "following")
        sequence["halt"] = dict(step=["cut", "m0", "m6"], reason="absent relation")

    outcome = _judged(claimed_halt, "second_seven_low")
    assert outcome["arms"]["second_seven_low"]["verdict"] == "undetermined"

    def admitted_and_shorter(record):
        _cut_after(record, "answer_3")

    assert _judged(admitted_and_shorter)["arms"]["outside"]["verdict"] == "undetermined"


def test_a_triangle_control_that_differs_leaves_every_arm_unread():
    def moved(arm):
        arm["exit"]["nodal"]["state"]["peer"]["phase"] += 1e-9

    def other_status(arm):
        arm["response"]["status"] = "no_request"

    def rescored(arm):
        arm["scores"][0]["weight"] -= 1e-9

    def reordered(arm):
        arm["exit_support"]["neighbors"]["pressure_peer"].reverse()

    def unreadable(arm):
        del arm["exit"]

    def raised(arm):
        arm.clear()
        arm["failure"] = dict(type="KeyError", message="history")

    for change in (moved, other_status, rescored, reordered, unreadable, raised):
        report = _report()
        change(report["controls"]["loss_bc"])
        outcome = rule.classify(_origin(), report)
        assert outcome["verdict"] == "undetermined" and outcome["arms"] == {}
        assert outcome["controls"] == dict.fromkeys(rule.TRIANGLE, True) | {
            "loss_bc": False
        }
        assert outcome["reason"].startswith("a triangle control")

    def bookkeeping(arm):
        arm["exit"]["nodal"]["state"]["peer"]["step"] += 1
        arm["exit"]["nodal"]["state"]["peer"]["phase"] += 1e-13
        arm["exit_support"]["version"] += 1

    report = _report()
    bookkeeping(report["controls"]["loss_bc"])
    assert rule.classify(_origin(), report)["verdict"] == "as_predicted"
    report = _report()
    del report["controls"]
    assert rule.classify(_origin(), report)["verdict"] == "undetermined"


def test_a_stored_verdict_cannot_replace_the_recorded_response():
    def contradicted(record):
        record.update(verdict="as_predicted", checks={"answer_0:stage": True})
        _row(record, "answer_0")["stage"]["edges"].clear()

    outcome = _judged(contradicted)
    assert outcome["arms"]["outside"]["verdict"] == "deviates"
    assert _failed(outcome) == ["answer_0:stage"]
