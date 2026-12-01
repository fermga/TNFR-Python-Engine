"""One ordinary Coupling stage for every requesting leaf of the acquired triangle.

The retained four-support record supplies the controls. The preparation and
the three previously executed arms must be reproduced before the reserved
reading of the A-C loss opens, and its own inputs are compared before its
Coupling stage is called. The law differs from the retained one only when
several leaves request at once.
"""

import json
import math
from contextlib import contextmanager
from dataclasses import asdict
from unittest.mock import patch

import networkx as nx
import pytest

from tests.operators._triangle_directional_state import (
    load_triangle_records,
    triangle_source_drift,
)
from tests.operators._triangle_joint_repair_rule import (
    DECLARED_GATES,
    PRE_RESPONSE,
    RESPONSE_INPUTS,
    TOL,
    executed,
)
from tests.operators.test_acquired_edge_form_response import _acquire
from tests.operators.test_acquired_edge_recovery import REFERENCE_SHA
from tests.operators.test_acquired_triangle_robustness import (
    ARMS,
    PREDICTED_REQUESTS,
    _coordinates,
    _intervene,
    _prior_control,
    _run_arm,
    _support,
)
from tests.operators.test_coupling_jacobi_stage import _graph, _structural_state
from tests.operators.test_dissonance_arrival_selection import _prepare_offer
from tests.operators.test_emission_triple_mutation import NODES, A, B, C
from tnfr.constants.aliases import (
    ALIAS_DNFR,
    ALIAS_EPI,
    ALIAS_SI,
    ALIAS_THETA,
    ALIAS_VF,
)
from tnfr.dynamics import selectors
from tnfr.errors import TNFRValueError
from tnfr.operators import _coupling_stage_kernel as kernel
from tnfr.operators.definitions import Coupling
from tnfr.operators.network_stage import (
    GraphTransactionSnapshot,
    execute_coupling_stage,
)
from tnfr.research import resonance_coupling as law


class ControlDeviation(AssertionError):
    """An arm's recorded inputs differ from the retained record."""


def _deviation(measured, archived, path="$"):
    """Return the largest float difference; discrete content must be equal."""
    if isinstance(archived, dict):
        if not isinstance(measured, dict) or measured.keys() != archived.keys():
            raise AssertionError(f"{path}: different keys")
        return max(
            (_deviation(measured[k], archived[k], f"{path}.{k}") for k in archived),
            default=0.0,
        )
    if isinstance(archived, list):
        if not isinstance(measured, list) or len(measured) != len(archived):
            raise AssertionError(f"{path}: different length")
        return max(
            (
                _deviation(new, old, f"{path}[{index}]")
                for index, (new, old) in enumerate(zip(measured, archived))
            ),
            default=0.0,
        )
    exact = (bool, str, int, type(None))
    if isinstance(archived, exact) or isinstance(measured, exact):
        if type(measured) is not type(archived) or measured != archived:
            raise AssertionError(f"{path}: {measured!r} != {archived!r}")
        return 0.0
    return abs(measured - archived)


def _control(label, measured, archived):
    """Compare a fresh record with the archive; keep whether it is bit exact."""
    tree = json.loads(json.dumps(measured, allow_nan=False))
    deviation = _deviation(tree, archived, label)
    assert deviation <= TOL, f"{label}: deviation {deviation!r} exceeds {TOL!r}"
    return dict(max_abs_deviation=deviation, bit_exact=tree == archived)


def _failure(exc):
    """Name an exception by type, message and context, without its rendering."""
    context = getattr(exc, "context", None)
    return dict(
        type=type(exc).__name__,
        message=str(getattr(exc, "message", exc)),
        context={
            str(key): (
                value
                if value is None
                or isinstance(value, (str, bool, int))
                or (isinstance(value, float) and math.isfinite(value))
                else repr(value)
            )
            for key, value in (context.items() if isinstance(context, dict) else ())
        },
    )


def _inputs(arm, *, batch, visits, requests):
    """Everything an arm has recorded when the law arbitrates its requests."""
    return dict(
        {key: arm[key] for key in PRE_RESPONSE},
        response=dict(batch=batch, visits=visits, requests=requests),
    )


def _archived_inputs(arm):
    return _inputs(arm, **{key: arm["response"][key] for key in RESPONSE_INPUTS})


@contextmanager
def _input_gate(label, arm, archived, controls):
    """Open a Coupling stage only after the arm's inputs reproduce the archive.

    The native cuts, Resonance reads, decisions, leaf bits, batch, visits and
    requests are all recorded when the law calls the stage. A deviation raises
    before that call, so a reserved reading stays unopened. A failure of the
    stage itself is recorded with the gate that raised it.
    """
    batch, stage = law._execute_batch_arrival_decision, law.execute_coupling_stage
    seen = {}

    def observe_batch(live, *, decision_trace, leaf_resonance_changes):
        seen["trace"] = decision_trace
        seen["batch"] = batch(
            live,
            decision_trace=decision_trace,
            leaf_resonance_changes=leaf_resonance_changes,
        )
        return seen["batch"]

    def gated(live, operator, targets, **kwargs):
        try:
            measured = _inputs(
                arm,
                batch=asdict(seen["batch"]),
                visits=[(event.node, event.applied_glyph) for event in seen["trace"]],
                requests=targets,
            )
            controls[label + "_inputs"] = _control(
                label + ".inputs", measured, _archived_inputs(archived)
            )
        except Exception as exc:
            raise ControlDeviation(f"{type(exc).__name__}: {exc}") from exc
        try:
            return stage(live, operator, targets, **kwargs)
        except Exception as exc:
            arm["stage_failure"] = _failure(exc)
            raise

    with (
        patch.object(law, "_execute_batch_arrival_decision", observe_batch),
        patch.object(law, "execute_coupling_stage", gated),
    ):
        yield


@contextmanager
def _order_control(rows):
    """Re-read each multi-target proposal with its targets reversed.

    The kernel reads one immutable snapshot and, for an unbounded candidate
    set, consumes no random state. The detached call cannot change the
    committed stage: its scores stay out of the arm's record and its own
    failure is recorded as an unavailable read. Only the raw reversed read is
    kept; the reader compares it with the committed proposal.
    """
    propose, weight = kernel.propose_coupling_stage, kernel._link_weight

    def observe(snapshot, targets, factors, **kwargs):
        result = propose(snapshot, targets, factors, **kwargs)
        if len(targets) > 1:
            row = dict(targets=list(targets))
            rows.append(row)
            try:
                if snapshot.graph.get("UM_CANDIDATE_COUNT", 0) != 0:
                    raise ValueError("bounded candidate sampling reads the node RNG")
                with patch.object(kernel, "_link_weight", weight):
                    mirror = propose(
                        snapshot, tuple(reversed(targets)), factors, **kwargs
                    )
                row.update(
                    reversed_targets=list(mirror.targets),
                    reversed_node_updates=[asdict(u) for u in mirror.node_updates],
                    reversed_edges=[asdict(e) for e in mirror.edges],
                )
            except Exception as exc:
                row["unavailable"] = _failure(exc)
        return result

    with patch.object(kernel, "propose_coupling_stage", observe):
        yield


def _observe_arm(graph, label, arm, archived, controls):
    """Run one arm under the joint law with its gate and reversed-order read."""
    arm["order_control"] = []
    try:
        with (
            _order_control(arm["order_control"]),
            _input_gate(label, arm, archived, controls),
        ):
            _run_arm(graph, arm, joint_requests=True)
    except Exception as exc:
        arm["failure"] = _failure(exc)
        raise


def _summary(arms):
    rows = {}
    for name, missing in ARMS:
        arm = arms[name]
        final = {frozenset((u, v)): w for u, v, w in arm["exit_support"]["edges"]}
        rows[name] = dict(
            requests=list(arm["response"]["requests"]),
            status=arm["response"]["status"],
            um_calls=len(arm["um_calls"]),
            triangle_present=len(final) == 3,
            missing_edge_weight=final.get(frozenset(missing or ())),
        )
    return rows


@pytest.mark.admitted_research
def test_joint_requests_repair_the_acquired_triangle(record_property):
    archived = load_triangle_records()
    record_property("source_drift", json.dumps(list(triangle_source_drift())))
    reference = _prior_control()
    preparation = {"prior_control_xml_sha256": REFERENCE_SHA}
    controls, arms = {}, {}
    try:
        graph = _prepare_offer(17 / 32)
        graph.remove_edge(A, B)
        graph.nodes[A].update(EPI=1 / 4, delta_nfr=1 / 32)
        graph.nodes[B].update(EPI=25 / 64, theta=math.pi / 12, delta_nfr=1 / 2)
        graph.nodes[C].update(EPI=1 / 2, delta_nfr=5 / 512)
        preparation["initial"] = _coordinates(graph)
        preparation["initial_support"] = _support(graph)
        preparation["acquisition"] = {}
        _acquire(graph, True, preparation["acquisition"])
        common = _coordinates(graph)
        support = _support(graph)
        preparation.update(common=common, acquired_support=support)
        assert json.loads(json.dumps(common["nodal"])) == reference["first"]["after_um"]
        assert (
            json.loads(json.dumps(support["edges"]))
            == reference["first"]["acquired_edges"]
        )
        controls["preparation"] = _control(
            "preparation", preparation, archived["preparation"]
        )
        snapshot = GraphTransactionSnapshot(graph)
        for index, (name, missing) in enumerate(ARMS):
            arm = arms[name] = {"removed": missing}
            if index:
                snapshot.restore(graph)
            assert _coordinates(graph) == common and _support(graph) == support
            arm["entry_support"] = _intervene(graph, missing)
            arm["entry"] = _coordinates(graph)
            assert arm["entry"] == common
            old = archived[name]
            _observe_arm(graph, name, arm, old, controls)
            if len(PREDICTED_REQUESTS[name]) <= 1:
                # The two laws make the same calls, so the whole arm is a control.
                controls[name] = _control(name, {key: arm[key] for key in old}, old)
            elif name + "_inputs" not in controls:
                # No stage opened. The inputs are still compared.
                controls[name + "_inputs"] = _control(
                    name + ".inputs", _archived_inputs(arm), _archived_inputs(old)
                )
        record_property("comparison", json.dumps(_summary(arms), allow_nan=False))
    finally:
        record_property("controls", json.dumps(controls, allow_nan=False))
        record_property("preparation", json.dumps(preparation, allow_nan=False))
        for name, arm in arms.items():
            record_property(name, json.dumps(arm, allow_nan=False))


def test_control_reader_separates_rounding_from_a_different_record():
    archived = {"edges": [["a", "b", 0.5]], "version": 3, "open": True, "Si": None}
    assert _control("same", {**archived, "edges": [("a", "b", 0.5)]}, archived) == dict(
        max_abs_deviation=0.0, bit_exact=True
    )
    rounded = _control(
        "near", {**archived, "edges": [["a", "b", 0.5 + 1e-13]]}, archived
    )
    assert 0.0 < rounded["max_abs_deviation"] <= TOL and not rounded["bit_exact"]
    for changed in (
        {**archived, "edges": [["a", "b", 0.5 + 1e-12]]},
        {**archived, "edges": [["a", "c", 0.5]]},
        {**archived, "version": 3.0},
        {**archived, "open": 1},
        {**archived, "edges": []},
        {key: archived[key] for key in ("edges", "version", "open")},
    ):
        with pytest.raises(AssertionError):
            _control("changed", changed, archived)


def _plain(recorded):
    return json.loads(json.dumps(recorded, allow_nan=False))


@pytest.mark.parametrize("bounded", [False, True])
def test_order_control_reads_a_synthetic_stage_without_changing_its_commit(bounded):
    plain = _graph((0.0, 0.0, 1.2, 2.0))
    plain.graph.update(
        UM_FUNCTIONAL_LINKS=True,
        UM_COMPAT_THRESHOLD=0.0,
        UM_CANDIDATE_COUNT=int(bounded),
        RANDOM_SEED=12,
    )
    observed = _graph((0.0, 0.0, 1.2, 2.0))
    observed.graph.update(plain.graph)
    rows, scores, proposals = [], [], []
    weight, propose = kernel._link_weight, kernel.propose_coupling_stage

    def count(candidate, phases):
        scores.append((candidate.source, candidate.target))
        return weight(candidate, phases)

    def keep(*args, **kwargs):
        proposals.append(propose(*args, **kwargs))
        return proposals[-1]

    execute_coupling_stage(plain, Coupling(), (0, 3))
    with (
        patch.object(kernel, "propose_coupling_stage", keep),
        _order_control(rows),
        patch.object(kernel, "_link_weight", count),
    ):
        execute_coupling_stage(observed, Coupling(), (0, 3))

    assert _structural_state(observed) == _structural_state(plain)
    (row,) = rows
    assert row["targets"] == [0, 3]
    if bounded:
        assert set(row) == {"targets", "unavailable"}
        assert row["unavailable"]["type"] == "ValueError" and len(proposals) == 1
    else:
        committed, mirror = proposals
        assert committed.targets == (0, 3) and mirror.targets == (3, 0)
        assert row["reversed_targets"] == [3, 0]
        assert row["reversed_node_updates"] == _plain(
            [asdict(update) for update in committed.node_updates]
        )
        assert row["reversed_edges"] == _plain(
            [asdict(edge) for edge in committed.edges]
        )
        assert row["reversed_edges"] and len(scores) == len(set(scores))


def _synthetic_cut():
    """The admitted A-C cut with arbitrary node state; no prepared value is read."""
    graph = nx.Graph(
        GRAMMAR_CANON={"enabled": True},
        GRAMMAR_REJECTION_MODE="raise",
        VALIDATE_OPERATOR_PRECONDITIONS=True,
        GLYPH_HYSTERESIS_WINDOW=7,
        RANDOM_SEED=5,
        _t=0.0,
        history={key: dict.fromkeys(NODES, 0) for key in ("since_EN", "since_AL")},
    )
    for node, phase, form in ((A, 0.0, 0.25), (B, 0.4, 0.5), (C, 0.1, 0.75)):
        graph.add_node(
            node,
            **{
                ALIAS_EPI[0]: form,
                ALIAS_VF[0]: 1.0 + form,
                ALIAS_THETA[0]: phase,
                ALIAS_DNFR[0]: form / 2,
                ALIAS_SI[0]: 0.5,
                "glyph_history": ["AL", "EN", "IL", "RA", "IL", "RA", "RA"],
            },
        )
    graph.add_weighted_edges_from(((B, C, 1.0), (A, B, 0.7655710371707345)))
    return graph


@pytest.fixture
def synthetic_batch(monkeypatch):
    """Replace the native batch by two leaf requests and one observed cut."""

    def batch(live, *, decision_trace, leaf_resonance_changes):
        for node in (A, C):
            leaf_resonance_changes[node] = True
        selectors._NativeBatchObservation.boundary(None, "post_dispatch", C)
        return law.BatchArrivalDecision(())

    monkeypatch.setattr(
        selectors._NativeBatchObservation,
        "boundary",
        lambda observer, phase, node=None: None,
    )
    monkeypatch.setattr(law, "_execute_batch_arrival_decision", batch)
    monkeypatch.setattr(law, "compute_Si", lambda live, *, inplace, n_jobs: None)


def _synthetic_arm(graph):
    return dict(
        removed=(A, C), entry_support=_support(graph), entry=_coordinates(graph)
    )


def _synthetic_archive():
    graph = _synthetic_cut()
    arm = _synthetic_arm(graph)
    _run_arm(graph, arm)
    assert arm["response"]["status"] == "ambiguous_requests"
    return _plain(arm)


def test_synthetic_stack_commits_one_joint_stage_the_rule_can_read(synthetic_batch):
    old = _synthetic_archive()
    plain = _synthetic_cut()
    execute_coupling_stage(plain, Coupling(), (A, C), validate_preconditions=True)
    graph = _synthetic_cut()
    arm, controls = _synthetic_arm(graph), {}

    _observe_arm(graph, "loss_ac", arm, old, controls)

    assert controls == {"loss_ac_inputs": dict(max_abs_deviation=0.0, bit_exact=True)}
    assert _structural_state(graph) == _structural_state(plain)
    assert "failure" not in arm and "stage_failure" not in arm
    record = _plain(arm)
    (proposal,) = record["proposals"]
    (edge,) = proposal["edges"]
    before = record["um_calls"][0]["before"]
    prediction = dict(
        phases_before={n: row["phase"] for n, row in before["nodal"]["state"].items()},
        senses=before["senses"],
        writes={
            update["node"]: {
                key: update[key] for key in ("theta_after", "vf_after", "dnfr_after")
            }
            for update in proposal["node_updates"]
        },
        weight=edge["weight"],
        threshold=0.0,
    )
    assert executed(prediction, record) == dict.fromkeys(
        (
            "one_joint_stage",
            "stage_inputs",
            "writes",
            "edge",
            "scores",
            "commit",
            "order",
            "edge_present",
        ),
        True,
    )


def test_synthetic_stack_keeps_a_deviating_arm_closed(synthetic_batch):
    old = _synthetic_archive()
    old["native_cuts"][-1]["state"]["state"][B]["phase"] += 1e-9
    graph = _synthetic_cut()
    before = _structural_state(graph)
    arm, controls = _synthetic_arm(graph), {}

    with pytest.raises(ControlDeviation, match="loss_ac.inputs"):
        _observe_arm(graph, "loss_ac", arm, old, controls)

    assert _structural_state(graph) == before and not controls
    assert arm["failure"]["type"] == "ControlDeviation"
    assert "response" not in arm and "stage_failure" not in arm
    assert not arm["proposals"] and not arm["scores"] and not arm["order_control"]
    assert [set(call) & {"targets", "stage"} for call in arm["um_calls"]] == [
        {"targets"}
    ]
    assert arm["exit_support"] == arm["entry_support"]


def test_synthetic_stack_survives_a_failed_reversed_read(synthetic_batch):
    old = _synthetic_archive()
    plain = _synthetic_cut()
    execute_coupling_stage(plain, Coupling(), (A, C), validate_preconditions=True)
    graph = _synthetic_cut()
    arm, controls = _synthetic_arm(graph), {}
    propose = kernel.propose_coupling_stage

    def forward_only(snapshot, targets, factors, **kwargs):
        if tuple(targets) == (C, A):
            raise RuntimeError("reversed read failed")
        return propose(snapshot, targets, factors, **kwargs)

    with patch.object(kernel, "propose_coupling_stage", forward_only):
        _observe_arm(graph, "loss_ac", arm, old, controls)

    assert _structural_state(graph) == _structural_state(plain)
    assert arm["response"]["status"] == "executed" and "failure" not in arm
    (row,) = arm["order_control"]
    assert set(row) == {"targets", "unavailable"}
    assert row["unavailable"]["message"] == "reversed read failed"
    assert len(arm["proposals"]) == 1


def test_recorded_failures_name_the_declared_gates(synthetic_batch, monkeypatch):
    star = nx.Graph(
        UM_FUNCTIONAL_LINKS=False, UM_BIDIRECTIONAL=False, DELTA_PHI_MAX=math.pi / 3
    )
    for node, phase in enumerate((0.0, -math.pi / 3, math.pi / 3, math.pi / 3)):
        star.add_node(node, EPI=0.6, nu_f=1.0, theta=phase, delta_nfr=0.2)
    star.add_edges_from(((0, 1), (0, 2), (0, 3)))
    factors = {"UM_theta_push": 1.0, "UM_vf_sync": 0.5, "UM_dnfr_reduction": 0.5}
    with pytest.raises(TNFRValueError) as rejected:
        kernel.propose_coupling_stage(star, (0,), factors)
    failure = _failure(rejected.value)
    assert (failure["type"], failure["message"]) == DECLARED_GATES[0]
    assert failure["context"]["operator"] == "Coupling"
    assert _plain(failure) == failure

    old = _synthetic_archive()
    graph = _synthetic_cut()
    before = _structural_state(graph)
    arm = _synthetic_arm(graph)
    stage = law.execute_coupling_stage
    monkeypatch.setattr(
        law,
        "execute_coupling_stage",
        lambda live, operator, targets, **kwargs: stage(
            live, operator, targets[:1], **kwargs
        ),
    )
    with pytest.raises(RuntimeError):
        _observe_arm(graph, "loss_ac", arm, old, {})
    assert (arm["failure"]["type"], arm["failure"]["message"]) == DECLARED_GATES[1]
    assert "response" not in arm and "stage_failure" not in arm
    assert _structural_state(graph) == before
    assert arm["exit_support"] == arm["entry_support"]
