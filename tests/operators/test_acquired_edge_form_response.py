"""Does native Resonance carry a new form input along a self-requested edge?"""

import json
import math
from dataclasses import asdict
from unittest.mock import patch

import pytest

from tests.operators.test_batch_arrival_recipient_action import _snapshot
from tests.operators.test_coupling_crossing_cuts import PATH, VISITS
from tests.operators.test_dissonance_arrival_selection import _prepare_offer
from tests.operators.test_emission_triple_mutation import A, B, C, NODES
from tnfr import operators
from tnfr.alias import _node_scalar_epi, get_attr, set_attr
from tnfr.constants.aliases import ALIAS_EPI, ALIAS_SI
from tnfr.dynamics import selectors
from tnfr.operators.dissonance_selection import execute_batch_arrival_decision
from tnfr.operators.network_stage import TWO_PHASE_JACOBI
from tnfr.research import resonance_coupling as law

ABS_TOL = 2e-14


def _acquire(graph, links, record):
    """Confine the counterfactual flag to the genuine requested UM stage."""
    execute = law.execute_coupling_stage
    calls = []
    record["um_calls"] = calls
    flag = "UM_FUNCTIONAL_LINKS"
    had_flag = flag in graph.graph
    previous = graph.graph.get(flag, True)
    assert previous is True

    def stage(live, operator, targets, **kwargs):
        assert live is graph and tuple(targets) == (A,)
        assert kwargs.get("validate_preconditions") is True
        assert kwargs.get("potential_partner") is None
        calls.append(dict(before=_snapshot(graph), links=links))
        if not links:
            graph.graph[flag] = False
        try:
            return execute(live, operator, targets, **kwargs)
        finally:
            if not links:
                if had_flag:
                    graph.graph[flag] = previous
                else:
                    del graph.graph[flag]

    with patch.object(law, "execute_coupling_stage", stage):
        outcome = law.run_resonance_coupling(graph)
    record["acquisition"] = asdict(outcome)
    assert outcome.visits == VISITS and not outcome.batch.contributions
    assert outcome.batch.receiver is None and outcome.requests == (A,)
    assert outcome.source == A and outcome.status == "executed"
    assert len(calls) == 1 and outcome.edge_created is links
    assert (
        outcome.stage.glyph,
        outcome.stage.schedule,
        outcome.stage.nodes_processed,
    ) == ("UM", TWO_PHASE_JACOBI, 1)
    assert (flag in graph.graph) == had_flag and graph.graph.get(flag, True) is True
    assert graph[A][C]["weight"] == graph[B][C]["weight"] == 1.0
    assert graph.has_edge(A, B) is links and graph.number_of_edges() == 2 + int(links)
    if links:
        assert graph[A][B]["weight"] == pytest.approx(
            0.7655710371707345, rel=0, abs=ABS_TOL
        )
    before = calls[0]["before"]
    after = _snapshot(graph)
    record.update(after_um=after, acquired_edges=tuple(graph.edges(data="weight")))
    assert before["clock"] == after["clock"] == 1 and before["waits"] == after["waits"]
    for node in NODES:
        row, new = before["state"][node], after["state"][node]
        assert new["history"] == row["history"] + (("UM",) if node == A else ())
        assert new["epi"] == row["epi"] and new["kind"] == row["kind"]
    assert after["state"][A]["capacity"] > before["state"][A]["capacity"]
    assert after["state"][A]["pressure"] < before["state"][A]["pressure"]
    assert after["state"][C]["phase"] != before["state"][C]["phase"]
    return after


def _run(links, increment, expected_form, record):
    graph = _prepare_offer(17 / 32)
    graph.remove_edge(A, B)
    graph.nodes[A].update(EPI=1 / 4, delta_nfr=1 / 32)
    graph.nodes[B].update(EPI=25 / 64, theta=math.pi / 12, delta_nfr=1 / 2)
    graph.nodes[C].update(EPI=1 / 2, delta_nfr=5 / 512)
    assert tuple(graph) == NODES and tuple(graph.edges(data="weight")) == PATH
    after_um = _acquire(graph, links, record)

    # This independent input is an instantaneous external boundary condition.
    # It supplies no operator, new derivative, or elapsed-time form sample.
    data = graph.nodes[B]
    had_history = "epi_time_history" in data
    history = tuple(data.get("epi_time_history", ()))
    assert not history
    assert _node_scalar_epi(graph, B) == 25 / 64
    set_attr(data, ALIAS_EPI, 25 / 64 + increment)
    input_cut = _snapshot(graph)
    record.update(
        increment=increment,
        after_input=input_cut,
        b_time_history=history,
        b_time_history_present=had_history,
    )
    assert ("epi_time_history" in data) == had_history
    assert tuple(data.get("epi_time_history", ())) == history
    assert input_cut == {
        **after_um,
        "state": {
            **after_um["state"],
            B: {**after_um["state"][B], "epi": 25 / 64 + increment},
        },
    }

    trace, visits = [], []
    reads = {A: [], C: []}
    record.update(actual_visits=visits, ra_reads=reads)
    boundary = selectors._NativeBatchObservation.boundary
    select_neighbors = operators._runtime_u3_neighbors

    def observe_cut(observer, phase, node=None):
        boundary(observer, phase, node)
        if node == A and phase in ("dispatch", "post_dispatch"):
            record[phase] = _snapshot(graph)
            if phase == "dispatch":
                record["fresh_senses"] = {
                    n: get_attr(graph.nodes[n], ALIAS_SI, strict=True) for n in graph
                }
        if phase == "post_dispatch":
            visits.append((node, observer.fields[node]["applied_glyph"]))
            if node == B:
                record["after_b"] = _snapshot(graph)
            elif node == C:
                record["after_c"] = _snapshot(graph)

    def observe_u3(node, operator_code):
        selected, neighbors = select_neighbors(node, operator_code)
        if operator_code == "RA" and node.n in reads and len(visits) < len(NODES):
            reads[node.n].append(
                dict(
                    **asdict(selected),
                    participant_forms=tuple(
                        _node_scalar_epi(graph, n.n) for n in neighbors
                    ),
                )
            )
        return selected, neighbors

    try:
        with (
            patch.object(selectors._NativeBatchObservation, "boundary", observe_cut),
            patch.object(operators, "_runtime_u3_neighbors", observe_u3),
        ):
            batch = execute_batch_arrival_decision(graph, decision_trace=trace)
        record["second_batch"] = asdict(batch)
    finally:
        record["second_decisions"] = [asdict(d) for d in trace]
        record["exit"] = _snapshot(graph)

    assert tuple(n for n, _ in visits) == NODES and visits[0] == (A, "RA")
    request = trace[0]
    assert (request.node, request.requested_glyph, request.applied_glyph) == (
        A,
        "RA",
        "RA",
    )
    assert request.selector_evaluated and request.lag_reason is None
    assert (
        request.selection.kind == "default" and request.selection.base_candidate == "RA"
    )
    assert request.selection.normalized_metrics[0] == record["fresh_senses"][A]
    assert (
        request.grammar_decision.allowed and request.grammar_decision.selected == "RA"
    )
    assert request.status == "applied"

    left, right = record["dispatch"], record["post_dispatch"]
    assert left["state"] == input_cut["state"]
    assert left["clock"] == right["clock"] == graph.graph["_t"] == 1
    assert right["state"][A]["history"] == left["state"][A]["history"] + ("RA",)
    for n in (B, C):
        assert left["state"][n] == right["state"][n]
    (reading,) = reads[A]
    neighbors = (C, B) if links else (C,)
    assert tuple(reading["neighbors"]) == neighbors
    assert reading["participant_forms"] == tuple(
        left["state"][n]["epi"] for n in neighbors
    )
    assert tuple(reading["phases"]) == tuple(
        left["state"][n]["phase"] for n in neighbors
    )
    assert all(
        abs(p - reading["target_phase"]) <= reading["effective_limit"]
        for p in reading["phases"]
    )
    rho = graph.graph["GLYPH_FACTORS"]["RA_epi_diff"]
    assert rho == 1 / (2 * math.pi)
    mean = math.fsum(reading["participant_forms"]) / len(neighbors)
    row = (1 - rho) * left["state"][A]["epi"] + rho * mean
    lower, upper, mode, _ = operators._operator_epi_clip_policy(graph.graph)
    assert mode == "hard" and lower < row < upper
    measured = right["state"][A]["epi"]
    assert measured == pytest.approx(row, rel=0, abs=ABS_TOL)
    assert measured == pytest.approx(expected_form, rel=0, abs=ABS_TOL)
    record.update(predicted=expected_form, form_row=row, observed=measured)


def test_first_native_resonance_uses_the_new_relation(record_property):
    arms = (
        ("open_zero", False, 0.0, 0.31919729024738713),
        ("open_input", False, 1 / 16, 0.31919729024738713),
        ("linked_zero", True, 0.0, 0.3125173079575063),
        ("linked_input", True, 1 / 16, 0.31749089992912805),
    )
    records = {}
    try:
        for label, links, increment, expected in arms:
            records[label] = {}
            _run(links, increment, expected, records[label])
        # Only support may differ in the retained projections after acquisition.
        baseline = records["open_zero"]
        for arm in records.values():
            assert arm["um_calls"][0]["before"] == baseline["um_calls"][0]["before"]
            assert arm["after_um"] == baseline["after_um"]
        for support in ("open", "linked"):
            zero, probe = records[support + "_zero"], records[support + "_input"]
            assert zero["fresh_senses"] == probe["fresh_senses"]
            assert zero["second_decisions"][0] == probe["second_decisions"][0]
            # The later mediator endpoint has a distinct, conditional prediction.
            if all(
                tuple(arm["actual_visits"]) == VISITS
                and len(arm["ra_reads"][C]) == 1
                and set(arm["ra_reads"][C][0]["neighbors"]) == {A, B}
                and arm["after_b"]["state"][B]["epi"]
                == arm["after_input"]["state"][B]["epi"]
                for arm in (zero, probe)
            ):
                c_effect = (
                    probe["after_c"]["state"][C]["epi"]
                    - zero["after_c"]["state"][C]["epi"]
                )
                expected_c = 1 / (64 * math.pi)
                if support == "linked":
                    expected_c *= 1 + 1 / (4 * math.pi)
                record_property(
                    support + "_c_contrast",
                    json.dumps(dict(observed=c_effect, expected=expected_c)),
                )
                assert c_effect == pytest.approx(expected_c, rel=0, abs=ABS_TOL)
        open_effect = (
            records["open_input"]["observed"] - records["open_zero"]["observed"]
        )
        link_effect = (
            records["linked_input"]["observed"] - records["linked_zero"]["observed"]
        )
        interaction = link_effect - open_effect
        record_property(
            "contrasts",
            json.dumps(
                dict(open=open_effect, linked=link_effect, interaction=interaction)
            ),
        )
        assert open_effect == 0.0
        assert link_effect == pytest.approx(1 / (64 * math.pi), rel=0, abs=ABS_TOL)
        assert interaction == pytest.approx(1 / (64 * math.pi), rel=0, abs=ABS_TOL)
    finally:
        for label, record in records.items():
            record_property(label, json.dumps(record))
