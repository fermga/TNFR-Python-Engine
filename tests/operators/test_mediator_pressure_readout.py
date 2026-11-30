"""Can a second Resonance read the distant pressure through a held nodal interval?"""

import json
import math
from dataclasses import asdict
from unittest.mock import patch

import pytest

from tests.operators._coupling_candidate_observation import observe_candidate_pair
from tests.operators._coupling_local_observation import observe_local_information
from tests.operators.test_batch_arrival_recipient_action import _snapshot
from tests.operators.test_coupling_crossing_cuts import PATH, VISITS
from tests.operators.test_dissonance_arrival_selection import _prepare_offer
from tests.operators.test_emission_triple_mutation import NODES, A, B, C
from tnfr import gamma
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_D2EPI, ALIAS_DEPI
from tnfr.dynamics import integrators, selectors
from tnfr.dynamics.structural_clip import resolve_clip_policy
from tnfr.operators import Coupling, Resonance
from tnfr.operators._phase_gate import resolve_u3_phase_neighbors
from tnfr.operators.dissonance_selection import execute_batch_arrival_decision
from tnfr.operators.network_stage import (
    TWO_PHASE_JACOBI,
    _detached_stage_graph,
    execute_coupling_stage,
    execute_neighbor_stage,
)


def _prepare(pressure):
    graph = _prepare_offer(15 / 32)
    graph.remove_edge(A, B)
    graph.nodes[A].update(EPI=1 / 4, delta_nfr=pressure)
    graph.nodes[B].update(EPI=25 / 64, theta=math.pi / 12, delta_nfr=1 / 2)
    graph.nodes[C].update(EPI=11 / 32, delta_nfr=5 / 512)
    return graph


def _inverse_form(before, after, rho):
    z = before["members"][C]["epi"]
    q = after["members"][C]["epi"]
    return 2 * (q - (1 - rho) * z) / rho - before["members"][B]["epi"]


def _decode(local, factors, threshold):
    """Use only B, its neighbor C, the supplied law and population summaries."""
    early, before_ra, after_ra, after_um, after_flow, final = local
    rho = factors["RA_epi_diff"]
    form = _inverse_form(before_ra, after_ra, rho)
    later_form = _inverse_form(after_flow, final, rho)
    z, q = before_ra["members"][C], after_ra["members"][C]
    phase = (
        2 * (z["phase"] + (q["phase"] - z["phase"]) / factors["RA_phase_coupling"])
        - before_ra["members"][B]["phase"]
    )
    v, w = q["capacity"], after_um["members"][C]["capacity"]
    capacity = (
        2 * (v + (w - v) / factors["UM_vf_sync"]) - after_ra["members"][B]["capacity"]
    )
    elapsed = after_flow["clock"] - after_um["clock"]
    result = dict(
        form=form,
        later_form=later_form,
        phase=phase,
        capacity=capacity,
        elapsed=elapsed,
        pressure=None,
        sense=None,
        score=None,
        eligible=None,
    )
    if elapsed == 0:
        return result

    pressure = (later_form - form) / (elapsed * capacity)
    vf_max, pressure_max = early["si_maxima"]
    alpha, beta, gamma_weight = early["si_weights"]
    own, neighbor = early["members"][B], early["members"][C]
    sense = (
        alpha * capacity / vf_max
        + beta * (1 - abs(phase - neighbor["phase"]) / math.pi)
        + gamma_weight * (1 - abs(pressure) / pressure_max)
    )
    pushed = (
        own["phase"] + factors["UM_theta_push"] * (neighbor["phase"] - own["phase"]) / 2
    )
    own_form = own["epi"]
    score = (
        0.5 * (1 - abs(pushed - phase) / math.pi)
        + 0.25 * (1 - abs(own_form - form) / (abs(own_form) + abs(form) + 1e-9))
        + 0.25 * (1 - abs(early["fresh_si"][B] - sense))
    )
    result.update(
        pressure=pressure, sense=sense, score=score, eligible=score >= threshold
    )
    return result


def _measure(graph, duration, record):
    cuts = [_detached_stage_graph(graph)]
    local, trace = [], []
    record.update(local=local, stages=[])
    boundary = selectors._NativeBatchObservation.boundary

    def sample():
        cuts.append(_detached_stage_graph(graph))
        local.append(observe_local_information(_detached_stage_graph(cuts[-1])))

    def capture(observer, stage, node=None):
        boundary(observer, stage, node)
        if stage == "post_dispatch":
            cuts.append(_detached_stage_graph(graph))

    assert tuple(graph) == NODES and tuple(graph[C]) == (B, A)
    assert graph.graph.get("UM_SYNC_VF", True) is True
    with patch.object(selectors._NativeBatchObservation, "boundary", capture):
        try:
            batch = execute_batch_arrival_decision(graph, decision_trace=trace)
        finally:
            record["decisions"] = [asdict(decision) for decision in trace]
    record["batch"] = asdict(batch)
    assert not batch.contributions and batch.receiver is None
    assert tuple((d.node, d.applied_glyph) for d in trace) == VISITS
    assert all(
        d.selector_evaluated and d.grammar_decision.allowed and d.status == "applied"
        for d in trace
    )
    assert len(cuts) == 4
    local.extend(
        observe_local_information(_detached_stage_graph(cut)) for cut in cuts[1:]
    )

    coupling = execute_coupling_stage(
        graph, Coupling(), (C,), validate_preconditions=True
    )
    record["stages"].append(asdict(coupling))
    assert (coupling.glyph, coupling.schedule, coupling.nodes_processed) == (
        "UM",
        TWO_PHASE_JACOBI,
        1,
    )
    sample()

    assert graph.graph["_t"] == 1
    assert graph.graph["use_extended_dynamics"] is False
    assert graph.graph["GAMMA"] == {"type": "none"}
    assert gamma.GAMMA_REGISTRY["none"] is gamma._BUILTIN_GAMMA_ENTRIES["none"]
    assert resolve_clip_policy(graph.graph)[:3] == (-1, 1, "hard")
    grid = integrators.prepare_integration_params(graph, duration, 1.0, "euler")
    assert grid == (duration, 1, 1.0, "euler")
    record["flow"] = dict(
        grid=grid,
        positive_substeps=int(duration > 0),
        backend="numpy" if integrators.np is not None else "python",
    )
    integrators.update_epi_via_nodal_equation(
        graph, dt=duration, t=1.0, method="euler", n_jobs=1
    )
    assert graph.graph["_t"] == 1 + duration
    sample()

    resonance = execute_neighbor_stage(
        graph,
        Resonance(),
        (C,),
        validate_preconditions=True,
        require_exact_operator=True,
    )
    record["stages"].append(asdict(resonance))
    assert (resonance.glyph, resonance.schedule, resonance.nodes_processed) == (
        "RA",
        TWO_PHASE_JACOBI,
        1,
    )
    sample()

    threshold = graph.graph["UM_COMPAT_THRESHOLD"]
    assert threshold == pytest.approx(math.pi / (1 + math.pi), rel=0, abs=2**-50)
    record.update(
        threshold=threshold,
        estimate=_decode(local, graph.graph["GLYPH_FACTORS"], threshold),
    )
    return cuts


def _audit(cuts, pressure, duration, record):
    """Open the sealed remote states and earlier ordinary UM only after prediction."""
    states = [_snapshot(graph) for graph in cuts]
    record["cuts"] = states
    record["flow_rows"] = {}
    entry, early, pre_ra, post_ra, pre_flow, post_flow, final = states
    assert all(tuple(graph.edges(data="weight")) == PATH for graph in cuts)
    assert all(cut["clock"] == 1 for cut in states[:5])
    assert post_flow["clock"] == final["clock"] == 1 + duration
    factors = cuts[0].graph["GLYPH_FACTORS"]
    rho = factors["RA_epi_diff"]
    for pre, post, graph, glyph in (
        (pre_ra, post_ra, cuts[2], "RA"),
        (post_ra, pre_flow, cuts[3], "UM"),
        (post_flow, final, cuts[5], "RA"),
    ):
        rows = pre["state"]
        admitted = resolve_u3_phase_neighbors(
            graph.graph,
            rows[C]["phase"],
            graph[C],
            phase_getter=lambda n: rows[n]["phase"],
            operator_code=glyph,
        )
        assert admitted.neighbors == (B, A)
        if glyph == "RA":
            raw = (1 - rho) * rows[C]["epi"] + rho * (
                rows[A]["epi"] + rows[B]["epi"]
            ) / 2
            assert 0 < raw < 1
            assert post["state"][C]["epi"] == pytest.approx(raw, rel=0, abs=2**-50)

    for node, initial_glyph in VISITS:
        before, after = pre_flow["state"][node], post_flow["state"][node]
        assert after["pressure"] == before["pressure"]
        assert after["capacity"] == before["capacity"]
        assert after["phase"] == before["phase"]
        assert after["history"] == before["history"] and after["step"] == before["step"]
        expected = before["epi"] + duration * before["capacity"] * before["pressure"]
        assert 0 < expected < 1
        assert after["epi"] == pytest.approx(expected, rel=0, abs=2**-50)
        before_rates, after_rates = (
            tuple(
                get_attr(cut.nodes[node], alias, 0.0, strict=True)
                for alias in (ALIAS_DEPI, ALIAS_D2EPI)
            )
            for cut in cuts[4:6]
        )
        record["flow_rows"][node] = dict(
            before_rates=before_rates,
            after_rates=after_rates,
            form_residual=after["epi"] - expected,
        )
        if duration:
            assert after_rates[0] == pytest.approx(
                before["capacity"] * before["pressure"], rel=0, abs=2e-13
            )
        else:
            assert before_rates == after_rates
        extra = ("UM", "RA") if node == C else ()
        assert final["state"][node]["history"] == entry["state"][node]["history"] + (
            initial_glyph,
            *extra,
        )
        assert final["state"][node]["step"] == entry["state"][node]["step"] + 1 + len(
            extra
        )
        assert not final["state"][node]["inbox"]
    assert final["waits"] == pre_flow["waits"] == post_ra["waits"]
    remote = early["state"][A]
    assert early["state"][A]["epi"] == pre_flow["state"][A]["epi"]
    assert all(s["state"][A]["pressure"] == pressure for s in states)
    assert all(s["state"][A]["capacity"] == remote["capacity"] for s in states[1:])
    prediction = record["estimate"]
    assert prediction["elapsed"] == duration
    assert prediction["capacity"] == pytest.approx(remote["capacity"], rel=0, abs=2e-13)
    assert prediction["phase"] == pytest.approx(remote["phase"], rel=0, abs=2e-13)
    assert prediction["form"] == pytest.approx(remote["epi"], rel=0, abs=2e-13)
    assert prediction["later_form"] == pytest.approx(
        post_flow["state"][A]["epi"], rel=0, abs=2e-13
    )
    proposal = observe_candidate_pair(_detached_stage_graph(cuts[1]))
    record["post_a_um"] = proposal
    oracle = proposal["directions"][B]
    assert oracle["grammar_allowed"] and oracle["preconditions_allowed"]
    assert oracle["threshold"] == record["threshold"]
    low = pressure == 1 / 32
    assert oracle["admitted"] == low
    assert oracle["score"] == pytest.approx(
        0.75867260 if low else 0.75821714, rel=0, abs=5e-9
    )
    if duration:
        assert prediction["pressure"] == pytest.approx(pressure, rel=0, abs=2e-12)
        assert prediction["sense"] == pytest.approx(
            proposal["senses"][A], rel=0, abs=2e-13
        )
        assert prediction["score"] == pytest.approx(oracle["score"], rel=0, abs=2e-13)
        assert prediction["eligible"] == oracle["admitted"]
    else:
        assert pre_flow == post_flow
        assert all(
            prediction[key] is None
            for key in ("pressure", "sense", "score", "eligible")
        )


def test_mediator_resonance_reads_held_pressure(record_property):
    cases = (
        ("low_elapsed", 1 / 32, 1 / 16),
        ("high_elapsed", 3 / 64, 1 / 16),
        ("low_zero", 1 / 32, 0.0),
        ("high_zero", 3 / 64, 0.0),
    )
    observations, records = {}, {}
    try:
        for name, pressure, duration in cases:
            records[name] = {}
            observations[name] = _measure(_prepare(pressure), duration, records[name])
        # All four independent predictions precede every remote audit.
        for name, pressure, duration in cases:
            _audit(observations[name], pressure, duration, records[name])
        low, high, zero_low, zero_high = (
            records[name]["local"] for name, _, _ in cases
        )
        assert low[:4] == high[:4] == zero_low[:4] == zero_high[:4]
        assert low[:-1] == high[:-1]
        assert zero_low == zero_high
        contrast = high[-1]["members"][C]["epi"] - low[-1]["members"][C]["epi"]
        remote_capacity = records["low_elapsed"]["estimate"]["capacity"]
        expected = (
            (1 / (2 * math.pi)) / 2 * (1 / 16) * remote_capacity * (3 / 64 - 1 / 32)
        )
        assert contrast > 0 and contrast == pytest.approx(expected, rel=0, abs=2e-15)
        record_property(
            "local_contrast", json.dumps(dict(observed=contrast, expected=expected))
        )
    finally:
        for name, record in records.items():
            record_property(name, json.dumps(record))
