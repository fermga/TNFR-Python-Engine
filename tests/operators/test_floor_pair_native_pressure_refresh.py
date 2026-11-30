"""Does a native pressure refresh open the floor for the restored pair?"""

import math
from fractions import Fraction as Q
from unittest.mock import patch

from tests.operators import test_native_pair_reception_recovery as recovery
from tests.operators.test_emission_episode_admission import _form
from tests.operators.test_joint_emission_onset import _state
from tnfr.dynamics import runtime
from tnfr.dynamics.dnfr import default_compute_delta_nfr
from tnfr.operators import execute_emission_to_floor_visit, observe_operator_epi_growth
from tnfr.operators.event_runtime import execute_operator_event_schedule
from tnfr.operators.event_timing import build_operator_event_schedule
from tnfr.operators.grammar_debt import read_grammar_state
from tnfr.operators.network_stage import _detached_stage_graph

A, C = recovery.A, recovery.C
NODES = (A, C)
FLOOR, DURATION = Q(3, 8), Q(1, 8)
START = Q(3597771661638627, 2**51)
FORMS = (FLOOR, Q(3446360905845415, 2**53))
CAPACITIES = (Q(4), Q(recovery.floor.RESONATOR_CAPACITY))
STORED = (Q(1, 32), Q(1, 128))


def _operator_state(graph):
    history = graph.graph["history"]
    return tuple(
        (
            read_grammar_state(graph.nodes[n]),
            graph.nodes[n]["_structural_lineage"]["activation_count"],
            history["since_AL"][n],
            history["since_EN"][n],
        )
        for n in NODES
    )


def _check_pair(graph, forms, pressures, time, operator_state):
    assert tuple(graph) == NODES and graph.number_of_edges() == 1
    assert graph[A][C]["weight"] == 1 and not graph.is_directed()
    assert Q(graph.graph["_t"]) == time
    assert tuple(Q(_form(graph, n)) for n in NODES) == forms
    assert tuple(Q(graph.nodes[n]["delta_nfr"]) for n in NODES) == pressures
    assert tuple(Q(graph.nodes[n]["nu_f"]) for n in NODES) == CAPACITIES
    assert all(
        graph.nodes[n]["theta"] == 0 and graph.nodes[n]["Si"] == 1 for n in NODES
    )
    assert _operator_state(graph) == operator_state


def _margin(forms):
    return sum((x - FLOOR) / v for x, v in zip(forms, CAPACITIES, strict=True))


def _flow(graph, schedule, pressures, operator_state):
    result = execute_operator_event_schedule(
        graph, schedule, method="euler", n_jobs=1, include_stage_certificates=True
    )
    assert result.events == () and result.pressure_refresh_callback_invocations == 0
    assert result.all_positive_flow_intervals_binary64_held_pressure_identified
    (interval,) = result.flow_interval_evidence
    assert interval.resolved_method == "euler" and interval.resolved_substeps == 1
    assert interval.integrator_name == "DefaultIntegrator" and interval.gamma_is_none
    assert (
        interval.clipping_applied is False and not interval.extended_dynamics_requested
    )
    report = observe_operator_epi_growth(result)
    assert report.available and report.nodes == NODES
    assert report.exact_start_time == START and report.exact_duration == DURATION
    assert report.exact_end_time == START + DURATION
    assert report.exact_epi_before == FORMS and report.exact_jump_increment == (0, 0)

    # Observe both roundings, first the nodal rate and then the form endpoint.
    # Multiplication by the dyadic duration is exact at these magnitudes.
    rates = tuple(v * p for v, p in zip(CAPACITIES, pressures, strict=True))
    ideal = tuple(x + DURATION * r for x, r in zip(FORMS, rates, strict=True))
    represented = tuple(
        Q(float(x + DURATION * Q(float(r)))) for x, r in zip(FORMS, rates, strict=True)
    )
    increments = tuple(y - x for x, y in zip(FORMS, represented, strict=True))
    assert report.exact_epi_after == represented
    assert report.exact_flow_increment == report.exact_net_increment == increments
    _check_pair(graph, represented, pressures, START + DURATION, operator_state)
    return ideal, represented


def test_native_refresh_reverses_one_rate_but_preserves_a_positive_floor_margin():
    graph = recovery._prepare(source_first=False)
    recovery._receive(graph, recovery.DEFAULT_MIX)
    hit = execute_emission_to_floor_visit(graph, horizon=Q(1, 2))
    assert hit.source == A and tuple(d.applied_glyph for d in hit.decisions) == (
        "IL",
        "AL",
    )
    operator_state = _operator_state(graph)
    assert tuple(row[1:] for row in operator_state) == ((2, 2, 1), (2, 0, 1))
    assert tuple(row[0].history[-3:] for row in operator_state) == (
        ("EN", "AL", "IL"),
        ("EN", "AL", "AL"),
    )
    _check_pair(graph, FORMS, STORED, START, operator_state)
    initial = _state(graph)
    refreshed = _detached_stage_graph(graph)
    control = _detached_stage_graph(graph)
    _check_pair(refreshed, FORMS, STORED, START, operator_state)
    _check_pair(control, FORMS, STORED, START, operator_state)

    # One unit-weight neighbor per row. Phase alignment and equal degree
    # give zero phase and topology contributions. The capacity term opposes
    # and outweighs the small positive form gradient at A.
    phase, rest = math.pi / (math.pi + 1), 1 / (math.pi + 1)
    weights = {"phase": phase, "epi": phase * rest, "vf": rest * rest, "topo": 0.0}
    assert math.fsum(weights.values()) == 1.0
    epi = weights["epi"] * float(FORMS[1] - FORMS[0])
    capacity = weights["vf"] * float(CAPACITIES[1] - CAPACITIES[0])
    assert 0 < epi < -capacity
    pressure_a = Q(epi + capacity)
    pressures = (pressure_a, -pressure_a)
    schedule = build_operator_event_schedule(
        (), start_time=START, flow_durations=(DURATION,)
    )
    with patch.object(
        runtime, "_invoke_dnfr_hook", wraps=runtime._invoke_dnfr_hook
    ) as invoke:
        owner = runtime._refresh_delta_nfr(refreshed, n_jobs=1)
        assert owner is default_compute_delta_nfr
        meta = refreshed.graph["_DNFR_META"]
        assert meta["hook"] == owner.__name__ and meta["weights_effective"] == weights
        _check_pair(refreshed, FORMS, pressures, START, operator_state)
        _check_pair(control, FORMS, STORED, START, operator_state)
        ideal, represented = _flow(refreshed, schedule, pressures, operator_state)
        held_ideal, held_represented = _flow(control, schedule, STORED, operator_state)
        invoke.assert_called_once_with(owner, refreshed, n_jobs=1)
    assert _state(graph) == initial

    assert represented[0] < FLOOR < FORMS[1] < represented[1]
    assert all(x < y for x, y in zip(FORMS, held_represented, strict=True))
    margin = _margin(FORMS)
    assert _margin(ideal) == margin == Q(68661185317543, 9365584325942408)
    assert _margin(held_ideal) == margin + DURATION * sum(STORED)
    # The represented invariant has a signed residual. At this endpoint
    # its magnitude is too small to exhaust the initial weighted reserve.
    residual = _margin(represented) - margin
    # Multiplication by 4 and by 1/8 is exact here. Each endpoint incurs
    # at most half an ULP; only C's refreshed rate also needs rounding.
    half_ulp = Q(1, 2**55)
    bound = (
        half_ulp / CAPACITIES[0] + (half_ulp + DURATION * Q(1, 2**56)) / CAPACITIES[1]
    )
    assert abs(residual) <= bound < margin
    assert residual == -Q(51927308992685, 10544710520105296655676543598592)
    control_error = _margin(held_represented) - _margin(held_ideal)
    assert control_error == -Q(17, 1198794793720628224)
    assert abs(control_error) < bound and _margin(held_represented) > margin
