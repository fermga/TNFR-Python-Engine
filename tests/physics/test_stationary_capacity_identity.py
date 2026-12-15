"""Analytic stationary form/phase targets and independently changed capacity.

All targets and controls are declared before a detached production-kernel
capture. The phase-compensation controls execute one native selector batch
and coordinator invocation each; there is no integration or complete step.
No solver, pressure fit, forced operator or longer trajectory is used.
The analytic target has zero pressure over exact reals; its materialized graph
retains phase/kernel/form-rounding residuals rather than claiming exact runtime
stationarity. Stored zero pressure is supplied initialization, not evidence.
"""

import math
from copy import deepcopy
from fractions import Fraction

import networkx as nx
import pytest

from tnfr.constants import DEFAULTS, inject_defaults
from tnfr.dynamics.dnfr import default_compute_delta_nfr
from tnfr.physics.forcing_realization import (
    capture_non_epi_forcing,
    observe_forcing_capacity_difference,
)

F = Fraction


def _analytic_target(*, disconnected=False, zero_vf_weight=False):
    graph = nx.Graph()
    if disconnected:
        graph.add_nodes_from(range(5))
        graph.add_weighted_edges_from(((0, 1, 1), (2, 3, 2)))
        capacity = (F(1, 2), F(1), F(1, 2), F(1), F(3, 4))
        phase_units = (F(0), F(1, 8), F(0), F(1, 8), F(0))
    else:
        graph.add_weighted_edges_from(((0, 1, 1), (1, 2, 2)))
        capacity = (F(1, 2), F(1), F(1, 2))
        phase_units = (F(0), F(1, 8), F(0))
    inject_defaults(graph)
    graph.graph.update(
        RANDOM_SEED=17, compute_delta_nfr=default_compute_delta_nfr, _t=0.0
    )
    if zero_vf_weight:
        graph.graph["DNFR_WEIGHTS"] = {
            **graph.graph["DNFR_WEIGHTS"],
            "vf": 0.0,
        }
    weights = {key: F(value) for key, value in graph.graph["DNFR_WEIGHTS"].items()}

    # At this particular target the path endpoints have equal phase/capacity;
    # weighted EPI and unweighted capacity neighbor rows therefore coincide.
    # This construction is not valid for arbitrary unequal endpoint capacities.
    target = tuple(
        F(3, 4)
        - weights["phase"] / weights["epi"] * phase
        - weights["vf"] / weights["epi"] * nu
        for phase, nu in zip(phase_units, capacity, strict=True)
    )
    for node, epi, phase, nu in zip(graph, target, phase_units, capacity, strict=True):
        graph.nodes[node].update(
            EPI=float(epi),
            theta=float(phase) * math.pi,
            nu_f=float(nu),
            delta_nfr=0.0,
            glyph_history=[],
        )
    return graph, target


def _capacity_copy(graph, capacity):
    result = deepcopy(graph)
    for node, value in zip(result, capacity, strict=True):
        result.nodes[node]["nu_f"] = float(value)
    return result


@pytest.fixture(scope="module")
def stationary_captures():
    graph, target = _analytic_target()
    contracted = _capacity_copy(graph, (F(7, 12), F(5, 6), F(7, 12)))
    shifted = _capacity_copy(graph, (F(3, 4), F(5, 4), F(3, 4)))
    asymmetric = _capacity_copy(graph, (F(3, 4), F(1), F(1, 2)))
    disconnected, disconnected_target = _analytic_target(disconnected=True)
    component_shifted = _capacity_copy(
        disconnected, (F(3, 4), F(5, 4), F(1), F(3, 2), F(3, 2))
    )
    uncoupled, uncoupled_target = _analytic_target(zero_vf_weight=True)
    uncoupled_contracted = _capacity_copy(uncoupled, (F(7, 12), F(5, 6), F(7, 12)))
    graphs = {
        "baseline": graph,
        "contracted": contracted,
        "shifted": shifted,
        "asymmetric": asymmetric,
        "disconnected": disconnected,
        "component_shifted": component_shifted,
        "uncoupled": uncoupled,
        "uncoupled_contracted": uncoupled_contracted,
    }
    return {
        "graphs": graphs,
        "captures": {
            name: capture_non_epi_forcing(value) for name, value in graphs.items()
        },
        "targets": (target, disconnected_target, uncoupled_target),
        "configuration": deepcopy(graph.graph["DNFR_WEIGHTS"]),
    }


def test_regular_nonzero_phase_target_is_analytic_before_kernel_observation(
    stationary_captures,
):
    case = stationary_captures
    baseline = case["captures"]["baseline"]
    assert case["configuration"] == DEFAULTS["DNFR_WEIGHTS"]
    # The prospective target used configured ratios, so verify them against
    # the effective captured coefficients before claiming its ideal balance.
    effective = dict(baseline.normalized_weights)
    for channel in ("phase", "vf"):
        assert effective[channel] / effective["epi"] == (
            F(case["configuration"][channel]) / F(case["configuration"]["epi"])
        )
    assert baseline.snapshot.epi == tuple(F(float(x)) for x in case["targets"][0])
    assert len(set(baseline.snapshot.epi)) == 2
    assert baseline.phase_gradient == pytest.approx(
        (0.125, -0.125, 0.125), rel=0, abs=2e-16
    )
    # The ideal target satisfies degree-weighted compatibility. Materialized
    # singleton phasors and certified midpoint rows round separately; retain
    # their mean defect instead of claiming exact runtime conservation.
    ideal_phase = (F(1, 8), -F(1, 8), F(1, 8))
    assert sum(d * p for d, p in zip((1, 3, 2), ideal_phase, strict=True)) == 0
    realized_balance = sum(
        d * p for d, p in zip((1, 3, 2), baseline.phase_gradient, strict=True)
    )
    rounding_budget = sum(
        d * abs(actual - ideal)
        for d, actual, ideal in zip(
            (1, 3, 2), baseline.phase_gradient, ideal_phase, strict=True
        )
    )
    assert abs(realized_balance) <= rounding_budget < F(1, 10**15)
    assert max(map(abs, baseline.full_kernel_pressure)) < F(1, 10**15)
    assert baseline.snapshot.stored_pressure == (0, 0, 0)
    assert baseline.full_kernel_pressure != baseline.snapshot.stored_pressure


def test_capacity_contraction_breaks_the_same_stationary_form_phase_target(
    stationary_captures,
):
    captures = stationary_captures["captures"]
    result = observe_forcing_capacity_difference(
        captures["baseline"], captures["contracted"]
    )
    b = dict(captures["baseline"].normalized_weights)["vf"]
    assert result.epi_offset == result.phase_offset == 0
    assert result.capacity_pressure_change == (-b / 4, b / 4, -b / 4)
    assert result.phase_realization_change == (0, 0, 0)
    assert result.component_capacity_offsets == (None,)
    assert result.identity_residual == result.stored_identity_residual == (0, 0, 0)
    assert result.fresh_pressure_change == tuple(
        predicted + defect
        for predicted, defect in zip(
            result.capacity_pressure_change, result.kernel_defect_change, strict=True
        )
    )
    assert tuple(float(p) for p in captures["contracted"].full_kernel_pressure) == (
        pytest.approx(-float(b) / 4, rel=0, abs=1e-15),
        pytest.approx(float(b) / 4, rel=0, abs=1e-15),
        pytest.approx(-float(b) / 4, rel=0, abs=1e-15),
    )
    # Supplied stored zeros do not cancel the fresh residual or certify a lock.
    assert result.stored_pressure_change == (0, 0, 0)
    assert result.stored_residual_change == tuple(
        -p for p in result.fresh_pressure_change
    )
    # A represented analytic target still has a small nonzero initial residual:
    # Delta(nu*p) = nu_after*Delta(p) + Delta(nu)*p_before, with BOTH terms.
    p_before = captures["baseline"].full_kernel_pressure
    p_after = captures["contracted"].full_kernel_pressure
    rate_difference = tuple(
        nu_after * after - nu_before * before
        for nu_after, after, nu_before, before in zip(
            result.after.capacity,
            p_after,
            result.before.capacity,
            p_before,
            strict=True,
        )
    )
    baseline_correction = tuple(
        delta * pressure
        for delta, pressure in zip(result.capacity_change, p_before, strict=True)
    )
    assert any(baseline_correction)
    assert rate_difference == tuple(
        nu * delta_p + correction
        for nu, delta_p, correction in zip(
            result.after.capacity,
            result.fresh_pressure_change,
            baseline_correction,
            strict=True,
        )
    )


def test_capacity_pressure_uses_unique_neighbors_not_transport_conductance(
    stationary_captures,
):
    captures = stationary_captures["captures"]
    result = observe_forcing_capacity_difference(
        captures["baseline"], captures["asymmetric"]
    )
    b = dict(captures["baseline"].normalized_weights)["vf"]
    assert result.capacity_pressure_change == (-b / 4, b / 8, 0)
    assert result.capacity_pressure_change[1] != b / 12
    assert result.fresh_pressure_change == pytest.approx(
        tuple(float(p) for p in (-b / 4, b / 8, 0)), rel=0, abs=2e-16
    )
    assert result.identity_residual == (0, 0, 0)


def test_a_common_additive_capacity_shift_is_invisible_to_stationary_pressure(
    stationary_captures,
):
    captures = stationary_captures["captures"]
    result = observe_forcing_capacity_difference(
        captures["baseline"], captures["shifted"]
    )
    assert result.capacity_change == (F(1, 4),) * 3
    assert result.support_components == ((0, 1, 2),)
    assert result.component_capacity_offsets == (F(1, 4),)
    assert result.capacity_pressure_change == result.fresh_pressure_change == (0, 0, 0)
    assert result.identity_residual == (0, 0, 0)
    assert result.before.capacity != result.after.capacity


def test_disconnected_support_retains_independent_component_capacity_offsets(
    stationary_captures,
):
    captures = stationary_captures["captures"]
    result = observe_forcing_capacity_difference(
        captures["disconnected"], captures["component_shifted"]
    )
    assert result.support_components == ((0, 1), (2, 3), (4,))
    assert result.component_capacity_offsets == (F(1, 4), F(1, 2), F(3, 4))
    assert len(set(result.capacity_change)) == 3
    assert result.capacity_pressure_change == result.fresh_pressure_change == (0,) * 5
    assert result.identity_residual == (0,) * 5


def test_zero_capacity_channel_weight_removes_this_stationary_obstruction(
    stationary_captures,
):
    captures = stationary_captures["captures"]
    result = observe_forcing_capacity_difference(
        captures["uncoupled"], captures["uncoupled_contracted"]
    )
    assert dict(captures["uncoupled"].normalized_weights)["vf"] == 0
    assert result.component_capacity_offsets == (None,)
    assert len(set(result.capacity_change)) > 1
    assert result.capacity_pressure_change == result.fresh_pressure_change == (0, 0, 0)
    assert result.identity_residual == (0, 0, 0)
