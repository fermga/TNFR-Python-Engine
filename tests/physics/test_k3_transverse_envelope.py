"""Live controls for the K3 transverse observer and its ideal-Euler envelope.

The prepared control of the scale chapter is rebuilt here from its declared
inputs.  An independent simulation of the ideal simultaneous Euler model
(plain floating point, no engine kernel) reproduces the two retained omission
errors, and the rational envelope of the engine is shown to contain that
trajectory at every step.  The comparison is a finite prepared control: it
selects no partition and derives neither the capacities nor the supplied
averaged-sine phase law.
"""

from __future__ import annotations

import math
from fractions import Fraction as F

import networkx as nx
import pytest

from tnfr.dynamics.dnfr import default_compute_delta_nfr
from tnfr.physics.joint_quotient import (
    bound_k3_transverse_euler,
    observe_k3_transverse_state,
    propose_joint_nodal_phase_step,
)
from tnfr.physics.phase_response import predict_synchronized_joint_euler

FORM = (0.25, 0.1875, 0.0625)
PHASE = (0.25, 0.875, 0.625)
CAPACITY = 1.0
COUPLING = 0.5
EPI_WEIGHT = 0.5
PHASE_WEIGHT = 0.5
STEP = 0.125
STEPS = 32
# The comparison state: same means, delta and q, no hidden phase or form.
LIFT_FORM = (0.25, 0.125, 0.125)
LIFT_PHASE = (0.25, 0.75, 0.75)


def _graph(form=FORM, phase=PHASE) -> nx.Graph:
    graph = nx.complete_graph(3)
    for node in graph:
        graph.nodes[node].update(
            EPI=form[node], theta=phase[node], nu_f=CAPACITY, delta_nfr=0.0
        )
    graph.graph["DNFR_WEIGHTS"] = {
        "phase": PHASE_WEIGHT,
        "epi": EPI_WEIGHT,
        "vf": 0.0,
        "topo": 0.0,
    }
    default_compute_delta_nfr(graph)
    return graph


def _contrasts(form, phase) -> tuple[float, float, float, float]:
    delta = (phase[1] + phase[2]) / 2 - phase[0]
    eta = phase[1] - phase[2]
    q = form[0] - (form[1] + form[2]) / 2
    u = form[1] - form[2]
    return delta, eta, q, u


def _ideal_euler_step(form, phase):
    """One simultaneous step: every row reads the same pre-step state."""

    new_form, new_phase = [], []
    for i in range(3):
        j, k = (n for n in range(3) if n != i)
        real = math.cos(phase[j]) + math.cos(phase[k])
        imaginary = math.sin(phase[j]) + math.sin(phase[k])
        gap = math.atan2(imaginary, real) - phase[i]
        gradient = math.atan2(math.sin(gap), math.cos(gap)) / math.pi
        pressure = (
            EPI_WEIGHT * ((form[j] + form[k]) / 2 - form[i]) + PHASE_WEIGHT * gradient
        )
        pull = math.sin(phase[j] - phase[i]) + math.sin(phase[k] - phase[i])
        new_form.append(form[i] + STEP * CAPACITY * pressure)
        new_phase.append(phase[i] + STEP * (CAPACITY + COUPLING * pull / 2))
    return tuple(new_form), tuple(new_phase)


def test_the_lift_keeps_the_macro_state_and_drops_the_hidden_one() -> None:
    exact = [tuple(map(F, values)) for values in (FORM, PHASE, LIFT_FORM, LIFT_PHASE)]
    form, phase, lift_form, lift_phase = exact

    assert sum(lift_form) == sum(form) and sum(lift_phase) == sum(phase)
    delta, eta, q, u = _contrasts(form, phase)
    assert _contrasts(lift_form, lift_phase) == (delta, 0, q, 0)
    assert (eta, u) == (F(1, 4), F(1, 8))


def test_the_observer_reads_the_declared_contrasts_exactly() -> None:
    state = observe_k3_transverse_state(_graph())

    assert (state.delta, state.eta, state.q, state.u) == (
        F(1, 2),
        F(1, 4),
        F(1, 8),
        F(1, 8),
    )
    assert state.capacity == 1
    assert state.phase_width == F(5, 8)
    assert state.mean_epi == F(1, 6)
    assert state.mean_phase == F(7, 12)


def test_an_independent_trajectory_reproduces_the_retained_omission_errors() -> None:
    full, reduced = (FORM, PHASE), (LIFT_FORM, LIFT_PHASE)
    for _ in range(STEPS):
        full, reduced = _ideal_euler_step(*full), _ideal_euler_step(*reduced)

    delta, eta, q, u = _contrasts(*full)
    lifted_delta, lifted_eta, lifted_q, lifted_u = _contrasts(*reduced)

    assert lifted_eta == 0.0 and lifted_u == 0.0
    assert abs(delta - lifted_delta) == pytest.approx(0.00010148122492026346, rel=1e-9)
    assert abs(q - lifted_q) == pytest.approx(0.00008750642343340054, rel=1e-9)
    assert eta == pytest.approx(0.0110270752, rel=1e-8)
    assert u == pytest.approx(-0.00620438720, rel=1e-8)


def test_the_rational_envelope_contains_the_independent_trajectory() -> None:
    envelope = bound_k3_transverse_euler(
        _graph(), dt=STEP, coupling_strength=COUPLING, steps=STEPS
    )
    assert len(envelope.samples) == STEPS + 1
    final = envelope.samples[-1]
    # The two bounds printed with the retained table.
    assert float(final.delta_omission_upper) == pytest.approx(
        0.00022025172008861333, rel=1e-12
    )
    assert float(final.q_omission_upper) == pytest.approx(
        0.00014777434227552532, rel=1e-12
    )

    full, reduced = (FORM, PHASE), (LIFT_FORM, LIFT_PHASE)
    slack = 1e-12
    for sample in envelope.samples:
        delta, eta, q, u = _contrasts(*full)
        lifted_delta, _, lifted_q, _ = _contrasts(*reduced)
        assert abs(delta) <= float(sample.delta_upper) + slack
        assert abs(eta) <= float(sample.eta_upper) + slack
        assert abs(u) <= float(sample.u_upper) + slack
        assert abs(delta - lifted_delta) <= float(sample.delta_omission_upper) + slack
        assert abs(q - lifted_q) <= float(sample.q_omission_upper) + slack
        full, reduced = _ideal_euler_step(*full), _ideal_euler_step(*reduced)

    # The bound is not vacuous: it stays within a small factor of the error.
    assert float(final.delta_omission_upper) < 3 * 0.00010148122492026346
    assert float(final.q_omission_upper) < 2 * 0.00008750642343340054


def test_the_joint_phase_proposal_matches_the_independent_step_on_the_lift() -> None:
    form, phase = LIFT_FORM, LIFT_PHASE
    proposal = propose_joint_nodal_phase_step(
        _graph(form, phase), ((0,), (1, 2)), dt=STEP, coupling_strength=COUPLING
    )
    _, expected = _ideal_euler_step(form, phase)

    assert tuple(map(float, proposal.fine_phase_after)) == pytest.approx(
        expected, abs=1e-15
    )
    # A synchronized pair is one block: fine and counted endpoints agree.
    assert all(abs(float(defect)) <= 1e-15 for defect in proposal.phase_step_defect)
    assert proposal.counted_neighbors == ((1, 1), (0, 1))


def test_the_tangent_prediction_and_its_bounds_hold_on_the_same_control() -> None:
    prediction = predict_synchronized_joint_euler(
        _graph(), dt=STEP, coupling_strength=COUPLING, steps=STEPS
    )
    origin = sum(PHASE) / 3
    assert float(prediction.phase_origin) == pytest.approx(origin, abs=1e-15)
    assert prediction.phase_width == F(5, 8)

    def laplacian(values):
        return tuple(
            values[i] - sum(values[n] for n in range(3) if n != i) / 2 for i in range(3)
        )

    linear_form = FORM
    linear_offset = tuple(angle - origin for angle in PHASE)
    full = (FORM, PHASE)
    for sample in prediction.samples:
        # The closed modal powers agree with a plain linear Euler recurrence.
        assert sample.epi == pytest.approx(linear_form, abs=1e-12)
        assert sample.phase_offset == pytest.approx(linear_offset, abs=1e-12)

        # The ideal nonlinear model stays within the two sup-norm bounds.
        elapsed = sample.step * STEP * CAPACITY
        offset = tuple(angle - origin - elapsed for angle in full[1])
        phase_error = max(abs(a - b) for a, b in zip(offset, linear_offset))
        form_error = max(abs(a - b) for a, b in zip(full[0], linear_form))
        assert phase_error <= float(sample.phase_error_upper) + 1e-12
        assert form_error <= float(sample.epi_error_upper) + 1e-12

        form_pull, phase_pull = laplacian(linear_form), laplacian(linear_offset)
        linear_form = tuple(
            x
            - STEP * CAPACITY * EPI_WEIGHT * fx
            - STEP * CAPACITY * PHASE_WEIGHT / math.pi * fz
            for x, fx, fz in zip(linear_form, form_pull, phase_pull)
        )
        linear_offset = tuple(
            z - STEP * COUPLING * fz for z, fz in zip(linear_offset, phase_pull)
        )
        full = _ideal_euler_step(*full)

    final = prediction.samples[-1]
    assert final.step == STEPS
    assert 0 < float(final.phase_error_upper) < 1
    assert 0 < float(final.epi_error_upper) < 1
