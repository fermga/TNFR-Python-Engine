r"""Tests for the transient U2 and potential-magnitude certificate.

These tests cover contracting fixtures and a weighted counterexample. The
ambient gain can additionally include the oblique projection factor ``‖Q‖``;
stationary-weighted contraction is tested separately.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from fractions import Fraction
from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

from tnfr.constants.canonical import U6_STRUCTURAL_POTENTIAL_LIMIT
from tnfr.physics import transient_u2 as tu2
from tnfr.physics.directed_diffusion import (
    consensus_projection,
    directed_cayley_adjacency,
)
from tnfr.physics.transient_u2 import (
    certify_transient_u2,
    kreiss_lower_bound,
    nonconsensus_basis,
    peak_transient_gain,
    potential_operator,
    potential_operator_from_graph,
    restricted_generator,
    structural_potential_peak,
    symmetric_part_min_eig,
)

NORMAL = directed_cayley_adjacency(7, {1, 2})
NON_NORMAL = np.array(
    [[0, 2, 0, 0], [0, 0, 2, 0], [0, 0, 0, 2], [2, 0, 1, 0]], dtype=float
)
STAR_IN = np.array(
    [[0, 1, 1, 1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=float
)
NON_NORMALS = [NON_NORMAL, STAR_IN]


def _unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


X4 = _unit([1.0, -1.0, 0.5, -0.5])


# --------------------------------------------------------------------------- #
# Non-consensus basis
# --------------------------------------------------------------------------- #
def test_nonconsensus_basis_orthonormal_and_spans_subspace():
    v = nonconsensus_basis(NON_NORMAL)
    assert v.shape == (4, 3)
    assert np.allclose(v.T @ v, np.eye(3))  # orthonormal
    from tnfr.physics.directed_diffusion import stationary_distribution

    pi = stationary_distribution(NON_NORMAL)
    assert np.allclose(pi @ v, 0.0, atol=1e-9)  # spans {pi^T y = 0}


def test_restricted_generator_shape():
    assert restricted_generator(NON_NORMAL).shape == (3, 3)


# --------------------------------------------------------------------------- #
# Euclidean contraction on the three supplied fixtures
# --------------------------------------------------------------------------- #
def test_symmetric_part_positive_definite_normal_and_nonnormal():
    assert symmetric_part_min_eig(NORMAL) > 0.0
    for w in NON_NORMALS:
        assert symmetric_part_min_eig(w) > 0.0  # Euclidean contraction


def test_peak_gain_is_one_no_transient_amplification():
    peak_n, _ = peak_transient_gain(NORMAL)
    assert peak_n == pytest.approx(1.0, abs=1e-6)
    for w in NON_NORMALS:
        peak, s_star = peak_transient_gain(w)
        assert peak == pytest.approx(1.0, abs=1e-6)  # no per-node-energy growth
        assert s_star == pytest.approx(0.0, abs=1e-6)


def test_kreiss_lower_bound_at_most_peak_gain():
    for w in [NORMAL, *NON_NORMALS]:
        peak, _ = peak_transient_gain(w)
        assert kreiss_lower_bound(w) <= peak * (1.0 + 1e-6)


def test_ambient_gain_equals_consensus_projection_norm_artifact():
    # the naive ambient "transient > 1" is exactly ‖Q‖ (peak at s = 0)
    for w in NON_NORMALS:
        c = certify_transient_u2(w, X4)
        q_norm = float(np.linalg.norm(consensus_projection(w), 2))
        assert c.consensus_projection_norm == pytest.approx(q_norm, abs=1e-9)
        assert c.ambient_oblique_gain == pytest.approx(q_norm, abs=1e-3)
        assert c.ambient_oblique_gain > 1.0  # naive number > 1
        assert c.no_transient_amplification  # but per-node energy = 1


def test_normal_graph_has_unit_ambient_gain():
    c = certify_transient_u2(NORMAL, _unit([1, -1, 0.5, -0.5, 0.3, -0.2, -0.1]))
    assert c.consensus_projection_norm == pytest.approx(1.0, abs=1e-6)
    assert c.ambient_oblique_gain == pytest.approx(1.0, abs=1e-6)


# --------------------------------------------------------------------------- #
# Structural-potential magnitude diagnostics
# --------------------------------------------------------------------------- #
def test_potential_operator_inverse_square_kernel():
    # undirected support path 0-1-2: d(0,1)=1, d(1,2)=1, d(0,2)=2
    w = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float)
    b = potential_operator(w)
    assert np.allclose(np.diag(b), 0.0)
    assert b[0, 1] == pytest.approx(1.0)
    assert b[1, 2] == pytest.approx(1.0)
    assert b[0, 2] == pytest.approx(0.25)  # 1 / 2^2
    assert np.allclose(b, b.T)  # symmetric distance kernel


def test_matrix_potential_kernel_preserves_directed_reachability():
    adjacency = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=float)

    kernel = potential_operator(adjacency)

    assert kernel[0, 1] == pytest.approx(1.0)
    assert kernel[1, 0] == pytest.approx(0.25)


def test_graph_potential_kernel_preserves_directed_weighted_convention():
    graph = __import__("networkx").DiGraph()
    graph.add_weighted_edges_from([(0, 1, 2.0), (1, 2, 3.0), (2, 0, 4.0)])
    nodes, kernel = potential_operator_from_graph(graph)
    assert nodes == [0, 1, 2]
    assert kernel[0, 1] == pytest.approx(0.25)
    assert kernel[0, 2] == pytest.approx(1.0 / 25.0)
    assert kernel[1, 0] == pytest.approx(1.0 / 49.0)


def test_graph_potential_kernel_prefers_length_over_conductance():
    graph = __import__("networkx").DiGraph()
    graph.add_edge(0, 1, weight=100.0, length=2.0)
    graph.add_edge(1, 2, weight=100.0, length=3.0)
    graph.add_edge(0, 2, weight=1.0, length=10.0)

    nodes, kernel = potential_operator_from_graph(graph)

    assert nodes == [0, 1, 2]
    assert kernel[0, 1] == pytest.approx(1.0 / 4.0)
    assert kernel[0, 2] == pytest.approx(1.0 / 25.0)


def test_structural_potential_peak_within_operator_bound():
    for w in [NORMAL, *NON_NORMALS]:
        x = _unit([(-1) ** i * (1.0 / (i + 1)) for i in range(len(w))])
        peak, bound = structural_potential_peak(w, x)
        assert peak <= bound * (1.0 + 1e-6)


def test_small_perturbation_has_small_potential_magnitude_without_u6_verdict():
    # A magnitude below π/2 does not assess U6 without a reference state.
    c = certify_transient_u2(NON_NORMAL, 0.1 * X4)
    assert c.peak_structural_potential_magnitude < U6_STRUCTURAL_POTENTIAL_LIMIT
    assert c.potential_magnitude_below_pi_scale
    assert not c.u6_drift_assessed
    # Compatibility aliases preserve the old API while exposing honest semantics.
    assert c.peak_structural_potential == c.peak_structural_potential_magnitude
    assert c.u6_confined is c.potential_magnitude_below_pi_scale


@pytest.mark.parametrize("kwargs", [{"t_max": -1.0}, {"samples": 1}])
@pytest.mark.parametrize(
    "adjacency", [NORMAL, np.zeros((1, 1))], ids=["nontrivial", "trivial"]
)
def test_finite_transient_scans_reject_degenerate_windows(kwargs, adjacency):
    x = _unit([(-1) ** i / (i + 1) for i in range(len(adjacency))])
    with pytest.raises(ValueError):
        peak_transient_gain(adjacency, **kwargs)
    with pytest.raises(ValueError):
        structural_potential_peak(adjacency, x, **kwargs)


def test_transient_certificate_reports_unassessed_tail():
    x = _unit([1.0, -1.0, 0.5, -0.5, 0.25, -0.25, 0.125])
    certificate = certify_transient_u2(NORMAL, x)
    assert certificate.observation_window_structural == pytest.approx(40.0)
    assert certificate.tail_status == "UNASSESSED_FINITE_WINDOW"
    assert certificate.continuous_u6_status == (
        "NOT_ASSESSED_NO_REFERENCE_STATE_TRAJECTORY"
    )
    assert not certificate.u6_drift_assessed


def test_transient_certificate_rejects_unimplemented_metric_label():
    with pytest.raises(ValueError, match="norm_kind.*euclidean_nonconsensus"):
        certify_transient_u2(NON_NORMAL, X4, norm_kind="weighted_l2")


def test_single_node_certificate_has_trivial_nonconsensus_sector(monkeypatch):
    original_norm = np.linalg.norm

    def reject_empty_reduction(value, *args, **kwargs):
        # NumPy 2.2 rejects both empty infinity and spectral norm reductions.
        # Keep this boundary covered when newer NumPy supplies zero itself.
        if np.asarray(value).size == 0:
            raise ValueError("Empty norm reduction has no maximum")
        return original_norm(value, *args, **kwargs)

    monkeypatch.setattr(np.linalg, "norm", reject_empty_reduction)
    certificate = certify_transient_u2(np.zeros((1, 1)), np.array([0.25]))

    assert certificate.peak_gain == 0.0
    assert certificate.kreiss_lower_bound == 0.0
    assert certificate.integrated_reorganization == 0.0
    assert certificate.integrated_reorganization_bound == 0.0
    assert certificate.bounds_hold


@pytest.mark.parametrize("x0", [[1.0], [1.0, float("nan"), 0.0, 0.0]])
def test_transient_certificate_rejects_misaligned_or_nonfinite_state(x0):
    with pytest.raises(ValueError, match="x0 must be a finite vector"):
        certify_transient_u2(NON_NORMAL, x0)


def test_legacy_dataclass_fields_remain_serializable_and_constructible():
    certificate = certify_transient_u2(NON_NORMAL, X4)
    payload = asdict(certificate)

    assert "peak_structural_potential" in payload
    assert "structural_potential_bound" in payload
    assert "u6_confined" in payload
    rebuilt = type(certificate)(**payload)
    assert rebuilt == certificate
    assert replace(certificate, u6_confined=False).u6_confined is False
    assert (
        certificate.peak_structural_potential_magnitude
        == certificate.peak_structural_potential
    )


# --------------------------------------------------------------------------- #
# Certificate bundle
# --------------------------------------------------------------------------- #
def test_certificate_bounds_hold_and_status_open():
    for w in NON_NORMALS:
        c = certify_transient_u2(w, X4)
        assert c.consensus_projection_residual < 1e-9  # LQ = L
        assert c.spectral_abscissa <= 1e-9  # spectrally stable
        assert c.bounds_hold
        assert "OPEN" in c.claim_status  # U2 metric not decided


def test_certificate_relabel_invariant():
    base = certify_transient_u2(NON_NORMAL, X4)
    perm = [2, 0, 3, 1]
    p = np.zeros((4, 4))
    for i, pi_ in enumerate(perm):
        p[pi_, i] = 1.0
    c = certify_transient_u2(p @ NON_NORMAL @ p.T, p @ X4)
    assert c.peak_gain == pytest.approx(base.peak_gain, abs=1e-6)
    assert c.kreiss_lower_bound == pytest.approx(base.kreiss_lower_bound, abs=1e-6)
    assert c.symmetric_part_min_eig == pytest.approx(
        base.symmetric_part_min_eig, abs=1e-6
    )
    assert c.consensus_projection_norm == pytest.approx(
        base.consensus_projection_norm, abs=1e-6
    )


def test_weighted_nonconsensus_euclidean_contraction_has_counterexample():
    """The weighted graph class is not universally Euclidean-contracting."""
    weights = np.array(
        [
            [0, 1, 0, 0, 0, 12],
            [0, 0, 1, 0, 0, 0],
            [0, 0, 0, 15, 0, 0],
            [0, 9, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 10],
            [1, 0, 0, 0, 0, 0],
        ],
        dtype=float,
    )
    vector = np.array([4341, -4028, -4275, -4065, 2273, 4998], dtype=float)
    basis = nonconsensus_basis(weights)
    restricted = basis.T @ tu2.directed_rw_laplacian(weights) @ basis
    symmetric_part = (restricted + restricted.T) / 2.0
    assert np.min(np.linalg.eigvalsh(symmetric_part)) < -1e-4
    assert np.linalg.norm(restricted @ (basis.T @ vector)) > 0.0

    instrument = run_path(
        str(Path(__file__).resolve().parents[2] / "benchmarks/directed_transient_u2.py")
    )
    np.testing.assert_array_equal(instrument["COUNTEREXAMPLE_WEIGHTS"], weights)
    np.testing.assert_array_equal(instrument["COUNTEREXAMPLE_STATE"], vector)

    # Independently differentiate the norm via an exact symmetric difference
    # along the initial velocity. Quadratic energy makes this identity exact.
    state = tuple(Fraction(int(value)) for value in vector)
    velocity = tuple(
        sum(Fraction(int(w), int(sum(row))) * y for w, y in zip(row, state)) - x
        for row, x in zip(weights, state)
    )
    epsilon = Fraction(1, 100)
    plus = sum((x + epsilon * v) ** 2 for x, v in zip(state, velocity))
    minus = sum((x - epsilon * v) ** 2 for x, v in zip(state, velocity))
    derivative = (plus - minus) / (2 * epsilon)
    assert derivative > 0
    assert instrument["counterexample_energy_derivative"]() == derivative


def test_module_exports_complete():
    expected = {
        "nonconsensus_basis",
        "restricted_generator",
        "symmetric_part_min_eig",
        "peak_transient_gain",
        "kreiss_lower_bound",
        "potential_operator",
        "structural_potential_peak",
        "TransientU2Certificate",
        "certify_transient_u2",
    }
    assert expected <= set(tu2.__all__)


def _tree_adjacency(edges, weights=None):
    size = 1 + max(max(edge) for edge in edges)
    adjacency = np.zeros((size, size))
    for index, (left, right) in enumerate(edges):
        weight = 1.0 if weights is None else weights[index]
        adjacency[left, right] = adjacency[right, left] = weight
    return adjacency


@pytest.mark.parametrize(
    ("edges", "weights", "abscissa", "gain"),
    [
        (
            [(0, 1), (0, 5), (1, 2), (1, 3), (1, 4), (5, 6), (5, 7)],
            None,
            -0.0032047,
            1.00031,
        ),
        (
            [(0, 1), (1, 3), (1, 4), (2, 3)],
            [1.0, 0.01, 0.01, 100.0],
            -0.1114372,
            1.1888,
        ),
    ],
    ids=["unit_tree", "weighted_tree"],
)
def test_euclidean_pressure_can_grow_on_symmetric_conductance(
    edges, weights, abscissa, gain
):
    """The log-norm criterion is not about direction."""

    adjacency = _tree_adjacency(edges, weights)
    assert np.array_equal(adjacency, adjacency.T)

    # Engine owners: a negative symmetric part and a peak gain above one.
    assert tu2.symmetric_part_min_eig(adjacency) == pytest.approx(abscissa, abs=1e-6)
    peak, _time = peak_transient_gain(adjacency, t_max=6.0, samples=600)
    assert peak == pytest.approx(gain, abs=2e-4)
    assert peak > 1.0

    # Independent evolution of p' = -L p: the Euclidean norm of a reachable
    # pressure rises, while the degree-weighted norm never does.
    degree = adjacency.sum(axis=1)
    laplacian = np.eye(len(degree)) - adjacency / degree[:, None]
    values, vectors = np.linalg.eig(laplacian)
    inverse = np.linalg.inv(vectors)

    def evolve(pressure, time):
        return (vectors @ (np.exp(-values * time) * (inverse @ pressure))).real

    basis = nonconsensus_basis(adjacency)
    restricted = basis.T @ laplacian @ basis
    _, directions = np.linalg.eigh((-restricted - restricted.T) / 2.0)
    pressure = basis @ directions[:, -1]
    assert abs(degree @ pressure) < 1e-12 * degree.max() ** 2

    times = np.linspace(0.0, 2.0, 81)
    euclidean = [np.linalg.norm(evolve(pressure, time)) for time in times]
    weighted = [float(degree @ evolve(pressure, time) ** 2) for time in times]
    assert max(euclidean) > euclidean[0] * (1 + 1e-6)
    assert all(
        later <= earlier + 1e-12 for earlier, later in zip(weighted, weighted[1:])
    )
