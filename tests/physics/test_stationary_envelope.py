r"""Controls of the stationary-metric envelope of directed EPI diffusion.

For fixed positive capacity ``nu`` on a strongly connected graph the flow
``x' = -diag(nu) L x`` conserves the mean weighted by ``h_i = pi_i / nu_i`` and
its centred energy decays at twice the first positive generalized eigenvalue
of the symmetrized stationary-flow Laplacian. Each expected value below is a
closed form, an independent computation or the symmetric theorem's own owner.
"""

from __future__ import annotations

import math

import networkx as nx
import numpy as np
import pytest

from tnfr.physics import verify_heterogeneous_diffusion_stability
from tnfr.physics.directed_diffusion import (
    consensus_projection,
    directed_rw_laplacian,
    dissipative_envelope_bound,
    stationary_distribution,
    stationary_envelope_bound,
    stationary_envelope_constants,
    total_variation_bound,
)
from tnfr.physics.heterogeneous_vf import (
    heterogeneous_generator,
    heterogeneous_stationary_distribution,
)
from tnfr.physics.spectral_projectors import matrix_exponential
from tnfr.physics.transient_u2 import nonconsensus_basis, symmetric_part_min_eig

NON_NORMAL_SC = np.array(
    [[0, 2, 0, 0], [0, 0, 2, 0], [0, 0, 0, 2], [2, 0, 1, 0]], dtype=float
)
WEIGHTED_COUNTEREXAMPLE = np.array(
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
CAPACITY = np.array([0.5, 2.0, 1.0, 3.0])


def _restricted_rate(adjacency, capacity):
    """First positive Rayleigh quotient on ``h^T y = 0``, without a similarity."""
    transition = np.eye(len(adjacency)) - directed_rw_laplacian(adjacency)
    pi = stationary_distribution(adjacency)
    weights = pi / capacity
    flow = pi[:, None] * transition
    dirichlet = np.diag(pi) - (flow + flow.T) / 2.0
    _, _, rows = np.linalg.svd(weights.reshape(1, -1))
    basis = rows[1:].T
    quotient = np.linalg.solve(
        basis.T @ np.diag(weights) @ basis, basis.T @ dirichlet @ basis
    )
    return float(np.min(np.linalg.eigvals(quotient).real))


def test_unit_path_has_the_closed_form_constants():
    path = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float)
    gain, rate = stationary_envelope_constants(path)
    # pi = (1/4, 1/2, 1/4); the normalized Laplacian of P3 has spectrum 0, 1, 2.
    assert gain == pytest.approx(math.sqrt(2.0), rel=1e-12)
    assert rate == pytest.approx(1.0, rel=1e-12)


def test_directed_cycle_has_the_closed_form_constants():
    cycle = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], dtype=float)
    gain, rate = stationary_envelope_constants(cycle)
    # Uniform pi; I - (P + P^T)/2 has spectrum 0, 3/2, 3/2.
    assert gain == pytest.approx(1.0, rel=1e-12)
    assert rate == pytest.approx(1.5, rel=1e-12)


def test_two_node_rate_is_the_symmetric_closed_form():
    gain, rate = stationary_envelope_constants(
        np.array([[0.0, 2.0], [2.0, 0.0]]), capacity=[0.5, 2.0]
    )
    # h is proportional to d/nu = (4, 1) and lambda_* = 5/2 for this pair.
    assert gain == pytest.approx(2.0, rel=1e-12)
    assert rate == pytest.approx(2.5, rel=1e-12)


def test_symmetric_conductance_gives_the_symmetric_theorem_rate():
    graph = nx.path_graph(5)
    weights = [0.7, 2.0, 0.3, 1.1]
    capacity = [0.4, 1.3, 2.2, 0.9, 1.7]
    for (left, right), weight in zip(graph.edges, weights):
        graph.edges[left, right]["weight"] = weight
    for node, nu_f in zip(graph, capacity):
        graph.nodes[node].update(EPI=0.1 * node, nu_f=nu_f, theta=0.0)
    owner = verify_heterogeneous_diffusion_stability(graph)
    adjacency = nx.to_numpy_array(graph, nodelist=list(graph), weight="weight")

    gain, rate = stationary_envelope_constants(adjacency, capacity=capacity)

    assert rate == pytest.approx(owner.generalized_gap, rel=1e-10)
    metric = np.asarray(owner.metric_weights, dtype=float)
    assert gain == pytest.approx(math.sqrt(metric.max() / metric.min()), rel=1e-10)


@pytest.mark.parametrize(
    "adjacency, capacity",
    [
        (NON_NORMAL_SC, np.ones(4)),
        (NON_NORMAL_SC, CAPACITY),
        (WEIGHTED_COUNTEREXAMPLE, np.ones(6)),
        (WEIGHTED_COUNTEREXAMPLE, np.array([0.3, 1.0, 2.5, 0.8, 1.6, 0.5])),
    ],
)
def test_rate_equals_the_restricted_rayleigh_quotient(adjacency, capacity):
    _, rate = stationary_envelope_constants(adjacency, capacity=capacity)
    assert rate > 0.0
    assert rate == pytest.approx(_restricted_rate(adjacency, capacity), rel=1e-9)


def test_unit_capacity_is_the_default():
    assert stationary_envelope_constants(NON_NORMAL_SC) == pytest.approx(
        stationary_envelope_constants(NON_NORMAL_SC, capacity=np.ones(4)), rel=1e-12
    )


def test_heterogeneous_flow_conserves_the_weighted_mean_and_decays():
    generator = heterogeneous_generator(CAPACITY, NON_NORMAL_SC)
    weights = heterogeneous_stationary_distribution(CAPACITY, NON_NORMAL_SC)
    gain, rate = stationary_envelope_constants(NON_NORMAL_SC, capacity=CAPACITY)
    pi = stationary_distribution(NON_NORMAL_SC)
    transition = np.eye(4) - directed_rw_laplacian(NON_NORMAL_SC)
    initial = np.array([1.0, -1.0, 0.5, -0.25])
    mean = float(weights @ initial)
    centred = initial - mean
    energy = 0.5 * float(weights @ centred**2)

    # The dissipation identity, summed edge by edge from the stationary flow.
    edge_sum = sum(
        pi[i] * transition[i, j] * (centred[i] - centred[j]) ** 2
        for i in range(4)
        for j in range(4)
    )
    rate_of_energy = float((weights * centred) @ (-generator @ initial))
    assert rate_of_energy * (pi / CAPACITY).sum() == pytest.approx(
        -0.5 * edge_sum, rel=1e-12
    )

    for time in np.linspace(0.0, 6.0, 25):
        state = matrix_exponential(-generator * time) @ initial
        assert float(weights @ state) == pytest.approx(mean, abs=1e-12)
        deviation = state - mean
        assert 0.5 * float(weights @ deviation**2) <= energy * math.exp(
            -2.0 * rate * time
        ) * (1.0 + 1e-9)
        assert np.linalg.norm(deviation) <= gain * math.exp(
            -rate * time
        ) * np.linalg.norm(centred) * (1.0 + 1e-9)


def test_envelope_holds_where_the_euclidean_logarithmic_norm_certifies_nothing():
    adjacency = WEIGHTED_COUNTEREXAMPLE
    assert symmetric_part_min_eig(adjacency) < 0.0
    initial = np.array([1.0, -2.0, 0.5, 3.0, -1.5, 0.25])
    assert np.isinf(dissipative_envelope_bound(adjacency, initial))

    gain, rate = stationary_envelope_constants(adjacency)
    laplacian = directed_rw_laplacian(adjacency)
    basis = nonconsensus_basis(adjacency)
    peak = 0.0
    for time in np.linspace(0.0, 30.0, 301):
        restricted = float(
            np.linalg.norm(matrix_exponential(-laplacian * time) @ basis, 2)
        )
        peak = max(peak, restricted)
        assert restricted <= gain * math.exp(-rate * time) * (1.0 + 1e-9)
    assert peak > 1.0  # the Euclidean transient that the envelope must cover

    bound = stationary_envelope_bound(adjacency, initial)
    measured, _, _ = total_variation_bound(adjacency, initial, t_max=120.0)
    assert np.isfinite(bound)
    assert 0.0 < measured <= bound


def test_bound_uses_the_disagreement_and_vanishes_at_consensus():
    assert stationary_envelope_bound(NON_NORMAL_SC, np.full(4, 0.75)) == pytest.approx(
        0.0, abs=1e-12
    )
    initial = np.array([1.0, -1.0, 0.5, -0.5])
    gain, rate = stationary_envelope_constants(NON_NORMAL_SC)
    disagreement = consensus_projection(NON_NORMAL_SC) @ initial
    restricted = directed_rw_laplacian(NON_NORMAL_SC) @ nonconsensus_basis(
        NON_NORMAL_SC
    )
    expected = (
        gain * np.linalg.norm(restricted, 2) * np.linalg.norm(disagreement) / rate
    )
    assert stationary_envelope_bound(NON_NORMAL_SC, initial) == pytest.approx(
        expected, rel=1e-12
    )
    shifted = stationary_envelope_bound(NON_NORMAL_SC, initial + 4.0)
    assert shifted == pytest.approx(expected, rel=1e-9)


def test_constants_are_relabel_invariant():
    order = [2, 0, 3, 1]
    permutation = np.zeros((4, 4))
    for source, target in enumerate(order):
        permutation[target, source] = 1.0
    relabelled = permutation @ NON_NORMAL_SC @ permutation.T
    assert stationary_envelope_constants(
        relabelled, capacity=permutation @ CAPACITY
    ) == pytest.approx(
        stationary_envelope_constants(NON_NORMAL_SC, capacity=CAPACITY), rel=1e-9
    )


def test_no_rate_is_certified_below_the_derived_tolerance():
    weak = 1e-9
    adjacency = np.array(
        [
            [0.0, 1.0, weak, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [weak, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
        ]
    )
    gain, rate = stationary_envelope_constants(adjacency)
    assert rate == 0.0
    assert gain == pytest.approx(1.0, abs=1e-6)
    assert np.isinf(stationary_envelope_bound(adjacency, [1.0, 0.0, -1.0, 0.0]))


def test_single_node_has_no_disagreement():
    lone = np.zeros((1, 1))
    assert stationary_envelope_constants(lone) == (1.0, float("inf"))
    assert stationary_envelope_bound(lone, [3.0]) == 0.0


@pytest.mark.parametrize(
    "capacity",
    [
        [1.0, 1.0, 1.0],
        [1.0, 0.0, 1.0, 1.0],
        [1.0, -2.0, 1.0, 1.0],
        [1.0, float("nan"), 1.0, 1.0],
        [1.0, float("inf"), 1.0, 1.0],
        [True, True, True, True],
        [1.0, True, 1.0, 1.0],
        [1.0, 1.0 + 0.0j, 1.0, 1.0],
        [1.0, None, 1.0, 1.0],
        ["a", "b", "c", "d"],
    ],
)
def test_capacity_outside_the_domain_is_refused(capacity):
    with pytest.raises(ValueError, match="capacity must be a finite positive"):
        stationary_envelope_constants(NON_NORMAL_SC, capacity=capacity)


@pytest.mark.parametrize(
    "initial",
    [
        [1.0, 2.0, 3.0],
        [1.0, float("nan"), 0.0, 0.0],
        [[1.0, 0.0, 0.0, 0.0]],
        [1.0, 1j, 0.0, 0.0],
        [True, 0.0, 0.0, 0.0],
        "abcd",
    ],
)
def test_state_outside_the_domain_is_refused(initial):
    with pytest.raises(ValueError, match="x0 must be a finite vector"):
        stationary_envelope_bound(NON_NORMAL_SC, initial)


def test_reducible_walk_keeps_the_stationary_gate():
    absorbing = np.array([[0.0, 1.0], [0.0, 0.0]])
    with pytest.raises(ValueError, match="strictly positive"):
        stationary_envelope_constants(absorbing)
