"""Two readings of the default law that the target requirements consume.

The default pressure makes the continuous form row relax: with phase,
capacity and support held, its generator has a real nonpositive spectrum,
so no linear mode oscillates or travels. The Sense Index and the default
phase coordination read graph-wide quantities: a value in a disconnected
component changes a local reading while the local pressure stays the same.

These are controls on the present engine. They assert no physical remote
interaction and no property of a measured system.
"""

import math

import networkx as nx
import numpy as np
import pytest

from tnfr.alias import get_attr, set_attr
from tnfr.constants import inject_defaults
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_EPI, ALIAS_THETA, ALIAS_VF
from tnfr.dynamics.coordination import coordinate_global_local_phase
from tnfr.dynamics.dnfr import default_compute_delta_nfr
from tnfr.metrics.sense_index import compute_Si

EDGES = (
    (0, 1, 0.7),
    (1, 2, 1.3),
    (2, 3, 0.4),
    (3, 4, 2.0),
    (4, 5, 0.9),
    (5, 0, 1.1),
    (0, 3, 0.6),
)
CAPACITY = (0.4, 1.6, 0.9, 1.2, 0.5, 1.1)
FORM = (0.21, -0.13, 0.05, -0.27, 0.18, 0.02)
PHASES = {
    "uniform": (0.0,) * 6,
    "nonuniform": (0.1, 0.5, -0.2, 0.3, 0.0, 0.4),
}


def _graph(edges, capacity, phase, form):
    graph = nx.Graph()
    graph.add_nodes_from(range(len(form)))
    for left, right, weight in edges:
        graph.add_edge(left, right, weight=weight)
    inject_defaults(graph)
    for node, values in enumerate(zip(form, capacity, phase)):
        for alias, value in zip((ALIAS_EPI, ALIAS_VF, ALIAS_THETA), values):
            set_attr(graph.nodes[node], alias, float(value))
    return graph


def _pressure(edges, capacity, phase, form):
    graph = _graph(edges, capacity, phase, form)
    default_compute_delta_nfr(graph)
    return np.array([get_attr(graph.nodes[node], ALIAS_DNFR, 0.0) for node in graph])


def _form_weight():
    graph = nx.Graph()
    inject_defaults(graph)
    return float(graph.graph["DNFR_WEIGHTS"]["epi"])


def _form_jacobian(edges, capacity, phase, form):
    """Derivative of the default pressure in the form, by exact differences."""
    base = _pressure(edges, capacity, phase, form)
    columns = []
    for node in range(len(form)):
        moved = list(form)
        moved[node] += 0.125
        columns.append((_pressure(edges, capacity, phase, moved) - base) / 0.125)
    return np.array(columns).T


@pytest.mark.parametrize("phase", sorted(PHASES))
def test_held_default_form_generator_is_a_weighted_mean_relaxation(phase):
    """The form generator is ``w N (D^-1 A - I)`` and its spectrum is real."""
    size = len(FORM)
    adjacency = np.zeros((size, size))
    for left, right, weight in EDGES:
        adjacency[left, right] = adjacency[right, left] = weight
    degree = adjacency.sum(axis=1)
    weight = _form_weight()
    assert weight > 0.0

    jacobian = _form_jacobian(EDGES, CAPACITY, PHASES[phase], FORM)
    expected = weight * (adjacency / degree[:, None] - np.eye(size))
    assert np.abs(jacobian - expected).max() < 1e-12

    generator = np.diag(CAPACITY) @ jacobian
    spectrum = np.linalg.eigvals(generator)
    assert np.abs(spectrum.imag).max() < 1e-12
    assert spectrum.real.max() < 1e-12

    # Independent route: P L with P = N D^-1 positive and L = D - A symmetric
    # shares its spectrum with the symmetric matrix P^1/2 L P^1/2.
    scale = np.sqrt(np.array(CAPACITY) / degree)
    symmetric = scale[:, None] * (np.diag(degree) - adjacency) * scale[None, :]
    rates = -weight * np.linalg.eigvalsh(symmetric)
    assert np.sort(spectrum.real) == pytest.approx(np.sort(rates), abs=1e-12)
    assert np.sort(rates)[-1] == pytest.approx(0.0, abs=1e-12)
    assert np.sort(rates)[-2] < -1e-3


@pytest.mark.parametrize("wavenumber", range(7))
def test_ring_modes_of_the_default_form_row_decay_in_place(wavenumber):
    """A ring mode keeps its shape: real rate ``-nu w (1 - cos(2 pi k / n))``."""
    size, capacity = 12, 0.8
    edges = tuple((node, (node + 1) % size, 1.0) for node in range(size))
    held = ((capacity,) * size, (0.0,) * size)
    angle = 2.0 * math.pi * wavenumber / size
    mode = np.array([0.25 * math.cos(angle * node + 0.3) for node in range(size)])
    base = np.array([0.05 * math.sin(1.7 * node) for node in range(size)])

    change = _pressure(edges, *held, base + mode) - _pressure(edges, *held, base)
    rate = -capacity * _form_weight() * (1.0 - math.cos(angle))
    assert capacity * change == pytest.approx(rate * mode, abs=1e-12)
    assert rate <= 0.0


def _two_paths(far_capacity=1.0, far_phase=0.2):
    edges = ((0, 1, 1.0), (1, 2, 1.0), (3, 4, 1.0), (4, 5, 1.0))
    capacity = (1.0, 0.8, 0.9, 1.0, far_capacity, 1.0)
    phase = (0.1, 0.2, 0.3, 0.2, far_phase, 0.1)
    form = (0.1, 0.2, 0.15, 0.1, 0.2, 0.1)
    return _graph(edges, capacity, phase, form)


def _local(graph, alias):
    return [get_attr(graph.nodes[node], alias, 0.0) for node in (0, 1, 2)]


def test_sense_index_reads_a_capacity_in_a_disconnected_component():
    readings = []
    for far_capacity in (1.0, 5.0):
        graph = _two_paths(far_capacity=far_capacity)
        default_compute_delta_nfr(graph)
        index = compute_Si(graph, inplace=False)
        readings.append((_local(graph, ALIAS_DNFR), [index[node] for node in range(3)]))

    (pressure, index), (far_pressure, far_index) = readings
    assert far_pressure == pressure
    assert all(low < 0.5 * high for low, high in zip(far_index, index))


def test_default_phase_coordination_reads_a_phase_in_a_disconnected_component():
    """The global target and the adaptive gains are graph-wide readings."""

    def coordinated(far_phase, **forces):
        graph = _two_paths(far_phase=far_phase)
        coordinate_global_local_phase(graph, **forces)
        return _local(graph, ALIAS_THETA)

    default = coordinated(0.2), coordinated(2.0)
    assert max(abs(a - b) for a, b in zip(*default)) > 1e-3

    graph = nx.Graph()
    inject_defaults(graph)
    local_only = {"global_force": 0.0, "local_force": graph.graph["PHASE_K_LOCAL"]}
    assert coordinated(0.2, **local_only) == coordinated(2.0, **local_only)
    # The middle node sits at its neighbor mean, so the local pull leaves it.
    assert coordinated(0.2, **local_only)[1] == pytest.approx(0.2, abs=1e-15)
