"""One rate expression for the acute phase-locking bounds.

The forced chapters bound the averaged-sine phase law on P2, on the unit
barbell and on a cycle. The three rates are ``K*cos(rho)*lambda_2(D^-1 L)``.
The spectral constant is read from the engine's diffusion spectrum, whose
generator is the same ``D^-1 L``, and compared with closed forms; the two
envelopes are checked against an independent integration of the supplied law.
"""

from __future__ import annotations

import math

import networkx as nx
import numpy as np
import pytest

from tnfr.physics import relaxation_spectrum

COUPLING = 0.8
CAPACITY = 1.0


def _unit_support(graph: nx.Graph) -> nx.Graph:
    for node in graph:
        graph.nodes[node].update(EPI=0.0, nu_f=1.0, theta=0.0)
    return graph


def _barbell() -> nx.Graph:
    return _unit_support(
        nx.Graph([(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5), (2, 3)])
    )


def _spectral_constant(graph: nx.Graph) -> float:
    return float(relaxation_spectrum(graph)[1])


def _averaged_sine_rate(graph: nx.Graph, phase: np.ndarray) -> np.ndarray:
    rate = np.full(len(phase), CAPACITY)
    for node in graph:
        neighbours = list(graph.neighbors(node))
        rate[node] += (COUPLING / len(neighbours)) * sum(
            math.sin(phase[other] - phase[node]) for other in neighbours
        )
    return rate


def _integrate(graph: nx.Graph, phase: np.ndarray, step: float, count: int):
    """Classical Runge-Kutta trajectory of the supplied averaged-sine law."""
    states = [phase.copy()]
    for _ in range(count):
        first = _averaged_sine_rate(graph, phase)
        second = _averaged_sine_rate(graph, phase + step / 2.0 * first)
        third = _averaged_sine_rate(graph, phase + step / 2.0 * second)
        fourth = _averaged_sine_rate(graph, phase + step * third)
        phase = phase + step / 6.0 * (first + 2.0 * second + 2.0 * third + fourth)
        states.append(phase.copy())
    return states


def test_spectral_constant_has_the_three_closed_forms():
    assert _spectral_constant(_unit_support(nx.path_graph(2))) == pytest.approx(
        2.0, rel=1e-12
    )
    assert _spectral_constant(_barbell()) == pytest.approx(
        (11.0 - math.sqrt(73.0)) / 12.0, rel=1e-12
    )
    for size in (5, 6, 9):
        assert _spectral_constant(_unit_support(nx.cycle_graph(size))) == pytest.approx(
            1.0 - math.cos(2.0 * math.pi / size), rel=1e-12
        )


def test_barbell_error_obeys_the_degree_weighted_envelope():
    graph = _barbell()
    degree = np.array([graph.degree[node] for node in graph], dtype=float)
    initial = np.array([0.3, -0.2, 0.1, -0.3, 0.25, -0.05])
    mean = float(degree @ initial / degree.sum())
    start = initial - mean
    spread = float(start.max() - start.min())
    assert spread < math.pi / 2.0
    rate = COUPLING * math.cos(spread) * _spectral_constant(graph)
    step, count = 0.01, 3000
    norms = []
    for index, phase in enumerate(_integrate(graph, initial, step, count)):
        time = index * step
        error = phase - CAPACITY * time - mean
        # Equal capacities conserve the degree-weighted mean in the corotating frame.
        assert float(degree @ error) == pytest.approx(0.0, abs=1e-9)
        norm = math.sqrt(float(degree @ error**2))
        assert norm <= math.exp(-rate * time) * math.sqrt(
            float(degree @ start**2)
        ) * (1.0 + 1e-9)
        norms.append(norm)
    # The constant is the right one: the late decay rate is K*lambda_2.
    late = math.log(norms[-501] / norms[-1]) / (500 * step)
    assert late == pytest.approx(COUPLING * _spectral_constant(graph), rel=5e-3)


def test_cycle_gaps_obey_the_same_expression_in_the_unit_winding_sector():
    size = 5
    graph = _unit_support(nx.cycle_graph(size))
    uniform = 2.0 * math.pi / size
    offset = np.array([0.08, -0.05, 0.02, -0.09, 0.04])
    assert float(offset.sum()) == pytest.approx(0.0, abs=1e-15)
    gaps = uniform + offset
    bound = float(np.max(np.abs(gaps)))
    assert bound < math.pi / 2.0
    initial = np.concatenate([[0.0], np.cumsum(gaps)[:-1]])
    rate = COUPLING * math.cos(bound) * _spectral_constant(graph)
    step = 0.01
    for index, phase in enumerate(_integrate(graph, initial, step, 2000)):
        lifted = np.append(phase, phase[0] + 2.0 * math.pi)
        current = np.diff(lifted)
        assert float(current.sum()) == pytest.approx(2.0 * math.pi, abs=1e-9)
        assert float(np.max(np.abs(current))) <= bound + 1e-12
        assert np.linalg.norm(current - uniform) <= math.exp(
            -rate * index * step
        ) * np.linalg.norm(offset) * (1.0 + 1e-9)
