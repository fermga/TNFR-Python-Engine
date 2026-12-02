"""The phase channel of the default pressure is the phase curvature.

On the regular branch, where the neighbour resultant ``S`` is nonzero, the
pressure reads ``g_phi = wrap(arg S - theta) / pi`` and the tetrad reads
``K_phi = wrap(theta - arg S)``. Separate kernels compute the two, so this
control holds ``g_phi = -K_phi / pi``: neither convention can change alone.
"""

from __future__ import annotations

import math
import random

import networkx as nx
import pytest

from tnfr.config.defaults_core import CORE_DEFAULTS
from tnfr.constants.aliases import ALIAS_DNFR
from tnfr.dynamics.dnfr import default_compute_delta_nfr
from tnfr.physics.canonical import compute_phase_curvature

PHASE_ONLY = {"phase": 1.0, "epi": 0.0, "vf": 0.0, "topo": 0.0}


def _random_graph(seed: int, *, uniform_form: bool) -> nx.Graph:
    rng = random.Random(seed)
    graph = nx.gnp_random_graph(rng.randint(4, 12), 0.5, seed=seed)
    for node in graph:
        graph.nodes[node].update(
            EPI=0.25 if uniform_form else rng.uniform(-1.0, 1.0),
            nu_f=1.0 if uniform_form else rng.uniform(0.1, 2.0),
            theta=rng.uniform(-math.pi, math.pi),
        )
    return graph


def _pressure(graph: nx.Graph) -> dict[object, float]:
    default_compute_delta_nfr(graph)
    return {
        node: next(data[alias] for alias in ALIAS_DNFR if alias in data)
        for node, data in graph.nodes(data=True)
    }


def test_hand_computed_path_gives_opposite_signs():
    # Centre at pi/2 between two neighbours at 0: its neighbour direction is
    # 0, so the pressure reading is -1/2 and the curvature +pi/2. Each end
    # sees the centre alone, with the opposite signs.
    graph = nx.path_graph(3)
    graph.graph["DNFR_WEIGHTS"] = dict(PHASE_ONLY)
    for node, theta in zip(graph, (0.0, math.pi / 2, 0.0)):
        graph.nodes[node].update(EPI=0.0, nu_f=1.0, theta=theta)

    assert _pressure(graph) == pytest.approx({0: 0.5, 1: -0.5, 2: 0.5})
    assert compute_phase_curvature(graph) == pytest.approx(
        {0: -math.pi / 2, 1: math.pi / 2, 2: -math.pi / 2}
    )


@pytest.mark.parametrize("seed", range(12))
def test_phase_only_pressure_is_minus_curvature_over_pi(seed):
    graph = _random_graph(seed, uniform_form=False)
    graph.graph["DNFR_WEIGHTS"] = dict(PHASE_ONLY)
    curvature = compute_phase_curvature(graph)
    pressure = _pressure(graph)

    connected = [node for node in graph if graph.degree(node)]
    assert connected
    for node in connected:
        assert math.pi * pressure[node] == pytest.approx(-curvature[node], abs=1e-12)


@pytest.mark.parametrize("seed", range(6))
def test_default_weights_on_uniform_form_and_capacity_give_one_coefficient(seed):
    # With uniform form and capacity only the phase channel acts, so the
    # default pressure is the curvature times -w_phase/pi = -1/(pi+1).
    graph = _random_graph(seed, uniform_form=True)
    weights = CORE_DEFAULTS["DNFR_WEIGHTS"]
    assert sum(weights.values()) == pytest.approx(1.0)
    assert weights["phase"] / math.pi == pytest.approx(1.0 / (math.pi + 1.0))
    curvature = compute_phase_curvature(graph)
    pressure = _pressure(graph)

    for node in graph:
        if graph.degree(node):
            assert pressure[node] == pytest.approx(
                -curvature[node] / (math.pi + 1.0), abs=1e-12
            )
