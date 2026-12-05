"""The phase channel of the default pressure is the phase curvature.

On the regular branch, where the neighbour resultant ``S`` is nonzero, the
pressure reads ``g_phi = wrap(arg S - theta) / pi`` and the tetrad reads
``K_phi = wrap(theta - arg S)``. Separate kernels compute the two, so this
control holds ``g_phi = -K_phi / pi``: neither convention can change alone.

Where the represented resultant is exactly zero no direction is chosen: the
pressure reading is zero, the curvature is unavailable, and every reader of
the neighbour mean keeps the node's own phase, whatever the phase origin.
"""

from __future__ import annotations

import math
import random

import networkx as nx
import pytest

from tnfr.config.defaults_core import CORE_DEFAULTS
from tnfr.constants.aliases import ALIAS_DNFR
from tnfr.dynamics.dnfr import default_compute_delta_nfr
from tnfr.mathematics.phasor_resultant import reduce_phasor_components
from tnfr.metrics.sense_index import compute_Si
from tnfr.metrics.trig import neighbor_phase_mean, neighbor_phase_mean_list
from tnfr.operators._coherence_stage_kernel import propose_coherence_phase
from tnfr.physics.canonical import compute_phase_curvature, observe_phase_curvature

PHASE_ONLY = {"phase": 1.0, "epi": 0.0, "vf": 0.0, "topo": 0.0}
# Binary64 components of these four phases sum exactly to zero.
CANCELLING = (0.0, 0.0, math.pi, -math.pi)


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


def _cancelling_star(centre_phase: float) -> nx.Graph:
    graph = nx.star_graph(4)
    graph.graph["DNFR_WEIGHTS"] = dict(PHASE_ONLY)
    graph.graph["SI_WEIGHTS"] = {"alpha": 0.0, "beta": 1.0, "gamma": 0.0}
    graph.nodes[0].update(EPI=0.25, nu_f=1.0, theta=centre_phase)
    for leaf, phase in zip(range(1, 5), CANCELLING):
        graph.nodes[leaf].update(EPI=0.25, nu_f=1.0, theta=phase)
    return graph


def test_the_four_phases_cancel_in_represented_components():
    resultant = reduce_phasor_components(
        (math.cos(phase), math.sin(phase)) for phase in CANCELLING
    )
    assert resultant.joint_zero and resultant.angle is None
    assert resultant.mean_length == 0.0


def test_mean_length_is_the_local_order_and_conditions_the_direction():
    def length(*phases: float) -> float:
        return reduce_phasor_components(
            (math.cos(phase), math.sin(phase)) for phase in phases
        ).mean_length

    assert length(0.3, 0.3) == pytest.approx(1.0)
    assert length(0.0, math.pi / 2) == pytest.approx(math.sqrt(0.5))
    # One degree short of opposition: a direction exists and is fragile.
    nearly = length(0.0, math.pi - math.radians(1.0))
    assert 0.0 < nearly < 0.01


@pytest.mark.parametrize("centre_phase", (0.0, 0.3, 1.7, -2.0, 3.0))
def test_no_reader_chooses_a_direction_at_an_exactly_zero_resultant(centre_phase):
    graph = _cancelling_star(centre_phase)

    # The shared neighbour mean keeps the caller's own phase.
    cosines = {node: math.cos(graph.nodes[node]["theta"]) for node in graph}
    sines = {node: math.sin(graph.nodes[node]["theta"]) for node in graph}
    leaves = [1, 2, 3, 4]
    assert neighbor_phase_mean_list(leaves, cosines, sines, fallback=centre_phase) == (
        centre_phase
    )
    assert float(neighbor_phase_mean(graph, 0)) == pytest.approx(centre_phase)

    # Pressure: zero phase reading. Curvature: unavailable, with zero order.
    assert _pressure(graph)[0] == 0.0
    row = observe_phase_curvature(graph).rows[0]
    assert row.status == "undefined_represented_resultant"
    assert row.curvature is None and row.resultant.mean_length == 0.0

    # Sense Index with the phase term alone: no dispersion, whatever the
    # phase origin. Reading the angle zero would give 1 - |centre_phase|/pi.
    assert compute_Si(graph, inplace=False)[0] == pytest.approx(1.0)

    # Coherence proposes no phase change toward an arbitrary angle.
    proposal = propose_coherence_phase(graph, 0, 0.3)
    assert proposal.delta_theta == 0.0
    assert proposal.theta_after == pytest.approx(centre_phase % math.tau)
