"""Resonance event observations and network coherence tracking."""

from __future__ import annotations

import math

import networkx as nx
import pytest

from tnfr.metrics.common import compute_coherence
from tnfr.operators.definitions import Resonance
from tnfr.operators.metrics_network import resonance_metrics
from tnfr.operators.network_stage import execute_neighbor_stage


def test_direct_resonance_records_canonical_coherence_samples() -> None:
    graph = nx.path_graph(2)
    graph.nodes[0].update(
        EPI=0.2,
        nu_f=1.0,
        theta=0.0,
        delta_nfr=0.2,
        dEPI_dt=0.2,
    )
    graph.nodes[1].update(
        EPI=0.8,
        nu_f=1.0,
        theta=0.2,
        delta_nfr=-0.4,
        dEPI_dt=-0.4,
    )
    graph.graph["TRACK_NETWORK_COHERENCE"] = True
    before = float(compute_coherence(graph))

    Resonance()(graph, 0)

    samples = graph.graph["_ra_c_tracking"]
    assert len(samples) == 1
    assert samples[0]["node"] == 0
    assert samples[0]["c_before"] == pytest.approx(before)
    assert samples[0]["c_after"] == pytest.approx(compute_coherence(graph))
    assert samples[0]["c_delta"] == pytest.approx(
        samples[0]["c_after"] - samples[0]["c_before"]
    )


def _phase_graph(phases: tuple[float, ...]) -> nx.Graph:
    graph = nx.star_graph(len(phases) - 1)
    graph.graph.update(
        COLLECT_RA_METRICS=True,
        GLYPH_FACTORS={"RA_phase_coupling": 1.0},
    )
    for node, phase in enumerate(phases):
        graph.nodes[node].update(
            EPI=(node + 1) / 4, nu_f=1.0, theta=phase, delta_nfr=0.0
        )
    return graph


@pytest.mark.parametrize("staged", [False, True], ids=["direct", "jacobi"])
@pytest.mark.parametrize(
    "phases, compatible, changed, improved",
    [
        ((math.tau, math.tau), 1, True, False),
        ((0.0, 0.5, math.pi), 1, True, True),
        ((0.0, math.pi / 2, -math.pi / 2), 2, False, False),
    ],
    ids=["whole-turn", "one-compatible-input", "undefined-resultant"],
)
def test_ra_observes_alignment_to_compatible_inputs(
    staged, phases, compatible, changed, improved
):
    graph = _phase_graph(phases)
    if staged:
        execute_neighbor_stage(graph, Resonance(), (0,))
    else:
        Resonance()(graph, 0)
    (event,) = graph.graph["ra_metrics"]
    assert event["node"] == 0
    assert event["compatible_neighbor_count"] == compatible
    assert event["neighbors_influenced"] == compatible
    assert (
        event["neighbor_epi_mean"]
        == event["epi_propagated"]
        == (0.5 if compatible == 1 else 0.625)
    )
    assert event["phase_coordinate_changed"] is changed
    assert event["phase_alignment_strengthened"] is improved
    if compatible == 2:
        assert event["neighbor_phase_mean"] is None


def test_ra_resolves_a_sub_ulp_gap_between_a_negative_phase_and_a_full_turn():
    graph = _phase_graph((-1e-20, 0.0))
    graph.graph["GLYPH_FACTORS"]["RA_phase_coupling"] = 0.5
    Resonance()(graph, 0)
    (event,) = graph.graph["ra_metrics"]
    assert event["phase_after"] == math.tau
    assert event["phase_alignment_strengthened"]


@pytest.mark.parametrize(
    ("form", "target_capacity"),
    [(2.0**-32, 1.0), (0.25, 1.25)],
    ids=["below-capacity-trigger", "above-capacity-trigger"],
)
def test_public_ra_capacity_depends_on_input_level_at_zero_form_and_phase_contrast(
    form, target_capacity
):
    graph = _phase_graph((0.0, 0.0))
    graph.graph["GLYPH_FACTORS"].update(RA_epi_diff=0.5, RA_vf_amplification=0.25)
    for node in graph:
        graph.nodes[node].update(EPI=form, EPI_kind="wave", glyph_history=["AL", "IL"])

    Resonance()(graph, 0)

    (event,) = graph.graph["ra_metrics"]
    assert graph.nodes[0]["glyph_history"][-1] == "RA"
    assert event["epi_after"] == event["neighbor_epi_mean"] == form
    assert event["phase_before"] == event["phase_after"] == 0.0
    assert event["vf_before"] == 1.0
    assert event["vf_after"] == graph.nodes[0]["nu_f"] == target_capacity
    assert graph.nodes[1]["EPI"] == form
    assert graph.nodes[1]["nu_f"] == 1.0


def test_jacobi_ra_observes_each_target_against_the_frozen_source_phase():
    graph = _phase_graph((0.0, 0.5))
    execute_neighbor_stage(graph, Resonance(), (0, 1))
    for event in graph.graph["ra_metrics"]:
        original_source_phase = (0.5, 0.0)[event["node"]]
        assert event["neighbor_phase_mean"] == pytest.approx(original_source_phase)
        assert event["phase_after"] == pytest.approx(original_source_phase)
        assert event["phase_alignment_strengthened"]


def test_ra_summary_detects_opposite_signs_even_when_their_product_underflows():
    graph = _phase_graph((0.0, 0.0))
    graph.nodes[0]["EPI"] = 1e-200
    assert not resonance_metrics(graph, 0, epi_before=-1e-200)["identity_preserved"]
    assert resonance_metrics(graph, 0, epi_before=0.0)["identity_preserved"]
