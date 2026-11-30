"""Distinguish hidden nodal capacities by addressed canonical pressure writes."""

from copy import deepcopy

import networkx as nx
import numpy as np
import pytest

from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_EPI
from tnfr.dynamics.integrators import update_epi_via_nodal_equation
from tnfr.operators.definitions import Dissonance, SelfOrganization
from tnfr.operators.grammar_types import glyph_function_name
from tnfr.physics.canonical import estimate_coherence_length_with_provenance
from tnfr.physics.observability import tetrad_observation_channels


def _prepared(capacities, curvature):
    graph = nx.Graph(
        GRAMMAR_REJECTION_MODE="raise",
        VALIDATE_OPERATOR_PRECONDITIONS=True,
        THOL_METABOLIC_ENABLED=False,
        BIFURCATION_THRESHOLD_TAU=0.5,
        GLYPH_FACTORS={"THOL_accel": 0.25},
        CLIP_MODE="hard",
        EPI_MIN=-1.0,
        EPI_MAX=1.0,
        _t=2.0,
    )
    for node, capacity in enumerate(capacities):
        graph.add_node(
            node,
            EPI=0.5,
            theta=0.0,
            nu_f=capacity,
            delta_nfr=0.25,
            glyph_history=["IL", "OZ"],
            epi_time_history=[(0.0, 0.5 + curvature), (1.0, 0.5), (2.0, 0.5)],
        )
    graph.add_edge(0, 1, length=2.0, weight=1.0)
    return graph


def _at_event(graph, targets):
    branch = deepcopy(graph)
    for node in targets:
        SelfOrganization()(branch, node)
        assert (
            glyph_function_name(branch.nodes[node]["glyph_history"][-1])
            == "self_organization"
        )
    assert tuple(branch) == (0, 1) and set(branch.edges) == {(0, 1)}
    assert all(get_attr(data, ALIAS_EPI) == 0.5 for _, data in branch.nodes(data=True))
    return branch


def _fields(graph):
    return tetrad_observation_channels(
        graph, representation="full", node_order=tuple(graph)
    )


def _endpoint(graph, duration):
    update_epi_via_nodal_equation(graph, t=2.0, dt=duration, method="euler")
    return np.array([get_attr(graph.nodes[node], ALIAS_EPI) for node in graph])


@pytest.mark.parametrize("curvature", [0.25, -0.25])
def test_peer_potential_and_held_form_contrast_separate_hidden_capacities(curvature):
    pulse = 0.25 * curvature
    duration = 0.25
    snapshots = []
    for capacities in ((0.5, 1.5), (1.5, 0.5)):
        control = _prepared(capacities, curvature)
        targeted = _at_event(control, (0,))
        common = _at_event(control, (0, 1))
        basal, applied = _fields(control), _fields(targeted)
        snapshots.append((basal, applied))
        estimate = estimate_coherence_length_with_provenance(targeted)
        assert estimate.method == "spectral_gap" and not estimate.fit_available
        potential_difference = (
            applied["structural_potential"] - basal["structural_potential"]
        )
        np.testing.assert_array_equal(potential_difference, [0.0, pulse / 4])
        calibrated = control.edges[0, 1]["length"] ** 2 * potential_difference[1]
        reference = _endpoint(control, duration)
        local_change = _endpoint(targeted, duration) - reference
        common_change = _endpoint(common, duration) - reference
        np.testing.assert_array_equal(
            local_change, [duration * capacities[0] * pulse, 0.0]
        )
        assert local_change[0] / (duration * calibrated) == capacities[0]
        assert common_change.mean() == duration * pulse
        assert local_change.mean() / common_change.mean() == capacities[0] / sum(
            capacities
        )
    for first, swapped in zip(*snapshots):
        assert first.keys() == swapped.keys()
        for channel in first:
            np.testing.assert_array_equal(first[channel], swapped[channel])


def test_flat_history_has_no_capacity_contrast():
    control = _prepared((0.5, 1.5), 0.0)
    targeted = _at_event(control, (0,))
    np.testing.assert_array_equal(
        _fields(targeted)["structural_potential"],
        _fields(control)["structural_potential"],
    )
    np.testing.assert_array_equal(_endpoint(targeted, 0.25), _endpoint(control, 0.25))


def test_dissonance_separates_quiescent_targets_even_with_a_distance_fit():
    """Full fields and all initial nodal rates agree after swapping capacities."""
    preparations = []
    duration = 0.25
    pressures = (0.0, 0.0, 0.125, 0.25, 0.375, 0.5)
    for capacities in ((1.0, 2.0), (2.0, 1.0)):
        graph = nx.path_graph(6)
        graph.graph.update(
            GRAMMAR_REJECTION_MODE="raise",
            VALIDATE_OPERATOR_PRECONDITIONS=True,
            OZ_NOISE_MODE=False,
            _t=2.0,
        )
        for node, pressure in enumerate(pressures):
            graph.nodes[node].update(
                EPI=0.5,
                theta=node / 8,
                nu_f=capacities[node] if node < 2 else 1.0,
                delta_nfr=pressure,
                glyph_history=["AL", "IL"],
            )
        captured = []
        for targets in ((), (0,), (0, 1)):
            branch = deepcopy(graph)
            for target in targets:
                Dissonance()(branch, target, propagate_to_network=False)
                assert (
                    glyph_function_name(branch.nodes[target]["glyph_history"][-1])
                    == "dissonance"
                )
                assert get_attr(branch.nodes[target], ALIAS_DNFR) == pytest.approx(0.1)
            fields = _fields(branch)
            estimate = estimate_coherence_length_with_provenance(branch)
            assert estimate.method == "autocorrelation_fit" and estimate.fit_available
            before = np.array(
                [get_attr(branch.nodes[node], ALIAS_EPI) for node in branch]
            )
            rate = (_endpoint(branch, duration) - before) / duration
            captured.append((fields, rate))
        preparations.append(captured)
        (_, basal), (_, targeted), (_, common) = captured
        np.testing.assert_array_equal(basal, pressures)
        np.testing.assert_allclose(targeted[1:], basal[1:])
        assert targeted[:2].mean() == pytest.approx(0.05 * capacities[0])
        assert common[:2].mean() == pytest.approx(0.15)
    for (first, _), (swapped, _) in zip(*preparations):
        for channel in first:
            np.testing.assert_array_equal(first[channel], swapped[channel])
