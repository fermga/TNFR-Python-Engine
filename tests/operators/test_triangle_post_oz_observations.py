"""Static observation of the prepared triangle's two recorded post-OZ cuts."""

import math

import networkx as nx
import pytest

from tnfr.alias import get_attr
from tnfr.constants import inject_defaults
from tnfr.constants.aliases import ALIAS_SI
from tnfr.dynamics.selectors import DefaultGlyphSelector
from tnfr.metrics.sense_index import compute_Si
from tnfr.physics.canonical import compute_structural_potential

CAPACITY_C = 1 + 1 / (8 * math.pi)
OZ_GAIN = (math.pi + 1) / math.pi


def _observe_cut(form_c, pressure_a):
    """Use independent stored primitives; no clock, word or selector visit advances."""
    graph = nx.Graph()
    graph.add_weighted_edges_from((("A", "B", 1.0), ("B", "C", 1.0), ("C", "A", 1.0)))
    inject_defaults(graph)
    graph.graph["GLYPH_SELECTOR_N_JOBS"] = 1
    for node, form, capacity, pressure, phase in (
        ("A", 0.2, 0.5, pressure_a, 2 * math.pi / 3),
        ("B", 0.125, 6.0, 0.0, 0.0),
        ("C", form_c, CAPACITY_C, 1 / 64, 0.0),
    ):
        graph.nodes[node].update(
            EPI=form, nu_f=capacity, delta_nfr=pressure, theta=phase
        )
    potential = compute_structural_potential(graph)
    compute_Si(graph, inplace=True, n_jobs=1)
    sense = {node: get_attr(graph.nodes[node], ALIAS_SI) for node in graph}
    selector = DefaultGlyphSelector()
    selector.prepare(graph, tuple(graph))
    choices = {node: selector.select(graph, node) for node in graph}
    return potential, sense, choices


@pytest.mark.parametrize("form_c", [0.19420428116025998, 0.19517131007905592])
def test_donor_observes_the_oz_write_without_changing_its_default_proposal(form_c):
    # Remove only A's pressure write at the same event boundary. The third
    # control changes pressure alone, holding all phases fixed.
    cuts = [_observe_cut(form_c, p) for p in (1 / 8, OZ_GAIN / 8, OZ_GAIN / 16)]
    (
        (baseline, sense_before, before),
        (applied, sense_after, after),
        (_, reduced, with_reduction),
    ) = cuts
    increment = (OZ_GAIN - 1) / 8
    assert {node: applied[node] - baseline[node] for node in applied} == {
        "A": 0.0,
        "B": increment,
        "C": increment,
    }
    assert sense_before["A"] == sense_after["A"] == reduced["A"]
    assert sense_before["B"] == sense_after["B"] == reduced["B"]
    assert reduced["C"] < sense_before["C"] < sense_after["C"]
    alpha = math.pi / (math.pi + 1)
    beta = alpha / (math.pi + 1)
    gamma = 1 / (math.pi + 1) ** 2
    for sense, relative_pressure in (
        (sense_before, 1 / 8),
        (sense_after, 1 / (8 * OZ_GAIN)),
        (reduced, 1 / (4 * OZ_GAIN)),
    ):
        predicted = (
            alpha * CAPACITY_C / 6 + 2 * beta / 3 + gamma * (1 - relative_pressure)
        )
        assert sense["C"] == pytest.approx(predicted, rel=0, abs=2**-49)
        assert 0.25 < sense["C"] < 0.5
    assert before == after == {"A": "OZ", "B": "IL", "C": "RA"}
    assert with_reduction == {"A": "OZ", "B": "IL", "C": "NAV"}
