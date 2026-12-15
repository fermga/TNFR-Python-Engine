"""Primitive glyph actions as compositions of elementary maps on the state.

Each test applies one primitive glyph through ``apply_glyph`` with the
default factors and compares the written coordinates with an expected value
computed here from the prepared state. The elementary maps are a form
translation, a form dilation, a form averaging over neighbors, a capacity
dilation, a phase averaging, an affine write of stored pressure and the
creation of an edge.

The scope is the primitive action on the scalar runtime. Public classes and
atomic stages add preconditions, grammar and secondary effects of their own.
"""

import math

import networkx as nx
import pytest

from tnfr.alias import get_attr, set_attr
from tnfr.constants import inject_defaults
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_EPI, ALIAS_THETA, ALIAS_VF
from tnfr.constants.canonical import (
    COHERENCE_RETENTION,
    COUPLING_FINE,
    COUPLING_GENTLE,
    COUPLING_MODERATE,
    DISSONANCE_AMPLIFICATION,
    EN_MIX_FACTOR,
    NUL_SCALE_FACTOR,
    SHA_VF_FACTOR,
    VAL_SCALE_FACTOR,
)
from tnfr.dynamics.dnfr import default_compute_delta_nfr
from tnfr.dynamics.integrators import update_epi_via_nodal_equation
from tnfr.operators import apply_glyph

FORM = (0.30, 0.10, 0.22, 0.05)
CAPACITY = (1.0, 0.8, 1.2, 0.9)
PHASE = (0.20, 0.50, 0.35, 2.60)
PRESSURE = (0.12, -0.07, 0.03, 0.05)
EDGES = ((0, 1), (0, 2), (0, 3), (1, 2))
ALIASES = {"x": ALIAS_EPI, "nu": ALIAS_VF, "theta": ALIAS_THETA, "p": ALIAS_DNFR}
# Node 3 is a neighbor of node 0 outside the U3 phase gate.
COMPATIBLE = (1, 2)


def _graph(form=FORM, capacity=CAPACITY, phase=PHASE, pressure=PRESSURE):
    graph = nx.Graph()
    graph.add_nodes_from(range(4))
    graph.add_edges_from(EDGES, weight=1.0)
    inject_defaults(graph)
    graph.graph["RANDOM_SEED"] = 7
    for node, values in enumerate(zip(form, capacity, phase, pressure)):
        for alias, value in zip(ALIASES.values(), values):
            set_attr(graph.nodes[node], alias, float(value))
    return graph


def _state(graph):
    values = {
        (name, node): get_attr(graph.nodes[node], alias, 0.0)
        for node in graph
        for name, alias in ALIASES.items()
    }
    return values, sorted(tuple(sorted(edge)) for edge in graph.edges)


def _changes(glyph, **prepared):
    """Apply one glyph at node 0; return the changed coordinates and the state."""
    graph = _graph(**prepared)
    before, edges = _state(graph)
    apply_glyph(graph, 0, glyph)
    after, edges_after = _state(graph)
    assert edges_after == edges
    changed = {key: after[key] for key in after if after[key] != before[key]}
    return changed, before


def test_emission_translates_the_form():
    changed, before = _changes("AL")
    assert set(changed) == {("x", 0)}
    assert changed["x", 0] == pytest.approx(before["x", 0] + COUPLING_GENTLE)


def test_reception_averages_the_form_over_all_neighbors():
    changed, before = _changes("EN")
    mean = sum(FORM[node] for node in (1, 2, 3)) / 3.0
    assert set(changed) == {("x", 0)}
    assert changed["x", 0] == pytest.approx(
        before["x", 0] + EN_MIX_FACTOR * (mean - before["x", 0])
    )


def test_reception_is_one_euler_step_of_the_default_form_row():
    """With equal phases and capacities the row holds only its form term."""
    held = {"capacity": (0.75,) * 4, "phase": (0.4,) * 4}
    received, _ = _changes("EN", **held)

    graph = _graph(**held)
    default_compute_delta_nfr(graph)
    weight = graph.graph["DNFR_WEIGHTS"]["epi"]
    step = EN_MIX_FACTOR / (0.75 * weight)
    update_epi_via_nodal_equation(graph, dt=step, method="euler")
    assert get_attr(graph.nodes[0], ALIAS_EPI, 0.0) == pytest.approx(received["x", 0])


def test_reception_moves_form_at_zero_capacity_where_the_row_is_frozen():
    frozen = {"capacity": (0.0, 0.8, 1.2, 0.9)}
    received, before = _changes("EN", **frozen)
    assert received["x", 0] != before["x", 0]

    graph = _graph(**frozen)
    default_compute_delta_nfr(graph)
    update_epi_via_nodal_equation(graph, dt=0.5, method="euler")
    assert get_attr(graph.nodes[0], ALIAS_EPI, 0.0) == before["x", 0]


@pytest.mark.parametrize(
    "glyph, factor",
    [("IL", COHERENCE_RETENTION), ("OZ", DISSONANCE_AMPLIFICATION)],
)
def test_coherence_and_dissonance_scale_stored_pressure_only(glyph, factor):
    changed, before = _changes(glyph)
    assert set(changed) == {("p", 0)}
    assert changed["p", 0] == pytest.approx(factor * before["p", 0])


@pytest.mark.parametrize(
    "glyph, factor",
    [("IL", COHERENCE_RETENTION), ("OZ", DISSONANCE_AMPLIFICATION)],
)
def test_a_held_pressure_scale_equals_a_capacity_scale_for_one_step(glyph, factor):
    """The form row consumes the product of capacity and pressure."""
    written = _graph()
    apply_glyph(written, 0, glyph)
    update_epi_via_nodal_equation(written, dt=0.25, method="euler")

    scaled = _graph(capacity=(factor * CAPACITY[0],) + CAPACITY[1:])
    update_epi_via_nodal_equation(scaled, dt=0.25, method="euler")

    for node in range(4):
        assert get_attr(written.nodes[node], ALIAS_EPI, 0.0) == pytest.approx(
            get_attr(scaled.nodes[node], ALIAS_EPI, 0.0), abs=1e-15
        )


@pytest.mark.parametrize("glyph", ["IL", "OZ", "NAV", "THOL", "REMESH"])
def test_a_pressure_write_does_not_survive_a_refresh(glyph):
    """The default pressure reads form, capacity, phase and support only."""
    reference = _graph()
    default_compute_delta_nfr(reference)
    written = _graph()
    apply_glyph(written, 0, glyph)
    changed = {
        key
        for key, value in _state(written)[0].items()
        if value != _state(_graph())[0][key]
    }
    assert changed <= {("p", 0)}
    default_compute_delta_nfr(written)
    assert _state(written) == _state(reference)


def test_silence_dilates_capacity_only():
    changed, before = _changes("SHA")
    assert set(changed) == {("nu", 0)}
    assert changed["nu", 0] == pytest.approx(SHA_VF_FACTOR * before["nu", 0])


def test_expansion_dilates_form_and_capacity():
    changed, before = _changes("VAL")
    assert set(changed) == {("x", 0), ("nu", 0)}
    assert changed["x", 0] == pytest.approx(VAL_SCALE_FACTOR * before["x", 0])
    assert changed["nu", 0] == pytest.approx(VAL_SCALE_FACTOR * before["nu", 0])


def test_contraction_dilates_form_and_capacity_and_keeps_the_form_rate():
    changed, before = _changes("NUL")
    assert set(changed) == {("x", 0), ("nu", 0), ("p", 0)}
    assert changed["x", 0] == pytest.approx(NUL_SCALE_FACTOR * before["x", 0])
    assert changed["nu", 0] == pytest.approx(NUL_SCALE_FACTOR * before["nu", 0])
    assert changed["nu", 0] * changed["p", 0] == pytest.approx(
        before["nu", 0] * before["p", 0]
    )


def test_default_capacity_factors_are_one_family_without_an_inverse_pair():
    assert NUL_SCALE_FACTOR == SHA_VF_FACTOR
    assert 0.0 < SHA_VF_FACTOR < 1.0 < VAL_SCALE_FACTOR
    assert VAL_SCALE_FACTOR * NUL_SCALE_FACTOR == pytest.approx(
        1.0 - COUPLING_GENTLE**2
    )


def test_resonance_composes_three_elementary_maps_over_compatible_neighbors():
    changed, before = _changes("RA")
    mean = sum(FORM[node] for node in COMPATIBLE) / len(COMPATIBLE)
    target = sum(PHASE[node] for node in COMPATIBLE) / len(COMPATIBLE)
    assert set(changed) == {("x", 0), ("nu", 0), ("theta", 0)}
    assert changed["x", 0] == pytest.approx(
        before["x", 0] + COUPLING_MODERATE * (mean - before["x", 0])
    )
    assert changed["nu", 0] == pytest.approx((1.0 + COUPLING_FINE) * before["nu", 0])
    assert changed["theta", 0] == pytest.approx(
        before["theta", 0] + COUPLING_GENTLE * (target - before["theta", 0])
    )


def test_coupling_averages_the_phases_of_the_compatible_participants():
    changed, before = _changes("UM")
    participants = (0,) + COMPATIBLE
    consensus = sum(PHASE[node] for node in participants) / len(participants)
    assert set(changed) <= {("theta", node) for node in participants} | {("p", 0)}
    for node in participants:
        expected = PHASE[node] + EN_MIX_FACTOR * (consensus - PHASE[node])
        after = changed.get(("theta", node), before["theta", node])
        assert after == pytest.approx(expected)
    assert 0.0 < changed["p", 0] / before["p", 0] < 1.0


def test_the_averaging_maps_fix_a_uniform_state_and_the_translation_does_not():
    uniform = {"form": (0.2,) * 4, "phase": (0.4,) * 4}
    for glyph in ("EN", "UM"):
        changed, _ = _changes(glyph, **uniform)
        assert not {key for key in changed if key[0] in ("x", "theta")}
    changed, _ = _changes("AL", **uniform)
    assert changed["x", 0] == pytest.approx(0.2 + COUPLING_GENTLE)
    assert math.isfinite(changed["x", 0])
