"""The configured capacity rails at the write boundary of the operators.

From a capacity inside ``[VF_MIN, VF_MAX]`` every registered operator that
writes capacity proposes a capacity inside it, on the direct glyph path and
on the atomic stages alike. The clamp of the general runtime then changes
nothing and the capacity invariant reports nothing. The expected values are
computed here from the registered factors.
"""

import math
import warnings

import networkx as nx
import pytest

from tnfr.alias import get_attr, set_attr
from tnfr.constants import inject_defaults
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_EPI, ALIAS_THETA, ALIAS_VF
from tnfr.constants.canonical import (
    COUPLING_FINE,
    NUL_SCALE_FACTOR,
    SHA_VF_FACTOR,
    VAL_SCALE_FACTOR,
    VF_MAX_CANONICAL,
)
from tnfr.dynamics.dnfr import default_compute_delta_nfr
from tnfr.errors import TNFRValueError
from tnfr.operators import apply_glyph
from tnfr.operators._capacity_rails import capacity_within_rails, resolve_capacity_rails
from tnfr.operators.definitions import (
    Contraction,
    Emission,
    Expansion,
    Resonance,
    SelfOrganization,
    Silence,
    Transition,
)
from tnfr.operators.network_stage import (
    execute_neighbor_stage,
    execute_pointwise_stage,
    execute_self_organization_stage,
)
from tnfr.validation import apply_canonical_clamps
from tnfr.validation.invariants import Invariant2_VfInHzStr

REFRESH = {"compute_delta_nfr": default_compute_delta_nfr}
CEILING = VF_MAX_CANONICAL


def _graph(capacity, pressure=0.0, **config):
    """Two related nodes with equal phases; the first carries ``capacity``."""
    graph = nx.path_graph(2)
    inject_defaults(graph)
    graph.graph.update(GRAMMAR_REJECTION_MODE="raise", RANDOM_SEED=3, **config)
    for node, (form, rate) in enumerate(((0.3, capacity), (0.4, 1.0))):
        data = graph.nodes[node]
        set_attr(data, ALIAS_EPI, form)
        set_attr(data, ALIAS_VF, rate)
        set_attr(data, ALIAS_THETA, 0.0)
        set_attr(data, ALIAS_DNFR, pressure if node == 0 else 0.0)
    return graph


def _capacity(graph, node=0):
    return get_attr(graph.nodes[node], ALIAS_VF, 0.0)


def _apply(graph, name, route, **options):
    """Execute one operator on node 0 by the direct glyph or by its stage."""
    operator = {
        "RA": Resonance,
        "VAL": Expansion,
        "NUL": Contraction,
        "SHA": Silence,
        "NAV": Transition,
    }[name]()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if route == "glyph":
            apply_glyph(graph, 0, name)
        elif name == "RA":
            execute_neighbor_stage(
                graph, operator, (0,), require_exact_operator=True, **REFRESH
            )
        else:
            execute_pointwise_stage(
                graph, operator, (0,), require_exact_operator=True, **REFRESH, **options
            )


def test_the_rails_are_admitted_from_the_configuration():
    assert resolve_capacity_rails({}) == (0.0, CEILING)
    assert resolve_capacity_rails({"VF_MIN": 0.5, "VF_MAX": 3}) == (0.5, 3.0)
    assert resolve_capacity_rails({"VF_MAX": math.inf}) == (0.0, math.inf)
    for invalid in (
        {"VF_MAX": True},
        {"VF_MIN": -0.1},
        {"VF_MIN": 2.0, "VF_MAX": 1.0},
        {"VF_MAX": math.nan},
        {"VF_MIN": math.inf},
        {"VF_MAX": "2"},
        {"VF_MIN": None},
    ):
        with pytest.raises(TNFRValueError, match="apacity rails"):
            resolve_capacity_rails(invalid)


def test_a_proposal_beyond_a_rail_is_the_rail_only_from_inside_the_rails():
    rails = (0.5, 3.0)
    assert capacity_within_rails(2.9, 3.2, rails) == 3.0
    assert capacity_within_rails(0.6, 0.4, rails) == 0.5
    assert capacity_within_rails(1.0, 1.1, rails) == 1.1
    assert capacity_within_rails(3.0, 3.3, rails) == 3.0
    # Outside the admitted interval an operator keeps its arithmetic.
    assert capacity_within_rails(3.5, 3.8, rails) == 3.8
    assert capacity_within_rails(0.2, 0.1, rails) == 0.1
    assert capacity_within_rails(2.9, 3.2, None) == 3.2
    assert capacity_within_rails(2.9, 3.2, (0.0, math.inf)) == 3.2


@pytest.mark.parametrize("route", ["glyph", "stage"])
@pytest.mark.parametrize(
    "name, factor",
    [("RA", 1.0 + COUPLING_FINE), ("VAL", VAL_SCALE_FACTOR)],
)
def test_a_raise_stops_at_the_configured_ceiling(name, factor, route):
    free = _graph(1.5)
    _apply(free, name, route)
    assert _capacity(free) == pytest.approx(1.5 * factor, rel=1e-12)

    start = 0.99 * CEILING
    assert start * factor > CEILING
    near = _graph(start)
    _apply(near, name, route)
    assert _capacity(near) == CEILING

    # A declared higher ceiling admits the whole registered factor.
    wide = _graph(start, VF_MAX=2.0 * CEILING)
    _apply(wide, name, route)
    assert _capacity(wide) == pytest.approx(start * factor, rel=1e-12)

    # Outside the admitted interval the operator keeps its arithmetic.
    above = _graph(1.5 * CEILING)
    _apply(above, name, route)
    assert _capacity(above) == pytest.approx(1.5 * CEILING * factor, rel=1e-12)


@pytest.mark.parametrize("route", ["glyph", "stage"])
@pytest.mark.parametrize(
    "name, factor", [("SHA", SHA_VF_FACTOR), ("NUL", NUL_SCALE_FACTOR)]
)
def test_a_lowering_stops_at_a_configured_floor(name, factor, route):
    free = _graph(1.5, pressure=0.2)
    _apply(free, name, route)
    assert _capacity(free) == pytest.approx(1.5 * factor, rel=1e-12)

    floor = 1.5 * (1.0 + factor) / 2.0
    held = _graph(1.5, pressure=0.2, VF_MIN=floor)
    _apply(held, name, route)
    assert _capacity(held) == floor


@pytest.mark.parametrize("route", ["glyph", "stage"])
def test_contraction_at_the_floor_keeps_its_stored_pressure_product(route):
    """The pressure is divided by the capacity ratio that was applied."""
    floor = 1.5 * (1.0 + NUL_SCALE_FACTOR) / 2.0
    graph = _graph(1.5, pressure=0.2, VF_MIN=floor)
    graph.graph["EDGE_AWARE_ENABLED"] = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if route == "glyph":
            apply_glyph(graph, 0, "NUL")
        else:
            execute_pointwise_stage(
                graph, Contraction(), (0,), require_exact_operator=True
            )
    pressure = get_attr(graph.nodes[0], ALIAS_DNFR, 0.0)
    assert _capacity(graph) == floor
    assert pressure == pytest.approx(0.2 * 1.5 / floor, rel=1e-12)
    assert _capacity(graph) * pressure == pytest.approx(1.5 * 0.2, rel=1e-12)


@pytest.mark.parametrize("route", ["operator", "stage"])
def test_transition_from_latency_stops_at_a_configured_ceiling(route):
    """The latent regime multiplies capacity by 1.2; the glyph alone moves none."""

    def transit(graph):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if route == "operator":
                Transition()(graph, 0)
            else:
                _apply(graph, "NAV", "stage")

    free = _graph(0.04)
    transit(free)
    assert _capacity(free) == pytest.approx(0.048, rel=1e-12)

    low = _graph(0.04, VF_MAX=0.045)
    transit(low)
    assert _capacity(low) == 0.045


def test_the_runtime_clamp_and_the_capacity_invariant_agree_with_the_operators():
    for name in ("RA", "VAL"):
        graph = _graph(0.99 * CEILING)
        _apply(graph, name, "stage")
        assert _capacity(graph) == CEILING
        assert Invariant2_VfInHzStr().validate(graph) == []
        apply_canonical_clamps(graph.nodes[0], graph, 0)
        assert _capacity(graph) == CEILING


def test_a_child_of_self_organization_is_born_inside_the_rails():
    """A child takes 0.95 of the capacity of its parent, and not less than the floor."""
    children = []
    for floored in (False, True):
        graph = _graph(1.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            execute_pointwise_stage(
                graph, Emission(), (0,), require_exact_operator=True, **REFRESH
            )
            execute_pointwise_stage(
                graph, Expansion(), (0,), require_exact_operator=True, **REFRESH
            )
            parent = _capacity(graph)
            form = get_attr(graph.nodes[0], ALIAS_EPI, 0.0)
            graph.nodes[0]["epi_history"] = [form - 0.46, form - 0.5, form]
            if floored:
                graph.graph["VF_MIN"] = 0.97 * parent
            execute_self_organization_stage(graph, SelfOrganization(), (0,), **REFRESH)
        (child,) = graph.nodes[0]["sub_nodes"]
        children.append(_capacity(graph, child) / parent)
    assert children == pytest.approx([0.95, 0.97], rel=1e-12)
