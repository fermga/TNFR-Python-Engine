"""Distinguishing experiments for the structural operator alphabet."""

from collections import deque
from copy import deepcopy

import networkx as nx
import pytest

from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_EPI, ALIAS_THETA, ALIAS_VF
from tnfr.operators.definitions import (
    Contraction,
    Reception,
    Resonance,
    Silence,
    Transition,
)
from tnfr.operators.grammar_types import glyph_function_name
from tnfr.operators.remesh import apply_network_remesh


def _graph(forms, *, directed=False):
    graph = nx.path_graph(len(forms), create_using=nx.DiGraph if directed else nx.Graph)
    graph.graph.update(
        GRAMMAR_REJECTION_MODE="raise",
        VALIDATE_OPERATOR_PRECONDITIONS=True,
        EDGE_AWARE_ENABLED=False,
        NAV_RANDOM=False,
        GLYPH_FACTORS={"EN_mix": 0.5, "RA_epi_diff": 0.5, "RA_vf_amplification": 0.25},
    )
    for node, form in enumerate(forms):
        graph.nodes[node].update(
            EPI=form,
            theta=0.0,
            nu_f=1.0,
            delta_nfr=0.0,
            epi_kind="same",
            glyph_history=["AL", "IL"],
        )
    return graph


def _apply(graph, op, node, **kwargs):
    op(graph, node, **kwargs)
    assert glyph_function_name(graph.nodes[node]["glyph_history"][-1]) == op.name


def _coordinates(graph, node):
    return tuple(
        get_attr(graph.nodes[node], aliases)
        for aliases in (ALIAS_EPI, ALIAS_THETA, ALIAS_VF, ALIAS_DNFR)
    )


def test_compatible_reception_and_resonance_choose_different_directed_inputs():
    graph = _graph((0.25, 0.5, 0.75), directed=True)
    other = deepcopy(graph)
    _apply(graph, Reception(), 1, track_sources=False)
    _apply(other, Resonance(), 1)
    assert _coordinates(graph, 1)[:3] == (0.375, 0.0, 1.0)
    assert _coordinates(other, 1)[:3] == (0.625, 0.0, 1.25)


def test_only_reception_after_the_echo_transmits_changed_peer_memory():
    def run(peer_past, *, echo_first):
        graph = _graph((0.25, 0.25))
        uniform = {0: 0.25, 1: 0.25}
        graph.graph.update(
            REMESH_TAU_LOCAL=1,
            REMESH_TAU_GLOBAL=2,
            REMESH_ALPHA=0.25,
            REMESH_ALPHA_HARD=True,
            EPI_MIN=-1.0,
            EPI_MAX=1.0,
            _epi_hist=deque([{0: peer_past, 1: -0.25}, uniform.copy(), uniform.copy()]),
        )
        if echo_first:
            apply_network_remesh(graph)
            assert _coordinates(graph, 1)[0] == 0.125
            _apply(graph, Reception(), 1, track_sources=False)
        else:
            _apply(graph, Reception(), 1, track_sources=False)
            apply_network_remesh(graph)
        return _coordinates(graph, 1)[0]

    assert [run(past, echo_first=True) for past in (-0.25, 0.75)] == [0.125, 0.25]
    assert [run(past, echo_first=False) for past in (-0.25, 0.75)] == [0.125, 0.125]


def test_nav_distinguishes_two_admitted_histories_with_identical_coordinates():
    quiet = _graph((0.75,))
    quiet.nodes[0]["nu_f"] = 0.3
    contracted = deepcopy(quiet)
    _apply(quiet, Silence(), 0)
    _apply(contracted, Contraction(), 0)
    assert _coordinates(quiet, 0) == _coordinates(contracted, 0)
    _apply(quiet, Transition(), 0)
    _apply(contracted, Transition(), 0)
    _, quiet_phase, quiet_capacity, _ = _coordinates(quiet, 0)
    _, contracted_phase, contracted_capacity, _ = _coordinates(contracted, 0)
    assert (quiet_phase, contracted_phase) == (0.1, 0.2)
    assert quiet_capacity > contracted_capacity


@pytest.mark.parametrize(
    ("capacity", "destination"), [(0.03, "latent"), (0.3, "active"), (0.9, "resonant")]
)
def test_one_nav_source_branch_has_three_reachable_destinations(capacity, destination):
    graph = _graph((0.75,))
    graph.nodes[0]["nu_f"] = capacity
    nav = Transition()
    _apply(graph, Silence(), 0)
    assert nav._detect_regime(graph, 0) == "latent"
    _apply(graph, nav, 0)
    assert nav._detect_regime(graph, 0) == destination


@pytest.mark.parametrize("strict", [True, False])
def test_observed_nav_pressure_loss_depends_on_the_handler(strict):
    outputs = []
    for pressure in (0.1, 0.2):
        graph = _graph((0.75,))
        graph.nodes[0].update(nu_f=0.3, delta_nfr=pressure)
        graph.graph["NAV_STRICT"] = strict
        graph.graph["GLYPH_FACTORS"].update(NAV_eta=0.5, NAV_jitter=0.0)
        _apply(graph, Transition(), 0)
        outputs.append(_coordinates(graph, 0))
    assert outputs[0][:3] == outputs[1][:3]
    if strict:
        assert outputs[0][3] == outputs[1][3] == 0.24
    else:
        assert (outputs[0][3], outputs[1][3]) == pytest.approx((0.16, 0.2))


def test_equal_growth_admits_mutation_but_curvature_distinguishes_thol_birth():
    """Two supplied physical histories share the last interval and differ one sample earlier."""
    from tnfr.operators.definitions import Mutation, SelfOrganization
    from tnfr.operators.grammar_dynamics import validate_candidate
    from tnfr.operators.nodal_equation import compute_d2epi_dt2
    from tnfr.operators.preconditions.mutation import diagnose_mutation_readiness

    constant_rate = _graph((1 / 2, 1 / 2))
    constant_rate.graph.update(
        THOL_METABOLIC_ENABLED=False,
        BIFURCATION_THRESHOLD_TAU=1 / 16,
        ZHIR_THRESHOLD_XI=1 / 16,
    )
    constant_rate.graph["GLYPH_FACTORS"]["THOL_accel"] = 1 / 4
    for data in constant_rate.nodes.values():
        data["delta_nfr"] = 1 / 4
    constant_rate.nodes[0].update(
        glyph_history=["IL", "OZ"],
        epi_time_history=[(0, 1 / 4), (1, 3 / 8), (2, 1 / 2)],
    )
    changing_rate = deepcopy(constant_rate)
    changing_rate.nodes[0]["epi_time_history"][0] = (0, 3 / 8)

    for graph, acceleration in ((constant_rate, 0), (changing_rate, 1 / 8)):
        assert _coordinates(graph, 0) == (1 / 2, 0, 1, 1 / 4)
        assert validate_candidate(graph, 0, "ZHIR").allowed
        assert validate_candidate(graph, 0, "THOL").allowed
        growth = diagnose_mutation_readiness(graph, 0)["checks"]["threshold_crossing"]
        assert growth["passed"] and growth["depi_dt"] == 1 / 8
        assert compute_d2epi_dt2(graph, 0, store=False) == acceleration
        _apply(deepcopy(graph), Mutation(), 0)
        _apply(graph, SelfOrganization(), 0)
        assert _coordinates(graph, 0) == (1 / 2, 0, 1, 1 / 4 + acceleration / 4)

    assert set(constant_rate) == {0, 1}
    (child,) = changing_rate.nodes[0]["sub_nodes"]
    assert set(changing_rate) == {0, 1, child}
    assert changing_rate.degree[child] == 0
    assert set(changing_rate.edges) == set(constant_rate.edges) == {(0, 1)}
