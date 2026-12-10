"""Counterexamples separating advisory routing from public THOL admission."""

from copy import deepcopy
from math import nextafter

import networkx as nx
import pytest

from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_EPI, ALIAS_THETA, ALIAS_VF
from tnfr.dynamics.bifurcation import compute_bifurcation_score, get_bifurcation_paths
from tnfr.operators.definitions import SelfOrganization
from tnfr.operators.metrics_basic import dissonance_metrics
from tnfr.operators.nodal_equation import compute_d2epi_dt2
from tnfr.operators.preconditions import OperatorPreconditionError
from tnfr.types import Glyph


def _prepared_graph():
    graph = nx.path_graph(3)
    graph.graph.update(VALIDATE_OPERATOR_PRECONDITIONS=True, RANDOM_SEED=17)
    for node in graph:
        graph.nodes[node].update(
            {
                ALIAS_EPI[0]: 0.6,
                ALIAS_VF[0]: 1.0,
                ALIAS_DNFR[0]: 0.2,
                ALIAS_THETA[0]: 0.0,
                "epi_history": [0.0, 0.1, 0.6],
                "glyph_history": ["IL", "OZ"],
            }
        )
    return graph


def test_advisory_thol_suggestion_does_not_authorize_public_pressure_gate():
    graph = _prepared_graph()
    graph.nodes[1].update(_bifurcation_ready=True)
    graph.nodes[1][ALIAS_DNFR[0]] = 0.0
    before_nodes = deepcopy(dict(graph.nodes(data=True)))
    before_edges = tuple(graph.edges)

    assert Glyph.THOL in get_bifurcation_paths(graph, 1)
    with pytest.raises(OperatorPreconditionError, match="positive"):
        SelfOrganization()(graph, 1)

    assert dict(graph.nodes(data=True)) == before_nodes
    assert tuple(graph.edges) == before_edges


def test_missing_readiness_flag_is_not_recomputed_from_current_acceleration():
    graph = _prepared_graph()
    before = deepcopy(dict(graph.nodes(data=True)))

    assert compute_d2epi_dt2(graph, 1, store=False) > 0.1
    assert get_bifurcation_paths(graph, 1) == []
    assert dict(graph.nodes(data=True)) == before


def test_contraction_suggestion_requires_readiness_and_form_strictly_below_half():
    graph = _prepared_graph()
    node = graph.nodes[0]
    node[ALIAS_EPI[0]] = nextafter(0.5, 0.0)
    assert get_bifurcation_paths(graph, 0) == []

    node["_bifurcation_ready"] = True
    assert get_bifurcation_paths(graph, 0) == [Glyph.ZHIR, Glyph.NUL, Glyph.IL]
    node[ALIAS_EPI[0]] = 0.5
    assert get_bifurcation_paths(graph, 0) == [Glyph.ZHIR, Glyph.IL]


def test_supplied_readiness_is_used_without_reading_or_writing_the_stored_flag():
    graph = _prepared_graph()
    before = deepcopy(dict(graph.nodes(data=True)))
    assert Glyph.IL in get_bifurcation_paths(graph, 1, ready=True)
    assert dict(graph.nodes(data=True)) == before

    graph.nodes[1]["_bifurcation_ready"] = True
    before = deepcopy(dict(graph.nodes(data=True)))
    assert get_bifurcation_paths(graph, 1, ready=False) == []
    assert Glyph.IL in get_bifurcation_paths(graph, 1)
    assert dict(graph.nodes(data=True)) == before
    with pytest.raises(TypeError, match="ready"):
        get_bifurcation_paths(graph, 1, ready=1)


def test_dissonance_metrics_apply_the_one_readiness_rule_and_write_no_flag():
    # The three samples give the acceleration 0.6 - 2*0.1 + 0 = 0.4.
    graph = _prepared_graph()
    metrics = dissonance_metrics(graph, 1, 0.2, 0.0)
    assert metrics["d2epi"] == pytest.approx(0.4)
    assert metrics["bifurcation_ready"] is False  # 0.4 does not exceed 0.5
    assert metrics["viable_paths"] == []

    graph.graph["OZ_BIFURCATION_THRESHOLD"] = 0.3
    metrics = dissonance_metrics(graph, 1, 0.2, 0.0)
    assert metrics["bifurcation_ready"] is True
    assert "IL" in metrics["viable_paths"]
    assert all("_bifurcation_ready" not in data for _, data in graph.nodes(data=True))


def test_a_high_score_without_acceleration_opens_no_suggestion():
    # The weighted score passes one half on pressure, capacity and form alone.
    graph = nx.path_graph(3)
    for node in graph:
        graph.nodes[node].update(
            {
                ALIAS_EPI[0]: 0.9,
                ALIAS_VF[0]: 2.0,
                ALIAS_DNFR[0]: 1.0,
                ALIAS_THETA[0]: 0.0,
            }
        )
    metrics = dissonance_metrics(graph, 1, 1.0, 0.0)
    assert metrics["bifurcation_score"] > 0.5 and metrics["bifurcation_active"]
    assert metrics["d2epi"] == 0.0
    assert metrics["bifurcation_ready"] is False
    assert metrics["viable_paths"] == []
    assert "_bifurcation_ready" not in graph.nodes[1]


def test_score_can_exceed_half_without_any_acceleration():
    score = compute_bifurcation_score(
        d2epi=0.0,
        dnfr=1.0,
        vf=2.0,
        epi=0.9,
        tau=0.25,
    )
    assert score == pytest.approx(0.54)
    assert score > 0.5


@pytest.mark.parametrize("acceleration", (0.25, 0.5, -0.5))
def test_score_can_stay_below_half_at_or_above_its_acceleration_scale(acceleration):
    score = compute_bifurcation_score(
        d2epi=acceleration,
        dnfr=0.0,
        vf=0.0,
        epi=0.0,
        tau=0.25,
    )
    assert abs(acceleration) >= 0.25
    assert score == pytest.approx(0.46)
    assert score < 0.5
