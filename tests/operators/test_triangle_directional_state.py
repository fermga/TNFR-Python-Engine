"""Synthetic reconstruction checks, with no native dispatch or proposal."""

import json
from copy import deepcopy

import pytest

from tests.operators._triangle_directional_state import reconstruct_endpoint
from tests.operators.test_acquired_triangle_robustness import _coordinates, _support
from tests.operators.test_dissonance_arrival_selection import _prepare_offer
from tests.operators.test_emission_triple_mutation import NODES, A, B, C


def _synthetic_record():
    graph = _prepare_offer(17 / 32)
    graph.remove_edge(A, B)
    graph.graph["_edge_version"] = 27
    for n in NODES:
        graph.nodes[n]["Si"] = 0.75
    graph.nodes[A]["_operator_step"] = 21
    graph.nodes[A]["_grammar_u2_debt"] = 2
    coordinates = _coordinates(graph)
    support = _support(graph)
    arm = dict(
        entry=coordinates,
        entry_support=support,
        native_cuts=[
            dict(
                cut=side,
                node=n,
                state=coordinates["nodal"],
                stored_si=coordinates["senses"],
                support=support,
            )
            for n in NODES
            for side in ("dispatch", "post_dispatch")
        ],
        decisions=[
            dict(
                node=n,
                status="applied",
                applied_glyph="RA",
                physical_history_invalidated=False,
            )
            for n in NODES
        ],
    )
    return json.loads(json.dumps(arm))


def test_cut_restores_neighbor_order_lifetime_counters_and_independent_state():
    arm = _synthetic_record()
    before = deepcopy(arm)
    one, two = reconstruct_endpoint(arm), reconstruct_endpoint(arm)
    assert tuple(one[C]) == tuple(two[C]) == (B, A)
    assert one.nodes[A]["_operator_step"] == 21
    assert one.nodes[A]["_grammar_u2_debt"] == 2
    one.nodes[A]["glyph_history"].append("UM")
    one.nodes[A]["Si"] = 0.0
    one.graph["history"]["since_AL"][A] = 11
    one.graph["GLYPH_FACTORS"]["UM_theta_push"] = 0.0
    assert arm == before
    assert two.nodes[A]["glyph_history"][-1] != "UM"
    assert two.nodes[A]["Si"] == 0.75
    assert two.graph["history"]["since_AL"][A] != 11
    assert two.graph["GLYPH_FACTORS"]["UM_theta_push"] != 0.0


@pytest.mark.parametrize("fault", ["history", "invalidated", "neighbor_order", "cut"])
def test_missing_premise_rejects_reconstruction(fault):
    arm = _synthetic_record()
    if fault == "history":
        del arm["entry"]["physical_history"][C]
    elif fault == "invalidated":
        arm["decisions"][0]["physical_history_invalidated"] = True
    elif fault == "neighbor_order":
        arm["entry_support"]["neighbors"][C].reverse()
        arm["native_cuts"][-1]["support"]["neighbors"][C].reverse()
    else:
        arm["native_cuts"].pop()
    with pytest.raises(ValueError):
        reconstruct_endpoint(arm)
