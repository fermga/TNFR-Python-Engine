"""Synthetic execution matrix over the canonical registry and its real entry points."""

import networkx as nx
import pytest

from tnfr.dynamics.selectors import apply_native_operator_batch
from tnfr.operators import apply_glyph
from tnfr.operators.factor_contracts import GlyphFactorValidationError
from tnfr.operators.operator_contracts import iter_contracts
from tnfr.operators.registry import get_operator_class
from tnfr.operators.word_execution import execute_network_operator_stage

# A consumed coordinate on each local transformation. REMESH's local advisory
# has no active numerical factor, and therefore has a separate no-effect test.
_FACTOR = {
    "AL": "AL_boost",
    "EN": "EN_mix",
    "RA": "RA_epi_diff",
    "SHA": "SHA_vf_factor",
    "VAL": "VAL_scale",
    "NUL": "NUL_scale",
    "UM": "UM_theta_push",
    "ZHIR": "ZHIR_theta_shift_factor",
    "IL": "IL_dnfr_factor",
    "OZ": "OZ_dnfr_factor",
    "THOL": "THOL_accel",
    "NAV": "NAV_eta",
}


def _graph(glyph):
    graph = nx.path_graph(3)
    graph.graph.update(
        NAV_RANDOM=False,
        RANDOM_SEED=17,
        ZHIR_THRESHOLD_XI=0.1,
        _t=2.0,
        EPI_MIN=-1.0,
        EPI_MAX=1.0,
        GLYPH_SELECTOR_N_JOBS=1,
    )
    for node in graph:
        form = 0.25 + 0.0625 * node
        history = ["IL", "OZ"] if glyph in {"ZHIR", "THOL"} else ["AL", "IL"]
        graph.nodes[node].update(
            EPI=form,
            nu_f=1.0,
            delta_nfr=0.25,
            theta=0.05 * node,
            Si=0.75,
            epi_history=[0.0, 0.1, form],
            d2EPI=0.2,
            glyph_history=history,
        )
    return graph


def _run(graph, operator, route):
    if route == "primitive":
        apply_glyph(graph, 0, operator.glyph)
    elif route == "public":
        operator(graph, 0)
    elif route == "stage":
        execute_network_operator_stage(graph, operator, (0,))
    else:
        # Isolate admission and real dispatch from the default selector's own
        # occurrence law. A separate NAV probe uses its actual default selection.
        graph.graph["glyph_selector"] = lambda graph, node: (
            operator.glyph if node == 0 else None
        )
        trace = []
        apply_native_operator_batch(graph, {}, decision_trace=trace)
        assert trace[0].applied_glyph == operator.glyph


@pytest.mark.parametrize("contract", iter_contracts(), ids=lambda c: c.glyph)
@pytest.mark.parametrize("route", ["primitive", "public", "stage", "native"])
def test_registered_operator_commits_and_rejects_its_own_boundary(contract, route):
    operator = get_operator_class(contract.name)()
    valid = _graph(contract.glyph)
    before = tuple(valid.nodes[0][key] for key in ("EPI", "nu_f", "delta_nfr", "theta"))
    _run(valid, operator, route)
    assert valid.nodes[0]["glyph_history"][-1] == contract.glyph
    if contract.glyph == "REMESH":
        assert (
            tuple(valid.nodes[0][key] for key in ("EPI", "nu_f", "delta_nfr", "theta"))
            == before
        )
        return
    invalid = _graph(contract.glyph)
    old_word = tuple(invalid.nodes[0]["glyph_history"])
    factor = _FACTOR[contract.glyph]
    invalid.graph["GLYPH_FACTORS"] = {factor: float("nan")}
    with pytest.raises(GlyphFactorValidationError, match=factor):
        _run(invalid, operator, route)
    assert tuple(invalid.nodes[0]["glyph_history"]) == old_word
