"""The exchange of capacity in the research law, and the registered stages it uses.

The research law executes the exchange with three registered operators. A
unit related to an emitter executes Expansion (VAL) with its form part
switched off, then Coherence (IL), which the registered grammar requires as
the stabilizer of each Expansion. The emitter executes Silence (SHA) with the
reciprocal factor. The exact model gives the expected values and runs no
engine code.

The first tests record what the registered Silence, Expansion and
Contraction stages do to a unit of the set.
"""

import warnings

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_emission_model as model
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_EPI, ALIAS_THETA, ALIAS_VF
from tnfr.constants.canonical import (
    EN_MIX_FACTOR,
    NUL_SCALE_FACTOR,
    SHA_VF_FACTOR,
    VAL_SCALE_FACTOR,
)
from tnfr.dynamics.dnfr import default_compute_delta_nfr
from tnfr.operators.coherence import Coherence
from tnfr.operators.contraction import Contraction
from tnfr.operators.expansion import Expansion
from tnfr.operators.grammar_types import StructuralGrammarError
from tnfr.operators.network_stage import execute_pointwise_stage
from tnfr.operators.silence import Silence
from tnfr.research.floor_emission import (
    ConductanceLaw,
    prepare_floor_units,
    run_floor_emission,
    set_capacity_by_total_conductance,
)

QUARTER = 0.25


def _units(support, coupling, forms, reception=None, sink=model.SINK):
    return prepare_floor_units(
        support,
        coupling=coupling,
        sink=sink,
        forms=forms,
        boost=model.BOOST,
        reception=reception,
    )


def _run(graph, horizon, **options):
    options.setdefault("exchange", VAL_SCALE_FACTOR)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return run_floor_emission(
            graph,
            floor=model.FLOOR,
            boost=model.BOOST,
            horizon=horizon,
            step=0.02,
            **options,
        )


def _stage(graph, operator, node):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return execute_pointwise_stage(
            graph,
            operator(),
            (node,),
            compute_delta_nfr=default_compute_delta_nfr,
            require_exact_operator=True,
        )


def _state(graph, node):
    data = graph.nodes[node]
    return tuple(
        get_attr(data, alias, 0.0) for alias in (ALIAS_EPI, ALIAS_VF, ALIAS_THETA)
    )


def _history(graph, node):
    return "".join(graph.nodes[node].get("glyph_history", ()))


def test_the_registered_silence_stage_lowers_the_capacity_and_nothing_else():
    graph = _units(nx.path_graph(2), 0.3, (0.2, 0.3))
    form, capacity, phase = _state(graph, 0)
    _stage(graph, Silence, 0)
    assert _state(graph, 0) == (form, pytest.approx(capacity * SHA_VF_FACTOR), phase)
    assert _state(graph, 1) == (0.3, capacity, 0.0)


@pytest.mark.parametrize(
    "operator, factor", [(Expansion, VAL_SCALE_FACTOR), (Contraction, NUL_SCALE_FACTOR)]
)
def test_the_registered_dilations_move_form_about_its_zero_unless_switched_off(
    operator, factor
):
    """Their form part depends on where the zero of form lies."""
    assert NUL_SCALE_FACTOR == SHA_VF_FACTOR
    for sink, form in ((model.SINK, 0.2), (0.0, 0.8)):
        graph = _units(nx.path_graph(2), 0.3, (form, form), sink=sink)
        capacity = _state(graph, 0)[1]
        _stage(graph, operator, 0)
        moved, raised, _phase = _state(graph, 0)
        assert raised == pytest.approx(capacity * factor, rel=1e-12)
        assert moved == pytest.approx(form * factor, rel=1e-12)

        graph = _units(nx.path_graph(2), 0.3, (form, form), sink=sink)
        graph.graph["EDGE_AWARE_ENABLED"] = False
        _stage(graph, operator, 0)
        assert _state(graph, 0)[:2] == (form, pytest.approx(capacity * factor))


def test_the_registered_grammar_admits_a_third_expansion_only_after_a_stabilizer():
    graph = _units(nx.path_graph(2), 0.3, (0.2, 0.3))
    graph.graph["EDGE_AWARE_ENABLED"] = False
    _stage(graph, Expansion, 0)
    _stage(graph, Expansion, 0)
    with pytest.raises(StructuralGrammarError, match="destabilizer debt"):
        _stage(graph, Expansion, 0)

    graph = _units(nx.path_graph(2), 0.3, (0.2, 0.3))
    graph.graph["EDGE_AWARE_ENABLED"] = False
    for _ in range(5):
        _stage(graph, Expansion, 0)
        before = _state(graph, 0)
        _stage(graph, Coherence, 0)
        assert _state(graph, 0) == before
    assert _history(graph, 0).endswith("VALIL" * 3)


@pytest.mark.parametrize(
    "support, coupling, start, reception, rates, holding, events",
    [
        (nx.path_graph(2), 0.3, (0.2, 1.0), None, None, None, 12),
        (nx.path_graph(2), 0.1, (0.6, 1.0), EN_MIX_FACTOR, (1.5, 1.0), None, 16),
        (
            nx.complete_graph(4),
            0.2,
            (0.9, 0.3, 0.55, 0.1),
            EN_MIX_FACTOR,
            None,
            None,
            16,
        ),
        (nx.star_graph(3), 0.2, (0.5, 0.9, 0.6, 0.3), EN_MIX_FACTOR, None, None, 16),
        (nx.path_graph(2), 0.3, (0.1, 1.0), None, (1.0, 0.9), QUARTER, 10),
    ],
)
def test_the_research_law_with_the_exchange_follows_the_exact_model(
    support, coupling, start, reception, rates, holding, events
):
    forms = [model.FLOOR + model.BOOST * share for share in start]
    exact = model.FloorEmissionModel(
        support,
        coupling,
        mix=reception or 0.0,
        intrinsic=1.0 if rates is None else rates,
        window=holding,
        exchange=VAL_SCALE_FACTOR,
    )
    state, clock, expected = np.array(forms), 0.0, []
    for _ in range(events):
        elapsed, targets, state = exact.event(state)
        clock += elapsed
        expected.append(
            (clock, targets, exact.receivers, state.copy(), exact.rate.copy())
        )

    engine = _units(support, coupling, forms, reception)
    if rates is not None:
        set_capacity_by_total_conductance(engine, dict(zip(support, rates)))
    configured = dict(engine.graph["GLYPH_FACTORS"])
    product = float(np.prod([_state(engine, node)[1] for node in support]))
    result = _run(engine, expected[-1][0] + 0.003, reception=reception, holding=holding)

    assert result.exchange == VAL_SCALE_FACTOR
    assert engine.graph["GLYPH_FACTORS"] == configured
    assert engine.graph["EDGE_AWARE_ENABLED"] is True
    assert len(result.events) == len(expected)
    for event, (clock, targets, receivers, after, capacities) in zip(
        result.events, expected
    ):
        assert event.time == pytest.approx(clock, abs=1e-7)
        assert event.targets == targets
        assert event.receivers == receivers
        assert event.forms_after == pytest.approx(after, abs=1e-7)
        assert event.capacities == pytest.approx(capacities, rel=1e-12)
        assert len(event.exchanges) >= 3
    assert result.capacities == pytest.approx(expected[-1][4], rel=1e-12)
    assert float(np.prod(result.capacities)) == pytest.approx(product, rel=1e-12)
    for node, capacity in zip(result.units, result.capacities):
        assert _state(engine, node)[1] == capacity
    words = "".join(_history(engine, node) for node in support)
    assert {"AL", "SHA", "VAL", "IL"} <= {
        code for code in ("AL", "SHA", "VAL", "IL", "EN") if code in words
    }


def test_the_exchange_runs_under_the_conductance_law_and_keeps_the_intrinsic_product():
    support, forms = nx.path_graph(2), (0.35, 0.075)
    graph = _units(support, 0.05, forms)
    set_capacity_by_total_conductance(graph, {0: 1.4, 1: 1.0})
    result = _run(graph, 4.0, conductance=ConductanceLaw(rate=0.2, gain=0.8))
    assert len(result.events) >= 6
    assert all(len(event.exchanges) == 3 for event in result.events)
    totals = [1.0 + result.conductances[0]] * 2
    intrinsic = [capacity / total for capacity, total in zip(result.capacities, totals)]
    assert float(np.prod(intrinsic)) == pytest.approx(1.4, rel=1e-9)


def test_an_invalid_exchange_is_rejected_and_a_failed_run_restores_the_graph():
    forms = [model.FLOOR + 0.45 * model.BOOST, model.RAISED]
    for bad in (1.0, 0.9, -2.0, True):
        with pytest.raises((TypeError, ValueError)):
            _run(_units(nx.path_graph(2), 0.3, forms), 2.0, exchange=bad)

    engine = _units(nx.path_graph(2), 0.3, forms, reception=0.5)
    capacities = [_state(engine, node)[1] for node in (0, 1)]
    with pytest.raises(RuntimeError, match="declared mix"):
        _run(engine, 2.0, reception=0.25)
    assert [_state(engine, node)[1] for node in (0, 1)] == capacities
    assert _history(engine, 0) == _history(engine, 1) == ""
