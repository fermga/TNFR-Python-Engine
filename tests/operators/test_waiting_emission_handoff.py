"""Bounded synthetic contracts for a waiting-driven AL and a separately offered hold."""

from fractions import Fraction

import pytest

from tests.operators import test_emission_episode_admission as admission
from tnfr.dynamics.selectors import DefaultGlyphSelector, apply_native_operator_batch
from tnfr.errors import TNFRValueError
from tnfr.operators.emission_episode import execute_emission_episode

CORE, PEER = admission.NODES


def _pair(*, clock=1, prior_lag=2):
    graph = admission._graph()
    graph.graph.update(
        _t=float(clock), AL_MAX_LAG=2, glyph_selector=DefaultGlyphSelector()
    )
    graph.graph["history"]["since_AL"][CORE] = prior_lag
    for node in admission.NODES:
        graph.nodes[node].update(nu_f=1.0, delta_nfr=0.25, Si=1.0)
    graph.nodes[CORE].update(EPI=0.125, epi_time_history=[(0.0, 0.125)])
    return graph


def _visit(graph):
    decisions, batches = [], []
    apply_native_operator_batch(
        graph, graph.graph["history"], decision_trace=decisions, epi_trace=batches
    )
    (batch,) = batches
    assert batch.completed and batch.clock_preserved
    assert [row.node for row in decisions] == list(admission.NODES)
    assert decisions[1].applied_glyph == "IL"
    return decisions[0], batch


@pytest.mark.parametrize(
    "clock,prior_lag,due", [(1, 2, True), (8, 2, True), (8, 1, False)]
)
def test_wait_counts_native_opportunities_at_the_supplied_clock(clock, prior_lag, due):
    graph = _pair(clock=clock, prior_lag=prior_lag)
    core = graph.nodes[CORE]
    word = tuple(core["glyph_history"])
    decision, batch = _visit(graph)
    expected = "AL" if due else "IL"
    gain = Fraction(1, 8) if due else Fraction(0)
    assert decision.since_al == prior_lag + 1
    assert decision.selector_evaluated is (not due)
    assert (decision.lag_reason == "al_lag") is due
    assert decision.requested_glyph == decision.applied_glyph == expected
    assert decision.grammar_decision.outcome == "accepted"
    assert batch.initial.exact_time == batch.final.exact_time == clock
    assert batch.exact_dispatch_increment == (gain, 0)
    assert admission._form(graph, CORE) == Fraction(1, 8) + gain
    assert tuple(core["glyph_history"]) == (*word, expected)
    assert decision.physical_history_invalidated is due
    assert graph.graph["history"]["since_AL"] == {CORE: 0 if due else 2, PEER: 1}
    assert "_structural_lineage" not in core and "_emission_activated" not in core


@pytest.mark.parametrize("duration, prior_count", [(0.25, 0), (0.5, 0), (0.5, 3)])
def test_positive_hold_after_waiting_al_records_another_glyph(duration, prior_count):
    graph = _pair()
    core = graph.nodes[CORE]
    if prior_count:
        core.update(
            _emission_activated=True,
            _structural_lineage={"activation_count": prior_count},
        )
    before = {node: tuple(graph.nodes[node]["glyph_history"]) for node in graph}
    decision, _ = _visit(graph)
    assert decision.applied_glyph == "AL"
    assert core.get("_structural_lineage", {}).get("activation_count", 0) == prior_count
    assert admission._form(graph, CORE) == admission._form(graph, PEER) == 0.25

    # The waiting request is local. The other member still has a positive row.
    post_visit = admission._state(graph)
    with pytest.raises(ValueError, match="unowned nonzero form row"):
        execute_emission_episode(graph, (CORE,), duration=duration, method="euler")
    assert admission._state(graph) == post_visit

    result = execute_emission_episode(
        graph, admission.NODES, duration=duration, method="euler"
    )
    assert result.start_time == 1 and result.final_time == 1 + duration
    assert result.exact_rates == (Fraction(1, 4), Fraction(1, 8))
    assert result.exact_epi_before == (Fraction(1, 4),) * 2
    assert result.exact_epi_after == tuple(
        Fraction(1, 4) + Fraction(duration) * rate for rate in result.exact_rates
    )
    assert tuple(core["glyph_history"]) == (*before[CORE], "AL", "AL")
    assert tuple(graph.nodes[PEER]["glyph_history"]) == (*before[PEER], "IL", "AL")
    assert core["_structural_lineage"]["activation_count"] == prior_count + 1
    assert graph.nodes[PEER]["_structural_lineage"]["activation_count"] == 1
    assert graph.graph["history"]["since_AL"] == {CORE: 0, PEER: 1}


def test_waiting_al_can_leave_the_positive_episode_entry_domain():
    graph = _pair()
    graph.nodes[CORE].update(EPI=0.375, epi_time_history=[(0.0, 0.375)])
    decision, _ = _visit(graph)
    assert decision.applied_glyph == "AL" and admission._form(graph, CORE) == 0.5
    post_visit = admission._state(graph)
    with pytest.raises(TNFRValueError, match="AL requires latent state"):
        execute_emission_episode(graph, admission.NODES, duration=0.25, method="euler")
    assert admission._state(graph) == post_visit
