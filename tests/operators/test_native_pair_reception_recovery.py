"""Can a downward EN in an ordinary pair visit date admissible shared AL?"""

import math
from fractions import Fraction as Q
from unittest.mock import patch

import pytest

from tests.operators import test_emission_floor_visit as floor
from tests.operators import test_resonance_local_opportunity as local
from tests.operators.test_emission_episode_admission import _form
from tests.operators.test_joint_emission_onset import _state
from tnfr.config.thresholds import DNFR_RECEPTION_MAX, EPI_SATURATION_MAX
from tnfr.dynamics.selectors import apply_native_operator_batch
from tnfr.operators import _reception_kernel
from tnfr.operators.grammar_debt import read_grammar_state
from tnfr.operators.network_stage import _detached_stage_graph
from tnfr.operators.preconditions.reception import validate_reception_strict

A, C = floor.PEER, floor.RESONATOR
INITIAL_EPI = {A: Q(7, 32), C: floor.RESONATOR_AT_ENTRY + Q(1, 32)}
RATES = {A: Q(1, 4), C: floor.RESONATOR_RATE / 2}
DEFAULT_MIX = 1 / (math.pi + 1)
SUB_ULP_MIX = 2.0**-60


def _prepare(source_first):
    graph = floor._acquire_cut(source_first=source_first)
    for expected in ({A: "IL", C: "AL"}, {A: "AL", C: "IL"}):
        rows = local._visit(graph)
        assert {n: row.applied_glyph for n, row in rows.items()} == expected
    assert graph.graph["_t"] == local.CLOCK
    memory = graph.graph["history"]
    assert memory["since_AL"] == {A: 0, C: 1}
    assert memory["since_EN"] == {A: 3, C: 3}
    assert {n: _form(graph, n) for n in graph} == INITIAL_EPI
    assert graph.graph["GLYPH_FACTORS"]["EN_mix"] == DEFAULT_MIX
    return graph


def _coordinates(graph):
    return {
        n: (
            d["nu_f"],
            d["delta_nfr"],
            d["theta"],
            d["_structural_lineage"]["activation_count"],
        )
        for n, d in graph.nodes(data=True)
    }


def _receive(graph, mix):
    nodes = tuple(graph)
    steps = {n: read_grammar_state(graph.nodes[n]).operator_step for n in nodes}
    coordinates = {
        A: (4, 1 / 16, 0.0, 1),
        C: (floor.RESONATOR_CAPACITY, 1 / 128, 0.0, 1),
    }
    assert _coordinates(graph) == coordinates
    assert {
        n: Q(capacity * pressure)
        for n, (capacity, pressure, _, _) in coordinates.items()
    } == RATES
    assert graph.graph["GLYPH_FACTORS"]["EN_mix"] == mix
    # The staged receiver's local gates can be checked without running a
    # stage. Each target retains its own inputs until its ordinary EN.
    assert graph.graph.get("EPI_SATURATION_MAX", EPI_SATURATION_MAX) == 0.9
    assert graph.graph.get("DNFR_RECEPTION_MAX", DNFR_RECEPTION_MAX) == 0.15
    for n in nodes:
        validate_reception_strict(graph, n)
    decisions, captures = [], []
    with patch.object(
        _reception_kernel,
        "apply_reception_read_snapshot",
        wraps=_reception_kernel.apply_reception_read_snapshot,
    ) as integrate:
        apply_native_operator_batch(
            graph, graph.graph["history"], decision_trace=decisions, epi_trace=captures
        )
    (batch,) = captures
    assert batch.completed and batch.available and batch.clock_preserved
    assert batch.exact_outside_dispatch_variation == (0, 0)
    current = dict(INITIAL_EPI)
    own_changes = {}
    for n, row, event, call in zip(
        nodes, decisions, batch.dispatches, integrate.call_args_list, strict=True
    ):
        assert n == row.node == event.node
        assert row.requested_glyph == row.applied_glyph == event.glyph == "EN"
        assert row.status == "applied" and row.grammar_decision.outcome == "accepted"
        assert row.lag_reason == "en_lag" and row.selector_evaluated is False
        assert (row.since_al, row.since_en) == (1 if n == A else 2, 4)
        assert event.returned and event.failure_type is None
        assert event.before.nodes == event.after.nodes == nodes
        assert event.before.exact_time == event.after.exact_time == local.CLOCK
        assert event.before.exact_epi == tuple(current[m] for m in nodes)
        other = C if n == A else A
        before = current[n]
        node, actual_mix, read = call.args
        assert node.G is graph and node.n == read.node == n
        assert actual_mix == mix and read.target_epi == before
        assert read.source_nodes is None and read.neighbors == (other,)
        assert read.compatibility_decision is None
        assert read.neighbor_epi_values == (current[other],)
        assert read.neighbor_epi_mean == current[other]
        # The scalar kernel operates in binary64. The second call sees the
        # first member's committed update even while the clock stays fixed.
        current[n] = Q((1 - mix) * float(before) + mix * float(current[other]))
        assert event.after.exact_epi == tuple(current[m] for m in nodes)
        own_changes[n] = current[n] - before

    assert batch.initial.exact_epi == tuple(INITIAL_EPI[m] for m in nodes)
    assert batch.final.exact_epi == tuple(current[m] for m in nodes)
    assert {n: _form(graph, n) for n in nodes} == current
    assert _coordinates(graph) == coordinates and graph.graph["_t"] == local.CLOCK
    assert graph.graph["history"]["since_AL"] == {A: 1, C: 2}
    assert graph.graph["history"]["since_EN"] == {A: 0, C: 0}
    for n, suffix in ((A, ("IL", "AL", "EN")), (C, ("AL", "IL", "EN"))):
        grammar = read_grammar_state(graph.nodes[n])
        assert grammar.history[-3:] == suffix and grammar.operator_step == steps[n] + 1
    return batch, own_changes


@pytest.mark.parametrize(
    ("source_first", "numerator"),
    [(False, 4161425363235184), (True, 5486048196968920)],
    ids=("A-then-C", "C-then-A"),
)
def test_native_lowering_reception_return_exceeds_pair_domain(source_first, numerator):
    graph = _prepare(source_first)
    batch, changes = _receive(graph, DEFAULT_MIX)
    assert changes[A] > 0 > changes[C]
    cut = _state(graph)
    nodes = tuple(graph)
    (lowering,) = (event for event in batch.dispatches if event.node == C)
    index = nodes.index(C)
    reference = lowering.before.exact_epi[index]
    current = lowering.after.exact_epi[index]
    assert current == _form(graph, C) and lowering.after.exact_time == graph.graph["_t"]
    assert reference - current == -changes[C]
    delay = (reference - current) / RATES[C]
    assert delay == Q(numerator, 1170698040742801)
    absolute_end = local.CLOCK + delay
    assert Q(float(delay)) != delay and Q(float(absolute_end)) != absolute_end
    assert graph.graph["EPI_LATENT_MAX"] == 0.5 and graph.graph["EPI_MAX"] == 1.0
    peer = batch.final.exact_epi[nodes.index(A)]
    to_ceiling = (Q(1, 2) - peer) / RATES[A]
    to_chart_edge = (1 - peer) / RATES[A]
    assert 0 < to_ceiling < to_chart_edge < delay
    assert current + delay * RATES[C] == reference < Q(1, 2)
    assert peer + delay * RATES[A] > 1
    assert _state(graph) == cut


def test_same_native_word_can_preserve_both_represented_forms():
    graph = _prepare(source_first=False)
    cut = _state(graph)
    control = _detached_stage_graph(graph)
    control.graph["GLYPH_FACTORS"]["EN_mix"] = SUB_ULP_MIX
    batch, changes = _receive(control, SUB_ULP_MIX)
    after = _state(control)
    assert changes == {A: 0, C: 0}
    assert batch.exact_dispatch_variation == (0, 0)
    assert all(
        event.before.exact_epi == event.after.exact_epi for event in batch.dispatches
    )
    assert _state(control) == after
    assert _state(graph) == cut
