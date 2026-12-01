"""Does C receive a distinguishable record when A overtakes it in a native visit?"""

from copy import deepcopy
from fractions import Fraction as Q

from tests.operators import test_floor_pair_native_pressure_refresh as pair
from tests.operators import test_floor_pair_native_sense_visit as sense
from tnfr.dynamics import runtime
from tnfr.dynamics.selectors import apply_native_operator_batch
from tnfr.metrics.common import compute_dnfr_accel_max
from tnfr.operators import execute_emission_to_floor_visit
from tnfr.operators.network_stage import _detached_stage_graph


def _receiver_view(graph):
    history = graph.graph["history"]
    return (
        deepcopy(dict(graph.nodes[pair.C])),
        history["since_AL"][pair.C],
        history["since_EN"][pair.C],
        graph.graph["_t"],
        compute_dnfr_accel_max(graph),
    )


def _visit(source, *, use_si, gain):
    graph = _detached_stage_graph(source)
    runtime._prepare_dnfr(graph, use_Si=use_si, job_overrides={"DNFR": 1, "SI": 1})
    assert tuple(Q(graph.nodes[n]["delta_nfr"]) for n in graph) == sense.PRESSURES
    assert Q(graph.graph["GLYPH_FACTORS"]["AL_boost"]) == sense.BOOST
    graph.graph["GLYPH_FACTORS"]["AL_boost"] = float(gain)
    before = _receiver_view(graph)
    had_timed_storage = graph.nodes[pair.A].get("epi_time_history") is not None

    decisions, endpoints = [], []
    apply_native_operator_batch(
        graph, graph.graph["history"], decision_trace=decisions, epi_trace=endpoints
    )
    (batch,) = endpoints
    glyph = "NAV" if use_si else "IL"
    assert [d.node for d in decisions] == list(pair.NODES)
    assert [d.requested_glyph for d in decisions] == ["AL", glyph]
    assert [d.applied_glyph for d in decisions] == ["AL", glyph]
    assert all(d.status == "applied" and d.grammar_decision.allowed for d in decisions)
    assert decisions[0].lag_reason == "al_lag" and decisions[0].selection is None
    assert decisions[1].selector_evaluated and decisions[1].selection.kind == "default"

    a0, c = pair.FORMS
    expected = (a0 + gain, c)
    assert batch.completed and batch.available and batch.clock_preserved
    assert batch.final.exact_time == pair.START
    assert batch.exact_outside_dispatch_variation == (0, 0)
    emission, response = batch.dispatches
    assert emission.returned and (emission.node, emission.glyph) == (pair.A, "AL")
    assert response.returned and (response.node, response.glyph) == (pair.C, glyph)
    assert emission.before.exact_epi == pair.FORMS
    assert emission.after.exact_epi == response.before.exact_epi == expected
    assert response.after.exact_epi == batch.final.exact_epi == expected
    assert Q(pair._form(graph, pair.A)) == expected[0]
    assert not graph.nodes[pair.A].get("epi_time_history")
    assert decisions[0].physical_history_invalidated is had_timed_storage
    if had_timed_storage:
        assert graph.nodes[pair.A]["epi_time_history"] == ()
    expected_q = Q(5751562475747543, 2**53) if use_si else sense.P / 2
    assert tuple(Q(graph.nodes[n]["delta_nfr"]) for n in graph) == (
        -sense.P,
        expected_q,
    )
    assert pair._operator_state(graph)[1][1:] == (2, 1, 2)
    observations = (
        before,
        _receiver_view(graph),
        dict(graph.graph["_sel_norms"]),
        decisions[1].selection.normalized_metrics,
    )
    return a0 < c < expected[0], observations


def test_same_receiver_record_after_crossing_and_noncrossing_emissions():
    source = pair.recovery._prepare(source_first=False)
    pair.recovery._receive(source, pair.recovery.DEFAULT_MIX)
    hit = execute_emission_to_floor_visit(source, horizon=Q(1, 2))
    assert hit.source == pair.A
    assert tuple(row.applied_glyph for row in hit.decisions) == ("IL", "AL")
    initial = pair._operator_state(source)
    pair._check_pair(source, pair.FORMS, pair.STORED, pair.START, initial)

    for use_si in (False, True):
        crossed_high, view_high = _visit(source, use_si=use_si, gain=sense.BOOST)
        crossed_low, view_low = _visit(source, use_si=use_si, gain=Q(1, 256))
        assert crossed_high and not crossed_low
        assert view_high == view_low
    pair._check_pair(source, pair.FORMS, pair.STORED, pair.START, initial)
