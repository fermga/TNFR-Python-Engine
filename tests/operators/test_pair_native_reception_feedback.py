"""Does due Reception transmit the peer's form into a later native response?"""

from copy import deepcopy
from fractions import Fraction as Q
from unittest.mock import patch

from tests.operators import test_floor_pair_native_pressure_refresh as pair
from tests.operators import test_floor_pair_native_sense_visit as sense
from tests.operators import test_resonance_local_opportunity as local
from tnfr.alias import set_attr, set_dnfr
from tnfr.constants.aliases import ALIAS_EPI
from tnfr.dynamics import runtime
from tnfr.dynamics.selectors import apply_native_operator_batch
from tnfr.metrics.common import compute_dnfr_accel_max
from tnfr.operators import _reception_kernel, execute_emission_to_floor_visit
from tnfr.operators.network_stage import _detached_stage_graph
from tnfr.operators.preconditions.reception import validate_reception_strict

A, C = pair.NODES
ALTERNATE_FORM = Q(3727835882556071, 2**53)
ALTERNATE_CAPACITY = Q(4240652303469427, 2**52)
MIX = pair.recovery.DEFAULT_MIX


def _blend(own, peer):
    return Q((1.0 - MIX) * float(own) + MIX * float(peer))


def _forms(graph):
    return tuple(Q(pair._form(graph, n)) for n in pair.NODES)


def _visit(graph, glyphs, reasons):
    decisions, traces = [], []
    with patch.object(
        _reception_kernel,
        "apply_reception_read_snapshot",
        wraps=_reception_kernel.apply_reception_read_snapshot,
    ) as integrate:
        apply_native_operator_batch(
            graph, graph.graph["history"], decision_trace=decisions, epi_trace=traces
        )
    (batch,) = traces
    assert batch.completed and batch.available and batch.clock_preserved
    assert batch.initial.exact_time == batch.final.exact_time == pair.START
    assert batch.exact_outside_dispatch_variation == (0, 0)
    assert batch.dispatches[0].after.exact_epi == batch.dispatches[1].before.exact_epi
    assert batch.final.exact_epi == _forms(graph)
    for node, glyph, reason, row, event in zip(
        pair.NODES, glyphs, reasons, decisions, batch.dispatches, strict=True
    ):
        assert node == row.node == event.node
        assert row.status == "applied" and row.grammar_decision.allowed
        assert row.requested_glyph == row.applied_glyph == event.glyph == glyph
        assert event.returned and row.lag_reason == reason
        assert row.selector_evaluated == (reason is None)
    if "EN" in glyphs:
        integrate.assert_called_once()
        node, mix, reading = integrate.call_args.args
        index = glyphs.index("EN")
        own = pair.NODES[index]
        peer = pair.NODES[1 - index]
        before = batch.dispatches[index].before.exact_epi
        assert node.G is graph and node.n == reading.node == own
        assert mix == MIX and reading.neighbors == (peer,)
        assert reading.target_epi == before[index]
        assert reading.neighbor_epi_values == (before[1 - index],)
        assert reading.neighbor_epi_mean == before[1 - index]
        assert reading.source_nodes is None and not reading.source_tracking_enabled
    else:
        integrate.assert_not_called()
    return batch


def _until_reception(graph, gain, use_si):
    runtime._prepare_dnfr(graph, use_Si=use_si, job_overrides={"DNFR": 1, "SI": 1})
    assert tuple(Q(graph.nodes[n]["delta_nfr"]) for n in pair.NODES) == sense.PRESSURES
    assert graph.graph["GLYPH_FACTORS"]["EN_mix"] == MIX
    graph.graph["GLYPH_FACTORS"]["AL_boost"] = float(gain)
    m, c = _forms(graph)
    assert m == pair.FLOOR
    a = m + gain
    response = "NAV" if use_si else "IL"
    first = _visit(graph, ("AL", response), ("al_lag", None))
    assert first.final.exact_epi == (a, c)
    second = _visit(graph, ("IL", response), (None, None))
    assert second.initial.exact_epi == second.final.exact_epi == (a, c)
    assert all(event.exact_increment == (0, 0) for event in second.dispatches)
    before = _a_record(graph)
    validate_reception_strict(graph, A)
    third = _visit(graph, ("EN", "AL"), ("en_lag", "al_lag"))
    y = _blend(a, c)
    assert third.initial.exact_epi == (a, c)
    assert third.dispatches[0].after.exact_epi == (y, c)
    assert third.final.exact_epi == (y, c + gain)
    assert (y > a) == (c > a) and y != a and y < c + gain
    assert graph.nodes[A]["source_glyph"] == "EN"
    assert not graph.nodes[A].get("epi_time_history")
    return before, y


def _a_record(graph):
    history = graph.graph["history"]
    return (
        deepcopy(dict(graph.nodes[A])),
        history["since_AL"][A],
        history["since_EN"][A],
        compute_dnfr_accel_max(graph),
        graph.graph["_t"],
    )


def test_next_reception_on_the_four_acquired_pair_returns():
    source = pair.recovery._prepare(source_first=False)
    pair.recovery._receive(source, MIX)
    hit = execute_emission_to_floor_visit(source, horizon=Q(1, 2))
    assert hit.source == A
    assert tuple(row.applied_glyph for row in hit.decisions) == ("IL", "AL")
    for use_si in (False, True):
        for gain in (sense.BOOST, Q(1, 256)):
            _until_reception(_detached_stage_graph(source), gain, use_si)


def _fixed_emitter_case(c, capacity):
    gain = sense.BOOST
    a = pair.FLOOR + gain
    graph = local._pair(
        peer_form=pair.FLOOR, source_capacity=capacity, source_pressure=pair.STORED[1]
    )
    set_attr(graph.nodes[C], ALIAS_EPI, float(c))
    set_dnfr(graph, A, float(pair.STORED[0]))
    graph.graph.update(
        _t=float(pair.START),
        history={"since_AL": {A: 2, C: 0}, "since_EN": {A: 1, C: 1}},
    )
    before, y = _until_reception(graph, gain, use_si=False)
    after = _a_record(graph)
    assert graph.nodes[A]["epi_kind"] == graph.nodes[C]["epi_kind"] == "form"
    assert "_reception_sources" not in graph.nodes[A]
    assert after[1:3] == (2, 0)
    validate_reception_strict(graph, C)
    fourth = _visit(graph, ("AL", "EN"), ("al_lag", "en_lag"))
    assert fourth.initial.exact_epi == (y, c + gain)
    assert fourth.dispatches[0].after.exact_epi == (y + gain, c + gain)
    received = _blend(c + gain, y + gain)
    assert fourth.final.exact_epi == (y + gain, received)
    # Hold the remaining translations and C's blend fixed. This reference
    # removes only A's earlier form increment from the source of the read.
    reference = _blend(c + gain, a + gain)
    assert (received > reference) == (y > a) and received != reference
    assert (received > c + gain) == (y < a) and received != c + gain
    return before, after


def test_fixed_emitter_reads_peer_and_its_changed_form_returns_to_peer():
    before_low, after_low = _fixed_emitter_case(pair.FORMS[1], pair.CAPACITIES[1])
    before_high, after_high = _fixed_emitter_case(ALTERNATE_FORM, ALTERNATE_CAPACITY)
    assert before_low == before_high
    assert after_low[1:] == after_high[1:]
    low, high = after_low[0], after_high[0]
    assert low.keys() == high.keys()
    changed = {key for key in low if low[key] != high[key]}
    assert changed and changed <= set(ALIAS_EPI)
