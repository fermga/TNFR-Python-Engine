"""Fresh first-hit Resonance and the two subsequent supplied native visits."""

import math
from fractions import Fraction

import networkx as nx
import pytest

from tests.operators import test_emission_episode_admission as admission
from tnfr.dynamics.selectors import DefaultGlyphSelector, apply_native_operator_batch
from tnfr.operators import (
    execute_competing_emission_with_resonance,
    execute_resonance_local_opportunity,
)
from tnfr.operators.grammar_debt import (
    read_grammar_state,
    reset_grammar_state_from_history,
)

FLOOR = Fraction(3, 8)
HORIZON = Fraction(5, 32)
CLOCK = Fraction(9, 8)
INITIAL = ("AL", "IL")


def _pair(
    *,
    peer="A",
    source="C",
    source_first=False,
    peer_form=1 / 16,
    source_capacity=1.0,
    source_pressure=1 / 32,
):
    order = (source, peer) if source_first else (peer, source)
    graph = nx.relabel_nodes(admission._graph(), dict(zip(admission.NODES, order)))
    graph.graph.update(
        _t=1.0,
        OZ_MIN_EPI=float(FLOOR),
        VALIDATE_OPERATOR_PRECONDITIONS=True,
        OZ_NOISE_MODE=False,
        COLLECT_RA_METRICS=True,
        AL_MAX_LAG=2,
        EN_MAX_LAG=3,
        glyph_selector=DefaultGlyphSelector(),
        history={
            "since_AL": dict.fromkeys(order, 0),
            "since_EN": dict.fromkeys(order, 0),
        },
    )
    graph.graph["GLYPH_FACTORS"].update(AL_boost=1 / 32, IL_dnfr_factor=0.5)
    graph.graph["IL_PRECONDITIONS"]["activity_policy"] = "event_domain"
    for n, form, capacity, pressure in (
        (peer, peer_form, 4.0, 1 / 4),
        (source, FLOOR - Fraction(1, 256), source_capacity, source_pressure),
    ):
        data = graph.nodes[n]
        data.update(
            EPI=float(form),
            nu_f=capacity,
            delta_nfr=pressure,
            theta=0.0,
            Si=1.0,
            glyph_history=list(INITIAL),
        )
        reset_grammar_state_from_history(data)
    assert tuple(graph) == order
    return graph


def _word(graph, node):
    return read_grammar_state(graph.nodes[node]).history


def _visit(graph):
    decisions = []
    apply_native_operator_batch(graph, graph.graph["history"], decision_trace=decisions)
    assert [row.node for row in decisions] == list(graph)
    assert all(row.grammar_decision.outcome == "accepted" for row in decisions)
    assert all(row.status == "applied" for row in decisions)
    return {row.node: row for row in decisions}


@pytest.mark.parametrize(
    ("peer", "source", "source_first", "local"),
    [
        ("A", "C", False, True),
        ("C", "A", False, True),
        ("A", "C", True, True),
        ("A", "C", False, False),
    ],
    ids=("local", "renamed", "order-reversed", "ordinary-accounting"),
)
def test_one_local_resonance_opportunity_before_two_shared_visits(
    peer, source, source_first, local
):
    graph = _pair(peer=peer, source=source, source_first=source_first)
    memory = graph.graph["history"]
    assert memory["since_AL"] == memory["since_EN"] == dict.fromkeys(graph, 0)
    if local:
        result = execute_resonance_local_opportunity(graph, horizon=HORIZON)
        # Reading a returned receipt again offers no further opportunity.
        for _ in range(2):
            assert result.owner == source
            assert memory["since_AL"] == {peer: 0, source: 1}
        event = result.crossing
    else:
        event = execute_competing_emission_with_resonance(
            graph, *graph, horizon=HORIZON
        )
    delays = {peer: Fraction(5, 16), source: Fraction(1, 8)}
    assert event.crossing.exact_crossing_delays == tuple(delays[n] for n in graph)
    assert event.crossing.source == source
    assert event.crossing.decision.source_proposal == "RA"
    assert event.resonance.glyph == "RA" and event.resonance.nodes_processed == 1
    assert graph.graph["_t"] == event.crossing.episode.final_time == CLOCK
    assert _word(graph, peer) == (*INITIAL, "AL")
    assert _word(graph, source) == (*INITIAL, "AL", "RA")
    mixing = 1 / (2 * math.pi)
    source_form = (1 - mixing) * float(FLOOR) + mixing * (3 / 16)
    (metric,) = graph.graph["ra_metrics"]
    assert metric["neighbors_influenced"] == 1
    assert metric["epi_propagated"] == admission._form(graph, peer) == 3 / 16
    assert metric["epi_after"] == admission._form(graph, source) == source_form
    credit = int(local)
    assert memory["since_AL"] == {peer: 0, source: credit}
    assert memory["since_EN"] == dict.fromkeys(graph, 0)

    # Ordinary visits consume the supplied stored Si. The crossing measured
    # its own population diagnostic on a detached graph for the RA decision.
    first = _visit(graph)
    for row in first.values():
        assert row.selector_evaluated and row.lag_reason is None
        assert row.requested_glyph == row.applied_glyph == "IL"
    assert memory["since_AL"] == {peer: 1, source: 1 + credit}
    assert memory["since_EN"] == dict.fromkeys(graph, 1)
    assert _word(graph, peer) == (*INITIAL, "AL", "IL")
    assert _word(graph, source) == (*INITIAL, "AL", "RA", "IL")

    second = _visit(graph)
    peer_row, source_row = second[peer], second[source]
    assert peer_row.since_al == peer_row.since_en == 2
    assert peer_row.selector_evaluated and peer_row.lag_reason is None
    assert peer_row.requested_glyph == peer_row.applied_glyph == "IL"
    assert source_row.since_al == 2 + credit and source_row.since_en == 2
    assert source_row.selector_evaluated is (not local)
    assert source_row.lag_reason == ("al_lag" if local else None)
    expected = "AL" if local else "IL"
    assert source_row.requested_glyph == source_row.applied_glyph == expected
    assert _word(graph, peer) == (*INITIAL, "AL", "IL", "IL")
    assert _word(graph, source) == (*INITIAL, "AL", "RA", "IL", expected)
    assert memory["since_AL"] == {peer: 2, source: 0 if local else 2}
    assert memory["since_EN"] == dict.fromkeys(graph, 2)
    assert graph.graph["_t"] == CLOCK
    assert admission._form(graph, source) == source_form + credit / 32


def test_equal_delays_leave_both_words_and_waits_at_entry():
    graph = _pair(peer_form=1 / 4)
    with pytest.raises(ValueError, match="no unique first source"):
        execute_resonance_local_opportunity(graph, horizon=HORIZON)
    assert graph.graph["_t"] == 1.0
    assert all(_word(graph, n) == INITIAL for n in graph)
    assert all(not graph.nodes[n].get("_emission_activated") for n in graph)
    assert admission._form(graph, "A") == 1 / 4
    assert admission._form(graph, "C") == FLOOR - Fraction(1, 256)
    assert graph.graph["history"]["since_AL"] == dict.fromkeys(graph, 0)
    assert graph.graph["history"]["since_EN"] == dict.fromkeys(graph, 0)


def test_horizon_before_first_hit_completes_emission_without_a_local_opportunity():
    graph = _pair()
    result = execute_resonance_local_opportunity(graph, horizon=Fraction(1, 16))
    assert (
        result.owner
        is result.crossing.resonance
        is result.crossing.crossing.source
        is None
    )
    assert graph.graph["_t"] == Fraction(17, 16)
    assert all(_word(graph, n) == (*INITIAL, "AL") for n in graph)
    assert graph.graph["history"]["since_AL"] == dict.fromkeys(graph, 0)
    assert graph.graph["history"]["since_EN"] == dict.fromkeys(graph, 0)


def test_unique_first_hit_without_resonance_grants_no_credit():
    graph = _pair(source_capacity=4.0, source_pressure=1 / 128)
    result = execute_resonance_local_opportunity(graph, horizon=HORIZON)
    assert result.crossing.crossing.source == "C"
    assert result.crossing.crossing.decision.source_proposal == "IL"
    assert result.crossing.resonance is result.owner is None
    assert graph.graph["_t"] == CLOCK
    assert all(_word(graph, n) == (*INITIAL, "AL") for n in graph)
    assert graph.graph["history"]["since_AL"] == dict.fromkeys(graph, 0)
    assert graph.graph["history"]["since_EN"] == dict.fromkeys(graph, 0)
