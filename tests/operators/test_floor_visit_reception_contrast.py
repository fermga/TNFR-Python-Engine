"""Can a floor-timed native visit reverse the form ordering after Reception?"""

from fractions import Fraction as Q
from unittest.mock import patch

import pytest

from tests.operators import test_native_pair_reception_recovery as recovery
from tests.operators.test_emission_episode_admission import _form
from tnfr.dynamics.selectors import _NativeBatchObservation
from tnfr.operators import execute_emission_to_floor_visit
from tnfr.operators.grammar_debt import read_grammar_state

A, C = recovery.A, recovery.C
FLOOR, ORIGIN, HORIZON = Q(3, 8), Q(9, 8), Q(1, 2)
RATES = {A: Q(1, 4), C: Q(1170698040742801, 2**57)}
BOOST = Q(1, 32)


def _floor_visit(graph):
    """Read the existing native decision observer at the primitive boundaries."""
    snapshots = []
    native_boundary = _NativeBatchObservation.boundary

    def observe(reader, stage, node=None):
        native_boundary(reader, stage, node)
        if stage in ("dispatch", "form_history_cleanup"):
            snapshots.append(
                (
                    node,
                    stage,
                    Q(graph.graph["_t"]),
                    (_form(graph, A), _form(graph, C)),
                    graph.nodes[A]["delta_nfr"],
                )
            )

    with patch.object(_NativeBatchObservation, "boundary", observe):
        result = execute_emission_to_floor_visit(graph, horizon=HORIZON)
    return result, snapshots


@pytest.mark.parametrize(
    ("source_first", "initial", "pure_at_horizon", "floor_delay_a"),
    [
        (
            False,
            (0.2568171063904888, 0.34753275908575204),
            (0.3818171063904888, 0.3515944338348652),
            Q(1064496871242723, 2**51),
        ),
        (
            True,
            (0.24762568908451751, 0.3383413417797807),
            (0.37262568908451754, 0.3424030165288939),
            Q(4589143193404325, 2**53),
        ),
    ],
    ids=("A-then-C-hit", "C-then-A-cutoff"),
)
def test_floor_visit_after_native_receptions(
    source_first, initial, pure_at_horizon, floor_delay_a
):
    graph = recovery._prepare(source_first)
    preparation, _ = recovery._receive(graph, recovery.DEFAULT_MIX)
    nodes = tuple(graph)
    assert tuple(event.node for event in preparation.dispatches) == nodes
    assert tuple(event.glyph for event in preparation.dispatches) == ("EN", "EN")
    forms = {A: Q(initial[0]), C: Q(initial[1])}
    assert preparation.final.exact_epi == tuple(forms[n] for n in nodes)
    assert forms[A] < forms[C] < FLOOR
    assert graph.graph["GLYPH_FACTORS"]["AL_boost"] == BOOST
    coords = recovery._coordinates(graph)
    steps = {n: read_grammar_state(graph.nodes[n]).operator_step for n in nodes}

    delays = {n: (FLOOR - forms[n]) / RATES[n] for n in nodes}
    assert floor_delay_a == delays[A] < delays[C]
    elapsed = min(floor_delay_a, HORIZON)
    end = ORIGIN + elapsed
    assert Q(float(elapsed)) == elapsed and Q(float(end)) == end
    neutral_delay = (forms[C] - forms[A]) / (RATES[A] - RATES[C])
    assert 0 < neutral_delay < elapsed
    result, snapshots = _floor_visit(graph)
    assert result.exact_floor == FLOOR
    assert result.exact_crossing_delays == tuple(delays[n] for n in nodes)
    episode = result.episode
    assert episode.nodes == episode.targets == nodes
    assert episode.exact_epi_before == tuple(forms[n] for n in nodes)
    assert episode.exact_rates == tuple(RATES[n] for n in nodes)
    assert (
        episode.start_time == ORIGIN and episode.final_time == graph.graph["_t"] == end
    )
    assert episode.flow_result.events == ()
    assert episode.flow_result.pressure_refresh_callback_invocations == 0
    assert (
        episode.flow_result.all_positive_flow_intervals_binary64_held_pressure_identified
    )

    # One binary64 Euler step; the retained section 18 endpoints are the
    # matched pure-Emission controls at 1/2. No control is dispatched again.
    (interval,) = episode.flow_result.flow_interval_evidence
    assert interval.resolved_substeps == 1
    held = {n: Q(float(forms[n]) + float(RATES[n]) * float(elapsed)) for n in nodes}
    assert episode.exact_epi_after == tuple(held[n] for n in nodes)
    assert held[C] < held[A] <= FLOOR < graph.graph["EPI_LATENT_MAX"]
    hit = floor_delay_a <= HORIZON
    final = {n: Q(_form(graph, n)) for n in nodes}
    history = graph.graph["history"]
    after = recovery._coordinates(graph)
    for n in nodes:
        grammar = read_grammar_state(graph.nodes[n])
        assert grammar.operator_step == steps[n] + 1 + int(hit)
        assert after[n][0] == coords[n][0] and after[n][2] == coords[n][2]
        assert after[n][3] == coords[n][3] + 1
    assert after[C][1] == coords[C][1]

    if not hit:
        assert floor_delay_a > HORIZON and result.source is None
        assert not snapshots and result.decisions == ()
        assert tuple(final[n] for n in (A, C)) == pure_at_horizon
        assert final == held and held[A] < FLOOR
        assert after[A][1] == coords[A][1]
        assert history["since_AL"] == {A: 1, C: 2} and history["since_EN"] == {
            A: 0,
            C: 0,
        }
        assert all(
            read_grammar_state(graph.nodes[n]).history[-2:] == ("EN", "AL")
            for n in nodes
        )
        return

    assert held[A] == FLOOR and result.source == A and nodes == (A, C)
    assert held[C] == Q(3164885929134759, 2**53)
    assert pure_at_horizon[0] > FLOOR and pure_at_horizon[1] < pure_at_horizon[0]
    a, c = result.decisions
    assert (a.node, c.node) == nodes
    assert (a.since_al, a.since_en) == (2, 1) and (c.since_al, c.since_en) == (3, 1)
    assert (
        a.selector_evaluated
        and a.lag_reason is None
        and a.selection.base_candidate == "IL"
    )
    assert a.requested_glyph == a.applied_glyph == "IL"
    assert (
        c.selector_evaluated is False
        and c.selection is None
        and c.lag_reason == "al_lag"
    )
    assert c.requested_glyph == c.applied_glyph == "AL"
    assert all(
        row.status == "applied" and row.grammar_decision.outcome == "accepted"
        for row in (a, c)
    )
    assert history["since_AL"] == {A: 2, C: 0} and history["since_EN"] == {A: 1, C: 1}

    before = (held[A], held[C])
    restored = (held[A], held[C] + BOOST)
    assert snapshots == [
        (A, "dispatch", end, before, 1 / 16),
        (A, "form_history_cleanup", end, before, 1 / 32),
        (C, "dispatch", end, before, 1 / 32),
        (C, "form_history_cleanup", end, restored, 1 / 32),
    ]
    assert after[A][1] == 1 / 32 and (final[A], final[C]) == restored
    assert 0 < held[A] - held[C] < BOOST and final[A] < final[C]
    for n, last in ((A, "IL"), (C, "AL")):
        assert read_grammar_state(graph.nodes[n]).history[-3:] == ("EN", "AL", last)
