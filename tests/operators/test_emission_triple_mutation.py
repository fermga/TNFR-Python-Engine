"""Can a held Emission supply the growth consumed by a measured-index Mutation?"""

import math
from copy import deepcopy

import pytest

from tests.operators import test_emission_episode_admission as admission
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_SI, ALIAS_THETA, ALIAS_VF
from tnfr.dynamics._mutation_occurrence import consumed_mutation_intervals
from tnfr.dynamics.selectors import DefaultGlyphSelector, apply_native_operator_batch
from tnfr.metrics.sense_index import compute_Si, get_Si_weights
from tnfr.operators import execute_emission_episode
from tnfr.operators._mutation_gate import validate_mutation_runtime_gate
from tnfr.operators.grammar_debt import (
    read_grammar_state,
    reset_grammar_state_from_history,
)
from tnfr.operators.grammar_dynamics import validate_candidate
from tnfr.operators.preconditions.coherence import validate_coherence_strict
from tnfr.operators.preconditions.mutation import validate_mutation_strict
from tnfr.operators.preconditions.reception import validate_reception_strict
from tnfr.operators.preconditions.resonance import validate_resonance_strict

A, B = admission.NODES
C = "pressure_peer"
NODES = (A, B, C)
START_WORD = ("AL", "IL", "OZ", "IL")
SAMPLES = ((1.0, 1 / 4), (1.5, 11 / 32))
INTERVAL = ("epi_time_history", 1.0, 1.5)


def _triple(with_ac):
    graph = admission._graph()
    graph.add_edge(B, C, weight=1.0)
    if with_ac:
        graph.add_edge(A, C, weight=1.0)
    graph.graph.update(
        _t=1.0,
        glyph_selector=DefaultGlyphSelector(),
        VALIDATE_OPERATOR_PRECONDITIONS=True,
        OZ_NOISE_MODE=False,
        AL_MAX_LAG=2,
        EN_MAX_LAG=3,
    )
    graph.graph["IL_PRECONDITIONS"]["activity_policy"] = "event_domain"
    graph.graph["history"] = {
        "since_AL": dict.fromkeys(NODES, 0),
        "since_EN": {A: 0, B: 0, C: 3},
    }
    for node, form, capacity, pressure, phase in (
        (A, 1 / 4, 1 / 2, 3 / 8, 0.0),
        (B, 11 / 32, 6.0, 0.0, 0.0),
        (C, 11 / 32, 0.0, -3.0, 2 * math.pi / 3),
    ):
        data = graph.nodes[node]
        data.update(
            EPI=form,
            nu_f=capacity,
            delta_nfr=pressure,
            theta=phase,
            epi_kind="form",
            d2EPI=0.0,
            glyph_history=list(START_WORD if node == A else ("AL", "IL")),
        )
        reset_grammar_state_from_history(data)
        assert not data.get("epi_time_history")
    return graph


@pytest.mark.parametrize("with_ac,glyph", [(True, "ZHIR"), (False, "RA")])
def test_incident_edge_changes_action_on_growth_generated_by_emission(with_ac, glyph):
    graph = _triple(with_ac)
    edges = tuple(graph.edges(data="weight"))
    assert set(graph[A]) == ({B, C} if with_ac else {B})
    assert graph.has_edge(B, C) and all(weight == 1.0 for _, _, weight in edges)
    episode = execute_emission_episode(
        graph, (A,), duration=0.5, method="euler", n_jobs=1
    )
    assert episode.nodes == NODES and episode.targets == (A,)
    assert episode.start_time == 1 and episode.final_time == graph.graph["_t"] == 1.5
    assert episode.exact_rates == (3 / 16, 0, 0)
    assert episode.effective_boosts == (3 / 32,)
    assert episode.exact_epi_before == (1 / 4, 11 / 32, 11 / 32)
    assert episode.exact_epi_after == (11 / 32,) * 3
    assert tuple(get_attr(graph.nodes[n], ALIAS_VF) for n in NODES) == (0.5, 6, 0)
    assert tuple(get_attr(graph.nodes[n], ALIAS_DNFR) for n in NODES) == (3 / 8, 0, -3)
    assert tuple(graph.nodes[A]["epi_time_history"]) == SAMPLES
    assert graph.nodes[A]["_structural_lineage"]["activation_count"] == 1
    assert read_grammar_state(graph.nodes[A]).history == (*START_WORD, "AL")
    assert all(consumed_mutation_intervals(graph.nodes[n]) == () for n in NODES)
    gate = validate_mutation_runtime_gate(graph.nodes[A], graph.graph)
    assert gate.threshold.depi_dt == 3 / 16 > gate.threshold.xi == 1 / 8

    # Audit strict object admission separately from the native glyph dispatch.
    strict = deepcopy(graph)
    assert validate_candidate(strict, A, "ZHIR").allowed
    validate_mutation_strict(strict, A)
    if not with_ac:
        assert validate_candidate(strict, A, "RA").allowed
        validate_resonance_strict(strict, A)
    validate_coherence_strict(strict, B, emit_warnings=False)
    validate_reception_strict(strict, C)

    compute_Si(graph, inplace=True, n_jobs=1)
    alpha, beta, gamma = get_Si_weights(graph)
    expected = alpha / 12 + beta * (2 / 3 if with_ac else 1) + gamma * 7 / 8
    sense = get_attr(graph.nodes[A], ALIAS_SI)
    assert sense == pytest.approx(expected, rel=0, abs=2**-50)
    assert 0 <= sense < 0.25 if with_ac else 0.25 < sense < 0.5
    # B sees the same mean direction, and C sees only phase-zero sources.
    assert get_attr(graph.nodes[B], ALIAS_SI) == pytest.approx(
        alpha + beta * 2 / 3 + gamma, rel=0, abs=2**-50
    )
    assert get_attr(graph.nodes[C], ALIAS_SI) == pytest.approx(
        beta / 3, rel=0, abs=2**-50
    )
    trace = []
    apply_native_operator_batch(graph, graph.graph["history"], decision_trace=trace)
    a, b, c = trace
    assert tuple(choice.node for choice in trace) == NODES
    assert a.selector_evaluated and a.lag_reason is None
    assert a.selection.kind == "default" and a.selection.base_candidate == glyph
    assert a.selection.normalized_metrics[:2] == (sense, 1 / 8)
    assert dict(a.selection.thresholds)["dnfr_hi"] == 0.133
    assert b.selector_evaluated and b.selection.base_candidate == "IL"
    assert not c.selector_evaluated and c.lag_reason == "en_lag" and c.since_en == 4
    for choice, expected_glyph in zip(trace, (glyph, "IL", "EN"), strict=True):
        assert choice.requested_glyph == choice.post_gate_glyph == expected_glyph
        assert (
            choice.grammar_decision.allowed
            and choice.grammar_decision.outcome == "accepted"
        )
        assert choice.applied_glyph == expected_glyph and choice.status == "applied"
    assert graph.graph["_t"] == 1.5 and tuple(graph.edges(data="weight")) == edges
    assert read_grammar_state(graph.nodes[A]).history == (*START_WORD, "AL", glyph)
    assert read_grammar_state(graph.nodes[B]).history == ("AL", "IL", "IL")
    assert read_grammar_state(graph.nodes[C]).history == ("AL", "IL", "EN")
    assert tuple(admission._form(graph, n) for n in NODES) == (11 / 32,) * 3
    assert tuple(graph.nodes[A]["epi_time_history"]) == SAMPLES
    assert get_attr(graph.nodes[A], ALIAS_THETA) == (0.25 if with_ac else 0.0)
    assert consumed_mutation_intervals(graph.nodes[A]) == (
        (INTERVAL,) if with_ac else ()
    )
    assert all(consumed_mutation_intervals(graph.nodes[n]) == () for n in (B, C))
    assert a.mutation_interval_committed is with_ac
    if with_ac:
        assert a.mutation_certificate.observed_depi_dt == 3 / 16
        assert (
            a.mutation_interval == INTERVAL
            and a.mutation_interval_previously_consumed is False
        )
    else:
        assert a.mutation_certificate is None and a.mutation_interval is None
