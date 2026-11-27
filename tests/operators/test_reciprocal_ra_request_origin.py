"""Native requests after held AL and independent staged witnesses of RA admission."""

import json

from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tnfr.alias import set_vf
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_SI, ALIAS_THETA, ALIAS_VF
from tnfr.dynamics.selectors import ParametricGlyphSelector
from tnfr.metrics.sense_index import compute_Si, get_Si_weights
from tnfr.operators import (
    Coherence,
    Contraction,
    Coupling,
    Resonance,
    execute_resonance_with_dissonance_decision,
)
from tnfr.operators.grammar_debt import read_grammar_state
from tnfr.operators.native_emission_window import execute_native_emission_window
from tnfr.operators.network_stage import (
    TWO_PHASE_JACOBI,
    execute_coupling_stage,
    execute_neighbor_stage,
    execute_pointwise_stage,
)

PAIR = renewal.PAIR


def _off_chart(extra_coherence):
    graph = renewal._prepare((3 / 16,) * 2, (1 / 32, 1 / 8), capacity=0.5)
    # The asymmetric capacity is a supplied boundary condition in both arms.
    set_vf(graph, PAIR[1], 2.0)
    if extra_coherence:
        stage = execute_pointwise_stage(
            graph,
            Coherence(),
            (PAIR[0],),
            require_exact_operator=True,
            phase_locking_coefficient=0.25,
        )
        assert (stage.schedule, stage.glyph, stage.nodes_processed) == (
            TWO_PHASE_JACOBI,
            "IL",
            1,
        )
    assert renewal._values(graph, ALIAS_DNFR) == (
        1 / 64 if extra_coherence else 1 / 32,
        1 / 8,
    )
    return graph


def _on_chart():
    graph = renewal._prepare((3 / 8,) * 2, (13 / 32,) * 2, capacity=0.5)
    del graph.graph["GLYPH_FACTORS"]["OZ_dnfr_factor"]
    prefix = execute_resonance_with_dissonance_decision(graph, PAIR, request_below=0.4)
    renewal._stage(prefix.resonance, "RA")
    assert prefix.decision.targets == PAIR
    assert prefix.decision.requests == (False, False)
    assert prefix.decision.stage_result is None
    renewal._pointwise(graph, Contraction())
    renewal._stage(
        execute_coupling_stage(graph, Coupling(), PAIR, preserve_relations=True), "UM"
    )
    renewal._pointwise(graph, Coherence(), phase_locking_coefficient=0.25)
    renewal._context(graph, ("IL", "RA", "NUL", "UM", "IL"), 0)
    assert renewal._values(graph, ALIAS_DNFR) == (39 / 128,) * 2
    assert renewal._values(graph, ALIAS_VF) == (0.5,) * 2
    return graph


def _boundary(graph):
    # Supplementary ZHIR uses its usual growth assessment on both nodes.
    graph.graph.update(
        glyph_selector=ParametricGlyphSelector(),
        history={},
        NATIVE_ZHIR_OCCURRENCE_POLICY="consume_timestamped_interval",
        NATIVE_ZHIR_ABSTENTION_POLICY="skip",
        ZHIR_THRESHOLD_XI=1.0,
        NAV_RANDOM=False,
        NAV_STRICT=False,
    )
    graph.graph["GLYPH_FACTORS"].update(NAV_eta=0.5, NAV_jitter=0.0)
    compute_Si(graph, inplace=True, n_jobs=1)
    capacities = renewal._values(graph, ALIAS_VF)
    pressures = renewal._values(graph, ALIAS_DNFR)
    ratios = tuple(p / max(pressures) for p in pressures)
    senses = renewal._values(graph, ALIAS_SI)
    alpha, beta, gamma = get_Si_weights(graph)
    assert senses == renewal._close(
        tuple(
            alpha * c / max(capacities) + beta + gamma * (1 - ratio)
            for c, ratio in zip(capacities, ratios, strict=True)
        )
    )
    assert renewal._values(graph, ALIAS_THETA) == (0.0, 0.0)
    assert tuple(graph.edges(data=True)) == (("A", "B", {"weight": 1.0}),)
    assert renewal._forms(graph) == (3 / 16, 3 / 16)
    return capacities, pressures, ratios, senses


def _compare(witness, graph, glyphs):
    boundary = _boundary(graph)
    assert _boundary(witness) == boundary
    capacities, pressures, ratios, senses = boundary
    original = tuple(read_grammar_state(graph.nodes[node]) for node in PAIR)
    assert original == tuple(read_grammar_state(witness.nodes[node]) for node in PAIR)
    rates = tuple(c * p for c, p in zip(capacities, pressures, strict=True))
    endpoints = tuple(3 / 16 + rate for rate in rates)

    mirror_episode = renewal._episode(witness)
    assert renewal._forms(witness) == endpoints
    assert renewal._values(witness, ALIAS_VF) == capacities
    assert renewal._values(witness, ALIAS_DNFR) == pressures
    assert renewal._values(witness, ALIAS_THETA) == (0.0, 0.0)
    assert renewal._values(witness, ALIAS_SI) == senses
    staged = execute_neighbor_stage(
        witness,
        Resonance(),
        PAIR,
        require_exact_operator=True,
        validate_preconditions=True,
    )
    renewal._stage(staged, "RA")
    assert renewal._forms(witness) == (sum(endpoints) / 2,) * 2

    result = execute_native_emission_window(
        graph,
        PAIR,
        duration=1,
        method="euler",
        n_jobs=1,
        selector_acceleration_source="emission_interior",
    )
    source = result.source_result
    for episode in (mirror_episode, source.episode_result):
        assert episode.nodes == episode.targets == PAIR
        assert (episode.start_time, episode.final_time) == (0, 1)
        assert episode.exact_epi_before == (3 / 16, 3 / 16)
        assert episode.exact_rates == rates and episode.exact_epi_after == endpoints
        assert episode.flow_result.pressure_refresh_callback_invocations == 0
        assert (
            episode.flow_result.all_positive_flow_intervals_binary64_held_pressure_identified
        )
    observation = source.selector_observation
    assert observation.exact_held_rates == rates
    assert observation.exact_interior_accelerations == (0, 0)
    assert source.native_batch.completed and source.native_batch.available
    assert source.native_batch.initial.exact_epi == endpoints
    assert source.native_batch.clock_preserved
    assert result.candidates == PAIR and result.selected_targets == ()
    assert not result.executed
    rows = source.native_decisions
    assert tuple(row.node for row in rows) == PAIR
    assert tuple(row.requested_glyph for row in rows) == glyphs
    assert tuple(row.applied_glyph for row in rows) == glyphs
    assert tuple(
        (d.node, d.glyph, d.returned) for d in source.native_batch.dispatches
    ) == (
        (PAIR[0], glyphs[0], True),
        (PAIR[1], glyphs[1], True),
    )
    for i, row in enumerate(rows):
        assert row.selector_evaluated and row.lag_reason is None
        selection = row.selection
        assert selection.kind == "parametric" and selection.hysteresis_candidate is None
        assert selection.normalized_metrics == (senses[i], ratios[i], 0.0)
        assert selection.acceleration_source == "emission_interior"
        assert selection.acceleration_window == (0, 1)
        assert selection.base_candidate == selection.override_candidate == glyphs[i]
        assert selection.soft_filter_candidate == glyphs[i]
        for subject, glyph in ((witness, "RA"), (graph, glyphs[i])):
            state = read_grammar_state(subject.nodes[row.node])
            assert state.history[-2:] == ("AL", glyph)
            assert state.operator_step == original[i].operator_step + 2
            assert state.prior_coherence and state.u2_debt == 0
    return {
        "capacity": capacities,
        "pressure": pressures,
        "normalized_pressure": ratios,
        "sense_index": senses,
        "entry_histories": [state.history for state in original],
        "held_rates": rates,
        "al_endpoint": endpoints,
        "eligible_staged": staged.nodes_processed,
        "staged_final_forms": renewal._forms(witness),
        "requested": [row.requested_glyph for row in rows],
        "applied": [row.applied_glyph for row in rows],
        "selector_scores": [row.selection.score for row in rows],
        "native_final_forms": renewal._forms(graph),
    }


def test_retained_pressure_changes_native_request_at_an_eligible_pair(record_property):
    comparisons = []
    for extra_coherence, glyph in ((False, "NAV"), (True, "RA")):
        row = _compare(
            _off_chart(extra_coherence), _off_chart(extra_coherence), (glyph, "IL")
        )
        assert 0.25 < row["sense_index"][0] < 0.5
        assert row["sense_index"][1] >= 0.5
        comparisons.append(row)
    assert (
        comparisons[1]["normalized_pressure"][0]
        < 0.133
        < comparisons[0]["normalized_pressure"][0]
    )
    assert comparisons[0]["native_final_forms"] == comparisons[0]["al_endpoint"]
    positive = comparisons[1]
    assert positive["native_final_forms"] == (
        positive["staged_final_forms"][0],
        positive["al_endpoint"][1],
    )
    assert positive["native_final_forms"] != positive["staged_final_forms"]
    record_property("pressure_contrast", json.dumps(comparisons))


def test_reciprocal_operating_domain_is_eligible_without_native_resonance(
    record_property,
):
    row = _compare(_on_chart(), _on_chart(), ("IL", "IL"))
    assert row["al_endpoint"] == (87 / 256,) * 2
    assert all(0.3 <= value < 0.5 for value in row["al_endpoint"])
    assert all(0.3 <= value <= 0.5 for value in row["pressure"])
    assert row["pressure"][0] == row["pressure"][1]
    assert all(si >= 0.5 for si in row["sense_index"])
    record_property("operating_domain", json.dumps(row))
