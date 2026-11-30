"""Peer pressure at a free visit after Emission and the return through Reception."""

from copy import deepcopy

import pytest

from tests.operators import test_emission_episode_admission as admission
from tests.operators.test_native_waiting_emission import _pair
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_THETA, ALIAS_VF
from tnfr.dynamics._mutation_occurrence import (
    admit_native_mutation_occurrence,
    consumed_mutation_intervals,
    native_mutation_occurrence_policy,
)
from tnfr.dynamics.selectors import apply_native_operator_batch
from tnfr.metrics.sense_index import compute_Si, get_Si_weights
from tnfr.operators import (
    ReceptionCompatibilityPolicy,
    execute_eligible_reception_stage,
    execute_native_waiting_emission,
)
from tnfr.operators._mutation_gate import validate_mutation_runtime_gate
from tnfr.operators.factor_contracts import GlyphFactorValidationError
from tnfr.operators.grammar_debt import (
    read_grammar_state,
    reset_grammar_state_from_history,
)
from tnfr.operators.grammar_dynamics import validate_candidate
from tnfr.operators.preconditions.coherence import validate_coherence_strict
from tnfr.operators.preconditions.dissonance import validate_dissonance_strict
from tnfr.operators.preconditions.mutation import validate_mutation_strict
from tnfr.operators.preconditions.reception import validate_reception_strict


@pytest.fixture(scope="module")
def prepared_pair():
    graph, emitter, peer = _pair("EN")
    graph.graph.update(VALIDATE_OPERATOR_PRECONDITIONS=True, OZ_NOISE_MODE=False)
    graph.graph["IL_PRECONDITIONS"]["activity_policy"] = "event_domain"
    graph.nodes[peer].update(nu_f=0.0, Si=1.0)
    graph.nodes[emitter].update(Si=0.0, glyph_history=["AL", "IL", "OZ", "IL"])
    reset_grammar_state_from_history(graph.nodes[emitter])
    graph.graph["history"]["since_EN"][emitter] = 0
    return graph, emitter, peer


@pytest.mark.parametrize(
    "peer_pressure,normalized_pressure,glyph",
    [(-1.0, 0.25, "OZ"), (-2.0, 0.125, "ZHIR")],
)
def test_stationary_peer_pressure_changes_the_free_terminal_choice(
    prepared_pair, peer_pressure, normalized_pressure, glyph
):
    original, emitter, peer = prepared_pair
    graph = deepcopy(original)
    graph.nodes[peer]["delta_nfr"] = peer_pressure
    _check_held_emission(graph, emitter, peer, "EN", 0.1875, peer_pressure)
    _check_free_visit(
        graph, emitter, peer, normalized_pressure, glyph, peer_pressure / 2
    )


def _equal_form_pair(prepared_pair, initial_en, retention):
    original, emitter, peer = prepared_pair
    graph = deepcopy(original)
    graph.nodes[peer].update(EPI=0.25, delta_nfr=-2.0)
    graph.graph["GLYPH_FACTORS"]["IL_dnfr_factor"] = retention
    graph.graph["history"]["since_EN"][peer] = initial_en
    assert admission._form(graph, emitter) == admission._form(graph, peer) == 0.25
    assert get_attr(graph.nodes[peer], ALIAS_DNFR) == -2.0
    return graph, emitter, peer


@pytest.mark.parametrize(
    "initial_en,peer_glyph,prepared_pressure,normalized_pressure,glyph,final_peer_pressure",
    [
        pytest.param(0, "IL", -1.0, 0.25, "OZ", -0.5, id="coherence-prefix"),
        pytest.param(3, "EN", -2.0, 0.125, "ZHIR", -1.0, id="reception-prefix"),
    ],
)
def test_preceding_peer_action_generates_the_pressure_for_the_free_visit(
    prepared_pair,
    initial_en,
    peer_glyph,
    prepared_pressure,
    normalized_pressure,
    glyph,
    final_peer_pressure,
):
    graph, emitter, peer = _equal_form_pair(prepared_pair, initial_en, retention=0.5)
    _check_held_emission(graph, emitter, peer, peer_glyph, 0.25, prepared_pressure)
    _check_free_visit(
        graph, emitter, peer, normalized_pressure, glyph, final_peer_pressure
    )


@pytest.mark.parametrize(
    "initial_en,peer_glyph,peer_pressure,ratio",
    [(0, "IL", -1.0, 0.25), (3, "EN", -2.0, 0.125)],
)
def test_measured_emitter_sense_selects_coherence_at_both_pressure_ratios(
    prepared_pair, initial_en, peer_glyph, peer_pressure, ratio, record_property
):
    graph, emitter, peer = _equal_form_pair(prepared_pair, initial_en, retention=0.5)
    _check_held_emission(graph, emitter, peer, peer_glyph, 0.25, peer_pressure)
    a, b = graph.nodes[emitter], graph.nodes[peer]
    strict = deepcopy(graph)
    readings = compute_Si(graph, inplace=False, n_jobs=1)
    assert (a["Si"], b["Si"]) == (0, 1)
    _, _, gamma = get_Si_weights(graph)
    measured = readings[emitter]
    assert measured == pytest.approx(1 - gamma * ratio, rel=0, abs=2**-51)
    assert measured >= 0.75
    a["Si"] = measured
    record_property("emitter_sense_index", measured)

    strict.nodes[emitter]["Si"] = measured
    validate_coherence_strict(strict, emitter, emit_warnings=False)
    decisions = []
    apply_native_operator_batch(graph, graph.graph["history"], decision_trace=decisions)
    b_choice, a_choice = decisions
    assert b_choice.selection.normalized_metrics == (1.0, 1.0, 0.0)
    assert a_choice.selection.normalized_metrics == (measured, ratio, 1.0)
    assert dict(a_choice.selection.thresholds)["si_hi"] == 0.5
    for choice, node in ((b_choice, peer), (a_choice, emitter)):
        assert choice.node == node and choice.selector_evaluated
        assert choice.lag_reason is None and choice.selection.kind == "default"
        assert choice.selection.base_candidate == choice.requested_glyph == "IL"
        assert choice.grammar_decision.allowed
        assert choice.applied_glyph == "IL" and choice.status == "applied"
    assert read_grammar_state(b).history == ("AL", "IL", peer_glyph, "IL")
    assert read_grammar_state(a).history == ("AL", "IL", "OZ", "IL", "AL", "IL")
    assert (get_attr(b, ALIAS_DNFR), get_attr(a, ALIAS_DNFR)) == (
        peer_pressure / 2,
        0.125,
    )
    assert get_attr(a, ALIAS_THETA) == get_attr(b, ALIAS_THETA) == 0
    assert (admission._form(graph, peer), admission._form(graph, emitter)) == (
        0.25,
        0.375,
    )
    assert graph.graph["_t"] == 1.5
    assert tuple(a["epi_time_history"]) == ((1.0, 0.25), (1.5, 0.375))
    assert not a_choice.mutation_interval_committed
    assert consumed_mutation_intervals(a) == ()


@pytest.fixture(scope="module")
def half_retention_endpoints(prepared_pair):
    endpoints = {}
    for initial_en, glyph in ((0, "OZ"), (3, "ZHIR")):
        graph, emitter, peer = _equal_form_pair(
            prepared_pair, initial_en, retention=0.5
        )
        execute_native_waiting_emission(graph, method="euler", n_jobs=1)
        apply_native_operator_batch(graph, graph.graph["history"])
        assert read_grammar_state(graph.nodes[emitter]).history[-1] == glyph
        endpoints[glyph] = graph, emitter, peer
    return endpoints


@pytest.mark.parametrize(
    "glyph,phase_tolerance,expected_en",
    [("OZ", 1 / 8, True), ("ZHIR", 1 / 8, False), ("ZHIR", 1 / 2, True)],
)
def test_emitter_phase_gates_an_offered_return_reception(
    half_retention_endpoints, glyph, phase_tolerance, expected_en
):
    endpoint, emitter, peer = half_retention_endpoints[glyph]
    # In particular, both ZHIR policies start from copies of the same endpoint.
    strict = deepcopy(endpoint)
    assert validate_candidate(strict, peer, "EN").allowed
    validate_reception_strict(strict, peer)
    b_word = read_grammar_state(endpoint.nodes[peer]).history
    graph = deepcopy(endpoint)
    result = execute_eligible_reception_stage(
        graph,
        peer,
        ReceptionCompatibilityPolicy(phase_tolerance, max_relative_capacity_gap=1.0),
        execution_kwargs={"validate_preconditions": True},
    )
    decision = result.compatibility
    assert decision.node == peer and decision.candidates == (emitter,)
    assert decision.target_phase == decision.target_capacity == 0
    assert decision.candidate_capacities == (1,)
    assert decision.candidate_phases == ((0 if glyph == "OZ" else 0.25),)
    assert decision.selected_sources == ((emitter,) if expected_en else ())
    assert decision.eligible is expected_en and result.executed is expected_en
    assert graph.graph["_t"] == endpoint.graph["_t"] == 1.5
    for wait in ("since_AL", "since_EN"):
        assert graph.graph["history"][wait] == endpoint.graph["history"][wait]
    assert graph.nodes[emitter] == endpoint.nodes[emitter]
    assert admission._form(graph, emitter) == 3 / 8
    if not expected_en:
        assert decision.abstention_reason == "no_compatible_sources"
        assert result.stage_result is None
        assert admission._state(graph) == admission._state(endpoint)
        assert admission._form(graph, peer) == 1 / 4
        return
    stage = result.stage_result
    assert stage.glyph == "EN" and stage.nodes_processed == 1
    (observation,) = stage.reception_observations
    assert observation.node == peer and observation.source_nodes == (emitter,)
    assert observation.source_selection_origin == "compatibility_policy"
    # Activity telemetry uses its own EPI cut of 1/2. The EN read still used A.
    assert observation.source_tracking_enabled and observation.reception_sources == ()
    assert observation.neighbor_epi_values == (3 / 8,)
    assert observation.target_epi_before == 1 / 4
    assert observation.target_epi_after == admission._form(graph, peer) == 5 / 16
    assert read_grammar_state(graph.nodes[peer]).history == (*b_word, "EN")


@pytest.mark.parametrize("initial_en", [0, 3], ids=["at-initial-il", "after-en-and-al"])
def test_unit_retention_rejects_at_the_first_actual_coherence(
    prepared_pair, initial_en
):
    graph, emitter, peer = _equal_form_pair(prepared_pair, initial_en, retention=1.0)
    if initial_en == 3:
        _check_held_emission(graph, emitter, peer, "EN", 0.25, -2.0)
    # With a due EN, the first B action and A's held AL are already committed.
    # Otherwise the very first visit will fail on B, before a held AL opens.
    memory = graph.graph["history"]
    next_al = {n: memory["since_AL"][n] + 1 for n in graph}
    next_en = {n: memory["since_EN"][n] + 1 for n in graph}
    words = {n: read_grammar_state(graph.nodes[n]) for n in graph}
    samples = tuple(graph.nodes[emitter]["epi_time_history"])
    lineage = deepcopy(graph.nodes[emitter].get("_structural_lineage"))
    with pytest.raises(
        GlyphFactorValidationError, match=r"IL_dnfr_factor must lie in \[0\.0, 1\.0\)"
    ):
        if initial_en == 3:
            apply_native_operator_batch(graph, memory)
        else:
            execute_native_waiting_emission(graph, method="euler", n_jobs=1)
    assert memory["since_AL"] == next_al and memory["since_EN"] == next_en
    assert {n: read_grammar_state(graph.nodes[n]) for n in graph} == words
    assert graph.graph["_t"] == (1.5 if initial_en == 3 else 1.0)
    assert admission._form(graph, peer) == 0.25
    assert admission._form(graph, emitter) == (0.375 if initial_en == 3 else 0.25)
    assert get_attr(graph.nodes[peer], ALIAS_DNFR) == -2.0
    assert get_attr(graph.nodes[emitter], ALIAS_DNFR) == 0.25
    assert get_attr(graph.nodes[emitter], ALIAS_THETA) == 0
    assert tuple(graph.nodes[emitter]["epi_time_history"]) == samples
    assert graph.nodes[emitter].get("_structural_lineage") == lineage
    assert all(consumed_mutation_intervals(graph.nodes[n]) == () for n in graph)


def _check_held_emission(graph, emitter, peer, peer_glyph, peer_epi, peer_pressure):
    # The public Emission entry returns the held episode. The peer's returned
    # prefix can be checked from its word, waiting counts and post-action row.
    strict = deepcopy(graph)
    assert validate_candidate(strict, peer, peer_glyph).allowed
    if peer_glyph == "EN":
        validate_reception_strict(strict, peer)
    else:
        validate_coherence_strict(strict, peer, emit_warnings=False)
    episode = execute_native_waiting_emission(graph, method="euler", n_jobs=1)

    # Every branch reaches the same emitter state before the free visit.
    assert episode.nodes == (peer, emitter) and episode.targets == (emitter,)
    assert episode.start_time == 1.0 and episode.final_time == graph.graph["_t"] == 1.5
    assert episode.exact_rates == (0, 0.25)
    assert episode.exact_epi_before == (peer_epi, 0.25)
    assert episode.exact_epi_after == (peer_epi, 0.375)
    b, a = graph.nodes[peer], graph.nodes[emitter]
    assert (get_attr(b, ALIAS_VF), get_attr(a, ALIAS_VF)) == (0, 1)
    assert (get_attr(b, ALIAS_DNFR), get_attr(a, ALIAS_DNFR)) == (peer_pressure, 0.25)
    assert (get_attr(b, ALIAS_THETA), get_attr(a, ALIAS_THETA)) == (0, 0)
    a_grammar = read_grammar_state(a)
    assert a_grammar.prior_coherence and a_grammar.u2_debt == 0
    assert a_grammar.operator_step == 5
    b_word, a_word = read_grammar_state(b).history, a_grammar.history
    assert b_word == ("AL", "IL", peer_glyph) and a_word == (
        "AL",
        "IL",
        "OZ",
        "IL",
        "AL",
    )
    memory = graph.graph["history"]
    assert memory["since_AL"] == {peer: 1, emitter: 0}
    assert memory["since_EN"] == {peer: 0 if peer_glyph == "EN" else 1, emitter: 1}
    samples = ((1.0, 0.25), (1.5, 0.375))
    assert tuple(a["epi_time_history"]) == samples
    assert consumed_mutation_intervals(a) == consumed_mutation_intervals(b) == ()
    gate = validate_mutation_runtime_gate(a, graph.graph)
    assert gate.threshold.depi_dt == 0.25 > gate.threshold.xi == 0.125
    assert a["_structural_lineage"]["activation_count"] == 1
    assert "_structural_lineage" not in b

    # Strict object checks may write diagnostic context. Keep these checks
    # separate from the real selection, which uses native direct dispatch.
    strict = deepcopy(graph)
    for candidate in ("OZ", "ZHIR"):
        assert validate_candidate(strict, emitter, candidate).allowed
    validate_dissonance_strict(strict, emitter)
    validate_mutation_strict(strict, emitter)
    validate_coherence_strict(strict, peer, emit_warnings=False)
    strict.graph["IL_PRECONDITIONS"].pop("activity_policy")
    with pytest.raises(ValueError, match="Capacity is outside"):
        validate_coherence_strict(strict, peer, emit_warnings=False)


def _check_free_visit(
    graph, emitter, peer, normalized_pressure, glyph, final_peer_pressure
):
    b, a = graph.nodes[peer], graph.nodes[emitter]
    b_word, a_word = read_grammar_state(b).history, read_grammar_state(a).history
    peer_epi = admission._form(graph, peer)
    samples = tuple(a["epi_time_history"])
    interval = ("epi_time_history", 1.0, 1.5)
    memory = graph.graph["history"]
    next_peer_en = memory["since_EN"][peer] + 1
    decisions = []
    apply_native_operator_batch(graph, memory, decision_trace=decisions)
    peer_decision, emitter_decision = decisions
    for decision, node, expected in (
        (peer_decision, peer, "IL"),
        (emitter_decision, emitter, glyph),
    ):
        assert decision.node == node
        assert decision.selector_evaluated is True and decision.lag_reason is None
        assert decision.selection.kind == "default"
        assert decision.selection.base_candidate == decision.requested_glyph == expected
        assert (
            decision.grammar_decision.allowed
            and decision.grammar_decision.outcome == "accepted"
        )
        assert decision.applied_glyph == expected and decision.status == "applied"
    assert peer_decision.selection.normalized_metrics == (1.0, 1.0, 0.0)
    assert emitter_decision.selection.normalized_metrics == (
        0.0,
        normalized_pressure,
        1.0,
    )
    assert dict(emitter_decision.selection.thresholds)["dnfr_hi"] == 0.133
    assert (peer_decision.since_al, peer_decision.since_en) == (2, next_peer_en)
    assert (emitter_decision.since_al, emitter_decision.since_en) == (1, 2)
    assert memory["since_AL"] == {peer: 2, emitter: 1}
    assert memory["since_EN"] == {peer: next_peer_en, emitter: 2}
    assert read_grammar_state(b).history == (*b_word, "IL")
    assert read_grammar_state(a).history == (*a_word, glyph)
    assert (admission._form(graph, peer), admission._form(graph, emitter)) == (
        peer_epi,
        0.375,
    )
    assert (get_attr(b, ALIAS_VF), get_attr(a, ALIAS_VF)) == (0, 1)
    assert (get_attr(b, ALIAS_DNFR), get_attr(a, ALIAS_DNFR)) == (
        final_peer_pressure,
        0.5 if glyph == "OZ" else 0.25,
    )
    assert (get_attr(b, ALIAS_THETA), get_attr(a, ALIAS_THETA)) == (
        0,
        0 if glyph == "OZ" else 0.25,
    )
    assert (
        graph.graph["_t"] == 1.5 and a["_structural_lineage"]["activation_count"] == 1
    )
    assert tuple(a["epi_time_history"]) == samples
    assert consumed_mutation_intervals(b) == ()
    if glyph == "ZHIR":
        assert emitter_decision.mutation_certificate.observed_depi_dt == 0.25
        assert emitter_decision.mutation_interval == interval
        assert emitter_decision.mutation_interval_previously_consumed is False
        assert emitter_decision.mutation_interval_committed
        assert consumed_mutation_intervals(a) == (interval,)
    else:
        assert emitter_decision.mutation_certificate is None
        assert not emitter_decision.mutation_interval_committed
        assert consumed_mutation_intervals(a) == ()
    # Same fresh two-sample evidence in both graphs; consumption belongs to
    # the member that actually dispatched Mutation. This read offers no visit.
    after = validate_mutation_runtime_gate(a, graph.graph)
    assert after.threshold.depi_dt == 0.25
    occurrence = admit_native_mutation_occurrence(
        a, after.threshold.certificate, native_mutation_occurrence_policy(graph.graph)
    )
    assert occurrence.interval == interval
    assert occurrence.previously_consumed is (glyph == "ZHIR")
    assert occurrence.reason == (
        "mutation_interval_already_consumed" if glyph == "ZHIR" else None
    )
