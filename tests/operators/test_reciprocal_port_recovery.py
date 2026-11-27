"""Recovery and first refusal under the ordinary word after a single port IL."""

import json

import pytest

from tests.operators import test_reciprocal_addressed_coherence as addressed
from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_VF
from tnfr.errors import TNFRValueError
from tnfr.operators import (
    Coherence,
    Contraction,
    Coupling,
    execute_resonance_with_dissonance_decision,
)
from tnfr.operators.grammar_debt import read_grammar_state
from tnfr.operators.network_stage import execute_coupling_stage

PAIR = renewal.PAIR
Q = addressed.Q
GROWTH = addressed.MEAN_MULTIPLIER
VOTES = {"E": (True, True), "A": (True, False), "S": (False, False)}


def _in_recovered_domain(forms, pressures):
    return (
        all(0.3 <= x < 0.5 for x in forms)
        and all(0.3 <= p <= 0.5 for p in pressures)
        and abs(pressures[0] - pressures[1]) / 2 <= addressed.WIDTH
    )


def _ordinary_round(graph, word, mark, start, form_mean, pressures, predicted):
    before = len(graph.graph["_oz_propagation_events"])
    result = execute_resonance_with_dissonance_decision(graph, PAIR, request_below=0.4)
    renewal._stage(result.resonance, "RA")
    decision = result.decision
    assert decision.targets == PAIR and decision.pressures == renewal._close(pressures)
    assert decision.requests == VOTES[mark]
    assert renewal._forms(graph) == renewal._close((form_mean,) * 2)
    word += ("RA",)
    transferred = graph.graph["_oz_propagation_events"][before:]
    debt = int(mark != "S")
    if debt:
        renewal._stage(decision.stage_result, "OZ")
        assert [(e["source"], e["affected_nodes"]) for e in transferred] == [
            (PAIR[0], [PAIR[1]]),
            (PAIR[1], [PAIR[0]]),
        ]
        word += ("OZ",)
    else:
        assert decision.stage_result is None and not transferred
    addressed._context(graph, word, debt)

    renewal._pointwise(graph, Contraction())
    word += ("NUL",)
    addressed._context(graph, word, debt)
    renewal._stage(
        execute_coupling_stage(graph, Coupling(), PAIR, preserve_relations=True), "UM"
    )
    word += ("UM",)
    addressed._context(graph, word, debt)
    renewal._pointwise(graph, Coherence(), phase_locking_coefficient=0.25)
    word += ("IL",)
    addressed._context(graph, word, 0)
    assert renewal._values(graph, ALIAS_VF) == (0.5, 0.5)
    assert renewal._values(graph, ALIAS_DNFR) == renewal._close(predicted)
    assert graph.graph["_t"] == start

    episode = renewal._episode(graph)
    rates = tuple(p / 2 for p in predicted)
    endpoints = tuple(form_mean / 2 + r for r in rates)
    assert episode.nodes == episode.targets == PAIR
    assert episode.exact_rates == renewal._close(rates)
    assert episode.exact_epi_before == renewal._close((form_mean / 2,) * 2)
    assert episode.exact_epi_after == renewal._close(endpoints)
    assert episode.flow_result.pressure_refresh_callback_invocations == 0
    assert (
        episode.flow_result.all_positive_flow_intervals_binary64_held_pressure_identified
    )
    assert (episode.start_time, episode.final_time, graph.graph["_t"]) == (
        start,
        start + 1,
        start + 1,
    )
    word += ("AL",)
    addressed._context(graph, word, 0)
    for node in PAIR:
        assert graph.nodes[node]["_structural_lineage"]["activation_count"] == start + 1
    forms = renewal._forms(graph)
    stored = renewal._values(graph, ALIAS_DNFR)
    assert forms == renewal._close(endpoints) and stored == renewal._close(predicted)
    return word, {
        "votes": decision.requests,
        "pressures": stored,
        "forms": forms,
        "half_difference": abs(stored[0] - stored[1]) / 2,
        "in_domain": _in_recovered_domain(forms, stored),
        "own_steps": [read_grammar_state(graph.nodes[n]).operator_step for n in PAIR],
        "time": graph.graph["_t"],
    }


def _continue_after_one_intervention(pressure, marks):
    form = 3 / 8
    graph, expected, initial = addressed._prepare_prefix(
        form, (pressure, pressure), (True, True), (True, True)
    )
    addressed._complete(graph, form, expected, initial)
    assert not _in_recovered_domain(initial["forms"], initial["stored_after_prefix"])
    initial_mean = Q * GROWTH * pressure
    initial_spread = Q * pressure / 4
    pressures = (initial_mean - initial_spread, initial_mean + initial_spread)
    assert initial["stored_after_prefix"] == renewal._close(pressures)
    form_mean = (form + initial_mean) / 2
    word = renewal.WORD
    rows = []
    executions = 0
    for n, mark in enumerate(marks, 1):
        executions += int(mark != "S")
        mean = initial_mean * GROWTH**executions * Q ** (n - executions)
        spread = initial_spread * Q**n
        predicted = (mean - spread, mean + spread)
        word, row = _ordinary_round(
            graph, word, mark, n, form_mean, pressures, predicted
        )
        rows.append(row)
        pressures = predicted
        form_mean = (form_mean + mean) / 2
    return graph, word, rows


def test_admitted_recovery_then_one_confirming_round(record_property):
    _, _, rows = _continue_after_one_intervention(85 / 256, "EASESEASESE")
    assert [row["in_domain"] for row in rows] == [False] * 9 + [True, True]
    assert rows[8]["half_difference"] > addressed.WIDTH
    assert rows[9]["half_difference"] < addressed.WIDTH
    record_property("recovery", json.dumps(rows))


def test_first_refusal_after_transient_contrast_decay(record_property):
    graph, word, rows = _continue_after_one_intervention(84 / 256, "EASEA")
    assert not any(row["in_domain"] for row in rows)
    assert rows[-1]["pressures"][0] < 0.5 < rows[-1]["pressures"][1]
    checkpoint = renewal._checkpoint(graph)
    with pytest.raises(
        TNFRValueError, match="RA requires controlled dissonance"
    ) as exc:
        execute_resonance_with_dissonance_decision(graph, PAIR, request_below=0.4)
    assert exc.value.context == {
        "dnfr": rows[-1]["pressures"][1],
        "max_dissonance": 0.5,
    }
    assert renewal._checkpoint(graph) == checkpoint and graph.graph["_t"] == 6
    addressed._context(graph, word, 0)
    record_property(
        "refusal", json.dumps({"completed": rows, "refused_RA": exc.value.context})
    )
