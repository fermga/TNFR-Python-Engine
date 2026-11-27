"""One named Coherence intervention before the closed pair's prescribed round."""

import json
import math

import pytest

from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_THETA, ALIAS_VF
from tnfr.errors import TNFRValueError
from tnfr.operators import (
    Coherence,
    Contraction,
    Coupling,
    execute_resonance_with_dissonance_decision,
)
from tnfr.operators.grammar_debt import read_grammar_state
from tnfr.operators.network_stage import (
    TWO_PHASE_JACOBI,
    execute_coupling_stage,
    execute_pointwise_stage,
)

PAIR = renewal.PAIR
Q = 3 / 4
GAIN = (math.pi + 1) / math.pi
MEAN_MULTIPLIER = Q * (2 * GAIN - 1)
WIDTH = (0.5 - MEAN_MULTIPLIER * 0.4) / (MEAN_MULTIPLIER + Q)
HIGH = 127 / 256


def _context(graph, suffix, debt):
    """Check different own words after the extra action at A."""
    window = graph.graph["GLYPH_HYSTERESIS_WINDOW"]
    for node, initial in zip(PAIR, (("IL", "IL"), ("IL",)), strict=True):
        word = initial + suffix
        state = read_grammar_state(graph.nodes[node])
        assert state.history == word[-window:]
        assert (state.operator_step, state.prior_coherence, state.u2_debt) == (
            len(word),
            True,
            debt,
        )
    assert renewal._values(graph, ALIAS_THETA) == (0.0, 0.0)
    assert tuple(graph.edges(data=True)) == (("A", "B", {"weight": 1.0}),)


def _prepare_prefix(form, pressures, votes, sends):
    graph = renewal._prepare((form, form), pressures, capacity=0.5)
    del graph.graph["GLYPH_FACTORS"]["OZ_dnfr_factor"]
    spread = abs(pressures[0] - pressures[1]) / 2
    assert 0.3 <= form < 0.5 and spread <= WIDTH
    assert all(0.3 <= p <= 0.5 for p in pressures)
    entry = (form, sum(pressures) / 2, spread)

    single = execute_pointwise_stage(
        graph,
        Coherence(),
        (PAIR[0],),
        require_exact_operator=True,
        phase_locking_coefficient=0.25,
    )
    assert (single.schedule, single.glyph, single.nodes_processed) == (
        TWO_PHASE_JACOBI,
        "IL",
        1,
    )
    post_il = renewal._values(graph, ALIAS_DNFR)
    assert post_il == (pressures[0] / 2, pressures[1])
    post_mean = sum(post_il) / 2
    recovered_port = 4 * (entry[1] - post_mean)
    recovered = (recovered_port, 2 * entry[1] - recovered_port)
    assert recovered == pressures
    assert renewal._forms(graph) == (form, form)
    assert renewal._values(graph, ALIAS_VF) == (0.5, 0.5)
    assert graph.graph["_t"] == 0
    _context(graph, (), 0)

    result = execute_resonance_with_dissonance_decision(graph, PAIR, request_below=0.4)
    renewal._stage(result.resonance, "RA")
    assert result.decision.targets == PAIR
    assert result.decision.pressures == post_il and result.decision.requests == votes
    renewal._stage(result.decision.stage_result, "OZ")
    _context(graph, ("RA", "OZ"), 1)
    assert renewal._forms(graph) == (form, form)
    assert renewal._values(graph, ALIAS_VF) == (1, 1)

    events = graph.graph["_oz_propagation_events"]
    assert tuple(event["source"] for event in events) == PAIR
    transfers = tuple(tuple(event["affected_nodes"]) for event in events)
    assert transfers == tuple((PAIR[1 - i],) if sends[i] else () for i in range(2))
    port, peer = post_il
    # The peer always transmits on this chart. The port may fall below the cutoff.
    z = (
        GAIN * port + peer / math.pi,
        GAIN * peer + (port / math.pi if sends[0] else 0.0),
    )
    assert renewal._values(graph, ALIAS_DNFR) == renewal._close(z)
    word = renewal.WORD
    renewal._pointwise(graph, Contraction())
    _context(graph, word[:3], 1)
    assert renewal._values(graph, ALIAS_DNFR) == renewal._close(tuple(2 * p for p in z))
    renewal._stage(
        execute_coupling_stage(graph, Coupling(), PAIR, preserve_relations=True), "UM"
    )
    _context(graph, word[:4], 1)
    assert renewal._values(graph, ALIAS_DNFR) == renewal._close(
        tuple(2 * Q * p for p in z)
    )
    renewal._pointwise(graph, Coherence(), phase_locking_coefficient=0.25)
    _context(graph, word[:5], 0)
    expected = tuple(Q * p for p in z)
    stored = renewal._values(graph, ALIAS_DNFR)
    assert stored == renewal._close(expected)
    assert renewal._values(graph, ALIAS_VF) == (0.5, 0.5)
    assert renewal._forms(graph) == (form / 2, form / 2)
    assert graph.graph["_t"] == 0
    return (
        graph,
        expected,
        {
            "entry": entry,
            "post_il": post_il,
            "post_il_mean": post_mean,
            "recovered_pressures": recovered,
            "votes": result.decision.requests,
            "recipients": transfers,
            "stored_after_prefix": stored,
        },
    )


def _complete(graph, form, expected, observed):
    episode = renewal._episode(graph)
    assert episode.nodes == episode.targets == PAIR
    assert episode.exact_epi_before == (form / 2, form / 2)
    assert episode.exact_rates == renewal._close(tuple(p / 2 for p in expected))
    endpoints = tuple((form + p) / 2 for p in expected)
    assert episode.exact_epi_after == renewal._close(endpoints)
    assert renewal._forms(graph) == renewal._close(endpoints)
    assert renewal._values(graph, ALIAS_DNFR) == renewal._close(expected)
    assert (episode.start_time, episode.final_time, graph.graph["_t"]) == (0, 1, 1)
    assert (
        episode.flow_result.all_positive_flow_intervals_binary64_held_pressure_identified
    )
    assert episode.flow_result.pressure_refresh_callback_invocations == 0
    for node in PAIR:
        assert graph.nodes[node]["_structural_lineage"]["activation_count"] == 1
    _context(graph, renewal.WORD, 0)
    stored = renewal._values(graph, ALIAS_DNFR)
    width = abs(stored[1] - stored[0]) / 2
    assert width > WIDTH
    observed.update(
        forms=renewal._forms(graph), half_difference=width, time=graph.graph["_t"]
    )


def test_addressed_port_distinguishes_swapped_pressures(record_property):
    pressures = (204 / 512, 206 / 512)
    rows = []
    for pair, votes in ((pressures, (True, False)), (pressures[::-1], (True, True))):
        graph, expected, observed = _prepare_prefix(3 / 8, pair, votes, (True, True))
        _complete(graph, 3 / 8, expected, observed)
        rows.append(observed)
    assert rows[0]["entry"] == rows[1]["entry"]
    assert sum(rows[0]["post_il"]) > sum(rows[1]["post_il"])
    assert sum(rows[0]["stored_after_prefix"]) > sum(rows[1]["stored_after_prefix"])
    record_property("observations", json.dumps(rows))


def test_addressed_port_selects_transfer_direction(record_property):
    pressures = (80 / 256, 81 / 256)
    rows = []
    for pair, sends in ((pressures, (False, True)), (pressures[::-1], (True, True))):
        graph, expected, observed = _prepare_prefix(3 / 8, pair, (True, True), sends)
        _complete(graph, 3 / 8, expected, observed)
        rows.append(observed)
    assert rows[0]["entry"] == rows[1]["entry"]
    assert sum(rows[0]["stored_after_prefix"]) < sum(rows[1]["stored_after_prefix"])
    record_property("observations", json.dumps(rows))


def test_emission_refusal_keeps_completed_port_and_joint_prefix(record_property):
    first, expected, ceiling = _prepare_prefix(
        HIGH, (HIGH, HIGH), (True, False), (True, True)
    )
    endpoints = tuple((HIGH + p) / 2 for p in expected)
    assert endpoints[0] < 0.5 < endpoints[1]
    before = renewal._checkpoint(first)
    with pytest.raises(TNFRValueError, match="AL requires latent state") as failure:
        renewal._episode(first)
    assert failure.value.context["epi"] == renewal._close(endpoints[1])
    assert failure.value.context["epi_threshold"] == 0.5
    assert renewal._checkpoint(first) == before and first.graph["_t"] == 0
    _context(first, renewal.WORD[:5], 0)
    ceiling.update(refused="AL", rejected_epi=failure.value.context["epi"], time=0)

    second, expected, next_ra = _prepare_prefix(
        3 / 8, (HIGH, HIGH), (True, False), (True, True)
    )
    assert ceiling["stored_after_prefix"] == next_ra["stored_after_prefix"]
    _complete(second, 3 / 8, expected, next_ra)
    before = renewal._checkpoint(second)
    with pytest.raises(
        TNFRValueError, match="RA requires controlled dissonance"
    ) as failure:
        execute_resonance_with_dissonance_decision(second, PAIR, request_below=0.4)
    assert failure.value.context == {
        "dnfr": next_ra["stored_after_prefix"][1],
        "max_dissonance": 0.5,
    }
    assert renewal._checkpoint(second) == before and second.graph["_t"] == 1
    _context(second, renewal.WORD, 0)
    next_ra.update(refused="next RA", rejected_pressure=failure.value.context["dnfr"])
    record_property("refusal", json.dumps([ceiling, next_ra]))
