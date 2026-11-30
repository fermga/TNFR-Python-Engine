"""Does receiving the reset allow a granted joint AL to return a signal to C?"""

import json
import math
from fractions import Fraction

import pytest

from tests.operators.test_dissonance_arrival_growth import GAIN
from tests.operators.test_dissonance_arrival_opportunity import _primitives
from tests.operators.test_emission_dissonance_floor import AL_WORDS, FLOOR, _words
from tests.operators.test_emission_triple_mutation import NODES, A, B, C
from tests.operators.test_post_resonance_selector_reset import CAPACITY, POST_WORDS
from tests.operators.test_triangle_reset_emission import (
    A_AT_HIT,
    _checkpoint,
    _prepared_triangle,
)
from tnfr.dynamics.propagation import resolve_dissonance_propagation_policy
from tnfr.operators import (
    ReceptionCompatibilityPolicy,
    dissonance_selection,
    execute_competing_emission_with_resonance,
    execute_emission_to_dissonance_floor,
)
from tnfr.operators.grammar_debt import read_grammar_state


@pytest.mark.parametrize(
    ("deliver", "expected_delay", "expected_c_endpoint"),
    [
        (True, Fraction(212782943470959, 562949953421312), 0.19420428116025998),
        (False, Fraction(7, 16), 0.19517131007905592),
    ],
    ids=("addressed-EN", "withheld-EN"),
)
def test_second_held_episode_cannot_return_an_oz_contribution(
    deliver, expected_delay, expected_c_endpoint, monkeypatch, record_property
):
    graph = _prepared_triangle(1 / 8)
    graph.nodes[A]["delta_nfr"] = 1 / 8
    graph.nodes[C]["delta_nfr"] = 1 / 64
    edges = tuple(graph.edges(data="weight"))
    assert tuple(graph) == NODES and len(edges) == 3
    assert all(weight == 1 for _, _, weight in edges)
    calls = []
    select = dissonance_selection._measured_default_proposal

    def trace(graph, node):
        proposal = select(graph, node)
        calls.append((node, proposal, Fraction(graph.graph["_t"]), _words(graph)))
        return proposal

    monkeypatch.setattr(dissonance_selection, "_measured_default_proposal", trace)
    horizon = Fraction(3, 4)
    policy = ReceptionCompatibilityPolicy(math.pi, 3 / 4) if deliver else None
    start = execute_competing_emission_with_resonance(
        graph, A, C, horizon=horizon, reset_reception_policy=policy
    )
    ra_clock = Fraction(5, 4)
    c_reset = Fraction(0.18806337926810784)
    assert start.crossing.source == C and start.continuation is None
    assert start.crossing.episode.exact_epi_after == (A_AT_HIT, 1 / 8, FLOOR)
    assert start.resonance.glyph == "RA" and start.resonance.nodes_processed == 1
    assert calls == [(C, "RA", ra_clock, AL_WORDS)]
    a_form = A_AT_HIT
    prior = POST_WORDS
    if deliver:
        assert start.reception.executed and start.reception.compatibility.node == A
        (read,) = start.reception.stage_result.reception_observations
        a_form = Fraction(0.17637634769110283)
        assert read.source_nodes == (C,) and read.neighbor_epi_values == (c_reset,)
        assert (read.target_epi_before, read.target_epi_after) == (A_AT_HIT, a_form)
        prior = ((*POST_WORDS[0], "EN"), *POST_WORDS[1:])
    else:
        assert start.reception is None
    cut = _primitives(graph)
    assert cut == (
        (a_form, 0.5, 2 * math.pi / 3, 1 / 8),
        (1 / 8, 6.0, 0.0, 0.0),
        (c_reset, CAPACITY, 0.0, 1 / 64),
    )
    assert _words(graph) == prior and graph.graph["_t"] == ra_clock

    rate_c = Fraction(CAPACITY) / 64
    delay_a = (FLOOR - a_form) * 16
    delay_c = (FLOOR - c_reset) / rate_c
    remaining = 1 + horizon - ra_clock
    assert delay_a == expected_delay < remaining == Fraction(1, 2)
    assert delay_c == Fraction(860124170883400, 1170698040742801) > remaining
    assert c_reset + rate_c * delay_a < FLOOR
    assert float(c_reset) + float(rate_c) * float(delay_a) == expected_c_endpoint
    assert expected_c_endpoint < FLOOR

    # This second opportunity is granted to both owners in both histories.
    result = execute_emission_to_dissonance_floor(graph, A, C, horizon=remaining)
    episode = result.episode
    end = ra_clock + delay_a
    assert result.exact_crossing_delay == delay_a and result.exact_floor == FLOOR
    assert (episode.start_time, episode.final_time, graph.graph["_t"]) == (
        ra_clock,
        end,
        end,
    )
    assert episode.nodes == NODES and episode.targets == (A, C)
    assert episode.exact_rates == (Fraction(1, 16), 0, rate_c)
    assert episode.exact_epi_before == (a_form, 1 / 8, c_reset)
    assert episode.exact_epi_after == (FLOOR, 1 / 8, expected_c_endpoint)
    assert episode.flow_result.pressure_refresh_callback_invocations == 0
    assert episode.flow_result.events == ()

    decision = result.decision
    assert decision.source_proposal == decision.source_stage.glyph == "OZ"
    assert decision.source_stage.nodes_processed == 1
    assert decision.source_stage.dissonance_contributions == ()
    assert (
        decision.arrival
        is decision.receiver_proposal
        is decision.receiver_applied
        is None
    )
    assert not any(graph.nodes[n].get("_oz_propagation") for n in NODES)
    window = graph.graph["GLYPH_HYSTERESIS_WINDOW"]
    at_hit = ((*prior[0], "AL")[-window:], prior[1], (*prior[2], "AL")[-window:])
    assert calls == [(C, "RA", ra_clock, AL_WORDS), (A, "OZ", end, at_hit)]
    final_words = ((*at_hit[0], "OZ")[-window:], *at_hit[1:])
    assert _words(graph) == final_words
    assert read_grammar_state(graph.nodes[A]).u2_debt == 1
    assert _primitives(graph) == (
        (FLOOR, *cut[0][1:3], GAIN / 8),
        cut[1],
        (expected_c_endpoint, *cut[2][1:]),
    )
    propagation = resolve_dissonance_propagation_policy(graph.graph)
    assert propagation.phase_threshold == math.pi / 2 < cut[0][2]
    assert (GAIN - 1) / 8 < propagation.min_propagation == 0.05
    assert len(graph.graph["ra_metrics"]) == 1
    assert tuple(graph.edges(data="weight")) == edges
    assert all(
        graph.nodes[n]["_structural_lineage"]["activation_count"] == 2 for n in (A, C)
    )
    assert not graph.nodes[B].get("_emission_activated")

    # OZ left A at the floor. The original two-source entry cannot be rearmed.
    stopped = _checkpoint(graph)
    with pytest.raises(ValueError, match="requires a source below the OZ floor"):
        execute_competing_emission_with_resonance(
            graph, A, C, horizon=1 + horizon - end, reset_reception_policy=policy
        )
    assert _checkpoint(graph) == stopped and len(calls) == 2
    record_property(
        "triangle_feedback",
        json.dumps(
            {
                "delivered": deliver,
                "post_ra_clock": str(ra_clock),
                "a_start_second_al": float(a_form),
                "c_start_second_al": float(c_reset),
                "a_delay": str(delay_a),
                "c_delay": str(delay_c),
                "end_clock": str(end),
                "epi_at_hit": [float(value) for value in episode.exact_epi_after],
                "a_pressure_after_oz": float(GAIN / 8),
                "decisions": [(n, glyph, str(t)) for n, glyph, t, _ in calls],
                "return_contributions": len(
                    decision.source_stage.dissonance_contributions
                ),
                "words": final_words,
            }
        ),
    )
