"""Does a supplied second Emission carry the post-Resonance form across the floor?"""

import logging
import math
from fractions import Fraction

import pytest

from tests.operators.test_competing_emission_dissonance_floor import _triangle
from tests.operators.test_dissonance_arrival_opportunity import _primitives
from tests.operators.test_emission_dissonance_floor import (
    AL_WORDS,
    FLOOR,
    HORIZON,
    PEER_FORM,
    _words,
)
from tests.operators.test_emission_triple_mutation import NODES, A, B, C
from tnfr.dynamics.selectors import DefaultGlyphSelector
from tnfr.operators import (
    execute_competing_emission_with_resonance,
    execute_emission_episode,
    network_stage,
    observe_emission_episode,
)
from tnfr.operators.network_stage import TWO_PHASE_JACOBI
from tnfr.utils._structural_signature import structural_proof_signature

LOG = logging.getLogger(__name__)
FIRST_HIT = Fraction(17, 16)
DURATION = Fraction(3, 32)
A_AT_HIT = FLOOR - Fraction(7, 256)
C_AFTER_RA = Fraction(0.195648107024831)
CAPACITY_AFTER_RA = Fraction(1.0397887357729738)


@pytest.mark.parametrize(
    ("pressure", "crosses", "predicted_delay", "predicted_end", "rounding_error"),
    [
        (
            Fraction(1, 32),
            False,
            Fraction(156793468650620, 1170698040742801),
            0.19869436308666588,
            Fraction(-13, 2**60),
        ),
        (
            Fraction(1, 16),
            True,
            Fraction(78396734325310, 1170698040742801),
            0.20174061914850075,
            Fraction(3, 2**59),
        ),
    ],
    ids=("lower-pressure", "higher-pressure"),
)
def test_second_passage_in_supplied_emission(
    pressure, crosses, predicted_delay, predicted_end, rounding_error, monkeypatch
):
    graph = _triangle(pressure / 16, gap_a=Fraction(11, 256))
    graph.nodes[C]["delta_nfr"] = float(pressure)
    graph.graph["COLLECT_RA_METRICS"] = True
    edges = tuple(graph.edges(data="weight"))
    selections, neighborhoods = [], []
    select = DefaultGlyphSelector.select
    propose = network_stage._propose_resonance

    def observe_choice(selector, snapshot, node, **kwargs):
        choice = select(selector, snapshot, node, **kwargs)
        selections.append((node, choice, snapshot.graph["_t"], _words(snapshot)))
        return choice

    def observe_neighbors(snapshot, node, factors):
        proposal = propose(snapshot, node, factors)
        neighborhoods.append((node, proposal.neighbors, proposal.neighbor_epi_mean))
        return proposal

    monkeypatch.setattr(DefaultGlyphSelector, "select", observe_choice)
    monkeypatch.setattr(network_stage, "_propose_resonance", observe_neighbors)
    first = execute_competing_emission_with_resonance(graph, A, C, horizon=HORIZON)
    crossing = first.crossing
    episode = crossing.episode
    assert crossing.source == C and crossing.exact_floor == FLOOR
    assert crossing.exact_crossing_delays == (Fraction(11, 64), Fraction(1, 16))
    assert (
        episode.start_time == 1 and episode.final_time == graph.graph["_t"] == FIRST_HIT
    )
    assert episode.targets == (A, C) and episode.nodes == NODES
    assert episode.exact_epi_before == (
        FLOOR - Fraction(11, 256),
        PEER_FORM,
        FLOOR - pressure / 16,
    )
    assert episode.exact_rates == (Fraction(1, 4), 0, pressure)
    assert episode.exact_epi_after == (A_AT_HIT, PEER_FORM, FLOOR)
    assert selections == [(C, "RA", FIRST_HIT, AL_WORDS)]
    assert (
        crossing.decision.source_proposal == "RA" and crossing.decision.arrival is None
    )
    stage = first.resonance
    assert (stage.glyph, stage.schedule, stage.nodes_processed) == (
        "RA",
        TWO_PHASE_JACOBI,
        1,
    )
    assert neighborhoods == [(C, (A,), A_AT_HIT)]
    (metric,) = graph.graph["ra_metrics"]
    assert metric["neighbors_influenced"] == 1 and metric["epi_propagated"] == A_AT_HIT
    assert metric["epi_after"] == C_AFTER_RA and metric["vf_after"] == CAPACITY_AFTER_RA
    before_second = (
        (A_AT_HIT, 0.5, 0.0, 0.5),
        (PEER_FORM, 6.0, 2 * math.pi / 3, 0.0),
        (C_AFTER_RA, CAPACITY_AFTER_RA, 0.0, pressure),
    )
    assert _primitives(graph) == before_second
    assert _words(graph) == (*AL_WORDS[:2], (*AL_WORDS[2], "RA"))

    second = execute_emission_episode(
        graph, (A, C), duration=DURATION, method="euler", n_jobs=1
    )
    reading = observe_emission_episode(second)
    end_time = FIRST_HIT + DURATION
    assert reading.nodes == NODES and reading.targets == (A, C)
    assert (
        reading.exact_start_time,
        reading.exact_duration,
        reading.exact_end_time,
    ) == (FIRST_HIT, DURATION, end_time)
    assert graph.graph["_t"] == end_time == Fraction(37, 32)
    assert second.exact_epi_before == tuple(row[0] for row in before_second)
    assert reading.exact_held_rates == (Fraction(1, 4), 0, CAPACITY_AFTER_RA * pressure)
    for flow in (episode.flow_result, second.flow_result):
        assert flow.positive_flow_interval_indices == (0,)
        assert flow.all_positive_flow_intervals_binary64_held_pressure_identified
        assert flow.pressure_refresh_callback_invocations == 0 and flow.events == ()

    # The held law fixes the interior slope. A secant uses the rounded endpoint.
    start = second.exact_epi_before[2]
    slope = reading.exact_held_rates[2]
    ideal_end = start + DURATION * slope
    actual_end = second.exact_epi_after[2]
    assert start < FLOOR and slope > 0
    delay = (FLOOR - start) / slope
    assert delay == predicted_delay > 0 and (delay < DURATION) is crosses
    assert ideal_end - actual_end == rounding_error
    assert abs(rounding_error) < abs(actual_end - FLOOR)
    assert (ideal_end > FLOOR) is crosses and (actual_end > FLOOR) is crosses
    assert actual_end == predicted_end
    assert reading.exact_observed_rates[2] == (actual_end - start) / DURATION
    final_a = FLOOR - Fraction(1, 256)
    assert second.exact_epi_after == (final_a, PEER_FORM, actual_end)
    assert A_AT_HIT < final_a < FLOOR
    after = _primitives(graph)
    assert tuple(row[1:] for row in after) == tuple(row[1:] for row in before_second)
    assert tuple(row[0] for row in after) == second.exact_epi_after
    assert tuple(graph.nodes[C]["epi_time_history"]) == (
        (FIRST_HIT, start),
        (end_time, actual_end),
    )
    assert _words(graph) == (
        (*AL_WORDS[0], "AL"),
        AL_WORDS[1],
        (*AL_WORDS[2], "RA", "AL"),
    )
    assert tuple(graph.edges(data="weight")) == edges
    assert selections == [(C, "RA", FIRST_HIT, AL_WORDS)] and len(neighborhoods) == 1
    assert all(
        graph.nodes[n]["_structural_lineage"]["activation_count"] == 2 for n in (A, C)
    )
    assert not graph.nodes[B].get("_emission_activated")
    assert all(not graph.nodes[n].get("_oz_propagation") for n in NODES)
    for counter in ("since_AL", "since_EN"):
        assert graph.graph["history"][counter] == dict.fromkeys(NODES, 0)
    LOG.info(
        "C pressure=%s, post-RA=%s, held rate=%s, delay=%s, end=%s, ideal minus actual=%s, crossed=%s",
        pressure,
        float(start),
        slope,
        delay,
        float(actual_end),
        rounding_error,
        crosses,
    )


def test_unowned_second_episode_retains_post_resonance_state():
    floor = Fraction(7, 32)
    graph = _triangle(Fraction(3, 2048), floor=floor, gap_a=Fraction(11, 256))
    first = execute_competing_emission_with_resonance(
        graph, A, C, horizon=Fraction(3, 32)
    )
    assert first.crossing.source == C and first.resonance.glyph == "RA"
    assert graph.graph["_t"] == Fraction(67, 64)
    assert _primitives(graph)[2][0] < floor == first.crossing.episode.exact_epi_after[2]
    # Reading the first episode cannot start a second. Offering only C would
    # leave A's positive held row unowned, so even that attempt must preserve RA.
    settled = structural_proof_signature(vars(graph), opaque_references=(graph,))
    assert observe_emission_episode(first.crossing.episode).exact_end_time == Fraction(
        67, 64
    )
    with pytest.raises(ValueError, match="unowned nonzero form row"):
        execute_emission_episode(graph, (C,), duration=1 / 32, method="euler", n_jobs=1)
    assert (
        structural_proof_signature(vars(graph), opaque_references=(graph,)) == settled
    )
