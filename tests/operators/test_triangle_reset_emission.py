"""Does the committed reset of C renew the held A/C Emission on a triangle?"""

import json
import math
from fractions import Fraction

import pytest

from tests.operators.test_competing_emission_dissonance_floor import _triangle
from tests.operators.test_dissonance_arrival_opportunity import _primitives
from tests.operators.test_emission_dissonance_floor import (
    AL_WORDS,
    FLOOR,
    HORIZON,
    _words,
)
from tests.operators.test_emission_triple_mutation import NODES, A, B, C
from tests.operators.test_post_resonance_selector_reset import (
    CAPACITY,
    CLOCK,
    POST_WORDS,
)
from tnfr.dynamics.selectors import DefaultGlyphSelector
from tnfr.errors import TNFRValueError
from tnfr.operators import (
    dissonance_selection,
    execute_competing_emission_with_resonance,
    network_stage,
    observe_emission_episode,
)
from tnfr.operators.network_stage import TWO_PHASE_JACOBI
from tnfr.utils._structural_signature import structural_proof_signature

A_AT_HIT = FLOOR - Fraction(7, 256)
REMAINDER = Fraction(1, 8)


def _prepared_triangle(peer_form):
    graph = _triangle(Fraction(1, 256), gap_a=Fraction(11, 256))
    graph.nodes[A]["theta"] = 2 * math.pi / 3
    graph.nodes[B].update(EPI=peer_form, theta=0.0)
    graph.nodes[C]["delta_nfr"] = 1 / 16
    graph.graph["COLLECT_RA_METRICS"] = True
    return graph


def _checkpoint(graph):
    return structural_proof_signature(vars(graph), opaque_references=(graph,))


@pytest.mark.parametrize(
    ("peer_form", "enabled", "expected_post_ra", "resumed"),
    [
        (1 / 8, True, 0.18806337926810784, True),
        (3 / 8, True, 0.2278521150410817, False),
        (1 / 8, False, 0.18806337926810784, False),
    ],
    ids=("reset-enabled", "above-floor-enabled", "reset-disabled"),
)
def test_resonance_reset_owns_one_remaining_emission(
    peer_form, enabled, expected_post_ra, resumed, monkeypatch, record_property
):
    graph = _prepared_triangle(peer_form)
    edges = tuple(graph.edges(data="weight"))
    assert tuple(graph) == NODES and graph.number_of_edges() == 3
    assert all(weight == 1 for _, _, weight in edges)
    choices, neighborhoods = [], []
    select = DefaultGlyphSelector.select
    propose = network_stage._propose_resonance

    def observe_choice(selector, snapshot, node, **kwargs):
        choice = select(selector, snapshot, node, **kwargs)
        choices.append((node, choice, snapshot.graph["_t"], _words(snapshot)))
        return choice

    def observe_neighbors(snapshot, node, factors):
        proposal = propose(snapshot, node, factors)
        neighborhoods.append((node, proposal.neighbors, proposal.neighbor_epi_mean))
        return proposal

    monkeypatch.setattr(DefaultGlyphSelector, "select", observe_choice)
    monkeypatch.setattr(network_stage, "_propose_resonance", observe_neighbors)
    result = execute_competing_emission_with_resonance(
        graph, A, C, horizon=HORIZON, resume_on_reset=enabled
    )
    crossing = result.crossing
    assert crossing.source == C and crossing.exact_floor == FLOOR
    assert crossing.exact_crossing_delays == (Fraction(11, 64), Fraction(1, 16))
    assert (
        crossing.decision.source_proposal == "RA" and crossing.decision.arrival is None
    )
    first = crossing.episode
    assert first.nodes == NODES and first.targets == (A, C)
    assert (first.start_time, first.final_time) == (1, CLOCK)
    assert first.exact_rates == (Fraction(1, 4), 0, Fraction(1, 16))
    assert first.exact_epi_before == (
        FLOOR - Fraction(11, 256),
        peer_form,
        FLOOR - Fraction(1, 256),
    )
    assert first.exact_epi_after == (A_AT_HIT, peer_form, FLOOR)
    assert choices == [(C, "RA", CLOCK, AL_WORDS)]
    assert neighborhoods == [(C, (B,), peer_form)]
    stage = result.resonance
    assert (stage.glyph, stage.schedule, stage.nodes_processed) == (
        "RA",
        TWO_PHASE_JACOBI,
        1,
    )
    (metric,) = graph.graph["ra_metrics"]
    assert (metric["epi_after"], metric["vf_after"]) == (expected_post_ra, CAPACITY)
    assert (metric["neighbors_influenced"], metric["epi_propagated"]) == (1, peer_form)

    second = result.continuation
    assert (second is not None) is resumed
    final_a, final_c, end = A_AT_HIT, expected_post_ra, CLOCK
    a_crossing_clock = None
    words = POST_WORDS
    if resumed:
        reading = observe_emission_episode(second)
        assert reading.nodes == NODES and reading.targets == (A, C)
        assert (
            reading.exact_start_time,
            reading.exact_duration,
            reading.exact_end_time,
        ) == (CLOCK, REMAINDER, Fraction(19, 16))
        assert reading.exact_held_rates == (Fraction(1, 4), 0, Fraction(CAPACITY) / 16)
        assert second.exact_epi_before == (A_AT_HIT, peer_form, expected_post_ra)
        end = 1 + HORIZON
        final_a = FLOOR + Fraction(1, 256)
        final_c = expected_post_ra + CAPACITY / 128
        assert second.exact_epi_after == (final_a, peer_form, final_c)
        assert A_AT_HIT < FLOOR < final_a and expected_post_ra < final_c < FLOOR
        a_delay = (FLOOR - second.exact_epi_before[0]) / reading.exact_held_rates[0]
        a_crossing_clock = reading.exact_start_time + a_delay
        assert a_delay == Fraction(7, 64) and CLOCK < a_crossing_clock < end
        assert a_crossing_clock == Fraction(75, 64)
        words = ((*POST_WORDS[0], "AL"), POST_WORDS[1], (*POST_WORDS[2], "AL"))
    for episode in (first, second) if resumed else (first,):
        flow = episode.flow_result
        assert flow.positive_flow_interval_indices == (0,)
        assert flow.all_positive_flow_intervals_binary64_held_pressure_identified
        assert flow.pressure_refresh_callback_invocations == 0 and flow.events == ()
    assert graph.graph["_t"] == end and _words(graph) == words
    assert _primitives(graph) == (
        (final_a, 0.5, 2 * math.pi / 3, 0.5),
        (peer_form, 6.0, 0.0, 0.0),
        (final_c, CAPACITY, 0.0, 1 / 16),
    )
    assert all(
        graph.nodes[node]["_structural_lineage"]["activation_count"] == 1 + int(resumed)
        for node in (A, C)
    )
    assert not graph.nodes[B].get("_emission_activated")
    assert all(not graph.nodes[node].get("_oz_propagation") for node in NODES)
    for counter in ("since_AL", "since_EN"):
        assert graph.graph["history"][counter] == dict.fromkeys(NODES, 0)
    assert tuple(graph.edges(data="weight")) == edges
    record_property(
        "triangle_reset",
        json.dumps(
            {
                "b_epi": peer_form,
                "enabled": enabled,
                "source": crossing.source,
                "ra_neighbors": neighborhoods[0][1],
                "ra_epi": metric["epi_after"],
                "resumed": second is not None,
                "clock": str(Fraction(graph.graph["_t"])),
                "inferred_a_crossing": (
                    None if a_crossing_clock is None else str(a_crossing_clock)
                ),
                "final_epi": [float(row[0]) for row in _primitives(graph)],
                "words": _words(graph),
                "selector_calls": len(choices),
            }
        ),
    )


def test_resume_flag_requires_a_bool_before_first_emission():
    graph = _prepared_triangle(1 / 8)
    initial = _checkpoint(graph)
    with pytest.raises(TypeError, match="resume_on_reset"):
        execute_competing_emission_with_resonance(
            graph, A, C, horizon=HORIZON, resume_on_reset=1
        )
    assert _checkpoint(graph) == initial


def test_reset_at_horizon_preserves_resonance_without_another_emission():
    graph = _prepared_triangle(1 / 8)
    result = execute_competing_emission_with_resonance(
        graph, A, C, horizon=Fraction(1, 16), resume_on_reset=True
    )
    assert result.crossing.source == C and result.resonance.glyph == "RA"
    assert result.continuation is None
    assert graph.graph["_t"] == CLOCK and _words(graph) == POST_WORDS
    assert _primitives(graph)[2][0] == 0.18806337926810784 < FLOOR


def test_failed_remaining_emission_retains_committed_resonance(monkeypatch):
    graph = _prepared_triangle(1 / 8)
    stage = dissonance_selection.execute_neighbor_stage
    committed = []

    def observe_commit(*args, **kwargs):
        result = stage(*args, **kwargs)
        committed.append(_checkpoint(graph))
        return result

    monkeypatch.setattr(dissonance_selection, "execute_neighbor_stage", observe_commit)
    with pytest.raises(TNFRValueError, match="latent"):
        execute_competing_emission_with_resonance(
            graph, A, C, horizon=2, resume_on_reset=True
        )
    assert committed == [_checkpoint(graph)]
    assert graph.graph["_t"] == CLOCK and _words(graph) == POST_WORDS
