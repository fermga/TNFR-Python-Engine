"""A later floor crossing on a held Emission can open one native pair visit."""

import math
from fractions import Fraction

import pytest

from tests.operators import test_resonance_local_opportunity as local
from tests.operators.test_emission_episode_admission import _form
from tnfr.operators import (
    execute_competing_emission_to_dissonance_floor,
    execute_emission_to_floor_visit,
    execute_resonance_local_opportunity,
)
from tnfr.operators.grammar_types import StructuralGrammarError

PEER, RESONATOR = "A", "C"
PEER_AT_ENTRY = Fraction(3, 16)
MIX = 1 / (2 * math.pi)
RESONATOR_AT_ENTRY = Fraction((1 - MIX) * (3 / 8) + MIX * (3 / 16))
RESONATOR_CAPACITY = 1 + 1 / (8 * math.pi)
RESONATOR_RATE = Fraction(RESONATOR_CAPACITY) / 64
PEER_DELAY = Fraction(3, 8)
RESONATOR_DELAY = Fraction(2150310427208500, 1170698040742801)
PEER_WORD = (*local.INITIAL, "AL", "IL")
RESONATOR_WORD = (*local.INITIAL, "AL", "RA", "IL")


def _acquire_cut(*, source_first=False):
    graph = local._pair(source_first=source_first)
    memory = graph.graph["history"]
    assert memory["since_AL"] == memory["since_EN"] == dict.fromkeys(graph, 0)
    first_crossing = execute_resonance_local_opportunity(graph, horizon=local.HORIZON)
    assert first_crossing.owner == RESONATOR
    assert first_crossing.crossing.resonance.glyph == "RA"
    first_visit = local._visit(graph)
    assert all(row.applied_glyph == "IL" for row in first_visit.values())

    assert graph.graph["_t"] == local.CLOCK
    assert local._word(graph, PEER) == PEER_WORD
    assert local._word(graph, RESONATOR) == RESONATOR_WORD
    assert memory["since_AL"] == {PEER: 1, RESONATOR: 2}
    assert memory["since_EN"] == dict.fromkeys(graph, 1)
    for n, form, capacity, pressure in (
        (PEER, PEER_AT_ENTRY, 4, 1 / 8),
        (RESONATOR, RESONATOR_AT_ENTRY, RESONATOR_CAPACITY, 1 / 64),
    ):
        data = graph.nodes[n]
        assert _form(graph, n) == form
        assert (data["nu_f"], data["delta_nfr"], data["theta"]) == (
            capacity,
            pressure,
            0.0,
        )
        assert data["_structural_lineage"]["activation_count"] == 1
    return graph


@pytest.mark.parametrize(
    ("horizon", "source_first", "hit", "residual"),
    [
        (Fraction(1, 4), False, False, Fraction(-1, 2**58)),
        (Fraction(1, 2), False, True, Fraction(13, 2**59)),
        (PEER_DELAY, True, True, Fraction(13, 2**59)),
    ],
    ids=("early-cutoff", "first-hit-before-cutoff", "hit-at-cutoff-reversed-order"),
)
def test_later_emission_dates_one_visit_from_the_acquired_post_coherence_cut(
    horizon, source_first, hit, residual
):
    graph = _acquire_cut(source_first=source_first)
    result = execute_emission_to_floor_visit(graph, horizon=horizon)
    episode = result.episode
    elapsed = min(horizon, PEER_DELAY)
    assert RESONATOR_DELAY == (local.FLOOR - RESONATOR_AT_ENTRY) / RESONATOR_RATE
    assert RESONATOR_DELAY > PEER_DELAY
    assert result.exact_floor == local.FLOOR
    assert dict(zip(graph, result.exact_crossing_delays, strict=True)) == {
        PEER: PEER_DELAY,
        RESONATOR: RESONATOR_DELAY,
    }
    assert result.source == (PEER if hit else None)

    assert episode.nodes == episode.targets == tuple(graph)
    assert episode.start_time == local.CLOCK
    assert episode.final_time == graph.graph["_t"] == local.CLOCK + elapsed
    assert (
        episode.flow_result.all_positive_flow_intervals_binary64_held_pressure_identified
    )
    assert episode.flow_result.pressure_refresh_callback_invocations == 0
    assert episode.flow_result.events == ()
    assert dict(zip(graph, episode.exact_rates, strict=True)) == {
        PEER: Fraction(1, 2),
        RESONATOR: RESONATOR_RATE,
    }
    assert dict(zip(graph, episode.exact_epi_before, strict=True)) == {
        PEER: PEER_AT_ENTRY,
        RESONATOR: RESONATOR_AT_ENTRY,
    }
    cut = dict(zip(graph, episode.exact_epi_after, strict=True))
    assert cut[PEER] == PEER_AT_ENTRY + elapsed / 2
    assert (cut[PEER] == local.FLOOR) == hit
    assert cut[RESONATOR] == RESONATOR_AT_ENTRY + RESONATOR_RATE * elapsed + residual
    assert cut[RESONATOR] < local.FLOOR
    assert all(
        graph.nodes[n]["_structural_lineage"]["activation_count"] == 2 for n in graph
    )
    assert len(graph.graph["ra_metrics"]) == 1
    memory = graph.graph["history"]
    assert _form(graph, PEER) == cut[PEER]
    assert graph.nodes[RESONATOR]["delta_nfr"] == 1 / 64
    if not hit:
        assert result.decisions == ()
        assert memory["since_AL"] == {PEER: 1, RESONATOR: 2}
        assert memory["since_EN"] == dict.fromkeys(graph, 1)
        assert local._word(graph, PEER) == (*PEER_WORD, "AL")
        assert local._word(graph, RESONATOR) == (*RESONATOR_WORD, "AL")
        assert _form(graph, RESONATOR) == cut[RESONATOR]
        assert graph.nodes[PEER]["delta_nfr"] == 1 / 8
        return

    assert [row.node for row in result.decisions] == list(graph)
    rows = {row.node: row for row in result.decisions}
    peer, resonator = rows[PEER], rows[RESONATOR]
    assert (peer.since_al, peer.since_en) == (2, 2)
    assert peer.selector_evaluated is True and peer.lag_reason is None
    assert peer.requested_glyph == peer.applied_glyph == "IL"
    assert (resonator.since_al, resonator.since_en) == (3, 2)
    assert resonator.selector_evaluated is False and resonator.lag_reason == "al_lag"
    assert resonator.requested_glyph == resonator.applied_glyph == "AL"
    assert all(row.grammar_decision.outcome == "accepted" for row in result.decisions)
    assert memory["since_AL"] == {PEER: 2, RESONATOR: 0}
    assert memory["since_EN"] == dict.fromkeys(graph, 2)
    assert local._word(graph, PEER) == (*PEER_WORD, "AL", "IL")
    assert local._word(graph, RESONATOR) == (*RESONATOR_WORD, "AL", "AL")
    assert graph.nodes[PEER]["delta_nfr"] == 1 / 16
    assert _form(graph, RESONATOR) == cut[RESONATOR] + Fraction(1, 32)
    assert _form(graph, RESONATOR) > local.FLOOR


def _synthetic_pair(c_form, c_pressure):
    graph = local._pair()
    graph.nodes[PEER].update(EPI=0.25, nu_f=1.0, delta_nfr=0.125)
    graph.nodes[RESONATOR].update(EPI=c_form, nu_f=1.0, delta_nfr=c_pressure)
    return graph


@pytest.mark.parametrize("horizon", [Fraction(3, 4), Fraction(1)])
def test_rounding_a_subfloor_member_onto_the_floor_refuses_before_al(horizon):
    # A hits after one unit. C's ideal delay is 4/3, yet both chosen
    # horizons round its endpoint to the floor in binary64.
    c_form = math.nextafter(float(local.FLOOR), 0.0)
    c_rate = 3 * 2.0**-56
    assert Fraction(c_form) + horizon * Fraction(c_rate) < local.FLOOR
    assert c_form + float(horizon) * c_rate == local.FLOOR
    graph = _synthetic_pair(c_form, c_rate)
    with pytest.raises(ValueError, match="floor"):
        execute_emission_to_floor_visit(graph, horizon=horizon)

    assert graph.graph["_t"] == 1 and _form(graph, RESONATOR) == c_form
    assert all(local._word(graph, n) == local.INITIAL for n in graph)
    assert all("_structural_lineage" not in graph.nodes[n] for n in graph)
    assert graph.graph["history"]["since_AL"] == dict.fromkeys(graph, 0)


def test_tied_delays_refuse_even_when_the_horizon_precedes_both():
    graph = _synthetic_pair(0.125, 0.25)
    with pytest.raises(ValueError, match="unique first source"):
        execute_emission_to_floor_visit(graph, horizon=Fraction(1, 2))
    assert graph.graph["_t"] == 1
    assert all(local._word(graph, n) == local.INITIAL for n in graph)


def test_original_exact_pair_crossing_still_requires_the_other_exact_endpoint():
    graph = _synthetic_pair(0.125, 3 * 2.0**-57)
    ideal = Fraction(1, 8) + Fraction(3, 2**57)
    assert Fraction(float(ideal)) != ideal and float(ideal) < local.FLOOR
    with pytest.raises(ValueError, match="exactly representable"):
        execute_competing_emission_to_dissonance_floor(
            graph, PEER, RESONATOR, horizon=1
        )
    assert graph.graph["_t"] == 1
    assert all(local._word(graph, n) == local.INITIAL for n in graph)


def test_second_dispatch_refusal_preserves_the_completed_al_and_first_member():
    graph = _synthetic_pair(0.125, 1 / 64)
    graph.nodes[RESONATOR].update(Si=3 / 8, theta=math.pi)
    with pytest.raises(StructuralGrammarError) as failure:
        execute_emission_to_floor_visit(graph, horizon=1)
    assert (failure.value.rule, failure.value.candidate) == ("U3", "RA")
    assert graph.graph["_t"] == 2
    assert _form(graph, PEER) == local.FLOOR
    assert _form(graph, RESONATOR) == Fraction(9, 64)
    assert graph.nodes[PEER]["delta_nfr"] == 1 / 16
    assert local._word(graph, PEER) == (*local.INITIAL, "AL", "IL")
    assert local._word(graph, RESONATOR) == (*local.INITIAL, "AL")
    assert all(
        graph.nodes[n]["_structural_lineage"]["activation_count"] == 1 for n in graph
    )
    for key in ("since_AL", "since_EN"):
        assert graph.graph["history"][key] == dict.fromkeys(graph, 1)
