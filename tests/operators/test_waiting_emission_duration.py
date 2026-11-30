"""Represented limits of matching the configured point gain before AL dispatch."""

import math
from fractions import Fraction

import pytest

from tests.operators import test_emission_episode_admission as admission
from tests.operators import test_waiting_emission_handoff as handoff
from tnfr.errors import TNFRValueError
from tnfr.operators.emission_episode import execute_emission_episode


def _one_emitter(*, rate, clock=0.0):
    graph = handoff._pair(clock=clock)
    graph.nodes[handoff.CORE]["delta_nfr"] = float(rate)
    graph.nodes[handoff.PEER]["delta_nfr"] = 0.0
    return graph


def test_distinct_represented_holds_match_one_boost_without_its_exact_duration():
    rate = Fraction(3, 8)
    gain = Fraction(1, 8)
    ideal = gain / rate
    lower = float(ideal)
    upper = math.nextafter(lower, math.inf)
    assert Fraction(lower) < ideal < Fraction(upper)
    # At the power of two the spacing above the gain is twice that below it.
    # Both exact products land at a midpoint that rounds to the configured gain.
    assert rate * Fraction(lower) == gain - Fraction(1, 2**57)
    assert rate * Fraction(upper) == gain + Fraction(1, 2**56)

    for offered in (lower, upper):
        graph = _one_emitter(rate=rate)
        assert graph.graph["GLYPH_FACTORS"]["AL_boost"] == gain
        held = execute_emission_episode(graph, (handoff.CORE,), duration=offered)
        assert held.exact_rates == (rate, 0)
        assert held.effective_boosts == (gain,)
        assert held.exact_epi_after == (Fraction(1, 4), Fraction(1, 4))
        assert Fraction(held.final_time) == Fraction(offered)


def test_exact_gain_and_duration_can_still_collapse_the_runtime_clock():
    rate = Fraction(1, 4)
    clock = float(2**53)
    graph = _one_emitter(rate=rate, clock=clock)
    gain = Fraction(graph.graph["GLYPH_FACTORS"]["AL_boost"])
    duration = gain / rate
    assert Fraction(float(duration)) == duration == Fraction(1, 2)
    assert clock + float(duration) == clock

    before = admission._state(graph)
    with pytest.raises(TNFRValueError, match="cannot bind") as failure:
        execute_emission_episode(graph, (handoff.CORE,), duration=duration)
    assert failure.value.context["collapsed_positive_interval_indices"] == (0,)
    assert admission._state(graph) == before


def test_exact_gain_match_at_the_latent_ceiling_refuses_the_held_al():
    rate = Fraction(1, 4)
    graph = _one_emitter(rate=rate)
    graph.nodes[handoff.CORE].update(EPI=0.375, epi_time_history=[(0.0, 0.375)])
    gain = Fraction(graph.graph["GLYPH_FACTORS"]["AL_boost"])
    duration = gain / rate
    endpoint = Fraction(admission._form(graph, handoff.CORE)) + rate * duration
    assert endpoint == Fraction(graph.graph["EPI_LATENT_MAX"]) == Fraction(1, 2)

    before = admission._state(graph)
    with pytest.raises(TNFRValueError, match="AL requires latent state") as failure:
        execute_emission_episode(graph, (handoff.CORE,), duration=duration)
    assert failure.value.context["epi"] == endpoint
    assert admission._state(graph) == before
