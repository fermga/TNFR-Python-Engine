"""Constituent and pooled EPI after a fixed fifth duration and a pressure intervention."""

import json
import math
from fractions import Fraction

import pytest

from tests.operators import test_adaptive_pooled_request as adaptive
from tests.operators import test_bilateral_second_return as previous
from tests.operators import test_elapsed_pooled_return as elapsed
from tests.operators import test_fifth_coherence_readout as fifth
from tests.operators import test_pooled_pair_memory as memory
from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tests.operators import test_recurrent_pooled_return as recurrent
from tests.operators import test_three_pressure_readout as three
from tnfr.alias import set_dnfr
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_VF
from tnfr.operators import Resonance
from tnfr.operators.emission_episode import execute_emission_episode
from tnfr.operators.network_stage import execute_neighbor_stage
from tnfr.research.pooled_pressure_response import held_pressure_response

PAIR = renewal.PAIR
LOW, HIGH = recurrent.FIFTH_PRESSURES
Q = math.ulp(LOW)
V = math.ulp(three.TARGET)
RADIUS = 1 / 64

# Rows give imposed changes in pressure, then predicted errors in EPI spacings.
ARMS = (
    ("baseline", (0.0, 0.0), (0, 0), 0),
    ("common_minus_one", (-Q, -Q), (-1, 0), 0),
    ("common_minus_two", (-2 * Q, -2 * Q), (-2, 0), -1),
    ("common_minus_three", (-3 * Q, -3 * Q), (-2, -1), -2),
    ("balanced", (-RADIUS, RADIUS), (-112740213302095, 112740213302095), 0),
    (
        "common_plus",
        (RADIUS, RADIUS),
        (112740213302094, 112740213302095),
        112740213302094,
    ),
)


def _acquire_fifth_duration():
    graph, gain = fifth._prepare(
        (0, 2), swap_forms=False, initial_clock=elapsed.CHART.coordinate(Fraction(0))
    )
    word, plans = ("IL",), (None, None)
    durations = []
    for cut, expected in enumerate((*adaptive.PREFIX_DURATIONS, elapsed.EARLIEST), 1):
        start = graph.graph["_t"]
        word, vote, receipts, scores = memory._next_cut(graph, word, cut == 2)
        assert vote.request_below == 0.4
        assert vote.requests == (cut in (1, 3, 5),) * 2
        returned = renewal._values(graph, ALIAS_DNFR)
        entries = renewal._forms(graph)
        checkpoint = renewal._checkpoint(graph)
        decisions = tuple(
            elapsed._local_choice(plan, p, signal, gain, start, held, entry, score)
            for plan, p, signal, held, entry, score in zip(
                plans, vote.pressures, receipts, returned, entries, scores, strict=True
            )
        )
        assert renewal._checkpoint(graph) == checkpoint
        ordinary, clocks, menus = zip(*decisions, strict=True)
        choices = tuple(menu[0] if menu else None for menu in menus)
        agreed = (
            choices[0] if choices[0] is not None and choices[0] == choices[1] else None
        )
        assert agreed == expected
        durations.append(agreed)
        if cut == 5:
            assert returned == (LOW, HIGH) and entries == (three.ENTRY,) * 2
            assert receipts == (recurrent.FIFTH_MAGNITUDE,) * 2
            assert all(c.reason == "unrepresentable_clock" for c in ordinary)
            assert menus == ((elapsed.EARLIEST,),) * 2
            assert elapsed.CHART.absolute(start) == Fraction(recurrent.FOURTH_END)
            evidence = dict(
                durations=durations,
                votes=vote.requests,
                receipts=receipts,
                menus=menus,
                original_pressures=returned,
                word_before=word,
                native_start=start,
            )
            return graph, word, agreed, evidence
        assert all(c.reason == "selected" for c in ordinary)
        episode = previous._held_emission(graph, agreed, word)
        word += ("AL",)
        plans = tuple(c.memory for c in clocks)
        physical_end = elapsed.CHART.absolute(episode.final_time)
        assert all(Fraction(plan.end_clock) == physical_end for plan in plans)
    raise AssertionError("the fifth decision was not reached")


def _apply_and_observe(graph, word, duration, deltas):
    start = graph.graph["_t"]
    original = renewal._values(graph, ALIAS_DNFR)
    pressures = tuple(p + delta for p, delta in zip(original, deltas, strict=True))
    for node, p, after, delta in zip(PAIR, original, pressures, deltas, strict=True):
        assert Fraction(after) == Fraction(p) + Fraction(delta)
        if delta:
            set_dnfr(graph, node, after)
    assert renewal._values(graph, ALIAS_DNFR) == pressures
    assert renewal._values(graph, ALIAS_VF) == (0.5, 0.5)
    assert renewal._forms(graph) == (three.ENTRY,) * 2
    assert graph.graph["_t"] == start
    renewal._context(graph, word, 0)
    forecast = held_pressure_response(
        entry_form=three.ENTRY, duration=duration, pressures=pressures
    )
    elapsed_time = Fraction(duration)
    original_mean = (
        Fraction(three.ENTRY) + elapsed_time * sum(map(Fraction, original)) / 4
    )
    assert (
        forecast.exact_mean
        == original_mean + elapsed_time * sum(map(Fraction, deltas)) / 4
    )
    episode = execute_emission_episode(
        graph, PAIR, duration=duration, method="euler", n_jobs=1
    )
    word += ("AL",)
    renewal._context(graph, word, 0)
    assert episode.nodes == episode.targets == PAIR
    assert episode.exact_rates == tuple(Fraction(p) / 2 for p in pressures)
    assert episode.exact_epi_before == (three.ENTRY,) * 2
    endpoints = renewal._forms(graph)
    assert episode.exact_epi_after == endpoints == forecast.stored_endpoints
    flow = episode.flow_result
    assert flow.all_positive_flow_intervals_binary64_held_pressure_identified
    assert flow.pressure_refresh_callback_invocations == 0
    assert flow.positive_flow_interval_indices == (0,)
    end = graph.graph["_t"]
    assert (episode.start_time, episode.final_time) == (start, end)
    assert Fraction(end) - Fraction(start) == Fraction(duration)
    renewal._stage(
        execute_neighbor_stage(graph, Resonance(), PAIR, require_exact_operator=True),
        "RA",
    )
    word += ("RA",)
    renewal._context(graph, word, 0)
    assert (word.count("AL"), word.count("RA"), word.count("OZ")) == (5, 6, 3)
    assert graph.graph["_t"] == end
    assert renewal._values(graph, ALIAS_DNFR) == pressures
    pooled = renewal._forms(graph)
    assert pooled == (forecast.stored_mean,) * 2
    return dict(
        deltas=deltas,
        held_pressures=pressures,
        rates=tuple(map(str, episode.exact_rates)),
        exact_endpoint_errors=tuple(
            str(x - Fraction(three.TARGET)) for x in forecast.exact_endpoints
        ),
        exact_mean_error=str(forecast.exact_mean - Fraction(three.TARGET)),
        before_ra=endpoints,
        after_ra=pooled,
        native_end=end,
        absolute_end=str(elapsed.CHART.absolute(end)),
        word=word,
    )


def test_controlled_pressure_changes_at_the_fifth_return(record_property):
    first = None
    for name, deltas, endpoints, pooled in ARMS:
        graph, word, duration, preparation = _acquire_fifth_duration()
        if first is None:
            first = preparation
        assert preparation == first
        row = _apply_and_observe(graph, word, duration, deltas)
        before = tuple((x - three.TARGET) / V for x in row["before_ra"])
        after = (row["after_ra"][0] - three.TARGET) / V
        assert before == endpoints and after == pooled
        record_property(name, json.dumps({**preparation, **row}))


def test_rounded_common_pressure_edges():
    for k, endpoints, mean in (
        (-3, (-2, -1), -2),
        (-2, (-2, 0), -1),
        (-1, (-1, 0), 0),
        (0, (0, 0), 0),
        (1, (0, 0), 0),
        (2, (0, 1), 0),
        (3, (0, 2), 1),
        (4, (1, 2), 2),
    ):
        response = held_pressure_response(
            entry_form=three.ENTRY,
            duration=elapsed.EARLIEST,
            pressures=(LOW + k * Q, HIGH + k * Q),
        )
        assert (
            tuple((x - three.TARGET) / V for x in response.stored_endpoints)
            == endpoints
        )
        assert (response.stored_mean - three.TARGET) / V == mean
        assert response.exact_mean == sum(response.exact_endpoints) / 2


def test_response_rejects_invalid_held_chart():
    with pytest.raises(ValueError):
        held_pressure_response(
            entry_form=three.ENTRY, duration=elapsed.EARLIEST, pressures=(LOW, -HIGH)
        )
