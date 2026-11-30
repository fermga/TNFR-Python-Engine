"""What can one routed OZ receipt reveal about a subsequent held Emission?"""

import logging
import math
from fractions import Fraction as Q

from tests.operators.test_emission_episode_admission import _form
from tests.operators.test_emission_triple_mutation import (
    NODES,
    START_WORD,
    A,
    B,
    C,
    _triple,
)
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_VF
from tnfr.dynamics.propagation import resolve_dissonance_propagation_policy
from tnfr.operators import Dissonance, execute_emission_episode
from tnfr.operators.factor_contracts import resolve_runtime_operator_factors
from tnfr.operators.grammar_debt import read_grammar_state
from tnfr.types import Glyph

GAIN = Q((math.pi + 1) / math.pi)
FORMS = (Q(1, 4), Q(11, 32), Q(11, 32))
DURATION = Q(1, 2)
LOG = logging.getLogger(__name__)


def _prepare_oz(pressure, capacity, *, aligned=C):
    graph = _triple(with_ac=True)
    graph.nodes[A].update(delta_nfr=float(pressure), nu_f=float(capacity))
    if aligned == C:
        graph.nodes[B]["theta"], graph.nodes[C]["theta"] = 2 * math.pi / 3, 0.0
    factors = graph.graph["GLYPH_FACTORS"]
    del factors["OZ_dnfr_factor"]
    resolved = resolve_runtime_operator_factors(factors, Glyph.OZ, graph.graph)
    assert Q(resolved["OZ_dnfr_factor"]) == GAIN
    policy = resolve_dissonance_propagation_policy(graph.graph)
    assert (policy.phase_threshold, policy.min_propagation) == (math.pi / 2, 0.05)
    assert graph.graph["VALIDATE_OPERATOR_PRECONDITIONS"] is True
    assert graph.graph["GRAMMAR_CANON"]["enabled"] is True
    assert graph.graph["GRAMMAR_REJECTION_MODE"] == "raise"
    assert graph.graph["OZ_NOISE_MODE"] is False
    return graph


def _apply_oz(pressure, capacity, *, propagate=True, aligned=C):
    graph = _prepare_oz(pressure, capacity, aligned=aligned)
    Dissonance()(
        graph, A, propagate_to_network=propagate, propagation_mode="phase_weighted"
    )

    assert graph.graph["_t"] == 1
    assert tuple(Q(_form(graph, node)) for node in NODES) == FORMS
    assert Q(get_attr(graph.nodes[A], ALIAS_DNFR)) == GAIN * pressure
    source = read_grammar_state(graph.nodes[A])
    assert source.history == (*START_WORD, "OZ") and source.u2_debt == 1
    for peer, initial_pressure in ((B, 0.0), (C, -3.0)):
        assert read_grammar_state(graph.nodes[peer]).history == ("AL", "IL")
        arrivals = graph.nodes[peer].get("_oz_propagation", [])
        if propagate and peer == aligned:
            (arrival,) = arrivals
            assert arrival == {
                "from_node": A,
                "magnitude": (GAIN - 1) * pressure,
                "phase_weight": 1.0,
                "coupling_weight": 1.0,
            }
            expected_pressure = initial_pressure + arrival["magnitude"]
        else:
            assert arrivals == []
            expected_pressure = initial_pressure
        assert get_attr(graph.nodes[peer], ALIAS_DNFR) == expected_pressure
    return graph


def test_original_phase_routes_to_active_b():
    graph = _apply_oz(Q(1, 2), Q(1, 2), aligned=B)
    pressure = Q(get_attr(graph.nodes[B], ALIAS_DNFR))
    b_rate = Q(get_attr(graph.nodes[B], ALIAS_VF)) * pressure
    assert b_rate == 3 * (GAIN - 1) > 0
    LOG.info(
        "Original route A to B: arrival=%s, B capacity times pressure=%s",
        pressure,
        b_rate,
    )


def test_local_receipt_forecasts_held_rate_with_known_source_capacity():
    weak = _apply_oz(Q(1, 4), Q(1, 2))
    strong = _apply_oz(Q(1, 2), Q(1, 2))
    higher_capacity = _apply_oz(Q(1, 4), Q(1))
    disabled = _apply_oz(Q(1, 2), Q(1, 2), propagate=False)

    # Compare all retained receiver fields before any of the four holds.
    assert weak.nodes[C] == higher_capacity.nodes[C]
    assert weak.nodes[C] != strong.nodes[C]
    for counter in ("since_AL", "since_EN"):
        assert (
            weak.graph["history"][counter][C]
            == higher_capacity.graph["history"][counter][C]
        )
    assert get_attr(strong.nodes[A], ALIAS_DNFR) == get_attr(
        disabled.nodes[A], ALIAS_DNFR
    )
    assert read_grammar_state(strong.nodes[A]) == read_grammar_state(disabled.nodes[A])

    contrasts = []
    for graph, capacity, expected_rate in (
        (weak, Q(1, 2), GAIN / 8),
        (strong, Q(1, 2), GAIN / 4),
        (higher_capacity, Q(1), GAIN / 4),
        (disabled, Q(1, 2), GAIN / 4),
    ):
        arrivals = graph.nodes[C].get("_oz_propagation", [])
        forecast = None
        if arrivals:
            (event,) = arrivals
            weight = Q(event["phase_weight"]) * Q(event["coupling_weight"])
            assert weight > 0
            # Only the local event and independently supplied source parameters.
            forecast = capacity * GAIN * Q(event["magnitude"]) / (weight * (GAIN - 1))

        episode = execute_emission_episode(
            graph, (A,), duration=float(DURATION), method="euler", n_jobs=1
        )
        assert episode.nodes == NODES and episode.targets == (A,)
        assert (
            episode.start_time == 1
            and episode.final_time == graph.graph["_t"] == 1 + DURATION
        )
        assert episode.exact_rates == (expected_rate, 0, 0)
        if forecast is not None:
            assert episode.exact_rates[0] == forecast
        assert episode.exact_epi_before == FORMS
        ideal_a = FORMS[0] + DURATION * expected_rate
        measured = tuple(Q(_form(graph, node)) for node in NODES)
        assert measured == episode.exact_epi_after == (Q(float(ideal_a)), *FORMS[1:])
        assert measured[0] < Q(graph.graph["EPI_LATENT_MAX"])
        source = read_grammar_state(graph.nodes[A])
        assert source.history == (*START_WORD, "OZ", "AL") and source.u2_debt == 1
        assert all(
            read_grammar_state(graph.nodes[node]).history == ("AL", "IL")
            for node in (B, C)
        )

        end_a, end_b, end_c = measured
        contrast = (end_a + end_b) / 2 - end_c
        contrasts.append(contrast)
        LOG.info(
            "C receipts=%s, supplied A capacity=%s, inferred rate=%s, held rate=%s, "
            "A endpoint rounding=%s, passive endpoint contrast=%s",
            arrivals,
            capacity,
            forecast,
            expected_rate,
            end_a - ideal_a,
            contrast,
        )

    assert contrasts[0] < 0 < contrasts[1] == contrasts[2] == contrasts[3]


def test_frequency_weighted_receipt_identifies_rate_on_lower_capacity_branch():
    duration = Q(1, 8)
    lower = _prepare_oz(Q(1, 2), Q(1, 2))
    upper = _prepare_oz(Q(1, 2), Q(2))
    expected_arrival = (GAIN - 1) / 4
    for graph in (lower, upper):
        graph.nodes[C].update(nu_f=1.0, delta_nfr=0.0)
        Dissonance()(
            graph, A, propagate_to_network=True, propagation_mode="frequency_weighted"
        )
        assert graph.graph["_t"] == 1
        assert tuple(Q(_form(graph, node)) for node in NODES) == FORMS
        assert get_attr(graph.nodes[A], ALIAS_DNFR) == GAIN / 2
        assert get_attr(graph.nodes[B], ALIAS_DNFR) == 0
        assert get_attr(graph.nodes[C], ALIAS_DNFR) == expected_arrival
        assert not graph.nodes[B].get("_oz_propagation")
        (arrival,) = graph.nodes[C]["_oz_propagation"]
        assert arrival == {
            "from_node": A,
            "magnitude": expected_arrival,
            "phase_weight": 1.0,
            "coupling_weight": 1.0,
        }
        source = read_grammar_state(graph.nodes[A])
        assert source.history == (*START_WORD, "OZ") and source.u2_debt == 1
        for node in (B, C):
            assert read_grammar_state(graph.nodes[node]).history == ("AL", "IL")

    assert lower.nodes[C] == upper.nodes[C]
    for counter in ("since_AL", "since_EN"):
        assert lower.graph["history"][counter][C] == upper.graph["history"][counter][C]

    # Both local records give the same forecast under the lower-branch premise.
    receiver = lower.nodes[C]
    (arrival,) = receiver["_oz_propagation"]
    weight = Q(arrival["phase_weight"]) * Q(arrival["coupling_weight"])
    receiver_capacity = Q(get_attr(receiver, ALIAS_VF))
    forecast = (
        receiver_capacity * GAIN * Q(arrival["magnitude"]) / (weight * (GAIN - 1))
    )
    receiver_rate = receiver_capacity * Q(get_attr(receiver, ALIAS_DNFR))
    assert forecast == GAIN / 4

    contrasts = []
    for graph, source_rate, predicted_slope in (
        (lower, GAIN / 4, (2 - GAIN) / 8),
        (upper, GAIN, (GAIN + 1) / 4),
    ):
        episode = execute_emission_episode(
            graph, (A, C), duration=float(duration), method="euler", n_jobs=1
        )
        assert episode.nodes == NODES and episode.targets == (A, C)
        assert episode.start_time == 1
        assert episode.final_time == graph.graph["_t"] == 1 + duration
        assert episode.exact_rates == (source_rate, 0, receiver_rate)
        rate_a, rate_b, rate_c = episode.exact_rates
        assert rate_a == (forecast if graph is lower else 4 * forecast)
        assert rate_c == expected_arrival
        slope = (rate_a + rate_b) / 2 - rate_c
        assert slope == predicted_slope
        assert episode.exact_epi_before == FORMS
        ideal_a = FORMS[0] + duration * source_rate
        ideal_c = FORMS[2] + duration * receiver_rate
        end_a, end_b, end_c = (Q(_form(graph, node)) for node in NODES)
        assert episode.exact_epi_after == (end_a, end_b, end_c)
        assert (end_a, end_b, end_c) == (Q(float(ideal_a)), FORMS[1], Q(float(ideal_c)))
        assert max(end_a, end_c) < Q(graph.graph["EPI_LATENT_MAX"])
        contrast = (end_a + end_b) / 2 - end_c
        contrasts.append(contrast)
        source = read_grammar_state(graph.nodes[A])
        assert source.history == (*START_WORD, "OZ", "AL") and source.u2_debt == 1
        peer = read_grammar_state(graph.nodes[C])
        assert peer.history == ("AL", "IL", "AL") and peer.u2_debt == 0
        assert read_grammar_state(graph.nodes[B]).history == ("AL", "IL")
        LOG.info(
            "Frequency-weighted arrival=%s, local lower-branch forecast=%s, "
            "held rates=%s, relative slope=%s, measured contrast=%s, "
            "endpoint rounding on A=%s and C=%s",
            expected_arrival,
            forecast,
            episode.exact_rates,
            slope,
            contrast,
            end_a - ideal_a,
            end_c - ideal_c,
        )

    assert contrasts[0] < 0 < contrasts[1]
