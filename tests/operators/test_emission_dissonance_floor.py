"""Can an upward form crossing during held AL time the first OZ offer?"""

import logging
import math
from fractions import Fraction

import pytest

from tests.operators.test_dissonance_arrival_growth import GAIN
from tests.operators.test_dissonance_arrival_opportunity import (
    MATCHED_PRESSURE,
    OZ_EVENT,
)
from tests.operators.test_dissonance_arrival_selection import _prepare_offer
from tests.operators.test_emission_episode_admission import _form, _state
from tests.operators.test_emission_triple_mutation import NODES, START_WORD, A, B, C
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_THETA, ALIAS_VF
from tnfr.operators import dissonance_selection, execute_emission_to_dissonance_floor
from tnfr.operators.grammar_debt import read_grammar_state
from tnfr.operators.preconditions import OperatorPreconditionError
from tnfr.utils._structural_signature import structural_proof_signature

LOG = logging.getLogger(__name__)
FLOOR = Fraction(0.2)
HORIZON = Fraction(3, 16)
PEER_FORM = Fraction(11, 32)
HELD_RATES = (Fraction(1, 4), 0, Fraction(1, 32))
AL_WORDS = ((*START_WORD, "AL"), ("AL", "IL"), ("AL", "IL", "AL"))


def _prepared(gap, *, floor=FLOOR):
    graph = _prepare_offer(1 / 2)
    graph.nodes[A]["EPI"] = float(floor - gap)
    assert Fraction(_form(graph, A)) == floor - gap
    return graph


def _words(graph):
    return tuple(read_grammar_state(graph.nodes[node]).history for node in NODES)


def _pressure(graph, node):
    return get_attr(graph.nodes[node], ALIAS_DNFR)


@pytest.fixture
def selector_calls(monkeypatch):
    """Read the live cut before each actual default selector call."""
    calls = []
    measure = dissonance_selection._measured_default_proposal

    def audited(graph, node):
        proposal = measure(graph, node)
        calls.append(
            (node, proposal, graph.graph["_t"], _form(graph, A), _words(graph))
        )
        return proposal

    monkeypatch.setattr(dissonance_selection, "_measured_default_proposal", audited)
    return calls


@pytest.mark.parametrize(
    ("gap", "delay", "end", "end_forms", "hit"),
    [
        (1 / 16, 1 / 4, 19 / 16, (FLOOR - 1 / 64, PEER_FORM, 179 / 512), False),
        (1 / 32, 1 / 8, 9 / 8, (FLOOR, PEER_FORM, 89 / 256), True),
    ],
    ids=("beyond-horizon", "first-hit"),
)
def test_first_crossing_times_an_arrival_decision(
    gap, delay, end, end_forms, hit, selector_calls
):
    graph = _prepared(Fraction(gap))
    edges = tuple(graph.edges(data="weight"))
    outcome = execute_emission_to_dissonance_floor(graph, A, C, horizon=HORIZON)
    episode = outcome.episode
    LOG.info(
        "gap=%s, AL endpoint=%s, calls=%s, pressure on C=%s",
        gap,
        episode.exact_epi_after,
        selector_calls,
        _pressure(graph, C),
    )
    assert outcome.exact_floor == FLOOR and outcome.exact_crossing_delay == delay
    assert episode.nodes == NODES and episode.targets == (A, C)
    assert episode.start_time == 1 and episode.final_time == graph.graph["_t"] == end
    assert episode.exact_rates == HELD_RATES
    assert episode.effective_boosts == ((end - 1) / 4, (end - 1) / 32)
    assert episode.exact_epi_before == (FLOOR - Fraction(gap), PEER_FORM, PEER_FORM)
    assert episode.exact_epi_after == tuple(map(Fraction, end_forms))
    assert tuple(_form(graph, n) for n in NODES) == end_forms
    flow = episode.flow_result
    assert flow.all_positive_flow_intervals_binary64_held_pressure_identified
    assert flow.positive_flow_interval_indices == (0,)
    assert flow.pressure_refresh_callback_invocations == 0 and flow.events == ()
    for node in (A, C):
        assert graph.nodes[node]["_structural_lineage"]["activation_count"] == 1
    assert not graph.nodes[B].get("_emission_activated")
    assert (
        graph.graph["history"]["since_AL"]
        == graph.graph["history"]["since_EN"]
        == dict.fromkeys(NODES, 0)
    )
    assert tuple(graph.edges(data="weight")) == edges
    assert tuple(get_attr(graph.nodes[n], ALIAS_THETA) for n in NODES) == (
        0,
        2 * math.pi / 3,
        0,
    )
    assert tuple(get_attr(graph.nodes[n], ALIAS_VF) for n in NODES) == (1 / 2, 6, 1)
    assert not any(graph.nodes[n].get("_oz_propagation") for n in (A, B))
    assert _pressure(graph, B) == 0
    if hit:
        decision = outcome.decision
        assert decision.source_proposal == decision.source_stage.glyph == "OZ"
        assert decision.source_stage.nodes_processed == 1
        assert decision.source_stage.dissonance_contributions == (decision.arrival,)
        assert (decision.arrival.source, decision.arrival.neighbor) == (A, C)
        assert decision.arrival.event() == OZ_EVENT and graph.nodes[C][
            "_oz_propagation"
        ] == [OZ_EVENT]
        assert decision.receiver_proposal == decision.receiver_applied == "NAV"
        source_word = (*AL_WORDS[0], "OZ")
        assert selector_calls == [
            (A, "OZ", end, FLOOR, AL_WORDS),
            (C, "NAV", end, FLOOR, (source_word, *AL_WORDS[1:])),
        ]
        assert _words(graph) == (source_word, AL_WORDS[1], (*AL_WORDS[2], "NAV"))
        assert read_grammar_state(graph.nodes[A]).u2_debt == 1
        assert _pressure(graph, A) == GAIN / 2
        factors = graph.graph["GLYPH_FACTORS"]
        nav_midpoint = (1 - factors["NAV_eta"]) * MATCHED_PRESSURE + factors["NAV_eta"]
        assert abs(_pressure(graph, C) - nav_midpoint) <= factors["NAV_jitter"]
        assert _pressure(graph, C) > MATCHED_PRESSURE
    else:
        assert outcome.decision is None and selector_calls == []
        assert _words(graph) == AL_WORDS and not graph.nodes[C].get("_oz_propagation")
        assert (_pressure(graph, A), _pressure(graph, C)) == (1 / 2, 1 / 32)


def test_configured_floor_includes_first_hit_at_horizon_and_cannot_rearm_there():
    floor = Fraction(3, 16)
    graph = _prepared(Fraction(3, 64), floor=floor)
    graph.graph["OZ_MIN_EPI"] = float(floor)
    outcome = execute_emission_to_dissonance_floor(graph, A, C, horizon=HORIZON)
    assert outcome.exact_floor == _form(graph, A) == floor
    assert outcome.exact_crossing_delay == HORIZON
    assert outcome.episode.final_time == 1 + HORIZON
    assert outcome.decision.receiver_applied == "NAV"
    before = _state(graph)
    with pytest.raises(ValueError):
        execute_emission_to_dissonance_floor(graph, A, C, horizon=HORIZON)
    assert _state(graph) == before


@pytest.mark.parametrize(
    "case",
    [
        "above-floor",
        "zero-rate",
        "unowned-row",
        "nonbinary-hit",
        "nonbinary-clock",
        "rounded-apparent-hit",
        "AL-endpoint",
    ],
)
def test_inadmissible_floor_episode_leaves_entry_intact(case, selector_calls):
    graph = _prepared(Fraction(1, 32))
    horizon = HORIZON
    if case == "above-floor":
        graph.nodes[A]["EPI"] = 0.25
    elif case == "zero-rate":
        graph.nodes[A]["delta_nfr"] = 0.0
    elif case == "unowned-row":
        graph.nodes[B]["delta_nfr"] = 1 / 64
    elif case == "nonbinary-hit":
        graph.nodes[A]["delta_nfr"] = 3 / 4
        assert Fraction(1, 32) / Fraction(3, 8) == Fraction(1, 12)
    elif case == "nonbinary-clock":
        graph.graph["_t"] = float(2**53)
    elif case == "rounded-apparent-hit":
        graph.graph["_t"] = 0.0
        source = math.nextafter(float(FLOOR), -math.inf)
        graph.nodes[A]["EPI"] = source
        delay = (FLOOR - Fraction(source)) * 4
        horizon = 3 * delay / 4
        assert Fraction(source) + horizon / 4 < FLOOR
        assert source + float(horizon / 4) == float(FLOOR)
    elif case == "AL-endpoint":
        # C starts inside the strict latent chart and exits before the prospective hit.
        graph.graph["EPI_LATENT_MAX"] = 0.345
    before = _state(graph)
    with pytest.raises((ValueError, OperatorPreconditionError)):
        execute_emission_to_dissonance_floor(graph, A, C, horizon=horizon)
    assert _state(graph) == before and not selector_calls


@pytest.mark.parametrize("horizon", [0.0, -0.25, math.inf, True])
def test_invalid_horizon_cannot_create_an_episode(horizon):
    graph = _prepared(Fraction(1, 16))
    before = _state(graph)
    with pytest.raises((ValueError, TypeError)):
        execute_emission_to_dissonance_floor(graph, A, C, horizon=horizon)
    assert _state(graph) == before


def test_nonbinary_future_hit_still_allows_exact_shorter_episode(selector_calls):
    graph = _prepared(Fraction(1, 32))
    graph.nodes[A]["delta_nfr"] = 3 / 4
    outcome = execute_emission_to_dissonance_floor(graph, A, C, horizon=1 / 16)
    assert outcome.exact_crossing_delay == Fraction(1, 12)
    assert outcome.episode.final_time == 17 / 16
    assert _form(graph, A) == FLOOR - Fraction(1, 128)
    assert _words(graph) == AL_WORDS and outcome.decision is None and not selector_calls


@pytest.mark.parametrize("side", [-1, 1], ids=["below-hit", "above-hit"])
def test_exact_rational_cap_cannot_round_into_or_out_of_a_hit(side, selector_calls):
    graph = _prepared(Fraction(1, 32))
    delay = Fraction(1, 8)
    horizon = delay + side * Fraction(1, 2**60)
    assert float(horizon) == float(delay)
    if side < 0:
        before = _state(graph)
        with pytest.raises(ValueError, match="exactly representable"):
            execute_emission_to_dissonance_floor(graph, A, C, horizon=horizon)
        assert _state(graph) == before and not selector_calls
    else:
        outcome = execute_emission_to_dissonance_floor(graph, A, C, horizon=horizon)
        assert outcome.exact_crossing_delay == delay < horizon
        assert outcome.episode.final_time == 1 + delay
        assert outcome.decision.receiver_applied == "NAV"
        assert [item[0] for item in selector_calls] == [A, C]


def test_failed_episode_verification_restores_the_entire_preceding_cut(
    monkeypatch, selector_calls
):
    graph = _prepared(Fraction(1, 32))
    before = _state(graph)
    observations = []

    def fail_after_al(episode):
        observations.append((episode.final_time, _form(graph, A), _words(graph)))
        raise RuntimeError("injected AL verification failure")

    monkeypatch.setattr(dissonance_selection, "observe_emission_episode", fail_after_al)
    with pytest.raises(RuntimeError, match="injected AL verification failure"):
        execute_emission_to_dissonance_floor(graph, A, C, horizon=HORIZON)
    assert observations == [(9 / 8, FLOOR, AL_WORDS)]
    assert _state(graph) == before and not selector_calls


@pytest.mark.parametrize("overshoot", [False, True], ids=["at-limit", "past-limit"])
def test_exact_peer_growth_respects_the_inclusive_hard_chart(overshoot, selector_calls):
    floor = Fraction(3, 16)
    graph = _prepared(Fraction(1, 32), floor=floor)
    graph.graph.update(OZ_MIN_EPI=float(floor), EPI_MAX=3 / 8, EPI_LATENT_MAX=0.5)
    rate = math.nextafter(0.25, math.inf) if overshoot else 0.25
    graph.nodes[C]["delta_nfr"] = rate
    delay = Fraction(1, 8)
    boundary = Fraction(3, 8)
    ideal = PEER_FORM + Fraction(rate) * delay
    assert float(ideal) == float(boundary)
    if overshoot:
        assert ideal - boundary == Fraction(1, 2**57)
        before = _state(graph)
        with pytest.raises(ValueError):
            execute_emission_to_dissonance_floor(graph, A, C, horizon=delay)
        assert _state(graph) == before and not selector_calls
    else:
        assert ideal == boundary
        outcome = execute_emission_to_dissonance_floor(graph, A, C, horizon=delay)
        assert outcome.episode.final_time == 1 + delay
        assert outcome.episode.exact_epi_after == (floor, PEER_FORM, boundary)
        assert outcome.decision.source_proposal == "OZ"
        assert selector_calls[0][:2] == (A, "OZ")


def test_soft_chart_cannot_admit_an_affine_first_crossing(selector_calls):
    floor = Fraction(3, 16)
    graph = _prepared(Fraction(1, 32), floor=floor)
    graph.graph.update(OZ_MIN_EPI=float(floor), CLIP_MODE="soft", CLIP_SOFT_K=0.1)
    before = structural_proof_signature(vars(graph), opaque_references=(graph,))
    with pytest.raises(ValueError, match="requires a hard EPI chart"):
        execute_emission_to_dissonance_floor(graph, A, C, horizon=HORIZON)
    assert structural_proof_signature(vars(graph), opaque_references=(graph,)) == before
    assert not selector_calls


@pytest.mark.parametrize(
    ("policy", "message"),
    [
        ("OZ_MAX_DNFR", "pressure ceiling exceeded"),
        ("NAV_MAX_DNFR", "too high for stable transition"),
    ],
)
def test_refusal_preserves_earlier_commits_at_the_crossing(
    policy, message, selector_calls
):
    graph = _prepared(Fraction(1, 32))
    graph.graph[policy] = 0.4 if policy == "OZ_MAX_DNFR" else 0.1
    with pytest.raises(OperatorPreconditionError, match=message):
        execute_emission_to_dissonance_floor(graph, A, C, horizon=HORIZON)
    assert graph.graph["_t"] == 9 / 8
    assert tuple(_form(graph, n) for n in NODES) == (FLOOR, PEER_FORM, 89 / 256)
    assert all(
        graph.nodes[n]["_structural_lineage"]["activation_count"] == 1 for n in (A, C)
    )
    assert "_rng_jitter_progress" not in graph.nodes[C]
    proposals = [(call[0], call[1]) for call in selector_calls]
    if policy == "OZ_MAX_DNFR":
        assert _words(graph) == AL_WORDS and proposals == [(A, "OZ")]
        assert not graph.nodes[C].get("_oz_propagation")
        assert (_pressure(graph, A), _pressure(graph, C)) == (1 / 2, 1 / 32)
    else:
        assert _words(graph) == ((*AL_WORDS[0], "OZ"), *AL_WORDS[1:])
        assert proposals == [(A, "OZ"), (C, "NAV")]
        assert graph.nodes[C]["_oz_propagation"] == [OZ_EVENT]
        assert (_pressure(graph, A), _pressure(graph, C)) == (
            GAIN / 2,
            MATCHED_PRESSURE,
        )
