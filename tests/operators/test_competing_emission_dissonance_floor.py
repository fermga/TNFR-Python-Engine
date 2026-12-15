"""Which emitting node first earns a decision at a common Dissonance floor?"""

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
from tests.operators.test_emission_dissonance_floor import (
    AL_WORDS,
    FLOOR,
    HELD_RATES,
    HORIZON,
    PEER_FORM,
    _pressure,
    _words,
)
from tests.operators.test_emission_episode_admission import _form, _state
from tests.operators.test_emission_triple_mutation import NODES, A, B, C
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_THETA, ALIAS_VF
from tnfr.operators import (
    dissonance_selection,
    execute_competing_emission_to_dissonance_floor,
)
from tnfr.operators.grammar_debt import read_grammar_state
from tnfr.operators.preconditions import OperatorPreconditionError
from tnfr.utils._structural_signature import structural_proof_signature

LOG = logging.getLogger(__name__)
CONTROL_FLOOR = Fraction(3, 16)


def _triangle(gap_c, *, floor=FLOOR, gap_a=Fraction(1, 32)):
    graph = _prepare_offer(1 / 2)
    if floor != FLOOR:
        graph.graph["OZ_MIN_EPI"] = float(floor)
    for node, gap in ((A, gap_a), (C, gap_c)):
        initial = floor - gap
        graph.nodes[node]["EPI"] = float(initial)
        assert Fraction(_form(graph, node)) == initial
    return graph


@pytest.fixture
def offers(monkeypatch):
    """Record the live word, form and pressure before each real proposal."""
    calls = []
    measure = dissonance_selection._measured_default_proposal

    def observe(graph, node):
        proposal = measure(graph, node)
        calls.append(
            (
                node,
                proposal,
                graph.graph["_t"],
                _form(graph, node),
                _pressure(graph, node),
                _words(graph),
            )
        )
        return proposal

    monkeypatch.setattr(dissonance_selection, "_measured_default_proposal", observe)
    return calls


@pytest.mark.parametrize(
    ("gap_c", "delay_c", "winner", "end", "cut"),
    [
        (
            Fraction(1, 128),
            Fraction(1, 4),
            A,
            Fraction(9, 8),
            (FLOOR, PEER_FORM, FLOOR - Fraction(1, 256)),
        ),
        (
            Fraction(1, 512),
            Fraction(1, 16),
            C,
            Fraction(17, 16),
            (FLOOR - Fraction(1, 64), PEER_FORM, FLOOR),
        ),
    ],
    ids=("first-A", "first-C"),
)
def test_first_emitter_decision_changes_with_initial_receiver_form(
    gap_c, delay_c, winner, end, cut, offers
):
    graph = _triangle(gap_c)
    edges = tuple(graph.edges(data="weight"))
    result = execute_competing_emission_to_dissonance_floor(
        graph, A, C, horizon=HORIZON
    )
    episode = result.episode
    decision = result.decision
    pressures = tuple(_pressure(graph, n) for n in NODES)
    LOG.info(
        "source=%s, clock=%s, EPI=%s, offers=%s, final pressures=%s",
        result.source,
        graph.graph["_t"],
        episode.exact_epi_after,
        offers,
        pressures,
    )
    assert result.source == winner and result.exact_floor == FLOOR
    assert result.exact_crossing_delays == (Fraction(1, 8), delay_c)
    assert episode.nodes == NODES and episode.targets == (A, C)
    assert episode.exact_epi_before == (
        FLOOR - Fraction(1, 32),
        PEER_FORM,
        FLOOR - gap_c,
    )
    assert episode.start_time == 1 and episode.final_time == graph.graph["_t"] == end
    assert episode.exact_rates == HELD_RATES
    assert episode.exact_epi_after == tuple(_form(graph, n) for n in NODES) == cut
    assert episode.effective_boosts == ((end - 1) / 4, (end - 1) / 32)
    flow = episode.flow_result
    assert flow.positive_flow_interval_indices == (0,)
    assert flow.all_positive_flow_intervals_binary64_held_pressure_identified
    assert flow.pressure_refresh_callback_invocations == 0 and flow.events == ()
    assert all(
        graph.nodes[n]["_structural_lineage"]["activation_count"] == 1 for n in (A, C)
    )
    assert not graph.nodes[B].get("_emission_activated")
    assert (
        graph.graph["history"]["since_AL"]
        == graph.graph["history"]["since_EN"]
        == dict.fromkeys(NODES, 0)
    )
    assert tuple(get_attr(graph.nodes[n], ALIAS_VF) for n in NODES) == (0.5, 6, 1)
    assert tuple(get_attr(graph.nodes[n], ALIAS_THETA) for n in NODES) == (
        0,
        2 * math.pi / 3,
        0,
    )
    assert tuple(graph.edges(data="weight")) == edges
    assert not any(graph.nodes[n].get("_oz_propagation") for n in (A, B))
    if winner == A:
        source_word = (*AL_WORDS[0], "OZ")
        assert offers == [
            (A, "OZ", end, FLOOR, 0.5, AL_WORDS),
            (C, "NAV", end, cut[2], MATCHED_PRESSURE, (source_word, *AL_WORDS[1:])),
        ]
        assert decision.source_proposal == decision.source_stage.glyph == "OZ"
        assert decision.source_stage.nodes_processed == 1
        assert decision.source_stage.dissonance_contributions == (decision.arrival,)
        assert (decision.arrival.source, decision.arrival.neighbor) == (A, C)
        assert decision.arrival.event() == OZ_EVENT
        assert graph.nodes[C]["_oz_propagation"] == [OZ_EVENT]
        assert decision.receiver_proposal == decision.receiver_applied == "NAV"
        assert _words(graph) == (source_word, AL_WORDS[1], (*AL_WORDS[2], "NAV"))
        assert read_grammar_state(graph.nodes[A]).u2_debt == 1
        assert pressures[:2] == (GAIN / 2, 0)
        factors = graph.graph["GLYPH_FACTORS"]
        midpoint = (1 - factors["NAV_eta"]) * MATCHED_PRESSURE + factors["NAV_eta"]
        assert abs(pressures[2] - midpoint) <= factors["NAV_jitter"]
        assert pressures[2] > MATCHED_PRESSURE
    else:
        assert offers == [(C, "RA", end, FLOOR, 1 / 32, AL_WORDS)]
        assert decision.source_proposal == "RA" and decision.source_stage is None
        assert (
            decision.arrival
            is decision.receiver_proposal
            is decision.receiver_applied
            is None
        )
        assert not graph.nodes[C].get("_oz_propagation")
        assert _words(graph) == AL_WORDS and pressures == (0.5, 0, 1 / 32)


@pytest.mark.parametrize("reverse_nodes", [False, True])
@pytest.mark.parametrize("targets", [(A, C), (C, A)])
def test_arrival_order_is_independent_of_candidate_and_graph_traversal(
    reverse_nodes, targets, offers
):
    graph = _triangle(Fraction(1, 1024), floor=CONTROL_FLOOR)
    if reverse_nodes:
        reversed_graph = type(graph)()
        reversed_graph.graph.update(graph.graph)
        reversed_graph.add_nodes_from((n, graph.nodes[n]) for n in reversed(NODES))
        reversed_graph.add_edges_from(graph.edges(data=True))
        graph = reversed_graph
    result = execute_competing_emission_to_dissonance_floor(
        graph, *targets, horizon=1 / 32
    )
    assert result.source == C and result.decision.source_proposal == "RA"
    assert result.episode.final_time == 1 + Fraction(1, 32)
    assert result.episode.targets == targets
    assert dict(zip(targets, result.exact_crossing_delays, strict=True)) == {
        A: Fraction(1, 8),
        C: Fraction(1, 32),
    }
    assert offers == [(C, "RA", 1 + Fraction(1, 32), CONTROL_FLOOR, 1 / 32, AL_WORDS)]


@pytest.mark.parametrize("targets", [(A, C), (C, A)])
@pytest.mark.parametrize("horizon", [Fraction(1, 16), Fraction(1, 8), HORIZON])
def test_equal_delays_refuse_before_any_episode(targets, horizon, monkeypatch, offers):
    graph = _triangle(Fraction(1, 256), floor=CONTROL_FLOOR)
    before = structural_proof_signature(vars(graph), opaque_references=(graph,))

    def unexpected(*args, **kwargs):
        pytest.fail("A tied crossing started an Emission")

    monkeypatch.setattr(dissonance_selection, "execute_emission_episode", unexpected)
    with pytest.raises(ValueError):
        execute_competing_emission_to_dissonance_floor(graph, *targets, horizon=horizon)
    assert structural_proof_signature(vars(graph), opaque_references=(graph,)) == before
    assert not offers


def test_horizon_with_two_future_hits_completes_only_emission(offers):
    graph = _triangle(Fraction(1, 128), floor=CONTROL_FLOOR)
    duration = Fraction(1, 16)
    result = execute_competing_emission_to_dissonance_floor(
        graph, C, A, horizon=duration
    )
    assert result.source is result.decision is None
    assert result.exact_crossing_delays == (Fraction(1, 4), Fraction(1, 8))
    assert graph.graph["_t"] == 1 + duration and _words(graph) == AL_WORDS
    assert tuple(_form(graph, n) for n in NODES) == (
        CONTROL_FLOOR - Fraction(1, 64),
        PEER_FORM,
        CONTROL_FLOOR - Fraction(3, 512),
    )
    assert not offers


def test_later_row_cannot_round_onto_winners_floor(offers):
    graph = _triangle(Fraction(1, 128), floor=CONTROL_FLOOR)
    initial = math.nextafter(float(CONTROL_FLOOR), -math.inf)
    gap = CONTROL_FLOOR - Fraction(initial)
    rate = math.nextafter(float(8 * gap), 0.0)
    graph.nodes[C].update(EPI=initial, delta_nfr=rate)
    actual = Fraction(initial) + Fraction(rate) / 8
    assert actual < CONTROL_FLOOR and float(actual) == float(CONTROL_FLOOR)
    before = _state(graph)
    with pytest.raises(ValueError):
        execute_competing_emission_to_dissonance_floor(graph, A, C, horizon=HORIZON)
    assert _state(graph) == before and not offers


@pytest.mark.parametrize("invalid", ["already-at-floor", "zero-rate", "inexact-hit"])
def test_invalid_second_candidate_cannot_be_ignored(invalid, offers):
    graph = _triangle(Fraction(1, 128), floor=CONTROL_FLOOR)
    if invalid == "already-at-floor":
        graph.nodes[C]["EPI"] = float(CONTROL_FLOOR)
    elif invalid == "zero-rate":
        graph.nodes[C]["delta_nfr"] = 0
    else:
        graph.nodes[C]["delta_nfr"] = 3 / 16
        assert Fraction(1, 128) / Fraction(3, 16) == Fraction(1, 24)
    before = _state(graph)
    with pytest.raises(ValueError):
        execute_competing_emission_to_dissonance_floor(graph, A, C, horizon=HORIZON)
    assert _state(graph) == before and not offers


@pytest.mark.parametrize(
    ("policy", "ceiling", "message"),
    [
        ("OZ_MAX_DNFR", 0.4, "pressure ceiling exceeded"),
        ("NAV_MAX_DNFR", 0.1, "too high for stable transition"),
    ],
)
def test_race_retains_the_last_committed_stage_on_refusal(
    policy, ceiling, message, offers
):
    graph = _triangle(Fraction(1, 128), floor=CONTROL_FLOOR)
    graph.graph[policy] = ceiling
    with pytest.raises(OperatorPreconditionError, match=message):
        execute_competing_emission_to_dissonance_floor(graph, C, A, horizon=HORIZON)
    assert graph.graph["_t"] == 9 / 8
    assert tuple(_form(graph, n) for n in NODES) == (
        CONTROL_FLOOR,
        PEER_FORM,
        CONTROL_FLOOR - Fraction(1, 256),
    )
    if policy == "OZ_MAX_DNFR":
        assert [o[:2] for o in offers] == [(A, "OZ")]
        assert _words(graph) == AL_WORDS and not graph.nodes[C].get("_oz_propagation")
        assert (_pressure(graph, A), _pressure(graph, C)) == (1 / 2, 1 / 32)
    else:
        assert [o[:2] for o in offers] == [(A, "OZ"), (C, "NAV")]
        assert _words(graph) == ((*AL_WORDS[0], "OZ"), *AL_WORDS[1:])
        assert graph.nodes[C]["_oz_propagation"] == [OZ_EVENT]
        assert (_pressure(graph, A), _pressure(graph, C)) == (
            GAIN / 2,
            MATCHED_PRESSURE,
        )
    assert "_rng_jitter_progress" not in graph.nodes[C]
