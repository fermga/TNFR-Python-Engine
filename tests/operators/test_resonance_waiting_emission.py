"""Can an opportunity opened by actual Resonance realize a waiting Emission?"""

import logging
import math
from fractions import Fraction

import pytest

from tests.operators import test_emission_episode_admission as admission
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_SI
from tnfr.dynamics import selectors
from tnfr.operators import (
    dissonance_selection,
    execute_competing_emission_with_resonance,
    execute_resonance_waiting_emission,
    observe_emission_episode,
    waiting_emission,
)
from tnfr.operators.grammar_debt import (
    read_grammar_state,
    reset_grammar_state_from_history,
)
from tnfr.utils._structural_signature import structural_proof_signature

LOG = logging.getLogger(__name__)
A, C = admission.NODES
FLOOR = Fraction(15, 32)
CEILING = Fraction(1, 2)
HORIZON = Fraction(3, 16)
CLOCK = Fraction(17, 16)
CAPACITY = 1 + 1 / (8 * math.pi)
GAIN = CAPACITY / 16
INITIAL = ("AL", "IL")
AFTER_AL = (*INITIAL, "AL")
AFTER_RA = (*AFTER_AL, "RA")


def _pair(a_form, *, waiting=2):
    graph = admission._graph()
    graph.graph.update(
        _t=1.0,
        OZ_MIN_EPI=float(FLOOR),
        VALIDATE_OPERATOR_PRECONDITIONS=True,
        OZ_NOISE_MODE=False,
        COLLECT_RA_METRICS=True,
        AL_MAX_LAG=2,
        EN_MAX_LAG=3,
        glyph_selector=selectors.DefaultGlyphSelector(),
    )
    graph.graph["history"]["since_AL"][C] = waiting
    graph.graph["GLYPH_FACTORS"].update(AL_boost=GAIN, IL_dnfr_factor=0.0)
    graph.graph["IL_PRECONDITIONS"]["activity_policy"] = "event_domain"
    for node, form, capacity, pressure in (
        (A, a_form, 4, 1 / 4),
        (C, FLOOR - Fraction(1, 512), 1, 1 / 32),
    ):
        data = graph.nodes[node]
        data.update(
            EPI=float(form),
            nu_f=float(capacity),
            delta_nfr=pressure,
            glyph_history=list(INITIAL),
        )
        reset_grammar_state_from_history(data)
    return graph


def _words(graph):
    return tuple(read_grammar_state(graph.nodes[node]).history for node in (A, C))


def _counts(graph):
    return tuple(
        tuple(graph.graph["history"][key][node] for node in (A, C))
        for key in ("since_AL", "since_EN")
    )


def _activations(graph):
    return tuple(
        graph.nodes[n]["_structural_lineage"]["activation_count"] for n in (A, C)
    )


@pytest.mark.parametrize(
    ("a_form", "reset", "candidate", "completes"),
    [
        (Fraction(1, 8), 0.4239876722554044, 0.48897446824121527, True),
        (Fraction(11, 32), 0.45880281605675655, 0.5237896120425674, False),
    ],
    ids=("deeper", "shallower"),
)
def test_fresh_resonance_opens_a_waiting_emission_opportunity(
    a_form, reset, candidate, completes, monkeypatch
):
    graph = _pair(a_form)
    a_at_hit = a_form + Fraction(1, 16)
    assert get_attr(graph.nodes[A], ALIAS_SI) == 0
    assert _counts(graph) == ((0, 2), (0, 0))
    # Read the actual crossing vote and the native terminal dispatch boundary.
    # The real selector, grammar, peer and completion retain their bindings.
    measure = dissonance_selection._measured_default_proposal
    batch = selectors._apply_last_waiting_emission_batch
    votes, visits, admitted = [], [], []

    def observe_vote(live, node):
        choice = measure(live, node)
        votes.append((node, choice, live.graph["_t"], _words(live)))
        return choice

    def observe_visit(live, history, pair, complete):
        assert live is graph and history is graph.graph["history"]
        assert pair == (A, C) and _words(live) == (AFTER_AL, AFTER_RA)
        assert _activations(live) == (1, 1) and _counts(live) == ((0, 2), (0, 0))
        assert live.graph["_t"] == CLOCK
        assert tuple(admission._form(live, n) for n in pair) == (a_at_hit, reset)
        assert get_attr(live.nodes[A], ALIAS_SI) == pytest.approx(0.9417004454081352)
        assert get_attr(live.nodes[C], ALIAS_SI) == pytest.approx(0.4313477173988481)
        visits.append(live.graph["_t"])

        def observe_admission(peer_glyph, window, since_al, since_en, en_max):
            assert peer_glyph == "IL" and _words(live) == ((*AFTER_AL, "IL"), AFTER_RA)
            assert since_al is history["since_AL"] and since_en is history["since_EN"]
            assert _counts(live) == ((1, 3), (1, 1))
            assert live.nodes[A]["delta_nfr"] == 0.0
            assert live.nodes[C]["delta_nfr"] == 1 / 32
            assert live.nodes[C]["nu_f"] == CAPACITY
            admitted.append(peer_glyph)
            return complete(peer_glyph, window, since_al, since_en, en_max)

        return batch(live, history, pair, observe_admission)

    monkeypatch.setattr(
        dissonance_selection, "_measured_default_proposal", observe_vote
    )
    monkeypatch.setattr(selectors, "_apply_last_waiting_emission_batch", observe_visit)
    if completes:
        result = execute_resonance_waiting_emission(graph, horizon=HORIZON)
        first = result.crossing.crossing
        assert result.crossing.resonance.glyph == "RA"
        assert first.source == C and first.decision.source_proposal == "RA"
        assert first.exact_crossing_delays == (FLOOR - a_form, Fraction(1, 16))
        assert first.episode.targets == (A, C) and first.episode.final_time == CLOCK
        assert first.episode.exact_epi_after == (a_at_hit, FLOOR)
        second = result.emission
        reading = observe_emission_episode(second)
        assert second.nodes == (A, C) and second.targets == (C,)
        assert reading.exact_start_time == CLOCK and reading.exact_duration == 2
        assert reading.exact_end_time == graph.graph["_t"] == Fraction(49, 16)
        assert reading.exact_held_rates == (0, Fraction(CAPACITY) / 32)
        assert second.effective_boosts == (GAIN,)
        assert second.exact_epi_before == (a_at_hit, reset)
        assert second.exact_epi_after == (a_at_hit, candidate)
        assert tuple(graph.nodes[C]["epi_time_history"]) == (
            (CLOCK, reset),
            (Fraction(49, 16), candidate),
        )
        assert FLOOR < candidate < CEILING
        assert _activations(graph) == (1, 2) and _counts(graph) == ((1, 0), (1, 1))
        assert _words(graph) == ((*AFTER_AL, "IL"), (*AFTER_RA, "AL"))
        assert admission._form(graph, C) == candidate
    else:
        with pytest.raises(ValueError, match="latent state throughout the hold"):
            execute_resonance_waiting_emission(graph, horizon=HORIZON)
        assert Fraction(reset) + Fraction(GAIN) > CEILING
        assert graph.graph["_t"] == CLOCK and admission._form(graph, C) == reset
        assert _activations(graph) == (1, 1) and _counts(graph) == ((1, 3), (1, 1))
        assert _words(graph) == ((*AFTER_AL, "IL"), AFTER_RA)
    assert votes == [(C, "RA", CLOCK, (AFTER_AL, AFTER_AL))]
    assert visits == [CLOCK] and admitted == ["IL"]
    (metric,) = graph.graph["ra_metrics"]
    assert metric["operator"] == "RA" and metric["neighbors_influenced"] == 1
    assert metric["epi_propagated"] == a_at_hit and metric["epi_before"] == FLOOR
    assert metric["epi_after"] == reset < FLOOR and metric["vf_after"] == CAPACITY
    assert candidate == reset + GAIN and Fraction(GAIN) / (Fraction(CAPACITY) / 32) == 2
    assert admission._form(graph, A) == a_at_hit and graph.nodes[A]["delta_nfr"] == 0
    LOG.info(
        "A start=%s, C after RA=%s, C proposed endpoint=%s, completion=%s, C actual EPI=%s, clock=%s, waits=%s",
        a_form,
        reset,
        candidate,
        completes,
        admission._form(graph, C),
        graph.graph["_t"],
        _counts(graph),
    )


def test_old_resonance_does_not_open_a_visit_after_a_horizon_only_stop():
    graph = _pair(Fraction(1, 4))
    # Keep the next short, exact AL patch representable after a genuine RA.
    graph.graph["GLYPH_FACTORS"]["RA_vf_amplification"] = 1.0
    previous = execute_competing_emission_with_resonance(graph, A, C, horizon=HORIZON)
    assert previous.crossing.source == C and previous.resonance.glyph == "RA"
    assert _words(graph) == (AFTER_AL, AFTER_RA)
    result = execute_resonance_waiting_emission(graph, horizon=1 / 64)
    assert (
        result.crossing.crossing.source
        is result.crossing.resonance
        is result.emission
        is None
    )
    assert graph.graph["_t"] == CLOCK + Fraction(1, 64)
    assert _counts(graph) == ((0, 2), (0, 0)) and len(graph.graph["ra_metrics"]) == 1
    assert _words(graph) == ((*AFTER_AL, "AL"), (*AFTER_RA, "AL"))


def test_first_member_resonance_does_not_open_the_last_members_visit():
    graph = _pair(Fraction(7, 16))
    graph.nodes[A].update(
        nu_f=1.0, delta_nfr=1 / 32, EPI=float(FLOOR - Fraction(1, 1024))
    )
    graph.nodes[C].update(nu_f=4.0, delta_nfr=1 / 4, EPI=0.25)
    result = execute_resonance_waiting_emission(graph, horizon=1 / 8)
    assert (
        result.crossing.crossing.source == A and result.crossing.resonance.glyph == "RA"
    )
    assert result.emission is None and _words(graph) == (AFTER_RA, AFTER_AL)
    assert _counts(graph) == ((0, 2), (0, 0)) and _activations(graph) == (1, 1)


def test_fresh_resonance_and_not_due_terminal_cannot_create_waiting_al():
    graph = _pair(Fraction(7, 32), waiting=1)
    with pytest.raises(ValueError, match="waiting-driven AL request"):
        execute_resonance_waiting_emission(graph, horizon=1 / 8)
    assert _words(graph) == ((*AFTER_AL, "IL"), AFTER_RA)
    assert graph.graph["_t"] == CLOCK and _counts(graph) == ((1, 2), (1, 1))
    assert _activations(graph) == (1, 1)


def test_nonunit_pair_refuses_before_a_crossing():
    graph = _pair(Fraction(7, 32))
    graph.edges[A, C]["weight"] = 0.5

    # NetworkX may cache a read-only degree view while checking a pair.
    def state():
        return structural_proof_signature(
            (graph.graph, tuple(graph.nodes(data=True)), tuple(graph.edges(data=True))),
            opaque_references=(graph,),
        )

    before = state()
    with pytest.raises(ValueError, match="unit pair"):
        execute_resonance_waiting_emission(graph, horizon=1 / 8)
    assert state() == before


def test_visit_refuses_a_different_selector_before_publishing_sense():
    graph = _pair(Fraction(9, 32))
    graph.graph["glyph_selector"] = selectors.ParametricGlyphSelector()
    with pytest.raises(TypeError, match="requires the default selector"):
        execute_resonance_waiting_emission(graph, horizon=1 / 8)
    assert _words(graph) == (AFTER_AL, AFTER_RA) and _counts(graph) == ((0, 2), (0, 0))
    assert graph.graph["_t"] == CLOCK
    assert tuple(get_attr(graph.nodes[node], ALIAS_SI) for node in (A, C)) == (0, 1)


def test_failed_sense_publication_restores_the_complete_post_resonance_graph(
    monkeypatch,
):
    graph = _pair(Fraction(5, 32))
    crossing = waiting_emission.execute_competing_emission_with_resonance
    publish = waiting_emission.set_attr
    post_ra, written = [], []

    def capture_cut(*args, **kwargs):
        result = crossing(*args, **kwargs)
        assert _words(graph) == (AFTER_AL, AFTER_RA)
        post_ra.append(
            structural_proof_signature(vars(graph), opaque_references=(graph,))
        )
        return result

    def fail_after_second_write(data, aliases, value):
        publish(data, aliases, value)
        written.append(get_attr(data, aliases))
        if data is graph.nodes[C]:
            raise RuntimeError("forced failure after the second Si write")

    monkeypatch.setattr(
        waiting_emission, "execute_competing_emission_with_resonance", capture_cut
    )
    monkeypatch.setattr(waiting_emission, "set_attr", fail_after_second_write)
    with pytest.raises(RuntimeError, match="second Si write"):
        execute_resonance_waiting_emission(graph, horizon=1 / 8)
    assert len(written) == 2 and written[0] > 0.5 and written[1] < 0.5
    assert post_ra == [
        structural_proof_signature(vars(graph), opaque_references=(graph,))
    ]
