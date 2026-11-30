"""Can a fresh Resonance reset address one Reception on its own triangle?"""

import json
import math
from fractions import Fraction

import pytest

from tests.operators.test_dissonance_arrival_opportunity import _primitives
from tests.operators.test_emission_dissonance_floor import (
    AL_WORDS,
    FLOOR,
    HORIZON,
    _words,
)
from tests.operators.test_emission_triple_mutation import NODES, A, B, C
from tests.operators.test_post_resonance_selector_reset import CAPACITY, POST_WORDS
from tests.operators.test_triangle_reset_emission import (
    A_AT_HIT,
    _checkpoint,
    _prepared_triangle,
)
from tnfr.dynamics.selectors import DefaultGlyphSelector
from tnfr.operators import (
    ReceptionCompatibilityPolicy,
    dissonance_selection,
    execute_competing_emission_with_resonance,
    network_stage,
    observe_reception_compatibility,
)
from tnfr.operators.network_stage import TWO_PHASE_JACOBI

POLICY = ReceptionCompatibilityPolicy(math.pi, 3 / 4)
CLOCK = Fraction(5, 4)
LIMIT = 4 * HORIZON
LOW_C = 0.18806337926810784
HIGH_C = 0.2278521150410817
RECEIVED_A = 0.17637634769110283


def _receptive_triangle(b_form):
    graph = _prepared_triangle(b_form)
    graph.nodes[A]["delta_nfr"] = 1 / 8
    graph.nodes[C]["delta_nfr"] = 1 / 64
    return graph


@pytest.mark.parametrize(
    ("b_form", "policy", "post_c", "received"),
    [
        (1 / 8, POLICY, LOW_C, True),
        (3 / 8, POLICY, HIGH_C, False),
        (1 / 8, None, LOW_C, False),
    ],
    ids=("addressed-reset", "above-floor", "withheld-reset"),
)
def test_fresh_reset_addresses_reception(
    b_form, policy, post_c, received, monkeypatch, record_property
):
    graph = _receptive_triangle(b_form)
    edges = tuple(graph.edges(data="weight"))
    assert tuple(graph) == NODES and len(edges) == 3
    assert all(weight == 1 for _, _, weight in edges)
    choices, receptions = [], []
    select = DefaultGlyphSelector.select
    propose = network_stage._propose_reception

    def observe_choice(selector, snapshot, node, **kwargs):
        choice = select(selector, snapshot, node, **kwargs)
        choices.append((node, choice, snapshot.graph["_t"], _words(snapshot)))
        return choice

    def observe_reception(snapshot, node, factors, **kwargs):
        proposal = propose(snapshot, node, factors, **kwargs)
        receptions.append((node, snapshot.graph["_t"], proposal.neighbors))
        return proposal

    monkeypatch.setattr(DefaultGlyphSelector, "select", observe_choice)
    monkeypatch.setattr(network_stage, "_propose_reception", observe_reception)
    result = execute_competing_emission_with_resonance(
        graph, A, C, horizon=LIMIT, reset_reception_policy=policy
    )
    crossing = result.crossing
    assert crossing.source == C and crossing.exact_floor == FLOOR
    assert crossing.exact_crossing_delays == (Fraction(11, 16), Fraction(1, 4))
    assert (
        crossing.decision.source_proposal == "RA" and crossing.decision.arrival is None
    )
    assert crossing.episode.nodes == NODES and crossing.episode.targets == (A, C)
    assert (crossing.episode.start_time, crossing.episode.final_time) == (1, CLOCK)
    assert crossing.episode.exact_epi_after == (A_AT_HIT, b_form, FLOOR)
    assert crossing.episode.exact_rates == (Fraction(1, 16), 0, Fraction(1, 64))
    assert choices == [(C, "RA", CLOCK, AL_WORDS)]
    assert result.resonance.glyph == "RA" and result.resonance.nodes_processed == 1
    (ra,) = graph.graph["ra_metrics"]
    assert (ra["neighbors_influenced"], ra["epi_propagated"], ra["epi_after"]) == (
        1,
        b_form,
        post_c,
    )
    assert result.continuation is None

    final_a = RECEIVED_A if received else float(A_AT_HIT)
    assert _primitives(graph) == (
        (final_a, 0.5, 2 * math.pi / 3, 1 / 8),
        (b_form, 6.0, 0.0, 0.0),
        (post_c, CAPACITY, 0.0, 1 / 64),
    )
    words = ((*POST_WORDS[0], "EN"), *POST_WORDS[1:]) if received else POST_WORDS
    assert _words(graph) == words
    assert receptions == ([(A, CLOCK, (C,))] if received else [])
    assert graph.graph["_t"] == CLOCK and tuple(graph.edges(data="weight")) == edges
    for node in (A, C):
        assert graph.nodes[node]["_structural_lineage"]["activation_count"] == 1
    assert not graph.nodes[B].get("_emission_activated")
    for counter in ("since_AL", "since_EN"):
        assert graph.graph["history"][counter] == dict.fromkeys(NODES, 0)
    settled = _checkpoint(graph)
    dispatch = result.reception
    assert (dispatch is not None) is received
    if received:
        assert dispatch.executed and dispatch.compatibility.node == A
        assert dispatch.compatibility.selected_sources == (C,)
        stage = dispatch.stage_result
        assert (stage.glyph, stage.nodes_processed, stage.schedule) == (
            "EN",
            1,
            TWO_PHASE_JACOBI,
        )
        (reading,) = stage.reception_observations
        assert reading.node == A and reading.source_nodes == reading.neighbors == (C,)
        assert (
            reading.neighbor_epi_values == (post_c,)
            and not reading.source_tracking_enabled
        )
        assert reading.source_selection_origin == "compatibility_policy"
        assert (reading.target_epi_before, reading.target_epi_after) == (
            A_AT_HIT,
            final_a,
        )
    assert result.reception is dispatch and _checkpoint(graph) == settled
    record_property(
        "addressed_reception",
        json.dumps(
            {
                "b_form": b_form,
                "rule_enabled": policy is not None,
                "clock": str(Fraction(graph.graph["_t"])),
                "winner": crossing.source,
                "receiver": dispatch.compatibility.node if received else None,
                "observed_sources": (
                    dispatch.compatibility.selected_sources if received else ()
                ),
                "epi": [float(row[0]) for row in _primitives(graph)],
                "words": _words(graph),
                "selector_calls": len(choices),
            }
        ),
    )


def test_addressed_rejection_preserves_post_resonance_graph(monkeypatch):
    graph = _prepared_triangle(1 / 8)
    execute_ra = dissonance_selection.execute_neighbor_stage
    committed = []

    def retain_ra(*args, **kwargs):
        stage = execute_ra(*args, **kwargs)
        assert stage.glyph == "RA" and stage.nodes_processed == 1
        committed.append(_checkpoint(graph))
        return stage

    monkeypatch.setattr(dissonance_selection, "execute_neighbor_stage", retain_ra)
    with pytest.raises(ValueError, match="EN precondition failed: DNFR"):
        execute_competing_emission_with_resonance(
            graph, A, C, horizon=HORIZON, reset_reception_policy=POLICY
        )
    assert committed == [_checkpoint(graph)]
    assert graph.graph["_t"] == Fraction(17, 16) and _words(graph) == POST_WORDS
    assert tuple(row[0] for row in _primitives(graph)) == (A_AT_HIT, 1 / 8, LOW_C)


def test_conflicting_reset_actions_reject_before_crossing():
    graph = _receptive_triangle(1 / 8)
    before = _checkpoint(graph)
    with pytest.raises(ValueError):
        execute_competing_emission_with_resonance(
            graph,
            A,
            C,
            horizon=LIMIT,
            resume_on_reset=True,
            reset_reception_policy=POLICY,
        )
    assert _checkpoint(graph) == before


def test_two_eligible_receivers_leave_the_reset_undelivered():
    graph = _receptive_triangle(1 / 8)
    policy = ReceptionCompatibilityPolicy(math.pi, 7 / 8)
    result = execute_competing_emission_with_resonance(
        graph, A, C, horizon=LIMIT, reset_reception_policy=policy
    )
    assert result.crossing.source == C and result.resonance.glyph == "RA"
    assert result.reception is None and result.continuation is None
    for candidate in (A, B):
        access = observe_reception_compatibility(graph, candidate, policy)
        assert access.selected_sources == (C,)
    assert _words(graph) == POST_WORDS and graph.graph["_t"] == CLOCK
    assert tuple(row[0] for row in _primitives(graph)) == (A_AT_HIT, 1 / 8, LOW_C)
