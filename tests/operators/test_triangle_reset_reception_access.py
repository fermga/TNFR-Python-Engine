"""Can a single strict EN at A read C's post-RA form on the full triangle?"""

import json
import math
from fractions import Fraction

import pytest

from tests.operators.test_dissonance_arrival_opportunity import _primitives
from tests.operators.test_emission_dissonance_floor import FLOOR, HORIZON, _words
from tests.operators.test_emission_triple_mutation import NODES, A, B, C
from tests.operators.test_post_resonance_selector_reset import CAPACITY, POST_WORDS
from tests.operators.test_triangle_reset_emission import (
    A_AT_HIT,
    _checkpoint,
    _prepared_triangle,
)
from tnfr.config.thresholds import DNFR_RECEPTION_MAX
from tnfr.operators import (
    ReceptionCompatibilityPolicy,
    execute_competing_emission_with_resonance,
    execute_eligible_reception_stage,
    observe_reception_compatibility,
)


@pytest.mark.parametrize(
    ("scale", "b_form", "offer", "verdict"),
    [
        (1, 1 / 8, True, "pressure_refusal"),
        (Fraction(1, 4), 1 / 8, True, "executed"),
        (Fraction(1, 4), 3 / 8, True, "executed"),
        (Fraction(1, 4), 1 / 8, False, "withheld"),
    ],
    ids=("original-pressure", "reset-read", "above-floor-read", "withheld"),
)
def test_triangle_post_resonance_reception_access(
    scale, b_form, offer, verdict, record_property
):
    graph = _prepared_triangle(b_form)
    edges = tuple(graph.edges(data="weight"))
    assert tuple(graph) == NODES and len(edges) == 3
    assert all(weight == 1 for _, _, weight in edges)
    p_a, p_c = float(scale / 2), float(scale / 16)
    graph.nodes[A]["delta_nfr"] = p_a
    graph.nodes[C]["delta_nfr"] = p_c
    policy = ReceptionCompatibilityPolicy(math.pi, 3 / 4)
    original = _checkpoint(graph)
    before = observe_reception_compatibility(graph, A, policy)
    assert before.candidates == (B, C) and before.candidate_capacities == (6.0, 1.0)
    assert before.selected_sources == (C,) and before.eligible
    assert _checkpoint(graph) == original
    clock = 1 + Fraction(1, 16) / scale
    first = execute_competing_emission_with_resonance(
        graph, A, C, horizon=HORIZON / scale
    )

    crossing = first.crossing
    assert crossing.source == C and crossing.exact_floor == FLOOR
    assert crossing.exact_crossing_delays == (Fraction(11, 64) / scale, clock - 1)
    assert crossing.episode.nodes == NODES and crossing.episode.targets == (A, C)
    assert crossing.episode.exact_rates == (p_a / 2, 0, p_c)
    assert crossing.episode.exact_epi_after == (A_AT_HIT, b_form, FLOOR)
    assert (
        crossing.episode.final_time == clock
        and crossing.decision.source_proposal == "RA"
    )
    assert first.resonance.glyph == "RA" and first.resonance.nodes_processed == 1
    assert first.continuation is None
    c_form = 0.18806337926810784 if b_form == 1 / 8 else 0.2278521150410817
    (ra,) = graph.graph["ra_metrics"]
    assert (ra["neighbors_influenced"], ra["epi_propagated"], ra["epi_after"]) == (
        1,
        b_form,
        c_form,
    )
    cut = _primitives(graph)
    assert cut == (
        (A_AT_HIT, 0.5, 2 * math.pi / 3, p_a),
        (b_form, 6.0, 0.0, 0.0),
        (c_form, CAPACITY, 0.0, p_c),
    )
    assert _words(graph) == POST_WORDS and graph.graph["_t"] == clock

    committed = _checkpoint(graph)
    access = observe_reception_compatibility(graph, A, policy)
    assert access.candidates == (B, C) and access.candidate_capacities == (
        6.0,
        CAPACITY,
    )
    assert access.candidate_phases == (0.0, 0.0)
    assert access.selected_sources == (C,) and access.eligible
    assert _checkpoint(graph) == committed
    assert graph.graph.get("DNFR_RECEPTION_MAX", DNFR_RECEPTION_MAX) == 0.15
    mix = 1 / (1 + math.pi)
    assert graph.graph["GLYPH_FACTORS"]["EN_mix"] == mix
    receiver_floor = (1 - mix) * float(A_AT_HIT) + mix * float(FLOOR)
    assert receiver_floor == 0.1792584806602991

    def receive():
        return execute_eligible_reception_stage(
            graph,
            A,
            policy,
            execution_kwargs={"track_sources": False, "validate_preconditions": True},
        )

    a_form = float(A_AT_HIT)
    words = POST_WORDS
    delivered_sources = ()
    if verdict == "pressure_refusal":
        assert offer and p_a >= DNFR_RECEPTION_MAX
        with pytest.raises(ValueError, match="EN precondition failed: DNFR"):
            receive()
    elif offer:
        assert p_a < DNFR_RECEPTION_MAX
        delivered = receive()
        assert delivered.executed and delivered.compatibility.selected_sources == (C,)
        (reading,) = delivered.stage_result.reception_observations
        delivered_sources = reading.source_nodes
        assert reading.node == A and delivered_sources == reading.neighbors == (C,)
        assert reading.source_selection_origin == "compatibility_policy"
        assert (
            reading.neighbor_epi_values == (c_form,)
            and reading.neighbor_epi_mean == c_form
        )
        a_form = (1 - mix) * float(A_AT_HIT) + mix * c_form
        assert (reading.target_epi_before, reading.target_epi_after) == (
            A_AT_HIT,
            a_form,
        )
        assert float(A_AT_HIT) < a_form < float(FLOOR)
        assert (a_form < receiver_floor) == (c_form < FLOOR)
        words = ((*POST_WORDS[0], "EN"), *POST_WORDS[1:])
    if verdict != "executed":
        assert _checkpoint(graph) == committed
    assert _words(graph) == words
    assert _primitives(graph) == ((a_form, *cut[0][1:]), *cut[1:])
    assert graph.graph["_t"] == clock and tuple(graph.edges(data="weight")) == edges
    assert all(
        graph.nodes[n]["_structural_lineage"]["activation_count"] == 1 for n in (A, C)
    )
    assert not graph.nodes[B].get("_emission_activated")
    record_property(
        "triangle_reception",
        json.dumps(
            {
                "scale": str(scale),
                "clock": str(clock),
                "b_form": b_form,
                "c_after_ra": c_form,
                "offer": offer,
                "initial_eligible_sources": before.selected_sources,
                "eligible_sources": access.selected_sources,
                "received_sources": delivered_sources,
                "verdict": verdict,
                "a_before": float(A_AT_HIT),
                "a_after": a_form,
                "a_transformed_floor": receiver_floor,
                "words": words,
            }
        ),
    )
