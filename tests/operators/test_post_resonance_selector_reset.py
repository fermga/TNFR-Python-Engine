"""Can the measured default selector distinguish opposite outcomes of Resonance?"""

import logging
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
from tnfr.dynamics.selectors import DefaultGlyphSelector
from tnfr.metrics.sense_index import get_Si_weights
from tnfr.operators import execute_competing_emission_with_resonance, network_stage
from tnfr.operators.dissonance_selection import _measured_default_proposal
from tnfr.operators.grammar_debt import read_grammar_state
from tnfr.operators.network_stage import TWO_PHASE_JACOBI
from tnfr.utils._structural_signature import structural_proof_signature

LOG = logging.getLogger(__name__)
CLOCK = Fraction(17, 16)
CAPACITY = 1 + 1 / (8 * math.pi)
POST_WORDS = (*AL_WORDS[:2], (*AL_WORDS[2], "RA"))


@pytest.fixture
def votes(monkeypatch):
    """Use the real prepared selector's optional trace on its single actual call."""
    select = DefaultGlyphSelector.select
    readings = []

    def observe(selector, snapshot, node):
        assert selector._prepared_graph is snapshot
        details = {}
        choice = select(selector, snapshot, node, _selection_details=details)
        primitives = _primitives(snapshot)
        readings.append(
            (
                node,
                snapshot.graph["_t"],
                primitives[NODES.index(node)][0],
                {
                    "choice": choice,
                    "details": details,
                    "norms": snapshot.graph["_sel_norms"].copy(),
                    "sense_weights": get_Si_weights(snapshot),
                    "capacity_phase_pressure": tuple(row[1:] for row in primitives),
                    "grammar": tuple(
                        read_grammar_state(snapshot.nodes[n]) for n in NODES
                    ),
                },
            )
        )
        return choice

    monkeypatch.setattr(DefaultGlyphSelector, "select", observe)
    return readings


def test_post_resonance_selector_cannot_distinguish_floor_sides(votes, monkeypatch):
    propose = network_stage._propose_resonance
    neighborhoods = []

    def observe_neighbors(snapshot, node, factors):
        proposal = propose(snapshot, node, factors)
        neighborhoods.append(
            (node, proposal.neighbors, proposal.neighbor_epi_mean, proposal.epi_before)
        )
        return proposal

    monkeypatch.setattr(network_stage, "_propose_resonance", observe_neighbors)
    post_readings = []
    for peer_form, predicted_form in (
        (1 / 8, 0.18806337926810784),
        (3 / 8, 0.2278521150410817),
    ):
        graph = _triangle(Fraction(1, 256), gap_a=Fraction(11, 256))
        graph.nodes[A]["theta"] = 2 * math.pi / 3
        graph.nodes[B].update(EPI=peer_form, theta=0.0)
        graph.nodes[C]["delta_nfr"] = 1 / 16
        graph.graph["COLLECT_RA_METRICS"] = True
        assert tuple(graph) == NODES
        edges = tuple(graph.edges(data="weight"))
        votes.clear()
        neighborhoods.clear()

        outcome = execute_competing_emission_with_resonance(
            graph, A, C, horizon=HORIZON
        )
        crossing = outcome.crossing
        assert crossing.source == C and crossing.exact_floor == FLOOR
        assert crossing.exact_crossing_delays == (Fraction(11, 64), Fraction(1, 16))
        episode = crossing.episode
        assert episode.targets == (A, C) and episode.nodes == NODES
        assert episode.start_time == 1 and episode.final_time == CLOCK
        assert episode.exact_rates == (1 / 4, 0, 1 / 16)
        assert episode.exact_epi_before == (
            FLOOR - Fraction(11, 256),
            peer_form,
            FLOOR - Fraction(1, 256),
        )
        a_at_hit = FLOOR - Fraction(7, 256)
        assert episode.exact_epi_after == (a_at_hit, peer_form, FLOOR)
        assert len(votes) == 1 and votes[0][:3] == (C, CLOCK, FLOOR)
        assert votes[0][3]["choice"] == crossing.decision.source_proposal == "RA"
        assert tuple(state.history for state in votes[0][3]["grammar"]) == AL_WORDS
        assert neighborhoods == [(C, (B,), peer_form, FLOOR)]
        stage = outcome.resonance
        assert (stage.glyph, stage.schedule, stage.nodes_processed) == (
            "RA",
            TWO_PHASE_JACOBI,
            1,
        )
        (metric,) = graph.graph["ra_metrics"]
        assert (metric["neighbors_influenced"], metric["epi_propagated"]) == (
            1,
            peer_form,
        )
        d = 1 / (2 * math.pi)
        assert predicted_form == (1 - d) * float(FLOOR) + d * peer_form
        assert (metric["epi_after"], metric["vf_after"]) == (predicted_form, CAPACITY)
        assert (predicted_form < FLOOR) == (peer_form < FLOOR)
        assert _primitives(graph) == (
            (a_at_hit, 0.5, 2 * math.pi / 3, 0.5),
            (peer_form, 6.0, 0.0, 0.0),
            (predicted_form, CAPACITY, 0.0, 1 / 16),
        )
        assert _words(graph) == POST_WORDS and graph.graph["_t"] == CLOCK
        assert tuple(graph.edges(data="weight")) == edges
        assert all(
            graph.nodes[n]["_structural_lineage"]["activation_count"] == 1
            for n in (A, C)
        )
        assert not graph.nodes[B].get("_emission_activated")
        assert all(not graph.nodes[n].get("_oz_propagation") for n in NODES)
        for key in ("since_EN", "since_AL"):
            assert graph.graph["history"][key] == dict.fromkeys(NODES, 0)

        # This owner recomputes population Si, prepares C and reads one proposal
        # on a detached graph. The result supplies no new live decision occasion.
        settled = structural_proof_signature(vars(graph), opaque_references=(graph,))
        assert _measured_default_proposal(graph, C) == "RA"
        assert (
            structural_proof_signature(vars(graph), opaque_references=(graph,))
            == settled
        )
        assert len(votes) == 2 and votes[1][:3] == (C, CLOCK, predicted_form)
        reading = votes[1][3]
        assert tuple(state.history for state in reading["grammar"]) == POST_WORDS
        details = reading["details"]
        assert (
            details["kind"] == "default"
            and details["base_candidate"] == reading["choice"]
        )
        assert reading["choice"] == "RA"
        sense, relative_pressure, acceleration = details["normalized_metrics"]
        alpha, beta, gamma = reading["sense_weights"]
        expected_sense = alpha * CAPACITY / 6 + beta * 2 / 3 + gamma * (1 - 1 / 8)
        assert sense == pytest.approx(expected_sense, rel=0, abs=2**-50)
        assert reading["norms"]["dnfr_max"] == 0.5 and relative_pressure == 1 / 8
        thresholds = dict(details["thresholds"])
        assert thresholds["si_lo"] < sense < thresholds["si_hi"]
        assert relative_pressure < thresholds["dnfr_hi"]
        assert details["acceleration_source"] == "solver_diagnostic"
        post_readings.append(reading)
        LOG.info(
            "B form=%s, C form=%s, Si=%s, relative pressure=%s, normalized acceleration=%s, proposal=%s",
            peer_form,
            predicted_form,
            sense,
            relative_pressure,
            acceleration,
            reading["choice"],
        )

    # Compare the actual prepared readings across the two distinct successors.
    assert post_readings[0] == post_readings[1]


def test_measured_default_read_distinguishes_a_pressure_band_change():
    graph = _triangle(Fraction(1, 128), floor=Fraction(7, 32))
    for pressure, expected in ((3 / 64, "RA"), (3 / 32, "NAV")):
        graph.nodes[C]["delta_nfr"] = pressure
        assert _measured_default_proposal(graph, C) == expected
