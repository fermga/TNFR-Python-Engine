"""Does the first emitter's selected Resonance read its phase-compatible peer?"""

import logging
import math
from fractions import Fraction

import pytest

from tests.operators.test_competing_emission_dissonance_floor import (
    CONTROL_FLOOR,
    _triangle,
)
from tests.operators.test_dissonance_arrival_opportunity import _primitives
from tests.operators.test_emission_dissonance_floor import (
    AL_WORDS,
    FLOOR,
    HELD_RATES,
    PEER_FORM,
    _words,
)
from tests.operators.test_emission_triple_mutation import NODES, A, B, C
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_SI
from tnfr.dynamics.selectors import DefaultGlyphSelector
from tnfr.errors import TNFRValueError
from tnfr.metrics.sense_index import get_Si_weights
from tnfr.operators import (
    execute_competing_emission_to_dissonance_floor,
    execute_competing_emission_with_resonance,
    network_stage,
)
from tnfr.operators.network_stage import TWO_PHASE_JACOBI
from tnfr.utils._structural_signature import structural_proof_signature

LOG = logging.getLogger(__name__)


@pytest.fixture
def selections(monkeypatch):
    """Read the measured graph passed to the real default selector."""
    select = DefaultGlyphSelector.select
    calls = []

    def observe(selector, graph, node, **kwargs):
        choice = select(selector, graph, node, **kwargs)
        calls.append(
            (
                node,
                choice,
                graph.graph["_t"],
                _words(graph),
                get_attr(graph.nodes[node], ALIAS_SI),
            )
        )
        return choice

    monkeypatch.setattr(DefaultGlyphSelector, "select", observe)
    return calls


@pytest.mark.parametrize(
    ("aligned", "expected_form"),
    [(A, 0.19502640802837828), (B, 0.22287852306945996)],
    ids=("aligned-A", "aligned-B"),
)
def test_phase_compatible_neighbor_controls_selected_resonance(
    aligned, expected_form, selections, monkeypatch
):
    graph = _triangle(Fraction(1, 512), gap_a=Fraction(3, 64))
    far = 2 * math.pi / 3
    phases = (0.0, far, 0.0) if aligned == A else (far, 0.0, 0.0)
    for node, phase in zip(NODES, phases, strict=True):
        graph.nodes[node]["theta"] = phase
    graph.graph["COLLECT_RA_METRICS"] = True
    edges = tuple(graph.edges(data="weight"))
    # Observe the actual proposal about to be committed, including the
    # member IDs consumed by the kernel. Never supply the neighbor set.
    propose = network_stage._propose_resonance
    proposals = []

    def observe(snapshot, node, factors):
        proposal = propose(snapshot, node, factors)
        proposals.append((proposal, _primitives(snapshot), _words(snapshot)))
        return proposal

    monkeypatch.setattr(network_stage, "_propose_resonance", observe)
    result = execute_competing_emission_with_resonance(
        graph, A, C, horizon=Fraction(3, 16)
    )
    crossing, stage = result.crossing, result.resonance
    cut = (FLOOR - Fraction(1, 32), PEER_FORM, FLOOR)
    end = Fraction(17, 16)
    assert crossing.source == C and crossing.exact_floor == FLOOR
    assert crossing.exact_crossing_delays == (Fraction(3, 16), Fraction(1, 16))
    episode = crossing.episode
    assert episode.nodes == NODES and episode.targets == (A, C)
    assert episode.exact_epi_before == (
        FLOOR - Fraction(3, 64),
        PEER_FORM,
        FLOOR - Fraction(1, 512),
    )
    assert episode.start_time == 1 and episode.final_time == graph.graph["_t"] == end
    assert episode.exact_rates == HELD_RATES and episode.exact_epi_after == cut
    assert (
        episode.flow_result.all_positive_flow_intervals_binary64_held_pressure_identified
    )
    assert episode.flow_result.positive_flow_interval_indices == (0,)
    assert episode.flow_result.pressure_refresh_callback_invocations == 0
    assert episode.flow_result.events == ()

    alpha, beta, gamma = get_Si_weights(graph)
    sense = alpha / 6 + beta * 2 / 3 + gamma * (1 - 1 / 16)
    assert selections == [
        (C, "RA", end, AL_WORDS, pytest.approx(sense, rel=0, abs=2**-50))
    ]
    decision = crossing.decision
    assert decision.source_proposal == "RA" and decision.source_stage is None
    assert (
        decision.arrival
        is decision.receiver_proposal
        is decision.receiver_applied
        is None
    )
    assert (stage.schedule, stage.glyph, stage.nodes_processed) == (
        TWO_PHASE_JACOBI,
        "RA",
        1,
    )
    assert len(proposals) == 1
    proposal, before, words = proposals[0]
    assert words == AL_WORDS and (proposal.node, proposal.neighbors) == (C, (aligned,))
    assert before == (
        (cut[0], 0.5, phases[0], 0.5),
        (cut[1], 6.0, phases[1], 0.0),
        (cut[2], 1.0, phases[2], 1 / 32),
    )
    neighbor_form = float(cut[NODES.index(aligned)])
    d = 1 / (2 * math.pi)
    expected_capacity = 1 + 1 / (8 * math.pi)
    assert expected_form == (1 - d) * float(FLOOR) + d * neighbor_form
    assert proposal.neighbor_epi_mean == neighbor_form
    assert proposal.epi_before == FLOOR and proposal.epi_after == expected_form
    observed = _primitives(graph)
    assert observed == (*before[:2], (expected_form, expected_capacity, 0.0, 1 / 32))
    assert _words(graph) == (*AL_WORDS[:2], (*AL_WORDS[2], "RA"))
    assert tuple(graph.edges(data="weight")) == edges
    assert all(not graph.nodes[n].get("_oz_propagation") for n in NODES)
    assert all(
        graph.nodes[n]["_structural_lineage"]["activation_count"] == 1 for n in (A, C)
    )
    assert not graph.nodes[B].get("_emission_activated")
    for counter in ("since_AL", "since_EN"):
        assert graph.graph["history"][counter] == dict.fromkeys(NODES, 0)
    (metric,) = graph.graph["ra_metrics"]
    assert (
        metric["neighbors_influenced"] == 1
        and metric["epi_propagated"] == neighbor_form
    )
    assert (
        metric["epi_after"] == expected_form and metric["vf_after"] == expected_capacity
    )
    LOG.info(
        "first=%s, clock=%s, U3=%s, Si=%s, EPI=%s, capacity=%s, word=%s",
        crossing.source,
        end,
        proposal.neighbors,
        selections[0][-1],
        *observed[2][:2],
        _words(graph)[2],
    )


def test_existing_restricted_opportunity_leaves_selected_resonance_passive(selections):
    graph = _triangle(Fraction(1, 1024), floor=CONTROL_FLOOR)
    graph.graph["COLLECT_RA_METRICS"] = True
    crossing = execute_competing_emission_to_dissonance_floor(
        graph, A, C, horizon=1 / 8
    )
    assert [(n, g) for n, g, *_ in selections] == [(C, "RA")]
    assert crossing.source == C and crossing.decision.source_proposal == "RA"
    assert crossing.decision.source_stage is None and _words(graph) == AL_WORDS
    assert graph.graph["_t"] == Fraction(33, 32) and not graph.graph.get("ra_metrics")
    assert _primitives(graph)[2] == (CONTROL_FLOOR, 1, 0, 1 / 32)


def test_fresh_strict_resonance_refusal_retains_verified_emission(selections):
    gap = Fraction(1, 2048)
    reference = _triangle(gap, floor=CONTROL_FLOOR)
    graph = _triangle(gap, floor=CONTROL_FLOOR)
    for candidate in (graph, reference):
        candidate.graph.update(RA_MAX_DISSONANCE=1 / 64, COLLECT_RA_METRICS=True)
    expected = execute_competing_emission_to_dissonance_floor(
        reference, A, C, horizon=1 / 8
    )
    assert expected.source == C and expected.decision.source_proposal == "RA"
    with pytest.raises(TNFRValueError, match="RA requires controlled dissonance"):
        execute_competing_emission_with_resonance(graph, A, C, horizon=1 / 8)
    # Both paths made the same new measurement. Only the opt-in path tried
    # the strict operator, whose failure must preserve precisely the AL cut.
    assert selections[0] == selections[1] and len(selections) == 2
    assert _primitives(graph) == _primitives(reference)
    assert graph.graph["_t"] == expected.episode.final_time == Fraction(65, 64)
    assert _words(graph) == AL_WORDS and not graph.graph.get("ra_metrics")
    assert all(not graph.nodes[n].get("_oz_propagation") for n in NODES)


@pytest.mark.parametrize("oz_hit", [False, True], ids=("no-hit", "OZ-and-NAV"))
def test_other_crossings_do_not_dispatch_resonance(oz_hit, selections):
    graph = _triangle(Fraction(1, 64), floor=CONTROL_FLOOR)
    graph.graph["COLLECT_RA_METRICS"] = True
    result = execute_competing_emission_with_resonance(
        graph, C, A, horizon=1 / 4 if oz_hit else 1 / 32
    )
    crossing = result.crossing
    assert result.resonance is None and not graph.graph.get("ra_metrics")
    if oz_hit:
        assert [(n, g) for n, g, *_ in selections] == [(A, "OZ"), (C, "NAV")]
        assert crossing.source == A and crossing.decision.receiver_applied == "NAV"
        assert _words(graph) == (
            (*AL_WORDS[0], "OZ"),
            AL_WORDS[1],
            (*AL_WORDS[2], "NAV"),
        )
    else:
        assert crossing.source is crossing.decision is None and not selections
        assert _words(graph) == AL_WORDS


def test_previous_resonance_result_cannot_authorize_another_run(selections):
    graph = _triangle(Fraction(3, 2048), floor=CONTROL_FLOOR)
    first = execute_competing_emission_with_resonance(graph, A, C, horizon=1 / 8)
    assert first.resonance.glyph == "RA" and first.crossing.source == C
    settled = structural_proof_signature(vars(graph), opaque_references=(graph,))
    for _ in range(2):
        assert first.crossing.decision.source_proposal == first.resonance.glyph
    assert (
        structural_proof_signature(vars(graph), opaque_references=(graph,)) == settled
    )
    # The winning node already sits at its new RA form; a fresh occasion
    # requires both candidates to start strictly below an upward floor.
    graph.graph["OZ_MIN_EPI"] = float(CONTROL_FLOOR - Fraction(1, 8))
    settled = structural_proof_signature(vars(graph), opaque_references=(graph,))
    with pytest.raises(ValueError):
        execute_competing_emission_with_resonance(graph, A, C, horizon=1 / 8)
    assert (
        structural_proof_signature(vars(graph), opaque_references=(graph,)) == settled
    )
    assert [(n, g) for n, g, *_ in selections] == [(C, "RA")]


def test_late_resonance_error_restores_full_verified_emission_cut(
    monkeypatch, selections
):
    from tnfr.operators import dissonance_selection

    floor = Fraction(7, 32)
    graph = _triangle(Fraction(3, 4096), floor=floor)
    graph.graph.update(COLLECT_RA_METRICS=True, ra_metrics=[{"operator": "earlier"}])
    execute = dissonance_selection.execute_neighbor_stage
    record = network_stage._record_schedule
    entry_cuts = []
    written_targets = []

    def capture_cut(graph, operator, targets, **kwargs):
        assert operator.glyph.value == "RA" and targets == (C,)
        assert graph.graph["_t"] == Fraction(131, 128) and _words(graph) == AL_WORDS
        assert _primitives(graph)[2] == (floor, 1, 0, 1 / 32)
        entry_cuts.append(
            structural_proof_signature(vars(graph), opaque_references=(graph,))
        )
        return execute(graph, operator, targets, **kwargs)

    def fail_after_schedule(graph, *, operator, schedule, count):
        record(graph, operator=operator, schedule=schedule, count=count)
        if operator.glyph.value == "RA":
            form, capacity, _, _ = _primitives(graph)[2]
            assert form < floor and capacity > 1
            assert _words(graph) == (*AL_WORDS[:2], (*AL_WORDS[2], "RA"))
            earlier, metric = graph.graph["ra_metrics"]
            assert earlier == {"operator": "earlier"} and metric["epi_after"] == form
            assert graph.graph[network_stage.STAGE_SCHEDULE_KEY]["glyph"] == "RA"
            written_targets.append(count)
            raise RuntimeError("forced failure after RA schedule publication")

    monkeypatch.setattr(dissonance_selection, "execute_neighbor_stage", capture_cut)
    monkeypatch.setattr(network_stage, "_record_schedule", fail_after_schedule)
    with pytest.raises(RuntimeError, match="after RA schedule publication"):
        execute_competing_emission_with_resonance(graph, A, C, horizon=1 / 8)
    assert [(n, g) for n, g, *_ in selections] == [(C, "RA")]
    assert written_targets == [1]
    assert entry_cuts == [
        structural_proof_signature(vars(graph), opaque_references=(graph,))
    ]
