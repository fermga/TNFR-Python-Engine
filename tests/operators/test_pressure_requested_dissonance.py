"""Joint OZ requests from two retained pressures at supplied post-RA opportunities."""

import math

import pytest

from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tnfr.constants.aliases import ALIAS_DNFR
from tnfr.errors import TNFRValueError
from tnfr.operators import Coherence, Contraction, Coupling, Dissonance, Resonance
from tnfr.operators.dissonance_selection import execute_pressure_requested_dissonance
from tnfr.operators.network_stage import execute_coupling_stage, execute_neighbor_stage
from tnfr.operators.preconditions import OperatorPreconditionError

PAIR = renewal.PAIR
MEAN = 13 / 32
FORMS = (MEAN, MEAN)
UNIFORM = (MEAN, MEAN)
MIXED = (3 / 8, 7 / 16)
NEITHER = (False, False)
BOTH = (True, True)
ONLY_A = (True, False)


def _opportunity(graph, targets, pressures, votes, word):
    """Observe the same engine call for every expected decision."""
    before = renewal._checkpoint(graph)
    old_counts = {n: len(graph.nodes[n].get("_oz_propagation", ())) for n in PAIR}
    result = execute_pressure_requested_dissonance(graph, targets, request_below=0.4)
    assert result.targets == targets
    assert result.pressures == renewal._close(
        tuple(pressures[PAIR.index(n)] for n in targets)
    )
    assert result.requests == tuple(votes[PAIR.index(n)] for n in targets)
    assert (result.stage_result is not None) == any(votes)
    if result.stage_result is None:
        assert renewal._checkpoint(graph) == before
        renewal._context(graph, word, 0)
        return word, 0

    renewal._stage(result.stage_result, "OZ")
    word += ("OZ",)
    renewal._context(graph, word, 1)
    for recipient, donor in (PAIR, PAIR[::-1]):
        arrivals = graph.nodes[recipient]["_oz_propagation"][old_counts[recipient] :]
        assert len(arrivals) == 1
        assert arrivals[0]["from_node"] == donor
        assert arrivals[0]["magnitude"] == renewal._close(
            pressures[PAIR.index(donor)] / 6
        )
    return word, 1


def _expected_return(completed, initial_half_difference, skip_index):
    # Both actions multiply pressure contrast by 3/4. Its mean loses 1/4
    # exactly once, then the form mean approaches the reduced mean by halves.
    half_difference = initial_half_difference * (3 / 4) ** completed
    since_omission = completed - skip_index
    if since_omission > 0:
        pressure_mean = 3 * MEAN / 4
        form_mean = pressure_mean + (MEAN / 4) * (1 / 2) ** since_omission
    else:
        pressure_mean = form_mean = MEAN
    pressures = (pressure_mean - half_difference, pressure_mean + half_difference)
    forms = (form_mean - half_difference / 2, form_mean + half_difference / 2)
    return forms, pressures


def _complete_round(graph, word, debt, start, entry_form, forms, pressures):
    renewal._pointwise(graph, Contraction())
    word += ("NUL",)
    renewal._context(graph, word, debt)
    renewal._stage(
        execute_coupling_stage(graph, Coupling(), PAIR, preserve_relations=True), "UM"
    )
    word += ("UM",)
    renewal._context(graph, word, debt)
    renewal._pointwise(graph, Coherence(), phase_locking_coefficient=0.25)
    word += ("IL",)
    renewal._context(graph, word, 0)
    assert renewal._forms(graph) == renewal._close((entry_form,) * 2)
    assert renewal._values(graph, ALIAS_DNFR) == renewal._close(pressures)

    episode = renewal._episode(graph)
    assert episode.nodes == episode.targets == PAIR
    assert (episode.start_time, episode.final_time, graph.graph["_t"]) == (
        start,
        start + 1,
        start + 1,
    )
    rates = tuple(p / 2 for p in pressures)
    assert episode.exact_rates == renewal._close(rates)
    assert episode.effective_boosts == renewal._close(rates)
    assert episode.exact_epi_before == renewal._close((entry_form,) * 2)
    assert episode.exact_epi_after == renewal._close(forms)
    assert renewal._forms(graph) == renewal._close(forms)
    assert renewal._values(graph, ALIAS_DNFR) == renewal._close(pressures)
    assert (
        episode.flow_result.all_positive_flow_intervals_binary64_held_pressure_identified
    )
    assert episode.flow_result.pressure_refresh_callback_invocations == 0
    for node in PAIR:
        assert graph.nodes[node]["_structural_lineage"]["activation_count"] == start + 1
    word += ("AL",)
    renewal._context(graph, word, 0)
    return word


@pytest.mark.parametrize(
    "initial,votes,targets",
    [
        (UNIFORM, (NEITHER, BOTH, BOTH), PAIR),
        (MIXED, (ONLY_A,) * 6 + (NEITHER, BOTH), PAIR[::-1]),
    ],
    ids=("uniform", "mixed"),
)
def test_repeated_joint_request_from_retained_pressures(initial, votes, targets):
    assert sum(initial) / 2 == MEAN
    graph = renewal._prepare(FORMS, initial, 0.5)
    forms, pressures = FORMS, initial
    word = ("IL",)
    for start, expected_votes in enumerate(votes):
        mean = renewal._resonate(graph, forms, pressures, 0.5, word)
        word, debt = _opportunity(
            graph, targets, pressures, expected_votes, word + ("RA",)
        )
        if initial == MIXED and start == 0:
            # At the identical asymmetric source, reversing target order
            # reverses the report rows and preserves both physical recipients.
            mirror = renewal._prepare(FORMS, initial, 0.5)
            renewal._resonate(mirror, FORMS, initial, 0.5, ("IL",))
            _opportunity(mirror, PAIR, initial, ONLY_A, ("IL", "RA"))
            assert renewal._values(mirror, ALIAS_DNFR) == renewal._values(
                graph, ALIAS_DNFR
            )
        forms, pressures = _expected_return(
            start + 1, (initial[1] - initial[0]) / 2, votes.index(NEITHER)
        )
        word = _complete_round(graph, word, debt, start, mean / 2, forms, pressures)


@pytest.mark.parametrize("above", [False, True], ids=("equal", "next-float-above"))
def test_strict_request_boundary_and_consumed_opportunity(above):
    graph = renewal._prepare(FORMS, UNIFORM, 0.5)
    renewal._resonate(graph, FORMS, UNIFORM, 0.5, ("IL",))
    before = renewal._checkpoint(graph)
    threshold = math.nextafter(MEAN, math.inf) if above else MEAN
    decision = execute_pressure_requested_dissonance(
        graph, PAIR, request_below=threshold
    )
    assert decision.pressures == UNIFORM
    assert decision.requests == (above, above)
    if above:
        renewal._stage(decision.stage_result, "OZ")
        renewal._context(graph, ("IL", "RA", "OZ"), 1)
        after = renewal._checkpoint(graph)
        with pytest.raises(ValueError, match="post-RA"):
            execute_pressure_requested_dissonance(graph, PAIR, request_below=threshold)
        assert renewal._checkpoint(graph) == after
    else:
        assert decision.stage_result is None
        assert renewal._checkpoint(graph) == before
        again = execute_pressure_requested_dissonance(
            graph, PAIR, request_below=threshold
        )
        assert again.stage_result is None and again.requests == NEITHER
        assert renewal._checkpoint(graph) == before


def test_joint_request_preserves_completed_ra_on_late_oz_refusal():
    graph = renewal._prepare((3 / 8, 1 / 8), (3 / 8, 3 / 8), 0.5)
    graph.graph["GLYPH_FACTORS"]["RA_epi_diff"] = 0.25
    renewal._stage(execute_neighbor_stage(graph, Resonance(), PAIR), "RA")
    assert renewal._forms(graph) == (5 / 16, 3 / 16)
    before = renewal._checkpoint(graph)
    with pytest.raises(
        OperatorPreconditionError, match="Configured EPI floor not met"
    ) as error:
        execute_pressure_requested_dissonance(graph, PAIR, request_below=0.4)
    assert error.value.operator == "Dissonance"
    assert renewal._checkpoint(graph) == before


def test_invalid_second_pressure_cannot_be_hidden_by_first_request():
    graph = renewal._prepare(FORMS, MIXED, 0.5)
    renewal._resonate(graph, FORMS, MIXED, 0.5, ("IL",))
    graph.nodes["B"][ALIAS_DNFR[0]] = True
    before = renewal._checkpoint(graph)
    with pytest.raises(OperatorPreconditionError):
        execute_pressure_requested_dissonance(graph, PAIR, request_below=0.4)
    assert renewal._checkpoint(graph) == before


def test_abstention_requires_enabled_grammar_at_the_opportunity():
    graph = renewal._prepare(FORMS, UNIFORM, 0.5)
    renewal._resonate(graph, FORMS, UNIFORM, 0.5, ("IL",))
    graph.graph["GRAMMAR_CANON"] = {"enabled": False}
    before = renewal._checkpoint(graph)
    with pytest.raises(ValueError, match="enabled grammar"):
        execute_pressure_requested_dissonance(graph, PAIR, request_below=0.4)
    assert renewal._checkpoint(graph) == before


def test_joint_request_refuses_a_sequential_operator_override(monkeypatch):
    graph = renewal._prepare(FORMS, MIXED, 0.5)
    renewal._resonate(graph, FORMS, MIXED, 0.5, ("IL",))

    def unexpected_execute(self, subject, node, **kwargs):
        pytest.fail(f"Joint request invoked a sequential OZ at {node!r}")

    monkeypatch.setattr(Dissonance, "_execute", unexpected_execute)
    before = renewal._checkpoint(graph)
    with pytest.raises(TNFRValueError, match="requires the exact two-phase OZ stage"):
        execute_pressure_requested_dissonance(graph, PAIR, request_below=0.4)
    assert renewal._checkpoint(graph) == before
