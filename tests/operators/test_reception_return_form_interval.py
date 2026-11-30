"""Reachability and size of the second EN when only A's initial form varies."""

import json
import math
from fractions import Fraction

import pytest

from tests.operators import test_changed_resonance_reception as changed
from tests.operators import test_native_reception_crossing as crossing
from tests.operators import test_reception_return_timing as timing
from tests.operators import test_reciprocal_dissonance_renewal as renewal

A, B = crossing.PAIR
B_FORM = Fraction(7, 16)
FIRST_BOOST = Fraction(5, 2048)
H = Fraction(1, 2**54)
C = B_FORM - FIRST_BOOST


def test_zero_refused_by_preparatory_coherence(record_property):
    with pytest.raises(
        ValueError, match="outside the selected signed_threshold policy"
    ) as exc:
        timing._pair(a_form=0.0)
    record_property("preparation", str(exc.value))


def _check_batch(window, start, end, initial, held, donor, visit):
    source = window.source_result
    episode, batch = source.episode_result, source.native_batch
    assert (episode.start_time, episode.final_time) == (start, end)
    assert episode.nodes == (A, B)
    assert episode.exact_epi_before == initial
    assert episode.exact_epi_after == batch.initial.exact_epi == held
    assert episode.flow_result.pressure_refresh_callback_invocations == 0
    assert batch.completed and batch.clock_preserved and not window.executed
    ra, il = batch.dispatches
    for row, event, node, glyph in zip(
        source.native_decisions, (ra, il), (A, B), ("RA", "IL"), strict=True
    ):
        assert row.node == event.node == node and event.returned
        assert row.selector_evaluated and row.lag_reason is None
        assert row.status == "applied" and row.grammar_decision.allowed
        assert row.requested_glyph == row.applied_glyph == event.glyph == glyph
        assert row.since_al == row.since_en == visit
    assert ra.before.exact_epi == held
    assert ra.after.exact_epi == il.before.exact_epi == (donor, B_FORM)
    assert il.after.exact_epi == batch.final.exact_epi == (donor, B_FORM)


@pytest.mark.parametrize(
    ("x", "a", "u", "y", "continuation"),
    [
        pytest.param(
            Fraction(math.ulp(0.0)),
            FIRST_BOOST,
            Fraction(901, 4096),
            Fraction(2693, 8192),
            (
                Fraction(891, 1024),
                Fraction(235111, 1048576),
                Fraction(693863, 2097152),
                Fraction(1611367, 4194304),
            ),
            id="smallest-positive-preparation",
        ),
        pytest.param(
            C - 6 * H,
            B_FORM - 6 * H,
            B_FORM - 3 * H,
            B_FORM - 2 * H,
            (16 * H, B_FORM - 3 * H, B_FORM - 2 * H, B_FORM - H),
            id="last-visible-response",
        ),
        pytest.param(
            C - 5 * H,
            B_FORM - 5 * H,
            B_FORM - 2 * H,
            B_FORM - H,
            (8 * H, B_FORM - 2 * H, B_FORM - H, B_FORM),
            id="first-form-preserving-reception",
        ),
        pytest.param(
            C - 3 * H,
            B_FORM - 3 * H,
            B_FORM - 2 * H,
            B_FORM - H,
            (8 * H, B_FORM - 2 * H, B_FORM - H, B_FORM),
            id="last-second-reception",
        ),
        pytest.param(
            C - 2 * H,
            B_FORM - 2 * H,
            B_FORM - H,
            B_FORM,
            None,
            id="first-nondownward-reception",
        ),
    ],
)
def test_prepared_form_interval(record_property, x, a, u, y, continuation):
    graph = timing._pair(a_form=float(x))
    result = changed._return(graph, True)
    first = timing._received(result.first)
    assert result.receiver == B and result.reference_epi == B_FORM
    assert (first.target_epi_before, first.target_epi_after) == (B_FORM, y)
    assert first.neighbor_epi_values == (u,)
    _check_batch(result.first.window, 0, 1, (x, Fraction(3, 16)), (a, B_FORM), u, 1)
    expected_a = ("IL", "AL", "RA")
    expected_b = ("IL", "AL", "IL", "EN")
    measurements = {
        "initial_a_hex": float(x).hex(),
        "first_held_a": str(
            result.first.window.source_result.episode_result.exact_epi_after[0]
        ),
        "first_en_b": str(Fraction(first.target_epi_after)),
        "return_reason": result.reason,
    }
    if continuation is None:
        assert result.reason == "not_downward" and result.continuation is None
        assert result.duration is None and graph.graph["_t"] == 1
        assert renewal._forms(graph) == (u, B_FORM)
    else:
        delay, v, w, z = continuation
        assert result.reason == "returned"
        assert result.duration == delay == 8 * (B_FORM - y)
        end = 1 + delay
        assert graph.graph["_t"] == end
        second = result.continuation
        _check_batch(second.window, 1, end, (u, y), (v, B_FORM), w, 2)
        assert w > v and second.reason == "changed_resonance"
        assert second.before.selected_sources == second.after.selected_sources == (A,)
        assert second.reception.executed
        (read,) = second.reception.stage_result.reception_observations
        assert (read.node, read.source_nodes) == (B, (A,))
        assert read.neighbor_epi_values == (w,)
        assert (read.target_epi_before, read.target_epi_after) == (B_FORM, z)
        assert renewal._forms(graph) == (w, z)
        expected_a += ("AL", "RA")
        expected_b += ("AL", "IL", "EN")
        ra = second.window.source_result.native_batch.dispatches[0]
        measurements.update(
            delay=str(Fraction(result.duration)),
            second_ra_jump=str(ra.after.exact_epi[0] - ra.before.exact_epi[0]),
            second_en_reason=second.reason,
            second_en_b=str(Fraction(read.target_epi_after)),
            receiver_drop=str(
                Fraction(read.target_epi_before) - Fraction(read.target_epi_after)
            ),
        )
    assert crossing._state(graph, A).history == expected_a
    assert crossing._state(graph, B).history == expected_b
    measurements["clock"] = str(Fraction(graph.graph["_t"]))
    measurements["receiver_word"] = crossing._state(graph, B).history
    record_property("form_interval", json.dumps(measurements))
