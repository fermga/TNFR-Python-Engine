"""A crossing-driven change of received form can admit the next held Emission."""

import json
import math
from fractions import Fraction

import pytest

from tests.operators import test_local_reception_identification as identification
from tests.operators import test_native_reception_continuation as continuation
from tests.operators import test_native_reception_crossing as crossing
from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_THETA, ALIAS_VF
from tnfr.errors import TNFRValueError
from tnfr.metrics.sense_index import compute_Si


def _free_ra_il(graph, result, count):
    source = result.window.source_result
    assert tuple(row.applied_glyph for row in source.native_decisions) == ("RA", "IL")
    for row in source.native_decisions:
        assert row.selector_evaluated and row.lag_reason is None
        assert row.selection.acceleration_source == "emission_interior"
        assert row.since_al == row.since_en == count
        assert row.grammar_decision.allowed
    for key in ("since_AL", "since_EN"):
        assert graph.graph["history"][key] == dict.fromkeys(crossing.PAIR, count)
    return source


def _first_window(capacity, received):
    a, b = crossing.PAIR
    graph = identification._prepare(
        a_capacity=capacity, b_form=3 / 16, b_pressure=1 / 16
    )
    result, _ = identification._step(graph, 1)
    source = _free_ra_il(graph, result, 1)
    assert source.episode_result.exact_rates == (capacity / 256, 1 / 4)
    assert source.episode_result.exact_epi_after == (389 / 2048, 7 / 16)
    assert source.native_batch.final.exact_epi == (1285 / 4096, 7 / 16)
    assert result.before.candidate_capacities == (capacity,)
    assert result.after.candidate_capacities == (2 * capacity,)
    assert result.before.target_capacity == result.after.target_capacity == 4
    margin = 2 * Fraction(capacity) - Fraction(5, 4)
    assert margin == (0 if received else -Fraction(1, 2**52))
    assert result.before.selected_sources == ()
    assert result.after.selected_sources == ((a,) if received else ())
    occurrence = identification._occurrence(graph, result)
    assert occurrence["crossing_receipt"] == received
    assert occurrence["reason"] == (
        "newly_compatible" if received else "not_compatible"
    )
    if received:
        (read,) = result.reception.stage_result.reception_observations
        assert read.neighbor_epi_values == (1285 / 4096,)
        assert (read.target_epi_before, read.target_epi_after) == (7 / 16, 3077 / 8192)
        assert graph.nodes[b]["epi_time_history"] == ()
    else:
        assert tuple(graph.nodes[b]["epi_time_history"])[-1] == (1, 7 / 16)
    assert crossing._state(graph, a).history == ("IL", "AL", "RA")
    assert occurrence["peer_history"] == ("IL", "AL", "IL") + (
        ("EN",) if received else ()
    )
    assert renewal._forms(graph) == (1285 / 4096, 3077 / 8192 if received else 7 / 16)
    assert renewal._values(graph, ALIAS_VF) == (2 * capacity, 4)
    assert renewal._values(graph, ALIAS_DNFR) == (1 / 256, 1 / 32)
    assert renewal._values(graph, ALIAS_THETA) == (0, 0)
    assert graph.graph["_t"] == 1
    return graph, {
        "capacity_A_hex": capacity.hex(),
        "compatibility_margin": str(margin),
        "time": 1,
        "forms": renewal._forms(graph),
        "A_word": crossing._state(graph, a).history,
        "B_event": occurrence,
    }


def _admitted(graph, duration, held, final, reason):
    a, b = crossing.PAIR
    initial = renewal._forms(graph)
    capacity = renewal._values(graph, ALIAS_VF)[0]
    words = tuple(crossing._state(graph, node).history for node in crossing.PAIR)
    result, _ = identification._step(graph, duration)
    source = _free_ra_il(graph, result, 2)
    episode = source.episode_result
    assert (episode.start_time, episode.final_time) == (1, 1 + duration)
    assert (episode.exact_epi_before, episode.exact_rates) == (
        initial,
        (capacity / 256, 1 / 8),
    )
    assert episode.exact_epi_after == source.native_batch.initial.exact_epi == held
    assert source.native_batch.final.exact_epi == (final[0], held[1])
    assert result.reason == reason
    second_en = reason == "newly_compatible"
    occurrence = identification._occurrence(graph, result)
    assert occurrence["crossing_receipt"] == second_en
    assert crossing._state(graph, a).history == words[0] + ("AL", "RA")
    assert crossing._state(graph, b).history == words[1] + ("AL", "IL") + (
        ("EN",) if second_en else ()
    )
    assert renewal._forms(graph) == final
    assert renewal._values(graph, ALIAS_VF) == (2 * capacity, 4)
    assert renewal._values(graph, ALIAS_DNFR) == (1 / 256, 1 / 64)
    return {
        "offered_duration": duration,
        "time": graph.graph["_t"],
        "held_forms": held,
        "final_forms": final,
        "native": [row.applied_glyph for row in source.native_decisions],
        "B_event": occurrence,
    }


def test_received_form_opens_next_emission(record_property):
    boundary = 5 / 8
    below = math.nextafter(boundary, 0.0)
    received, first_received = _first_window(boundary, True)
    missed, first_missed = _first_window(below, False)
    short, first_short = _first_window(below, False)
    assert first_short == first_missed

    long_result = _admitted(
        received,
        3 / 4,
        (325 / 1024, 3845 / 8192),
        (6445 / 16384, 3845 / 8192),
        "already_compatible",
    )
    compute_Si(missed, inplace=True, n_jobs=1)
    before = renewal._checkpoint(missed)
    with pytest.raises(TNFRValueError, match="AL precondition failed: EPI=") as exc:
        continuation._window(missed, 3 / 4)
    assert exc.value.context == {"epi": 17 / 32, "epi_threshold": 1 / 2}
    assert renewal._checkpoint(missed) == before
    assert missed.graph["_t"] == 1
    short_result = _admitted(
        short,
        1 / 4,
        (645 / 2048, 15 / 32),
        (1605 / 4096, 3525 / 8192),
        "newly_compatible",
    )
    record_property(
        "form_admission",
        json.dumps(
            {
                "received": [first_received, long_result],
                "missed": [
                    first_missed,
                    {
                        "offered_duration": 3 / 4,
                        "refusal": exc.value.context,
                        "time": missed.graph["_t"],
                        "checkpoint_preserved": True,
                    },
                ],
                "short_missed": [first_short, short_result],
            }
        ),
    )
