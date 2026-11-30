"""Receiver information after the ordinary native batch and before peer EN."""

from collections.abc import Mapping
from copy import deepcopy
from datetime import datetime, timezone
from fractions import Fraction
import json

import pytest

from tests.operators import test_local_reception_identification as identification
from tests.operators import test_native_reception_crossing as crossing
from tests.operators import test_reception_return_timing as timing
from tnfr.operators import (
    emission_episode,
    execute_native_reception_return,
    native_emission_window,
)

A, B = crossing.PAIR


def _pin_emission_provenance(monkeypatch):
    """Give both preparations the same UTC birth stamp; leave TNFR time alone."""
    instant = datetime(2026, 11, 29, tzinfo=timezone.utc)

    class FixedDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            if tz is None:
                return instant.astimezone().replace(tzinfo=None)
            return instant.astimezone(tz)

    monkeypatch.setattr(emission_episode, "datetime", FixedDatetime)


def _receiver_at_cut(graph, receiver):
    """Detach B's records, its incident edge and its available native history."""
    local_history = {}
    for key, entries in graph.graph["history"].items():
        if key == "sense_sigma_mag":
            # The selector can also consult this shared trend for repeated glyphs.
            local_history[key] = entries
        elif isinstance(entries, Mapping) and receiver in entries:
            local_history[key] = entries[receiver]
    return deepcopy(
        {
            "time": graph.graph["_t"],
            "node": dict(graph.nodes[receiver]),
            "incident_edges": dict(graph.adj[receiver]),
            "history": local_history,
        }
    )


def _observe_receiver_cuts(monkeypatch, receiver):
    """Record each real pre-EN cut, then resume the original delivery law."""
    cuts = []
    original = native_emission_window._PeerReceptionCrossing.finish

    def observe(crossing, graph, window):
        before = _receiver_at_cut(graph, receiver)
        result = original(crossing, graph, window)
        cuts.append((before, _receiver_at_cut(graph, receiver)))
        return result

    monkeypatch.setattr(
        native_emission_window._PeerReceptionCrossing, "finish", observe
    )
    return cuts


def _prepared_pair(case, changed):
    pressure = 1 / 256
    if case == "equal_payloads":
        h = 2**-55
        gain, old_b, y, delay = 2**-54, 1777 / 4096, 1393 / 4096, 3 / 4
        u, w = 1009 / 4096, 1 / 4
        first_endpoint = u - h
        initial_a = first_endpoint - 5 / 2048
        v = w
        if changed:
            pressure -= h
            initial_a += h
            v -= h
    else:
        h = 2**-54
        y = 7 / 16
        gain, old_b, delay, w = 1 / 2, y + h, 8 * h, y
        first_endpoint = y - (5 if changed else 1) * h
        initial_a = first_endpoint - 5 / 2048
        u = v = y - (2 * h if changed else 0)
    graph = identification._prepare(
        a_capacity=5 / 8,
        a_form=initial_a,
        a_pressure=pressure,
        b_form=old_b - 1 / 4,
        b_pressure=1 / 16,
    )
    graph.graph["GLYPH_FACTORS"]["RA_epi_diff"] = gain
    return graph, first_endpoint, old_b, y, delay, u, v, w


@pytest.mark.parametrize("case", ["equal_payloads", "half_mixing"])
def test_change_observed_at_the_source_and_receiver(monkeypatch, record_property, case):
    _pin_emission_provenance(monkeypatch)
    cuts = _observe_receiver_cuts(monkeypatch, B)
    local_histories, first_payloads = [], []
    for changed in (False, True):
        graph, first_endpoint, b, y, delay, u, v, w = _prepared_pair(case, changed)
        initial = _receiver_at_cut(graph, B)
        cuts.clear()
        result = execute_native_reception_return(
            graph,
            crossing.POLICY,
            initial_duration=1,
            method="euler",
            n_jobs=1,
            receive_changed_resonance=True,
        )
        assert result.reason == "returned" and result.receiver == B
        assert result.duration == delay and result.reference_epi == b
        assert len(cuts) == 2
        (first_cut, after_first), (second_cut, after_second) = cuts
        assert (first_cut["time"], second_cut["time"]) == (1, 1 + delay)
        first = timing._received(result.first)
        assert (first.target_epi_before, first.target_epi_after) == (b, y)
        assert first.neighbor_epi_values == (u,) and not first.source_tracking_enabled
        first_payloads.append(first.neighbor_epi_values)
        second = result.continuation
        assert second.before.selected_sources == second.after.selected_sources == (A,)
        for window, pre, post in (
            (result.first.window, first_endpoint, u),
            (second.window, v, w),
        ):
            source = window.source_result
            batch = source.native_batch
            assert batch.completed and batch.clock_preserved and not window.executed
            assert (
                source.episode_result.flow_result.pressure_refresh_callback_invocations
                == 0
            )
            ra, il = batch.dispatches
            assert (
                source.episode_result.exact_epi_after == ra.before.exact_epi == (pre, b)
            )
            assert (
                ra.after.exact_epi
                == il.before.exact_epi
                == il.after.exact_epi
                == (post, b)
            )
            for row, event, node, glyph in zip(
                source.native_decisions, (ra, il), (A, B), ("RA", "IL"), strict=True
            ):
                assert row.node == event.node == node and event.returned
                assert row.selector_evaluated and row.lag_reason is None
                assert row.status == "applied" and row.grammar_decision.allowed
                assert row.requested_glyph == row.applied_glyph == event.glyph == glyph
        measured = second.window.source_result.native_batch.dispatches[0]
        jump = measured.after.exact_epi[0] - measured.before.exact_epi[0]
        assert jump == Fraction(w) - Fraction(v) and (jump > 0) == changed
        expected_word = ("IL", "AL", "IL", "EN", "AL", "IL")
        if changed:
            assert second.reason == "changed_resonance" and second.reception.executed
            (read,) = second.reception.stage_result.reception_observations
            assert read.node == B and read.source_nodes == (A,)
            assert read.neighbor_epi_values == (w,)
            assert (read.target_epi_before, read.target_epi_after) == (b, (b + w) * 0.5)
            expected_word += ("EN",)
        else:
            assert second.reason == "already_compatible" and second.reception is None
            assert second_cut == after_second
        assert crossing._state(graph, B).history == expected_word
        local_histories.append((initial, first_cut, after_first, second_cut))
        record_property(
            f"{case}_{'changed' if changed else 'preserved'}",
            json.dumps(
                {
                    "time": str(Fraction(second_cut["time"])),
                    "read_on_first_en": str(Fraction(u)),
                    "before_ra": str(measured.before.exact_epi[0]),
                    "after_ra": str(measured.after.exact_epi[0]),
                    "jump": str(jump),
                    "reason": second.reason,
                    "receiver_word": expected_word,
                    "node_fields_at_cut": sorted(second_cut["node"]),
                }
            ),
        )
    assert local_histories[0] == local_histories[1]
    assert (first_payloads[0] == first_payloads[1]) == (case == "equal_payloads")
