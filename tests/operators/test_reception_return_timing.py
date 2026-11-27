"""Can an actual downward Reception time one further native decision?"""

import json
import math
from fractions import Fraction

import pytest

from tests.operators import test_local_reception_identification as identification
from tests.operators import test_native_reception_crossing as crossing
from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tnfr.alias import set_attr, set_dnfr
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_EPI, ALIAS_VF
from tnfr.errors import TNFRValueError
from tnfr.operators import execute_native_reception_return, reception_return

A, B = crossing.PAIR


def _pair(a_form=3 / 16, b_form=3 / 16, *, b_pressure=1 / 16, a_capacity=5 / 8):
    return identification._prepare(
        a_capacity=a_capacity, a_form=a_form, b_form=b_form, b_pressure=b_pressure
    )


def _timed(graph):
    return execute_native_reception_return(
        graph, crossing.POLICY, initial_duration=1, method="euler", n_jobs=1
    )


def _received(first):
    assert first.reason == "newly_compatible" and first.reception.executed
    assert first.before.selected_sources == () and first.after.selected_sources == (A,)
    (reading,) = first.reception.stage_result.reception_observations
    assert reading.node == B and reading.source_nodes == (A,)
    assert reading.source_selection_origin == "compatibility_policy"
    source = first.window.source_result
    assert source.native_batch.completed and source.native_batch.clock_preserved
    assert [row.applied_glyph for row in source.native_decisions] == ["RA", "IL"]
    return reading


def _endpoint(graph, second, delay, reference):
    assert second.reason == "already_compatible" and second.reception is None
    source = second.window.source_result
    episode = source.episode_result
    end = Fraction(1) + delay
    assert Fraction(episode.start_time) == 1 and Fraction(episode.final_time) == end
    assert episode.exact_rates == (5 / 1024, 1 / 8)
    assert episode.exact_epi_after[1] == reference
    assert Fraction(episode.exact_epi_before[1]) + delay * Fraction(1, 8) == reference
    assert episode.flow_result.pressure_refresh_callback_invocations == 0
    assert source.native_batch.completed and source.native_batch.clock_preserved
    choices = []
    for row, event, node, glyph in zip(
        source.native_decisions,
        source.native_batch.dispatches,
        (A, B),
        ("RA", "IL"),
        strict=True,
    ):
        assert row.node == event.node == node
        assert row.status == "applied" and event.returned
        assert row.requested_glyph == row.applied_glyph == event.glyph == glyph
        assert row.selector_evaluated and row.lag_reason is None
        assert row.since_al == row.since_en == 2
        assert row.selection.acceleration_window == (1, float(end))
        assert row.grammar_decision.allowed and row.grammar_decision.selected == glyph
        choices.append((row.selection.normalized_metrics, row.applied_glyph))
    assert not second.window.executed and Fraction(graph.graph["_t"]) == end
    return {
        "time": float(end),
        "episode_start": tuple(map(float, episode.exact_epi_before)),
        "episode_end": tuple(map(float, episode.exact_epi_after)),
        "choices": choices,
        "forms": renewal._forms(graph),
        "capacities": renewal._values(graph, ALIAS_VF),
        "pressures": renewal._values(graph, ALIAS_DNFR),
        "words": [crossing._state(graph, node).history for node in (A, B)],
        "samples": [tuple(graph.nodes[node]["epi_time_history"]) for node in (A, B)],
        "counts": [graph.graph["history"][key] for key in ("since_AL", "since_EN")],
    }


def test_return_timing_matches_supplied_continuation(record_property):
    rows = {}
    for label, a_form, b_form, delay in (
        ("reference", 3 / 16, 3 / 16, Fraction(507, 1024)),
        ("different_donor", 9 / 64, 13 / 64, Fraction(635, 1024)),
        (
            "rounded_pair",
            3 / 16,
            3 / 16 + 2**-54,
            Fraction(507, 1024) + Fraction(1, 2**51),
        ),
    ):
        reference = b_form + 1 / 4
        graph = _pair(a_form, b_form)
        timed = _timed(graph)
        read = _received(timed.first)
        assert read.target_epi_before == timed.reference_epi == reference
        assert read.target_epi_after == 3077 / 8192
        assert timed.reason == "returned" and timed.receiver == B
        assert Fraction(timed.duration) == delay
        actual = _endpoint(graph, timed.continuation, delay, reference)

        supplied = _pair(a_form, b_form)
        first, _ = identification._step(supplied, 1)
        control_read = _received(first)
        assert (control_read.target_epi_before, control_read.target_epi_after) == (
            reference,
            read.target_epi_after,
        )
        second, _ = identification._step(supplied, float(delay))
        control = _endpoint(supplied, second, delay, reference)
        assert actual == control
        rows[label] = {
            "reference": reference,
            "duration": str(delay),
            "matched_control": control,
        }
    record_property("matched_timing", json.dumps(rows))


def test_missing_and_non_downward_reception_leave_first_window(record_property):
    observations = []
    for graph, reason in (
        (_pair(a_capacity=math.nextafter(5 / 8, 0)), "no_crossing"),
        (_pair(3 / 8, 3 / 8 + 5 / 2048 - 1 / 4), "not_downward"),
    ):
        result = _timed(graph)
        assert result.reason == reason and result.continuation is None
        if reason == "no_crossing":
            assert result.first.reason == "not_compatible"
            assert result.first.reception is None
        else:
            read = _received(result.first)
            assert read.target_epi_before == read.target_epi_after == 3 / 8 + 5 / 2048
        assert graph.graph["_t"] == 1
        assert graph.graph["history"]["since_EN"] == {A: 1, B: 1}
        observations.append((reason, result.first.reason, renewal._forms(graph)))
    record_property("inactive_timing", json.dumps(observations))


def test_return_clock_and_companion_ceiling(monkeypatch, record_property):
    rows = {}
    for label, pressure, origin, ideal in (
        ("nonbinary_delay", 3 / 64, 0, Fraction(379, 768)),
        ("unrepresentable_end", 1 / 16, 2**49, Fraction(507, 1024)),
    ):
        graph = _pair(b_pressure=pressure)
        graph.graph["_t"] = float(origin)
        result = _timed(graph)
        read = _received(result.first)
        rate = Fraction(renewal._values(graph, ALIAS_DNFR)[1]) * 4
        delay = (
            Fraction(read.target_epi_before) - Fraction(read.target_epi_after)
        ) / rate
        assert delay == ideal
        requested_end = Fraction(origin + 1) + delay
        if label == "nonbinary_delay":
            assert Fraction(float(delay)) != delay
        else:
            assert Fraction(float(delay)) == delay
            assert Fraction(float(requested_end)) != requested_end
        assert result.reason == "unrepresentable_time" and result.continuation is None
        assert (
            result.duration is None and result.reference_epi == read.target_epi_before
        )
        assert graph.graph["_t"] == origin + 1
        assert graph.graph["history"]["since_EN"] == {A: 1, B: 1}
        rows[label] = {
            "delay": str(delay),
            "end": str(requested_end),
            "first": result.first.reason,
        }

    graph = _pair()
    graph.graph["GLYPH_FACTORS"]["IL_dnfr_factor"] = 1 / 256
    refresh = reception_return.compute_Si
    committed = []

    def capture_first_state(target, *args, **kwargs):
        if target.graph["_t"] == 1:
            committed.append(renewal._checkpoint(target))
        return refresh(target, *args, **kwargs)

    monkeypatch.setattr(reception_return, "compute_Si", capture_first_state)
    with pytest.raises(TNFRValueError, match="AL precondition failed: EPI=") as error:
        _timed(graph)
    assert error.value.context == {"epi": 5105 / 8192, "epi_threshold": 1 / 2}
    assert graph.graph["_t"] == 1 and crossing._state(graph, B).history[-1] == "EN"
    assert renewal._values(graph, ALIAS_DNFR) == (1 / 256, 1 / 4096)
    assert renewal._forms(graph) == (1285 / 4096, 3077 / 8192)
    assert committed == [renewal._checkpoint(graph)]
    a_start, b_start = map(Fraction, renewal._forms(graph))
    delay = (Fraction(7, 16) - b_start) / Fraction(1, 1024)
    assert delay == Fraction(507, 8)
    assert a_start + delay * Fraction(5, 1024) == error.value.context["epi"]
    rows["companion_ceiling"] = {
        "delay": str(delay),
        "b_endpoint": "7/16",
        "refusal": error.value.context,
    }
    record_property("clock_limits", json.dumps(rows))


def test_changed_return_input_restores_received_state(monkeypatch, record_property):
    refresh = reception_return.compute_Si
    rows = {}
    for changed in ("current_form", "pressure"):
        graph = _pair()
        committed = []

        def change_during_refresh(target, *args, **kwargs):
            if target.graph["_t"] == 1:
                committed.append(renewal._checkpoint(target))
            measured = refresh(target, *args, **kwargs)
            if target.graph["_t"] == 1:
                if changed == "current_form":
                    set_attr(target.nodes[B], ALIAS_EPI, 3 / 8)
                else:
                    set_dnfr(target, B, 1 / 16)
            return measured

        monkeypatch.setattr(reception_return, "compute_Si", change_during_refresh)
        with pytest.raises(RuntimeError, match="stale") as error:
            _timed(graph)
        assert committed == [renewal._checkpoint(graph)]
        assert graph.graph["_t"] == 1
        assert crossing._state(graph, B).history == ("IL", "AL", "IL", "EN")
        assert renewal._forms(graph) == (1285 / 4096, 3077 / 8192)
        assert renewal._values(graph, ALIAS_DNFR) == (1 / 256, 1 / 32)
        rows[changed] = {"refusal": str(error.value), "restored": True}
    record_property("stale_return", json.dumps(rows))
