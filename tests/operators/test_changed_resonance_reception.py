"""A fresh represented RA change as a cause of peer EN at the recovery cut."""

import json
from fractions import Fraction as Q

import pytest

from tests.operators import test_native_reception_crossing as crossing
from tests.operators import test_reception_return_timing as timing
from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_VF
from tnfr.operators import (
    execute_native_reception_return,
    reception_return,
)
from tnfr.operators.preconditions import OperatorPreconditionError

A, B = crossing.PAIR
B_REFERENCE = Q(7, 16)


def _return(graph, deliver):
    return execute_native_reception_return(
        graph,
        crossing.POLICY,
        initial_duration=1,
        method="euler",
        n_jobs=1,
        receive_changed_resonance=deliver,
    )


def test_change_at_resonance_and_change_since_peer_read(record_property):
    observations = []
    for label, deliver, gain, u, w in (
        ("interrupted", False, 0.5, Q(1285, 4096), Q(790247, 2097152)),
        ("delivered", True, 0.5, Q(1285, 4096), Q(790247, 2097152)),
        ("form_preserved", True, 2**-60, Q(389, 2048), Q(102119, 524288)),
    ):
        graph = timing._pair()
        graph.graph["GLYPH_FACTORS"]["RA_epi_diff"] = gain
        report = _return(graph, deliver)
        first = timing._received(report.first)
        y = (B_REFERENCE + u) / 2
        delay = (B_REFERENCE - y) * 8
        end = 1 + delay
        v = u + Q(5, 1024) * delay
        assert first.neighbor_epi_values == (u,)
        assert (first.target_epi_before, first.target_epi_after) == (B_REFERENCE, y)
        assert report.reason == "returned" and report.receiver == B
        assert report.duration == delay and graph.graph["_t"] == end

        second = report.continuation
        source = second.window.source_result
        episode, batch = source.episode_result, source.native_batch
        assert episode.exact_rates == (Q(5, 1024), Q(1, 8))
        assert episode.exact_epi_before == (u, y)
        assert episode.exact_epi_after == batch.initial.exact_epi == (v, B_REFERENCE)
        assert (episode.start_time, episode.final_time) == (1, end)
        assert batch.completed and batch.clock_preserved and not second.window.executed
        ra, il = batch.dispatches
        for row, event, node, glyph in zip(
            source.native_decisions, (ra, il), (A, B), ("RA", "IL"), strict=True
        ):
            assert row.node == event.node == node
            assert row.selector_evaluated and row.lag_reason is None
            assert row.status == "applied" and event.returned
            assert row.requested_glyph == row.applied_glyph == event.glyph == glyph
            assert row.grammar_decision.allowed
        assert ra.before.exact_epi == (v, B_REFERENCE)
        assert ra.after.exact_epi == il.before.exact_epi == (w, B_REFERENCE)
        assert il.after.exact_epi == batch.final.exact_epi == (w, B_REFERENCE)
        assert second.before.selected_sources == second.after.selected_sources == (A,)
        assert second.before.candidate_capacities == (5 / 4,)
        assert second.after.candidate_capacities == (5 / 2,)
        assert w > u and ((w == v) == (label == "form_preserved"))

        expected_b_word = ("IL", "AL", "IL", "EN", "AL", "IL")
        b_final = B_REFERENCE
        if label == "delivered":
            assert second.reason == "changed_resonance" and second.reception.executed
            stage = second.reception.stage_result
            assert stage.nodes_processed == 1
            (read,) = stage.reception_observations
            assert read.node == B and read.source_nodes == (A,)
            assert read.source_selection_origin == "compatibility_policy"
            assert read.neighbor_epi_values == (w,)
            b_final = (B_REFERENCE + w) / 2
            assert (read.target_epi_before, read.target_epi_after) == (
                B_REFERENCE,
                b_final,
            )
            expected_b_word += ("EN",)
        else:
            assert second.reason == "already_compatible" and second.reception is None
        assert renewal._forms(graph) == (w, b_final)
        assert renewal._values(graph, ALIAS_DNFR) == (1 / 256, 1 / 64)
        assert renewal._values(graph, ALIAS_VF) == (5 / 2, 4)
        assert crossing._state(graph, A).history == ("IL", "AL", "RA", "AL", "RA")
        assert crossing._state(graph, B).history == expected_b_word
        for key in ("since_EN", "since_AL"):
            assert graph.graph["history"][key] == {A: 2, B: 2}
        before_read = renewal._checkpoint(graph)
        assert report.continuation.reason == second.reason
        if second.reception is not None:
            assert second.reception.stage_result.reception_observations == (read,)
        assert renewal._checkpoint(graph) == before_read
        observations.append(
            {
                "case": label,
                "reason": second.reason,
                "clock": str(end),
                "since_read": str(w - u),
                "across_ra": str(w - v),
                "receiver_form": str(b_final),
                "receiver_word": expected_b_word,
            }
        )
    record_property("changed_resonance_returns", json.dumps(observations))


def test_delivery_failure_restores_first_reception(monkeypatch):
    """Exercise the second transaction without replaying a measured pair return."""
    from types import SimpleNamespace
    from tnfr.operators import apply_glyph

    import networkx as nx

    graph = nx.Graph()
    graph.add_node(A, EPI=0.125, nu_f=1.0, delta_nfr=0.125, theta=0.0)
    graph.add_node(B, EPI=0.375, nu_f=1.0, delta_nfr=0.25, theta=0.0)
    graph.add_edge(A, B, weight=1.0)
    graph.graph.update(
        _t=0.0,
        EPI_LATENT_MAX=1.0,
        GLYPH_FACTORS={"EN_mix": 0.5},
        history={
            "since_EN": dict.fromkeys(graph, 0),
            "since_AL": dict.fromkeys(graph, 0),
        },
    )
    graph._last_operator_applied = None
    post_first = []
    delivered = []
    fault = RuntimeError("injected after changed-form Reception")

    def first_window(target, *args, **kwargs):
        target.graph["_t"] = 1.0
        apply_glyph(target, B, "EN")
        current = float(renewal._forms(target)[1])
        assert current == 0.25
        post_first.append(renewal._checkpoint(target))
        reading = SimpleNamespace(
            node=B,
            target_epi_before=0.375,
            target_epi_after=current,
            _proof_fields_are_intact=lambda: True,
        )
        return SimpleNamespace(
            reception=SimpleNamespace(
                stage_result=SimpleNamespace(reception_observations=(reading,))
            ),
            window=SimpleNamespace(
                source_result=SimpleNamespace(
                    episode_result=SimpleNamespace(nodes=(A, B), final_time=1.0)
                )
            ),
        )

    def fail_at_delivery(target, *args, duration, changed_form_receiver, **kwargs):
        assert duration == 0.5 and changed_form_receiver == B
        target.graph["_t"] += duration
        apply_glyph(target, B, "EN")
        delivered.append(renewal._forms(target)[1])
        raise fault

    monkeypatch.setattr(reception_return, "compute_Si", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        reception_return,
        "execute_native_emission_with_reception_crossing",
        first_window,
    )
    monkeypatch.setattr(
        reception_return, "_execute_peer_reception_window", fail_at_delivery
    )
    with pytest.raises(RuntimeError) as caught:
        _return(graph, True)
    assert caught.value is fault
    assert delivered == [Q(3, 16)]
    assert graph.graph["_t"] == 1.0
    assert post_first == [renewal._checkpoint(graph)]


def test_delivery_option_must_be_boolean_before_first_window():
    graph = timing._pair()
    initial = renewal._checkpoint(graph)
    with pytest.raises(OperatorPreconditionError, match="receive_changed_resonance"):
        _return(graph, 1)
    assert renewal._checkpoint(graph) == initial
