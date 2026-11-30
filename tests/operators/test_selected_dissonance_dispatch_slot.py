"""Compare two realizations of one admitted OZ in the same ordinary visit."""

import json
from contextlib import nullcontext
from dataclasses import asdict

import pytest

from tests.operators import test_dissonance_arrival_selection as triangle
from tests.operators.test_recovered_pair_partner_relay import _read_nodes
from tnfr.dynamics import selectors
from tnfr.errors import TNFRValueError
from tnfr.metrics.sense_index import compute_Si
from tnfr.operators import Dissonance
from tnfr.operators.network_stage import TWO_PHASE_JACOBI, execute_dissonance_stage
from tnfr.operators.preconditions import OperatorPreconditionError

A, B, C = triangle.NODES
GAIN = float(triangle.GAIN)


def _waits(graph):
    history = graph.graph["history"]
    return {name: dict(history[name]) for name in ("since_AL", "since_EN")}


@pytest.mark.parametrize("unresolved", [False, True], ids=["resolved", "unresolved"])
@pytest.mark.parametrize("stage_slot", [False, True], ids=["ordinary", "propagating"])
def test_selected_oz_dispatch_slot(
    monkeypatch, record_property, unresolved, stage_slot
):
    graph = triangle._prepare_offer(0.5)
    if unresolved:
        _, initial_request, prefix = triangle._run_source_offer(graph, delivered=True)
        assert initial_request == "OZ" and prefix.nodes_processed == 1
    compute_Si(graph, inplace=True, n_jobs=1)
    entry = _read_nodes(graph)
    visits = []
    slots = []
    original = selectors.apply_glyph

    def dispatch(live, node, glyph, *, window):
        # Only the already selected OZ gets a different realization. The batch
        # continues to own admission, observation, peer actions and all lags.
        slot = dict(node=node, glyph=glyph, entry=_read_nodes(live), waits=_waits(live))
        slots.append(slot)
        try:
            if glyph != "OZ":
                return original(live, node, glyph, window=window)
            stage = execute_dissonance_stage(
                live,
                Dissonance(),
                (node,),
                window=window,
                validate_preconditions=True,
                require_exact_operator=True,
                capture_contributions=True,
                propagate_to_network=True,
                propagation_mode="frequency_weighted",
            )
            slot["stage"] = asdict(stage)
        finally:
            slot["exit"] = _read_nodes(live)

    blocked = stage_slot and unresolved
    expected_failure = (
        pytest.raises((TNFRValueError, OperatorPreconditionError), match="overload")
        if blocked
        else nullcontext()
    )
    try:
        with monkeypatch.context() as patch, expected_failure:
            if stage_slot:
                patch.setattr(selectors, "apply_glyph", dispatch)
            selectors.apply_native_operator_batch(
                graph, graph.graph["history"], decision_trace=visits
            )
    finally:
        after = _read_nodes(graph)
        waits = _waits(graph)
        record_property(
            "dispatch_slot",
            json.dumps(
                dict(
                    unresolved=unresolved,
                    stage_slot=stage_slot,
                    entry=entry,
                    exit=after,
                    slots=slots,
                    visits=[asdict(v) for v in visits],
                    waits=waits,
                    clock=graph.graph["_t"],
                )
            ),
        )

    assert graph.graph["_t"] == 1 and tuple(v.node for v in visits) == triangle.NODES
    assert all(counts == dict.fromkeys(triangle.NODES, 1) for counts in waits.values())
    initial_pressure = GAIN / 2 if unresolved else 0.5
    assert entry[A]["pressure"] == initial_pressure
    assert (entry[A]["step"], entry[A]["debt"]) == ((5, 1) if unresolved else (4, 0))
    assert entry[C]["pressure"] == 1 / 32 + ((GAIN - 1) / 4 if unresolved else 0.0)
    assert len(entry[C]["inbox"]) == int(unresolved)
    receiver_glyph = "NAV" if unresolved else "RA"
    choices = ("OZ", "IL", receiver_glyph)
    for v, expected in zip(visits, choices, strict=True):
        assert v.selector_evaluated and v.lag_reason is None
        assert v.selection.base_candidate == expected
        assert (v.since_al, v.since_en) == (1, 1)
    assert visits[0].grammar_decision.allowed and visits[0].post_gate_glyph == "OZ"
    assert visits[2].selection.normalized_metrics[1] == (
        entry[C]["pressure"] / entry[A]["pressure"]
    )
    if blocked:
        assert [v.status for v in visits] == ["failed", "not_reached", "not_reached"]
        assert visits[0].failure_stage == "dispatch"
        assert all(v.applied_glyph is None for v in visits)
        assert len(slots) == 1 and "stage" not in slots[0]
        assert slots[0]["entry"] == slots[0]["exit"] == after == entry
        assert slots[0]["waits"] == waits
        return

    assert tuple(v.applied_glyph for v in visits) == choices
    for v in visits:
        assert v.status == "applied" and v.grammar_decision.outcome == "accepted"
        old, new = entry[v.node], after[v.node]
        assert new["history"] == old["history"] + (v.applied_glyph,)
        assert new["step"] == old["step"] + 1
    assert after[A]["debt"] == entry[A]["debt"] + 1
    assert after[A]["pressure"] == GAIN * entry[A]["pressure"]
    assert all(
        after[A][k] == entry[A][k] for k in ("epi", "phase", "capacity", "inbox")
    )
    assert after[B]["inbox"] == entry[B]["inbox"]
    if stage_slot:
        magnitude = (GAIN - 1) / 4
        event = dict(
            from_node=A, magnitude=magnitude, phase_weight=1.0, coupling_weight=1.0
        )
        assert [slot["node"] for slot in slots] == list(triangle.NODES)
        stage = slots[0]["stage"]
        assert (stage["schedule"], stage["glyph"], stage["nodes_processed"]) == (
            TWO_PHASE_JACOBI,
            "OZ",
            1,
        )
        (contribution,) = stage["dissonance_contributions"]
        assert (
            contribution["source"],
            contribution["neighbor"],
            contribution["magnitude"],
        ) == (A, C, magnitude)
        assert slots[0]["exit"][A] == after[A]
        assert slots[0]["exit"][B] == entry[B]
        assert slots[0]["exit"][C] == {
            **entry[C],
            "inbox": (event,),
            "pressure": 1 / 32 + magnitude,
        }
        assert slots[1]["entry"][C] == slots[2]["entry"][C] == slots[0]["exit"][C]
        assert (
            after[C]["inbox"] == (event,) and after[C]["pressure"] == 1 / 32 + magnitude
        )
        assert all(slot["waits"] == waits for slot in slots)
    else:
        assert after[C]["inbox"] == entry[C]["inbox"]
        if not unresolved:
            assert after[C]["pressure"] == entry[C]["pressure"]
