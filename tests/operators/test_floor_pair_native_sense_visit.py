"""Does reading Sense Index change a native visit's effect on the restored pair?"""

import math
from fractions import Fraction as Q
from unittest.mock import patch

import tnfr.dynamics as dynamics
from tests.operators import test_floor_pair_native_pressure_refresh as pair
from tests.operators import test_native_pair_reception_recovery as recovery
from tests.operators.test_joint_emission_onset import _state
from tnfr import operators
from tnfr.dynamics import runtime
from tnfr.dynamics.dnfr import default_compute_delta_nfr
from tnfr.dynamics.selectors import _NativeBatchObservation, apply_native_operator_batch
from tnfr.operators import execute_emission_to_floor_visit
from tnfr.operators.network_stage import _detached_stage_graph

A, C = pair.NODES
P = Q(3083755781707217, 2**54)
PRESSURES = (-P, P)
BOOST = Q(1, 32)
FINAL_FORMS = (pair.FORMS[0] + BOOST, pair.FORMS[1])


def _pressures(graph):
    return tuple(Q(graph.nodes[n]["delta_nfr"]) for n in pair.NODES)


def _visit(graph):
    decisions, captures, boundaries, draws = [], [], [], []
    native_boundary = _NativeBatchObservation.boundary
    random_jitter = operators.random_jitter

    def observe(reader, stage, node=None):
        native_boundary(reader, stage, node)
        if stage in ("dispatch", "epi_capture"):
            boundaries.append((node, stage, _pressures(graph)))

    def observe_draw(node, amplitude):
        value = random_jitter(node, amplitude)
        draws.append((node.n, amplitude, value))
        return value

    with (
        patch.object(_NativeBatchObservation, "boundary", observe),
        patch.object(operators, "random_jitter", observe_draw),
    ):
        try:
            apply_native_operator_batch(
                graph,
                graph.graph["history"],
                decision_trace=decisions,
                epi_trace=captures,
            )
        except Exception as exc:
            raise AssertionError(
                f"Native prefix: {decisions!r}; pressure reads: {boundaries!r}; jitter: {draws!r}"
            ) from exc
    (batch,) = captures
    return decisions, batch, boundaries, draws


def _check_physical_state(graph, forms, indices):
    assert tuple(graph) == pair.NODES and graph.number_of_edges() == 1
    assert graph[A][C]["weight"] == 1 and not graph.is_directed()
    assert tuple(Q(pair._form(graph, n)) for n in pair.NODES) == forms
    assert tuple(graph.nodes[n]["nu_f"] for n in pair.NODES) == pair.CAPACITIES
    assert all(graph.nodes[n]["theta"] == 0 for n in pair.NODES)
    assert tuple(graph.nodes[n]["Si"] for n in pair.NODES) == indices
    assert Q(graph.graph["_t"]) == pair.START


def _check_visit(graph, use_si, operator_state):
    pair._check_pair(graph, pair.FORMS, pair.STORED, pair.START, operator_state)
    assert graph.graph["RANDOM_SEED"] == 43
    assert all("_rng_jitter_progress" not in graph.nodes[n] for n in pair.NODES)
    with (
        patch.object(
            runtime, "_invoke_dnfr_hook", wraps=runtime._invoke_dnfr_hook
        ) as pressure,
        patch.object(dynamics, "compute_Si", wraps=dynamics.compute_Si) as sense,
    ):
        runtime._prepare_dnfr(graph, use_Si=use_si, job_overrides={"DNFR": 1, "SI": 1})
        pressure.assert_called_once_with(default_compute_delta_nfr, graph, n_jobs=1)
        if use_si:
            sense.assert_called_once_with(graph, inplace=True, n_jobs=1)
        else:
            sense.assert_not_called()

    primary, rest = math.pi / (math.pi + 1), 1 / (math.pi + 1)
    secondary = primary * rest
    fresh = tuple(primary * float(v / 4) + secondary for v in pair.CAPACITIES)
    indices = fresh if use_si else (1.0, 1.0)
    if use_si:
        assert graph.graph["_Si_weights"] == {
            "alpha": primary,
            "beta": secondary,
            "gamma": rest * rest,
        }
    _check_physical_state(graph, pair.FORMS, indices)
    assert _pressures(graph) == PRESSURES
    assert pair._operator_state(graph) == operator_state

    glyph = "NAV" if use_si else "IL"
    decisions, batch, boundaries, draws = _visit(graph)
    a, c = decisions
    assert (a.node, c.node) == pair.NODES
    assert (a.since_al, a.since_en) == (3, 2) and (c.since_al, c.since_en) == (1, 2)
    assert (
        a.lag_reason == "al_lag"
        and a.selector_evaluated is False
        and a.selection is None
    )
    assert c.lag_reason is None and c.selector_evaluated
    assert c.selection.kind == "default" and c.selection.base_candidate == glyph
    assert c.selection.normalized_metrics[:2] == (indices[1], 1.0)
    thresholds = dict(c.selection.thresholds)
    assert (thresholds["si_lo"], thresholds["si_hi"], thresholds["dnfr_hi"]) == (
        0.25,
        0.5,
        0.133,
    )
    assert thresholds["si_lo"] < fresh[1] < thresholds["si_hi"] <= 1
    assert thresholds["dnfr_hi"] < 1
    for row, expected in zip(decisions, ("AL", glyph), strict=True):
        assert row.requested_glyph == row.applied_glyph == expected
        assert row.status == "applied" and row.grammar_decision.outcome == "accepted"

    assert batch.completed and batch.available and batch.clock_preserved
    assert batch.exact_outside_dispatch_variation == (0, 0)
    assert len(batch.dispatches) == 2
    for event, node, expected, before in zip(
        batch.dispatches,
        pair.NODES,
        ("AL", glyph),
        (pair.FORMS, FINAL_FORMS),
        strict=True,
    ):
        assert event.node == node and event.glyph == expected and event.returned
        assert event.before.exact_time == event.after.exact_time == pair.START
        assert event.before.exact_epi == before and event.after.exact_epi == FINAL_FORMS
    assert batch.final.exact_epi == FINAL_FORMS
    reserve = pair._margin(batch.final.exact_epi)
    assert reserve - pair._margin(pair.FORMS) == BOOST / 4 and reserve > 0

    if use_si:
        factors = graph.graph["GLYPH_FACTORS"]
        assert graph.graph["NAV_RANDOM"] and not graph.graph["NAV_STRICT"]
        assert factors["NAV_eta"] == 0.5 and factors["NAV_jitter"] == 1 / (8 * math.pi)
        amplitude = factors["NAV_jitter"]
        # First C draw, seed 43, node offset 1, using the two BLAKE2b seed hashes.
        draw = 0.033065924148704705
        assert draws == [(C, amplitude, draw)]
        base = 0.5 * float(P) + 0.5 * float(pair.CAPACITIES[1])
        final_c = Q(base + draw)
        assert -amplitude <= draw <= amplitude
        assert Q(base - amplitude) > P
        assert graph.nodes[C]["_rng_jitter_progress"] == {
            "seed": 43,
            "offset": 1,
            "draws": 1,
        }
    else:
        final_c = P / 2
        assert not draws
        assert "_rng_jitter_progress" not in graph.nodes[C]
    assert "_rng_jitter_progress" not in graph.nodes[A]
    returned = (-P, final_c)
    assert boundaries == [
        (A, "dispatch", PRESSURES),
        (A, "epi_capture", PRESSURES),
        (C, "dispatch", PRESSURES),
        (C, "epi_capture", returned),
    ]
    assert _pressures(graph) == returned
    _check_physical_state(graph, FINAL_FORMS, indices)
    after = pair._operator_state(graph)
    assert tuple(row[1:] for row in after) == ((2, 0, 2), (2, 1, 2))
    for old, new, expected in zip(operator_state, after, ("AL", glyph), strict=True):
        assert new[0].operator_step == old[0].operator_step + 1
        assert new[0].history[-1] == expected
    return sum(returned)


def test_native_sense_read_changes_operator_and_signed_pressure_balance():
    graph = recovery._prepare(source_first=False)
    recovery._receive(graph, recovery.DEFAULT_MIX)
    hit = execute_emission_to_floor_visit(graph, horizon=Q(1, 2))
    assert hit.source == A and tuple(row.applied_glyph for row in hit.decisions) == (
        "IL",
        "AL",
    )
    operator_state = pair._operator_state(graph)
    assert tuple(row[1:] for row in operator_state) == ((2, 2, 1), (2, 0, 1))
    initial = _state(graph)
    stored, fresh = _detached_stage_graph(graph), _detached_stage_graph(graph)
    stored_slope = _check_visit(stored, False, operator_state)
    assert stored_slope == -P / 2 < 0
    stored_end = _state(stored)
    fresh_slope = _check_visit(fresh, True, operator_state)
    assert fresh_slope == Q(8419369169787869, 2**54) > 0
    assert _state(graph) == initial and _state(stored) == stored_end
