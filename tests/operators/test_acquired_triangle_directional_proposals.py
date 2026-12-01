"""Read ordinary singleton Coupling eligibility at retained post-batch cuts."""

import json
from dataclasses import asdict
from unittest.mock import patch

import pytest

from tests.operators._triangle_directional_state import (
    load_triangle_records,
    reconstruct_endpoint,
    triangle_source_drift,
)
from tests.operators.test_emission_triple_mutation import A, B, C
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_SI, ALIAS_THETA
from tnfr.metrics.sense_index import compute_Si
from tnfr.operators import _coupling_stage_kernel as kernel
from tnfr.operators import grammar_application
from tnfr.operators._argument_validation import require_list_sink
from tnfr.operators.coupling import (
    _CANONICAL_COUPLING_CALL,
    _CANONICAL_COUPLING_CLASS,
    _CANONICAL_COUPLING_EXECUTE,
    Coupling,
)
from tnfr.operators.dissonance_selection import _require_strict_dissonance
from tnfr.operators.factor_contracts import (
    _resolve_coupling_flags,
    resolve_runtime_operator_factors,
)
from tnfr.operators.grammar_types import StructuralGrammarError
from tnfr.operators.network_stage import _preflight_two_phase_stage
from tnfr.operators.preconditions import OperatorPreconditionError
from tnfr.rng import resolve_graph_seed, validate_graph_seed
from tnfr.utils import angle_diff
from tnfr.utils.cache import ensure_node_offset_map


def _read_direction(arm, source, target, row):
    """Follow the live path as far as its immutable proposal, recording actual reads."""
    graph = reconstruct_endpoint(arm)
    assert set(graph) - {source} - set(graph[source]) == {target}
    _require_strict_dissonance(graph)
    operator = Coupling()
    assert type(operator) is _CANONICAL_COUPLING_CLASS
    assert type(operator).__call__ is _CANONICAL_COUPLING_CALL
    assert type(operator)._execute is _CANONICAL_COUPLING_EXECUTE
    compute_Si(graph, inplace=True, n_jobs=1)
    senses = {n: get_attr(graph.nodes[n], ALIAS_SI, strict=True) for n in graph}
    phases = {n: get_attr(graph.nodes[n], ALIAS_THETA, strict=True) for n in graph}
    row.update(senses=senses, phases_before=phases, grammar=[], scores=[])

    enforce = grammar_application.enforce_canonical_grammar

    def observe_grammar(*args, **kwargs):
        trace = []
        try:
            return enforce(*args, **kwargs, _decision_trace=trace)
        finally:
            row["grammar"].extend(asdict(decision) for decision in trace)

    # Observe the *actual* preflight grammar decision once. This also uses the
    # live window, history/debt, U3 invariant and strict application checks.
    with patch.object(
        grammar_application, "enforce_canonical_grammar", observe_grammar
    ):
        try:
            preflight = _preflight_two_phase_stage(
                graph,
                operator,
                (source,),
                sequence_context=None,
                execution_kwargs={"validate_preconditions": True},
            )
        except OperatorPreconditionError as exc:
            assert row["grammar"] == []
            row.update(eligible=False, outcome="precondition_rejected", reason=str(exc))
            return
        except StructuralGrammarError as exc:
            (decision,) = row["grammar"]
            assert not decision["allowed"] and decision["outcome"] == "rejected"
            row.update(eligible=False, outcome="grammar_rejected", reason=str(exc))
            return
    (decision,) = row["grammar"]
    assert (
        preflight.exact_stage and decision["allowed"] and decision["selected"] == "UM"
    )
    snapshot = preflight.snapshot
    factors = resolve_runtime_operator_factors(
        snapshot.graph.get("GLYPH_FACTORS"), operator.glyph, snapshot.graph
    )
    require_list_sink(
        snapshot.graph, "recognized_coherence_patterns", operator=operator.name
    )
    flags = _resolve_coupling_flags(snapshot.graph)
    assert flags.functional_links and validate_graph_seed(snapshot) is not None
    seed = resolve_graph_seed(snapshot)
    offsets = dict(ensure_node_offset_map(snapshot))
    row.update(
        window=preflight.window,
        factors=factors,
        flags=asdict(flags),
        seed=seed,
        node_offsets=offsets,
    )

    weight = kernel._link_weight

    def observe_weight(candidate, merged_phases):
        result = weight(candidate, merged_phases)
        row["scores"].append(
            dict(candidate=asdict(candidate), phases=dict(merged_phases), weight=result)
        )
        return result

    with patch.object(kernel, "_link_weight", observe_weight):
        stage = kernel.propose_coupling_stage(
            snapshot, (source,), factors, resolved_seed=seed, node_offsets=offsets
        )
    row["proposal"] = asdict(stage)
    (proposal,) = stage.target_proposals
    assert stage.targets == (source,) and proposal.node == source
    assert proposal.potential_partner is None
    merged_phases = phases.copy()
    for update in stage.node_updates:
        if update.theta_after is not None:
            merged_phases[update.node] = update.theta_after
    separation = abs(angle_diff(merged_phases[source], merged_phases[target]))
    row.update(
        phases_after=merged_phases,
        separation_before=abs(angle_diff(phases[source], phases[target])),
        separation_after=separation,
        phase_limit=proposal.effective_phase_limit,
        threshold=proposal.compatibility_threshold,
    )
    if not proposal.link_candidates:
        assert not row["scores"] and not stage.edges
        row.update(eligible=False, outcome="no_candidate")
        return
    (candidate,) = proposal.link_candidates
    assert (candidate.source, candidate.target) == (source, target)
    assert (candidate.si_source, candidate.si_target) == (
        senses[source],
        senses[target],
    )
    if separation > proposal.effective_phase_limit:
        assert not row["scores"] and not stage.edges
        row.update(eligible=False, outcome="merged_phase_rejected")
        return
    (score,) = row["scores"]
    assert score["candidate"] == asdict(candidate) and score["phases"] == merged_phases
    margin = score["weight"] - proposal.compatibility_threshold
    assert bool(stage.edges) == (margin >= 0)
    if stage.edges:
        (edge,) = stage.edges
        assert {edge.left, edge.right} == {source, target} and edge.weight == score[
            "weight"
        ]
    row.update(
        eligible=bool(stage.edges),
        outcome="edge_proposed" if stage.edges else "below_threshold",
        score_margin=margin,
    )


@pytest.mark.parametrize("arm_id,source", [("loss_ab", A), ("loss_bc", C)])
def test_detached_singleton_controls(arm_id, source, record_property):
    """Check both recorded live UM calls down to their complete merged proposals.

    This is the behavioral association between the current engine and the
    archived stages. The recorded drift names the sources that changed since
    the freeze; exact reproduction here is what a continuation relies on.
    """
    try:
        arm = load_triangle_records()[arm_id]
        drift = triangle_source_drift()
    except FileNotFoundError as exc:
        pytest.skip(f"retained triangle evidence unavailable: {exc}")
    row = dict(source=source, target=B, arm=arm_id, source_drift=list(drift))
    try:
        (call,) = arm["um_calls"]
        cut = arm["native_cuts"][-1]
        assert cut["cut"] == "post_dispatch" and cut["node"] == C
        assert (
            cut["state"] == call["before"]["nodal"]
            and cut["support"] == call["support"]
        )
        row["cut_matches_call"] = True
        _read_direction(arm, source, B, row)
        assert call["targets"] == [source] and call["strict"] is True
        assert call["explicit_partner"] is None and call["functional_links"] is True
        assert row["senses"] == call["before"]["senses"]
        assert row["phases_before"] == {
            n: state["phase"] for n, state in call["before"]["nodal"]["state"].items()
        }
        assert [json.loads(json.dumps(row["proposal"]))] == arm["proposals"]
        assert row["scores"] == arm["scores"]
        assert row["eligible"] and arm["response"]["edge_created"]
        assert (
            arm["response"]["status"] == "executed" and call["stage"]["glyph"] == "UM"
        )
        assert call["stage"]["nodes_processed"] == 1
        actual_weight = next(
            w for u, v, w in arm["exit_support"]["edges"] if {u, v} == {source, B}
        )
        assert actual_weight == row["scores"][0]["weight"]
    finally:
        record_property("control", json.dumps(row, allow_nan=False))


@pytest.mark.admitted_research
def test_two_directions_on_unrepaired_edge(record_property):
    """Two independent singleton proposals conditional on the same A–C loss."""
    arm = load_triangle_records()["loss_ac"]
    assert arm["response"]["requests"] == [A, C]
    assert arm["response"]["status"] == "ambiguous_requests"
    assert not arm["um_calls"] and not arm["proposals"] and not arm["scores"]
    cut = arm["native_cuts"][-1]
    assert cut["cut"] == "post_dispatch" and cut["node"] == C
    assert cut["state"] == arm["exit"]["nodal"]
    assert cut["stored_si"] == arm["exit"]["senses"]
    assert cut["support"] == arm["exit_support"]
    record_property("cut_matches_exit", "true")
    directions = []
    for key, source, target in (("a_to_c", A, C), ("c_to_a", C, A)):
        row = dict(source=source, target=target, arm="loss_ac")
        try:
            _read_direction(arm, source, target, row)
        except Exception as exc:
            row.update(
                eligible=None,
                outcome="unavailable",
                reason=f"{type(exc).__name__}: {exc}",
            )
            raise
        finally:
            record_property(key, json.dumps(row, allow_nan=False))
        directions.append(row)
    eligible_sources = [row["source"] for row in directions if row["eligible"]]
    record_property("eligible_sources", json.dumps(eligible_sources))
