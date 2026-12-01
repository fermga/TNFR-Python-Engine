"""Four interventions from one acquired triangle under a single native response."""

import json
import math
from dataclasses import asdict
from hashlib import sha256
from random import Random
from unittest.mock import patch
from xml.etree import ElementTree

import networkx as nx
import pytest

from tests.operators.test_acquired_edge_form_response import _acquire
from tests.operators.test_acquired_edge_recovery import REFERENCE, REFERENCE_SHA
from tests.operators.test_batch_arrival_recipient_action import _snapshot
from tests.operators.test_dissonance_arrival_selection import _prepare_offer
from tests.operators.test_emission_triple_mutation import NODES, A, B, C
from tests.operators.test_resonance_coupling_response import _stored_senses
from tnfr import operators
from tnfr.alias import _node_scalar_epi
from tnfr.dynamics import selectors
from tnfr.operators import _coupling_stage_kernel as kernel
from tnfr.operators.network_stage import GraphTransactionSnapshot
from tnfr.research import resonance_coupling as law
from tnfr.utils.cache import edge_version_update, get_graph_version

ARMS = (("intact", None), ("loss_ab", (A, B)), ("loss_bc", (B, C)), ("loss_ac", (A, C)))
PREDICTED_REQUESTS = {"intact": (), "loss_ab": (A,), "loss_bc": (C,), "loss_ac": (A, C)}


def _prior_control():
    """Authenticate the positive-control endpoint without calling its producer."""
    raw = (REFERENCE / "result.xml").read_bytes()
    assert sha256(raw).hexdigest() == REFERENCE_SHA
    (item,) = ElementTree.fromstring(raw).findall(
        ".//property[@name='removed_enabled']"
    )
    return json.loads(item.attrib["value"])


def _support(graph):
    return {
        "nodes": tuple(graph),
        "neighbors": {node: tuple(graph[node]) for node in graph},
        "edges": tuple(graph.edges(data="weight")),
        "version": get_graph_version(graph.graph, "_edge_version"),
    }


def _coordinates(graph):
    return {
        "nodal": _snapshot(graph),
        "senses": _stored_senses(graph),
        "physical_history": {
            n: ("epi_time_history" in row, tuple(row.get("epi_time_history", ())))
            for n, row in graph.nodes(data=True)
        },
    }


def _intervene(graph, missing):
    """Apply a common invalidation even for the intact control."""
    prior = _support(graph)
    removed = frozenset(missing or ())
    with edge_version_update(graph):
        if missing is not None:
            graph.remove_edge(*missing)
    after = _support(graph)
    assert after["nodes"] == prior["nodes"] and after["version"] > prior["version"]
    for node, neighbors in prior["neighbors"].items():
        assert after["neighbors"][node] == tuple(
            n for n in neighbors if frozenset((n, node)) != removed
        )
    assert after["edges"] == tuple(
        edge for edge in prior["edges"] if frozenset(edge[:2]) != removed
    )
    return after


def _run_arm(graph, record, **policy):
    """Observe one response; ``policy`` selects the law's request arbitration."""
    cuts, reads, calls, proposals, scores = [], [], [], [], []
    record.update(
        native_cuts=cuts,
        ra_reads=reads,
        um_calls=calls,
        proposals=proposals,
        scores=scores,
    )
    boundary = selectors._NativeBatchObservation.boundary
    neighbors = operators._runtime_u3_neighbors
    batch = law._execute_batch_arrival_decision
    stage = law.execute_coupling_stage
    propose = kernel.propose_coupling_stage
    score = kernel._link_weight

    def visit(observer, phase, node=None):
        boundary(observer, phase, node)
        if phase in ("dispatch", "post_dispatch"):
            cuts.append(
                dict(
                    cut=phase,
                    node=node,
                    state=_snapshot(graph),
                    stored_si=_stored_senses(graph),
                    support=_support(graph),
                )
            )

    def observe_neighbors(node, glyph):
        resolution, admitted = neighbors(node, glyph)
        if glyph == "RA":
            reads.append(
                dict(
                    node=node.n,
                    target_epi=_node_scalar_epi(graph, node.n),
                    **asdict(resolution),
                    participant_forms=tuple(
                        _node_scalar_epi(graph, peer.n) for peer in admitted
                    ),
                )
            )
        return resolution, admitted

    def observe_batch(live, *, decision_trace, leaf_resonance_changes):
        try:
            return batch(
                live,
                decision_trace=decision_trace,
                leaf_resonance_changes=leaf_resonance_changes,
            )
        finally:
            record["decisions"] = [asdict(event) for event in decision_trace]
            record["leaf_bits"] = dict(leaf_resonance_changes)

    def observe_um(live, operator, targets, **kwargs):
        call = dict(
            targets=targets,
            strict=kwargs.get("validate_preconditions"),
            explicit_partner=kwargs.get("potential_partner"),
            functional_links=live.graph.get("UM_FUNCTIONAL_LINKS", True),
            before=_coordinates(live),
            support=_support(live),
        )
        calls.append(call)
        result = stage(live, operator, targets, **kwargs)
        call["stage"] = asdict(result)
        return result

    def observe_proposal(*args, **kwargs):
        result = propose(*args, **kwargs)
        proposals.append(asdict(result))
        return result

    def observe_score(candidate, phases):
        result = score(candidate, phases)
        scores.append(
            dict(candidate=asdict(candidate), phases=dict(phases), weight=result)
        )
        return result

    try:
        with (
            patch.object(selectors._NativeBatchObservation, "boundary", visit),
            patch.object(operators, "_runtime_u3_neighbors", observe_neighbors),
            patch.object(law, "_execute_batch_arrival_decision", observe_batch),
            patch.object(law, "execute_coupling_stage", observe_um),
            patch.object(kernel, "propose_coupling_stage", observe_proposal),
            patch.object(kernel, "_link_weight", observe_score),
        ):
            response = law.run_acquired_triangle_response(graph, **policy)
            record["response"] = asdict(response)
    finally:
        record.update(exit=_coordinates(graph), exit_support=_support(graph))


def _classify(arms, reference):
    """Check the observation cuts independently and retain every measured outcome."""
    comparison = {}
    for name, missing in ARMS:
        arm = arms[name]
        entry = arm["entry_support"]
        cuts = arm["native_cuts"]
        assert [(cut["node"], cut["cut"]) for cut in cuts] == [
            (node, side) for node in NODES for side in ("dispatch", "post_dispatch")
        ]
        own_rows = {}
        for before, after, decision in zip(
            cuts[::2], cuts[1::2], arm["decisions"], strict=True
        ):
            node = before["node"]
            assert decision["node"] == node
            before_epi = before["state"]["state"][node]["epi"]
            after_epi = after["state"]["state"][node]["epi"]
            if len(entry["neighbors"][node]) == 1:
                own_rows[node] = {
                    "glyph": decision["applied_glyph"],
                    "before_epi": before_epi,
                    "after_epi": after_epi,
                    "changed_by_ra": (
                        decision["status"] == "applied"
                        and decision["applied_glyph"] == "RA"
                        and before_epi != after_epi
                    ),
                }
        bits = {node: row["changed_by_ra"] for node, row in own_rows.items()}
        assert arm["leaf_bits"] == bits
        requests = tuple(node for node in NODES if bits.get(node))
        response = arm["response"]
        assert tuple(response["requests"]) == requests
        final = {frozenset((u, v)): w for u, v, w in arm["exit_support"]["edges"]}
        before_edges = {frozenset((u, v)): w for u, v, w in entry["edges"]}
        assert len(arm["um_calls"]) == int(len(requests) == 1)
        for call in arm["um_calls"]:
            assert tuple(call["targets"]) == requests and call["strict"] is True
            assert call["explicit_partner"] is None and call["functional_links"] is True
        triangle = {frozenset((A, B)), frozenset((B, C)), frozenset((A, C))}
        # Preserve observations of the pre-response support and actual accepted
        # edge. An unexpected topology change cannot be credited to a later UM.
        pre_um_supports = [cut["support"] for cut in cuts] + [
            call["support"] for call in arm["um_calls"]
        ]
        native_support_held = all(
            observed["nodes"] == entry["nodes"]
            and observed["edges"] == entry["edges"]
            and observed["neighbors"] == entry["neighbors"]
            for observed in pre_um_supports
        )
        created_by_um = False
        if (
            missing is not None
            and native_support_held
            and response["status"] == "executed"
        ):
            pair = frozenset(missing)
            created_by_um = any(
                frozenset((e["left"], e["right"])) == pair
                and e["weight"] == final.get(pair)
                and any(
                    frozenset((s["candidate"]["source"], s["candidate"]["target"]))
                    == pair
                    and s["weight"] == e["weight"]
                    for s in arm["scores"]
                )
                for proposal in arm["proposals"]
                for e in proposal["edges"]
            )
        clock = arm["entry"]["nodal"]["clock"]
        comparison[name] = dict(
            leaf_rows=own_rows,
            prediction_matched=requests == PREDICTED_REQUESTS[name],
            response_status=response["status"],
            native_support_held=native_support_held,
            clock_held=all(cut["state"]["clock"] == clock for cut in cuts)
            and arm["exit"]["nodal"]["clock"] == clock,
            missing_edge_created_by_um=created_by_um,
            triangle_present=set(final) == triangle,
            missing_edge_present=missing is not None and frozenset(missing) in final,
            missing_edge_weight=final.get(frozenset(missing or ())),
            surviving_weights_preserved=all(
                final.get(edge) == w for edge, w in before_edges.items()
            ),
        )
    historical_weight = next(
        w for u, v, w in reference["exit_edges"] if {u, v} == {A, B}
    )
    actual = comparison["loss_ab"]["missing_edge_weight"]
    comparison["loss_ab"]["historical_weight"] = historical_weight
    comparison["loss_ab"]["historical_weight_matched"] = (
        actual is not None and abs(actual - historical_weight) <= 2e-13
    )
    return comparison


@pytest.mark.admitted_research
def test_acquired_triangle_single_edge_losses(record_property):
    reference = _prior_control()
    preparation = {"prior_control_xml_sha256": REFERENCE_SHA}
    arms = {}
    try:
        graph = _prepare_offer(17 / 32)
        graph.remove_edge(A, B)
        graph.nodes[A].update(EPI=1 / 4, delta_nfr=1 / 32)
        graph.nodes[B].update(EPI=25 / 64, theta=math.pi / 12, delta_nfr=1 / 2)
        graph.nodes[C].update(EPI=1 / 2, delta_nfr=5 / 512)
        preparation["initial"] = _coordinates(graph)
        preparation["initial_support"] = _support(graph)
        preparation["acquisition"] = {}
        _acquire(graph, True, preparation["acquisition"])
        common = _coordinates(graph)
        support = _support(graph)
        preparation.update(common=common, acquired_support=support)
        assert json.loads(json.dumps(common["nodal"])) == reference["first"]["after_um"]
        assert (
            json.loads(json.dumps(support["edges"]))
            == reference["first"]["acquired_edges"]
        )
        snapshot = GraphTransactionSnapshot(graph)
        for index, (name, missing) in enumerate(ARMS):
            arm = arms[name] = {"removed": missing}
            if index:
                snapshot.restore(graph)
            assert _coordinates(graph) == common and _support(graph) == support
            arm["entry_support"] = _intervene(graph, missing)
            arm["entry"] = _coordinates(graph)
            assert arm["entry"] == common
            _run_arm(graph, arm)
        record_property(
            "comparison", json.dumps(_classify(arms, reference), allow_nan=False)
        )
    finally:
        record_property("preparation", json.dumps(preparation, allow_nan=False))
        for name, arm in arms.items():
            record_property(name, json.dumps(arm, allow_nan=False))


def test_synthetic_branches_restore_neighbor_order_aliases_and_rng():
    graph = nx.Graph()
    graph.add_nodes_from(NODES)
    graph.add_weighted_edges_from(((B, C, 1.0), (A, C, 1.0), (A, B, 0.375)))
    assert tuple(graph[C]) == (B, A)
    rng = Random(1701)
    graph.graph["branch_rng"] = rng
    shared = graph.nodes[C]["payload"] = [3, 7]
    graph.graph["shared"] = shared
    common = _support(graph)
    rng_state = rng.getstate()
    snapshot = GraphTransactionSnapshot(graph)
    for _, missing in ARMS:
        snapshot.restore(graph)
        assert _support(graph) == common
        assert graph.nodes[C]["payload"] is graph.graph["shared"] is shared
        assert shared == [3, 7]
        assert graph.graph["branch_rng"] is rng and rng.getstate() == rng_state
        _intervene(graph, missing)
        rng.random()
        shared.append(9)


def test_synthetic_observation_keeps_unavailable_si_and_an_unaccepted_score(
    monkeypatch,
):
    graph = nx.path_graph(NODES)
    for node in graph:
        graph.nodes[node]["EPI"] = 0.125
    graph.graph.update(
        _t=0.0,
        history={key: dict.fromkeys(NODES, 0) for key in ("since_EN", "since_AL")},
    )
    candidate = kernel.CouplingLinkCandidate(A, C, 0.25, -0.25, 0.1, 0.3)
    phases = dict.fromkeys(NODES, 0.0)
    expected_weight = kernel._link_weight(candidate, phases)
    empty_proposal = kernel.CouplingStageProposal((), (), (), ())

    def synthetic_response(graph):
        kernel._link_weight(candidate, phases)
        kernel.propose_coupling_stage(graph, ())
        return law.ResonanceCouplingResult(
            "no_request", law.BatchArrivalDecision(()), (), ()
        )

    monkeypatch.setattr(kernel, "propose_coupling_stage", lambda *args: empty_proposal)
    monkeypatch.setattr(law, "run_acquired_triangle_response", synthetic_response)
    recorded = {}
    _run_arm(graph, recorded)
    assert recorded["exit"]["senses"] == dict.fromkeys(NODES)
    assert recorded["scores"] == [
        dict(candidate=asdict(candidate), phases=phases, weight=expected_weight)
    ]
    assert recorded["proposals"][0]["edges"] == () and not graph.has_edge(A, C)
