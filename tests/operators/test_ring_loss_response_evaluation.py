"""One supplied batch and stage per call on declared rings that lose a relation.

The retained joint repair record supplies the controls. Each of its four arms
is rebuilt at its recorded entry and run through the current law before any
ring is touched, and a deviation stops the evaluation there. Every sequence
of a ring arm starts from a fresh declared preparation, which is compared
with the declaration before its first call. The prediction and the decision
rule live in ``_ring_loss_rule``: nothing here compares a response with a
prediction.

The rehearsal below runs on rings without phase winding, which are outside
the reserved family, on a triangle state of its own and on stubs. It builds
and reads the declared preparations and executes nothing on them.
"""

import json
import math
import sys
from copy import deepcopy
from dataclasses import asdict
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import networkx as nx
import pytest

from tests.operators import _ring_loss_executed_model as model
from tests.operators import _ring_loss_rule as rule
from tests.operators.test_acquired_triangle_evidence import ROOT
from tests.operators.test_acquired_triangle_robustness import _coordinates, _support
from tests.operators.test_dissonance_arrival_selection import _prepare_offer
from tests.operators.test_emission_triple_mutation import NODES, A, B, C
from tests.operators.test_triangle_joint_repair_evidence import _case, _retained
from tnfr.alias import _node_scalar_epi, get_attr, set_attr
from tnfr.constants import inject_defaults
from tnfr.constants.aliases import (
    ALIAS_DNFR,
    ALIAS_EPI,
    ALIAS_EPI_KIND,
    ALIAS_SI,
    ALIAS_THETA,
    ALIAS_VF,
)
from tnfr.errors import TNFRValueError
from tnfr.operators import _coupling_stage_kernel as kernel
from tnfr.operators.grammar_debt import (
    OPERATOR_STEP_KEY,
    PRIOR_COHERENCE_KEY,
    U2_DEBT_KEY,
    read_grammar_state,
    reset_grammar_state_from_history,
)
from tnfr.operators.grammar_types import RepeatWindowError
from tnfr.operators.preconditions import OperatorPreconditionError
from tnfr.physics.winding_certificates import certify_phase_winding
from tnfr.research import resonance_coupling as law
from tnfr.research.frozen_source import working_source_drift
from tnfr.utils.cache import GRAPH_RUNTIME_CACHE_KEYS, edge_version_update

LAW = "src/tnfr/research/resonance_coupling.py"
# Rehearsal rings, outside the reserved family: no phase winding. With one
# capacity no member can choose Resonance. ``PHASES`` makes the neighbors of a
# member unequal, so a loss changes the index of its two endpoints. ``LOW``
# gives two members a capacity that chooses Resonance on the intact ring.
# ``FOLDED`` runs out and back along one arc: its two members of low capacity
# hold one phase and choose Resonance whatever the support, so their requests
# do not come from a loss and a first stage links them and no other node.
REHEARSAL = rule.DEFAULTS | dict(
    n=8, u=1.0, layout="outside", plan="one_loss", winding=0
)
PHASES = {
    5: (0.0, 0.7, 1.4, 0.8, 0.2),
    7: (0.0, 0.7, 1.4, 2.0, 1.5, 0.8, 0.2),
    8: (0.0, 0.7, 1.4, 2.0, 1.5, 0.8, 0.2, -0.5),
}
LOW = {"m2": 0.3, "m6": 0.3}
FOLDED = dict(
    phases=(0.0, 1.3, 2.6, 3.9, 3.9, 2.6, 1.3, 0.0),
    capacity={"m0": 0.15, "m7": 0.15},
    pressure=0.05,
)


class ControlDeviation(AssertionError):
    """A recorded input differs from its retained or declared counterpart."""


class Stopped(Exception):
    """The law raised inside a call; the sequence's record names the failure."""


def _plain(tree):
    return json.loads(json.dumps(tree, allow_nan=False))


def _dump(tree):
    """Serialize a record without losing it to one unreadable value."""
    try:
        return json.dumps(tree, allow_nan=False, default=repr)
    except ValueError:
        return json.dumps(dict(unreadable=repr(tree)))


def _failure(exc):
    """Name an exception by type, lineage, message and context."""
    context = getattr(exc, "context", None)
    return dict(
        type=type(exc).__name__,
        lineage=[cls.__name__ for cls in type(exc).__mro__[:-1]],
        message=str(getattr(exc, "message", exc)),
        context={
            str(key): (
                value
                if value is None
                or isinstance(value, (str, bool, int))
                or (isinstance(value, float) and math.isfinite(value))
                else repr(value)
            )
            for key, value in (context.items() if isinstance(context, dict) else ())
        },
    )


# Readers ---------------------------------------------------------------------
def _rows(graph):
    rows = {}
    for node, data in graph.nodes(data=True):
        grammar = read_grammar_state(data)
        rows[node] = dict(
            phase=get_attr(data, ALIAS_THETA, strict=True),
            capacity=get_attr(data, ALIAS_VF, strict=True),
            pressure=get_attr(data, ALIAS_DNFR, strict=True),
            epi=_node_scalar_epi(graph, node),
            kind=get_attr(data, ALIAS_EPI_KIND, strict=True, conv=str),
            history=list(grammar.history),
            debt=grammar.u2_debt,
        )
    return rows


def _senses(graph):
    return {node: get_attr(graph.nodes[node], ALIAS_SI, strict=True) for node in graph}


def _winding(graph, ring):
    reading = certify_phase_winding(graph, ring)
    return dict(
        status=reading.status,
        winding=reading.winding,
        margin=reading.minimum_u3_margin,
    )


def _edges(graph):
    return sorted([*sorted((u, v)), w] for u, v, w in graph.edges(data="weight"))


def _situation(graph, ring):
    """Nodal state, counters, clock, support and winding reading of one moment."""
    waits = graph.graph["history"]
    return dict(
        state=_rows(graph),
        waits=dict(since_AL=dict(waits["since_AL"]), since_EN=dict(waits["since_EN"])),
        clock=graph.graph["_t"],
        neighbors={node: list(graph[node]) for node in graph},
        edges=_edges(graph),
        winding=_winding(graph, ring),
    )


def _policy(graph):
    """The policies in force, as the prepared graph stores them."""
    config = graph.graph
    cuts, weights = config["SELECTOR_THRESHOLDS"], config["SI_WEIGHTS"]
    return dict(
        lag=[config["AL_MAX_LAG"], config["EN_MAX_LAG"]],
        grammar=[config["GRAMMAR_CANON"]["enabled"], config["GRAMMAR_REJECTION_MODE"]],
        preconditions=config["VALIDATE_OPERATOR_PRECONDITIONS"],
        clip=[config["CLIP_MODE"], config["EPI_MIN"], config["EPI_MAX"]],
        selector=[cuts["si_hi"], cuts["si_lo"], cuts["dnfr_hi"]],
        index_weights=[weights["alpha"], weights["beta"], weights["gamma"]],
        factors={key: config["GLYPH_FACTORS"][key] for key in rule.FACTORS},
        candidates=[config["UM_CANDIDATE_COUNT"], config.get("_node_sample")],
        link_threshold=config["UM_COMPAT_THRESHOLD"],
        absent_index=config["UM_ABSENT_SI_POLICY"],
        seed=config["RANDOM_SEED"],
    )


def _observed(invoke, seen=None):
    """Run one call of the law and keep what its batch and stage consumed.

    A caller that supplies ``seen`` keeps the observations of a call that
    raised.
    """
    seen = {} if seen is None else seen
    seen.update(trace=None, stage=None, proposals=[], scores=[])
    batch, stage = law._execute_batch_arrival_decision, law.execute_coupling_stage
    propose, weight = kernel.propose_coupling_stage, kernel._link_weight

    def observe_batch(live, *, decision_trace, leaf_resonance_changes):
        seen["trace"] = decision_trace
        return batch(
            live,
            decision_trace=decision_trace,
            leaf_resonance_changes=leaf_resonance_changes,
        )

    def observe_stage(live, operator, targets, **kwargs):
        seen["stage"] = dict(
            targets=list(targets),
            index=_senses(live),
            phases_before={node: row["phase"] for node, row in _rows(live).items()},
        )
        try:
            return stage(live, operator, targets, **kwargs)
        except Exception as exc:
            # The law turns two of these into a status. The reason stays here.
            seen["stage"]["rejected"] = _failure(exc)
            raise

    def observe_proposal(*args, **kwargs):
        result = propose(*args, **kwargs)
        seen["proposals"].append(result)
        return result

    def observe_weight(candidate, phases):
        result = weight(candidate, phases)
        seen["scores"].append(dict(candidate=asdict(candidate), weight=result))
        return result

    with (
        patch.object(law, "_execute_batch_arrival_decision", observe_batch),
        patch.object(law, "execute_coupling_stage", observe_stage),
        patch.object(kernel, "propose_coupling_stage", observe_proposal),
        patch.object(kernel, "_link_weight", observe_weight),
    ):
        seen["response"] = invoke()
    return seen


# Triangle controls ---------------------------------------------------------------
def _triangle_entry(archived):
    """Rebuild one retained arm at its recorded entry. Nothing executes."""
    state, support = archived["entry"]["nodal"], archived["entry_support"]
    factory = _prepare_offer(17 / 32)
    graph = nx.Graph()
    graph.graph.update(
        (key, value)
        for key, value in factory.graph.items()
        if key not in GRAPH_RUNTIME_CACHE_KEYS
    )
    graph.add_nodes_from(factory.nodes(data=True))
    graph.graph["history"] = deepcopy(state["waits"])
    graph.graph["_t"] = state["clock"]
    graph.graph["_edge_version"] = support["version"]
    # The two supplied edges were B-C and A-C; the first Coupling added A-B.
    weights = {frozenset((u, v)): w for u, v, w in support["edges"]}
    for pair in ((B, C), (A, C), (A, B)):
        if frozenset(pair) in weights:
            graph.add_edge(*pair, weight=weights[frozenset(pair)])
    for node in NODES:
        row, data = state["state"][node], graph.nodes[node]
        for alias, field in (
            (ALIAS_EPI, "epi"),
            (ALIAS_VF, "capacity"),
            (ALIAS_DNFR, "pressure"),
            (ALIAS_THETA, "phase"),
        ):
            set_attr(data, alias, row[field])
        set_attr(data, ALIAS_SI, archived["entry"]["senses"][node])
        data.update(epi_kind=row["kind"], glyph_history=list(row["history"]))
        data[U2_DEBT_KEY] = row["debt"]
        data[PRIOR_COHERENCE_KEY] = row["prior_coherence"]
        data[OPERATOR_STEP_KEY] = row["step"]
        if row["inbox"]:
            data["_oz_propagation"] = deepcopy(row["inbox"])
    return graph


def _triangle_at_entry(name, archived):
    """One retained arm with every recorded entry coordinate reproduced."""
    graph = _triangle_entry(archived)
    entry, support = _coordinates(graph), _support(graph)
    if (
        _plain(entry) != archived["entry"]
        or _plain(support) != archived["entry_support"]
    ):
        raise ControlDeviation(f"{name}: the rebuilt entry differs from the record")
    return graph, entry, support


def _triangle_record(graph, entry, support, seen):
    """A triangle arm after its response, in the shape of the retained record."""
    response = seen["response"]
    return _plain(
        dict(
            entry=entry,
            entry_support=support,
            response=dict(
                status=response.status,
                visits=[list(visit) for visit in response.visits],
                requests=list(response.requests),
                edge_created=response.edge_created,
            ),
            scores=seen["scores"],
            exit=_coordinates(graph),
            exit_support=_support(graph),
        )
    )


def _triangle_control(name, archived, controls):
    """Reproduce one consumed arm under the current law, or stop."""
    graph, entry, support = _triangle_at_entry(name, archived)
    try:
        seen = _observed(
            lambda: law.run_acquired_triangle_response(graph, joint_requests=True)
        )
    except Exception as exc:
        controls[name] = dict(failure=_failure(exc))
        raise ControlDeviation(f"{name}: the law raised {type(exc).__name__}") from exc
    controls[name] = _triangle_record(graph, entry, support, seen)
    differing = rule.differences(
        rule.triangle_view(controls[name]), rule.triangle_view(archived)
    )
    if differing:
        raise ControlDeviation(f"{name}: the retained outcome differs: {differing[:6]}")


# Ring arms -----------------------------------------------------------------------
def _ring_graph(declared):
    """The declared preparation as a fresh graph, in the declared visit order."""
    ring, extra = rule.members(declared), rule.outside(declared)
    graph = nx.Graph()
    graph.add_nodes_from((*ring, *extra))
    for k, node in enumerate(ring):
        graph.add_edge(node, ring[(k + 1) % len(ring)], weight=1.0)
    inject_defaults(graph)
    emission, reception = declared["lag"]
    graph.graph.update(
        _t=0.0,
        GRAMMAR_CANON={"enabled": True},
        GRAMMAR_REJECTION_MODE="raise",
        VALIDATE_OPERATOR_PRECONDITIONS=True,
        AL_MAX_LAG=emission,
        EN_MAX_LAG=reception,
        history={
            "since_AL": dict.fromkeys(graph, 0),
            "since_EN": dict.fromkeys(graph, 0),
        },
    )
    for node, row in rule.entry(declared).items():
        data = graph.nodes[node]
        data.update(
            EPI=row["epi"],
            nu_f=row["capacity"],
            delta_nfr=row["pressure"],
            theta=row["phase"],
            epi_kind=row["kind"],
            glyph_history=[],
        )
        reset_grammar_state_from_history(data)
    return graph


def _call(graph, declared, label, sequence):
    """One call of the law on a ring, recorded in the shape that the rule reads."""
    ring = list(rule.members(declared))
    arbitration = [declared["degree_one_rule"], declared["joint_requests"]]
    row = dict(
        label=label, arbitration=arbitration, winding_before=_winding(graph, ring)
    )
    sequence["calls"].append(row)
    # The law is given the graph's own node objects, in the declared order.
    nodes, seen = tuple(graph), {}
    try:
        _observed(
            lambda: law.run_ring_loss_response(
                graph,
                members=nodes[: len(ring)],
                outside=nodes[len(ring) :],
                degree_one_rule=arbitration[0],
                joint_requests=arbitration[1],
            ),
            seen,
        )
    except Exception as exc:
        # What the batch decided and applied before it stopped stays recorded.
        sequence["failure"] = dict(_failure(exc), label=label)
        row.update(
            reached=[
                dict(
                    node=event.node,
                    status=event.status,
                    requested=event.requested_glyph,
                    applied=event.applied_glyph,
                    failure=[
                        event.failure_stage,
                        event.failure_type,
                        event.failure_message,
                    ],
                )
                for event in seen["trace"] or ()
            ],
            stage=seen["stage"],
            **_situation(graph, ring),
        )
        raise Stopped(label) from exc
    response, trace = seen["response"], seen["trace"]
    # None without a stage call. A stage that the law rejected keeps what it
    # read and the reason; an executed one adds what it proposed.
    stage = seen["stage"]
    if response.status == "executed":
        proposal = seen["proposals"][-1]
        stage = dict(
            stage,
            candidates=[
                [link.source, link.target]
                for target in proposal.target_proposals
                for link in target.link_candidates
            ],
            scores=[
                [
                    scored["candidate"]["source"],
                    scored["candidate"]["target"],
                    scored["weight"],
                ]
                for scored in seen["scores"]
            ],
            edges=sorted(
                [*sorted((edge.left, edge.right)), edge.weight]
                for edge in proposal.edges
            ),
        )
    row.update(
        index={
            event.node: (
                None
                if event.selection is None
                else event.selection.normalized_metrics[0]
            )
            for event in trace
        },
        visits=[[event.node, event.applied_glyph] for event in trace],
        decisions=[
            [
                event.node,
                None if event.selection is None else event.selection.base_candidate,
                event.requested_glyph,
                event.lag_reason,
                event.since_al,
                event.since_en,
                event.al_max,
                event.en_max,
                event.status,
            ]
            for event in trace
        ],
        # Index, relative pressure and acceleration as the selector read them.
        selector_read={
            event.node: (
                None
                if event.selection is None
                else list(event.selection.normalized_metrics)
            )
            for event in trace
        },
        requests=list(response.requests),
        status=response.status,
        stage=stage,
        **_situation(graph, ring),
    )


def _follow(graph, declared, steps, sequence):
    """Apply the steps of one sequence to its fresh preparation.

    The sequence ends before a loss whose relation is absent and before a
    call on a support that the law does not admit. Both are outcomes of the
    preceding calls, and the rule reads them from those calls.
    """
    ring = list(rule.members(declared))
    for step in steps:
        if step[0] == "call":
            if not rule.admitted(ring, _edges(graph)):
                sequence["halt"] = dict(step=list(step), reason="unadmitted support")
                return
            _call(graph, declared, step[1], sequence)
        elif graph.has_edge(step[1], step[2]):
            with edge_version_update(graph):
                graph.remove_edge(step[1], step[2])
        else:
            sequence["halt"] = dict(step=list(step), reason="absent relation")
            return


def _run_arm(declared, record):
    """Follow every sequence of one arm from a fresh declared preparation.

    Each preparation is compared with the declaration before a call reads
    it. A declared gate ends its sequence and the next one opens. Any other
    failure propagates and ends the evaluation.
    """
    ring = list(rule.members(declared))
    record["sequences"] = []
    for steps in rule.plan(declared):
        graph = _ring_graph(declared)
        entry = _plain(dict(_situation(graph, ring), policy=_policy(graph)))
        sequence = dict(entry=entry, calls=[])
        record["sequences"].append(sequence)
        differing = rule.differences(entry, rule.start(declared))
        if differing:
            raise ControlDeviation(f"the preparation differs: {differing[:6]}")
        try:
            _follow(graph, declared, steps, sequence)
        except Stopped:
            if not rule.declared_gate(sequence["failure"]):
                raise


def _drift():
    """Sources of the retained joint repair that the working tree changed."""
    with ZipFile(BytesIO(_retained("source.zip"))) as archive:
        manifest = json.loads(archive.read("SOURCE_MANIFEST.json"))["files"]
        archived = {
            name: archive.read(name)
            for name in manifest
            if name.startswith(("src/tnfr/", "tests/"))
            and name.endswith((".py", ".pyi"))
        }
    return list(working_source_drift(ROOT, archived))


def _evaluate(keep):
    """Controls first, then the arms in their declared order.

    A failed control, a preparation that differs from its declaration or a
    failure that is not a declared gate stops the evaluation with the
    remaining arms unopened. Everything recorded up to that point is kept.
    """
    archived, failed = _case(_retained("result.xml"))
    assert not failed
    try:
        keep("source_drift", _dump(_drift()))
    except Exception as exc:
        # The listing is a report. The controls decide whether to continue.
        keep("source_drift", _dump(dict(unavailable=_failure(exc))))
    controls, arms = {}, {}
    try:
        for name in rule.TRIANGLE:
            _triangle_control(name, archived[name], controls)
        for name in rule.ARMS:
            arms[name] = {}
            _run_arm(rule.arm(name), arms[name])
    finally:
        keep("controls", _dump(controls))
        for name, record in arms.items():
            keep(name, _dump(record))


@pytest.mark.admitted_research
def test_ring_loss_response(record_property):
    _evaluate(record_property)


# Rehearsal: construction, stubs, rings without winding and a triangle of our own ----
_declared_graph, _declared_net = _ring_graph, rule.prepare


def _unwound(monkeypatch, phases, capacity=(), pressure=None):
    """Swap the declared preparation for one without winding, in both builders."""
    capacity = dict(capacity)

    def graph(declared):
        built, ring = _declared_graph(declared), rule.members(declared)
        for node, phase in zip(ring, phases):
            built.nodes[node]["theta"] = phase % math.tau
            if pressure is not None:
                built.nodes[node]["delta_nfr"] = pressure
        for node, value in capacity.items():
            built.nodes[node]["nu_f"] = value
        return built

    def net(declared):
        built, ring = _declared_net(declared), rule.members(declared)
        for node, phase in zip(ring, phases):
            built.theta[node] = phase % math.tau
            if pressure is not None:
                built.dnfr[node] = pressure
        for node, value in capacity.items():
            built.vf[node] = value
        return built

    monkeypatch.setattr(sys.modules[__name__], "_ring_graph", graph)
    monkeypatch.setattr(rule, "prepare", net)


def _gated(row, predicted):
    """Differences between a recorded call and the model over every gate."""
    keys = sorted({key for gate in rule.GATES.values() for key in gate})
    assert set(keys) | {"label"} == set(predicted)
    return rule.differences(
        [row[key] for key in keys], [predicted[key] for key in keys]
    )


def test_every_declared_preparation_is_built_as_declared():
    """Construction only: no operator runs on a declared ring."""
    for name in rule.ARMS:
        declared = rule.arm(name)
        graph, ring = _ring_graph(declared), list(rule.members(declared))
        assert tuple(graph) == (*ring, *rule.outside(declared))
        measured = _plain(dict(_situation(graph, ring), policy=_policy(graph)))
        assert rule.same(measured, rule.start(declared))
        winding = measured["winding"]
        assert (winding["status"], winding["winding"]) == ("defined", 1)
        assert winding["margin"] == pytest.approx(
            math.pi / 2 - math.tau / declared["n"], abs=1e-12, rel=0
        )
        assert all(row["history"] == [] for row in measured["state"].values())
        assert rule.admitted(ring, measured["edges"])


def test_retained_triangle_entries_are_rebuilt_without_executing():
    archived, failed = _case(_retained("result.xml"))
    assert not failed
    for name in rule.TRIANGLE:
        graph, entry, support = _triangle_at_entry(name, archived[name])
        assert _plain(_coordinates(graph)) == archived[name]["entry"]
        # A recorded coordinate that the reconstruction does not carry stops it.
        unbuilt = deepcopy(archived[name])
        unbuilt["entry"]["physical_history"][A] = [True, [0.5]]
        with pytest.raises(ControlDeviation, match="rebuilt entry differs"):
            _triangle_at_entry(name, unbuilt)


def test_triangle_control_reads_the_response_and_scores_of_a_record():
    """The control's record and comparison, fed with the retained response."""
    archived, _ = _case(_retained("result.xml"))
    for name in rule.TRIANGLE:
        old = archived[name]
        graph, entry, support = _triangle_at_entry(name, old)
        seen = dict(
            response=SimpleNamespace(
                status=old["response"]["status"],
                visits=tuple(map(tuple, old["response"]["visits"])),
                requests=tuple(old["response"]["requests"]),
                edge_created=old["response"]["edge_created"],
            ),
            scores=deepcopy(old["scores"]),
        )
        record = _triangle_record(graph, entry, support, seen)
        differing = rule.differences(
            rule.triangle_view(record), rule.triangle_view(old)
        )
        # Nothing executed, so the graph still holds the entry: only the exit differs.
        assert differing and all(path.startswith("$.exit") for path in differing)
        seen["response"].status = "requested"
        record = _triangle_record(graph, entry, support, seen)
        assert "$.response.status" in rule.differences(
            rule.triangle_view(record), rule.triangle_view(old)
        )


def test_a_rebuilt_triangle_answers_like_the_live_one_that_recorded_it():
    """The control's reconstruction, on a triangle state of our own.

    The retained record supplies only the shape of the bookkeeping fields:
    every nodal value, history and counter below is declared here, so no
    retained arm is rebuilt and executed.
    """
    archived, _ = _case(_retained("result.xml"))
    made = deepcopy(archived["intact"])
    values = {
        A: (0.30, 0.3, 0.05, 0.0),
        B: (0.25, 1.0, 1.0, 0.3),
        C: (0.20, 0.3, 0.05, 0.5),
    }
    for node, (epi, capacity, pressure, phase) in values.items():
        made["entry"]["nodal"]["state"][node].update(
            epi=epi,
            capacity=capacity,
            pressure=pressure,
            phase=phase,
            kind="form",
            history=["AL"],
            debt=0,
            step=1,
            prior_coherence=False,
            inbox=[],
        )
    made["entry"]["nodal"]["waits"] = {
        key: dict.fromkeys(NODES, 0) for key in ("since_AL", "since_EN")
    }
    live = _triangle_entry(made)
    # A first response leaves in the live graph whatever the engine keeps
    # besides the coordinates that a record holds.
    first = law.run_acquired_triangle_response(live, joint_requests=True)
    assert first.status == "no_request"
    assert first.visits == ((A, "RA"), (B, "IL"), (C, "RA"))
    with edge_version_update(live):
        live.remove_edge(A, C)
    entry, support = _coordinates(live), _support(live)
    recorded = _plain(dict(entry=entry, entry_support=support))
    rebuilt, _, _ = _triangle_at_entry("of our own", recorded)
    live_record, rebuilt_record = (
        _triangle_record(
            graph,
            entry,
            support,
            _observed(
                lambda: law.run_acquired_triangle_response(graph, joint_requests=True)
            ),
        )
        for graph in (live, rebuilt)
    )
    assert live_record["response"] == dict(
        status="executed",
        visits=[[A, "RA"], [B, "IL"], [C, "RA"]],
        requests=[A, C],
        edge_created=True,
    )
    # Bit for bit, bookkeeping included.
    assert rebuilt_record == live_record


def test_source_drift_names_the_sources_changed_since_the_retained_freeze():
    drift = _drift()
    assert drift == sorted(drift) and LAW in drift
    assert all(name.startswith(("src/tnfr/", "tests/")) for name in drift)


@pytest.mark.parametrize(
    "size, layout", [(8, "outside"), (7, "inside"), (5, "outside")]
)
def test_instrument_follows_a_plan_on_an_unwound_ring(monkeypatch, size, layout):
    """Real native batches around a loss, where every member chooses Coherence."""
    declared = REHEARSAL | dict(n=size, layout=layout)
    _unwound(monkeypatch, PHASES[size])
    record = {}
    _run_arm(declared, record)
    record = _plain(record)
    (sequence,) = record["sequences"]
    intact, answer = sequence["calls"]
    assert (intact["label"], answer["label"]) == ("intact", "answer")
    for row in (intact, answer):
        assert all(glyph == "IL" for _, glyph in row["visits"])
        assert (row["status"], row["requests"], row["stage"]) == (
            "no_request",
            [],
            None,
        )
    # The loss changes the index of its two endpoints and of no other node,
    # so a neighbor list kept from before the loss would show here.
    moved = {
        node
        for node, value in intact["index"].items()
        if abs(value - answer["index"][node]) > 1e-6
    }
    assert moved == {"m0", f"m{size - 1}"}
    assert (intact["winding"]["status"], intact["winding"]["winding"]) == ("defined", 0)
    assert (
        answer["winding_before"]["status"] == answer["winding"]["status"] == "undefined"
    )
    verdict = rule.judge(record, rule.predict(declared))
    assert verdict["verdict"] == "as_predicted", verdict


def test_instrument_reads_resonance_and_a_joint_stage_on_an_unwound_ring(monkeypatch):
    """A real batch and stage on an intact ring without winding, against the model."""
    _unwound(monkeypatch, PHASES[8], LOW)
    graph, net = _ring_graph(REHEARSAL), rule.prepare(REHEARSAL)
    ring = list(rule.members(REHEARSAL))
    sequence = dict(calls=[])
    _call(graph, REHEARSAL, "detuned", sequence)
    (row,) = _plain(sequence["calls"])
    assert [glyph for _, glyph in row["visits"]] == [
        "RA" if node in LOW else "IL" for node in (*ring, rule.HOLDER)
    ]
    assert (row["status"], row["requests"]) == ("executed", list(LOW))
    assert len(row["stage"]["candidates"]) == len(row["stage"]["scores"]) == 10
    assert [edge[:2] for edge in row["stage"]["edges"]] == [
        ["m0", "m6"],
        ["m2", "m4"],
        ["m2", "m6"],
    ]
    assert _gated(row, rule.call(net, "detuned", ring)) == []
    # A stage stores its targets as adjacency keys, and the next stage reads
    # those keys by identity: they must be the graph's own node objects.
    own = {id(node) for node in graph}
    assert all(id(peer) in own for node in graph for peer in graph[node])
    # The selector's own reading of the relative pressure is recorded as well.
    assert row["selector_read"]["m2"][:2] == pytest.approx(
        [row["index"]["m2"], 0.1], abs=1e-12, rel=0
    )


def test_instrument_follows_batches_after_a_stage_on_a_folded_ring(monkeypatch):
    """Real calls without winding, one of them on a support that a stage repaired."""
    declared = REHEARSAL | dict(plan="two_losses", lag=(8, 8))
    _unwound(monkeypatch, **FOLDED)
    record = {}
    _run_arm(declared, record)
    record = _plain(record)
    (sequence,) = record["sequences"]
    intact, answer, after = sequence["calls"]
    ring, lost = list(rule.members(declared)), ["m0", "m7"]
    for row in (intact, answer, after):
        assert (row["requests"], row["status"]) == (lost, "executed")
        assert row["winding"]["winding"] == 0
    assert intact["stage"]["edges"] == []
    assert [edge[:2] for edge in answer["stage"]["edges"]] == [lost]
    # The third batch reads the repaired support, whose new relation carries
    # another weight. Its stage adds two chords, so the plan cannot continue.
    assert rule.admitted(ring, answer["edges"])
    assert sum(edge[2] != 1.0 for edge in answer["edges"]) == 1
    assert [edge[:2] for edge in after["stage"]["edges"]] == [
        ["m0", "m6"],
        ["m1", "m7"],
    ]
    assert sequence["halt"] == dict(
        step=["call", "second_answer"], reason="unadmitted support"
    )
    verdict = rule.judge(record, rule.predict(declared))
    assert verdict["verdict"] == "as_predicted", verdict


def test_instrument_follows_a_second_loss_of_a_re_created_relation(monkeypatch):
    """The relation that a stage re-created is removed again, without winding."""
    declared = REHEARSAL | dict(lag=(8, 8))
    _unwound(monkeypatch, **FOLDED)
    ring = list(rule.members(declared))
    lost = ("cut", ring[0], ring[-1])
    steps = [
        ("call", "intact"),
        lost,
        ("call", "answer"),
        lost,
        ("call", "again"),
        ("call", "after"),
    ]
    graph, net = _ring_graph(declared), rule.prepare(declared)
    sequence = dict(calls=[])
    _follow(graph, declared, steps, sequence)
    rows = _plain(sequence["calls"])
    assert [row["label"] for row in rows] == ["intact", "answer", "again"]
    assert sequence["halt"] == dict(step=["call", "after"], reason="unadmitted support")
    expected = []
    for step in steps[:5]:
        if step[0] == "cut":
            net.cut(step[1], step[2])
        else:
            expected.append(rule.call(net, step[1], ring))
    for row, wanted in zip(rows, expected):
        assert _gated(row, wanted) == [], row["label"]
    assert [edge[:2] for edge in rows[1]["stage"]["edges"]] == [["m0", "m7"]]
    assert len(rows[2]["stage"]["edges"]) == 3


def test_instrument_reads_a_real_stage_behind_a_stubbed_batch(monkeypatch):
    """The stage row of the record against the model, with equal phases."""
    ring = list(rule.members(REHEARSAL))
    targets = [ring[0], ring[-1]]
    graph = _ring_graph(REHEARSAL)
    with edge_version_update(graph):
        graph.remove_edge(*targets)

    def batch(live, *, decision_trace, leaf_resonance_changes):
        for node in targets:
            leaf_resonance_changes[node] = True
        return law.BatchArrivalDecision(())

    monkeypatch.setattr(law, "_execute_batch_arrival_decision", batch)
    sequence = dict(calls=[])
    _call(graph, REHEARSAL, "stage_only", sequence)
    (row,) = _plain(sequence["calls"])
    assert row["status"] == "executed" and row["requests"] == targets
    assert len(row["stage"]["edges"]) > 1 and row["visits"] == []

    net = rule.prepare(REHEARSAL)
    net.cut(*targets)
    net.selection_index = {}
    monkeypatch.setattr(model.Net, "batch", lambda self, order=None: ([], targets))
    assert _gated(row, rule.call(net, "stage_only", ring)) == []


def test_a_failed_call_names_its_failure_and_keeps_the_prefix(monkeypatch):
    def refuse(graph, **policy):
        raise KeyError("history")

    monkeypatch.setattr(law, "run_ring_loss_response", refuse)
    record = {}
    with pytest.raises(Stopped):
        _run_arm(REHEARSAL, record)
    (sequence,) = record["sequences"]
    assert sequence["failure"]["type"] == "KeyError"
    assert sequence["failure"]["label"] == "intact" and len(sequence["calls"]) == 1
    assert sequence["calls"][0]["reached"] == []
    assert not rule.declared_gate(sequence["failure"])
    verdict = rule.judge(_plain(record), rule.predict(REHEARSAL))
    assert verdict["verdict"] == "undetermined"


def test_a_batch_that_stops_keeps_the_operators_it_applied():
    """A real batch that the grammar stops at its third node."""
    batch = law._execute_batch_arrival_decision
    graph = _ring_graph(REHEARSAL)
    # A zero form with an empty history fails the initiation rule at m2.
    graph.nodes["m2"]["EPI"] = 0.0
    sequence = dict(calls=[])
    with pytest.raises(Stopped):
        _call(graph, REHEARSAL, "intact", sequence)
    assert law._execute_batch_arrival_decision is batch
    row = _plain(sequence)["calls"][0]
    assert sequence["failure"]["type"] == "StructuralGrammarError"
    assert rule.declared_gate(sequence["failure"])
    reached = [(r["node"], r["status"], r["applied"]) for r in row["reached"]]
    assert reached[:4] == [
        ("m0", "applied", "IL"),
        ("m1", "applied", "IL"),
        ("m2", "failed", None),
        ("m3", "not_reached", None),
    ]
    assert row["reached"][2]["failure"][:2] == ["grammar", "StructuralGrammarError"]
    assert (
        row["state"]["m0"]["history"] == ["IL"] and row["state"]["m2"]["history"] == []
    )
    assert row["stage"] is None


def test_a_declared_gate_ends_its_sequence_and_the_next_one_opens(monkeypatch):
    """Eight sequences without winding; the law is stopped once, in the second."""
    declared = REHEARSAL | dict(plan="every_relation")
    respond, made = law.run_ring_loss_response, []

    def stopped_once(graph, **policy):
        made.append(len(made))
        if len(made) == 5:
            raise RepeatWindowError(rule="U4", candidate="RA", message="veto")
        return respond(graph, **policy)

    monkeypatch.setattr(law, "run_ring_loss_response", stopped_once)
    record = {}
    _run_arm(declared, record)
    record = _plain(record)
    assert len(made) == 23 and len(record["sequences"]) == 8
    stopped = record["sequences"][1]
    assert [row["label"] for row in stopped["calls"]] == ["intact_1", "answer_1"]
    assert stopped["failure"]["label"] == "answer_1"
    assert stopped["failure"]["lineage"][:2] == [
        "RepeatWindowError",
        "StructuralGrammarError",
    ]
    others = [s for k, s in enumerate(record["sequences"]) if k != 1]
    assert all(len(s["calls"]) == 3 and "failure" not in s for s in others)
    verdict = rule.judge(record, rule.predict(declared))
    assert verdict["verdict"] == "deviates", verdict
    assert verdict["reason"] == "declared gate at answer_1: veto, calls"


def test_a_sequence_ends_before_a_call_on_a_support_the_law_does_not_admit(monkeypatch):
    """A stage that adds chords behind a stubbed batch; the next call never opens."""
    declared = REHEARSAL | dict(plan="loss_and_return")
    ring = list(rule.members(declared))
    respond, batches, opened = law.run_ring_loss_response, [], []

    def batch(live, *, decision_trace, leaf_resonance_changes):
        batches.append(len(batches))
        if len(batches) == 2:
            leaf_resonance_changes[ring[0]] = leaf_resonance_changes[ring[-1]] = True
        return law.BatchArrivalDecision(())

    def counted(graph, **policy):
        opened.append(len(opened))
        return respond(graph, **policy)

    monkeypatch.setattr(law, "_execute_batch_arrival_decision", batch)
    monkeypatch.setattr(law, "run_ring_loss_response", counted)
    record = {}
    _run_arm(declared, record)
    record = _plain(record)
    (sequence,) = record["sequences"]
    assert [row["label"] for row in sequence["calls"]] == ["intact", "answer"]
    assert len(opened) == 2 and "failure" not in sequence
    assert sequence["halt"] == dict(
        step=["call", "following"], reason="unadmitted support"
    )
    answer = sequence["calls"][1]
    assert len(answer["stage"]["edges"]) > 1
    assert not rule.admitted(ring, answer["edges"])
    verdict = rule.judge(record, rule.predict(declared))
    assert verdict["verdict"] == "deviates", verdict
    assert "answer:stage" in verdict["reason"] and verdict["checks"]["calls"] is False


@pytest.mark.parametrize(
    "name, change",
    [
        ("intact", lambda g: None),
        ("one absent", lambda g: g.remove_edge("m0", "m7")),
        ("two absent", lambda g: g.remove_edges_from([("m0", "m7"), ("m3", "m4")])),
        ("chord", lambda g: g.add_edge("m0", "m2", weight=1.0)),
        ("holder attached", lambda g: g.add_edge("m0", rule.HOLDER, weight=1.0)),
        ("one re-created", lambda g: g["m0"]["m7"].update(weight=0.8)),
        (
            "two re-created",
            lambda g: [
                g[a][b].update(weight=0.8) for a, b in (("m0", "m7"), ("m3", "m4"))
            ],
        ),
        ("below the threshold", lambda g: g["m0"]["m7"].update(weight=0.7)),
        ("above one", lambda g: g["m0"]["m7"].update(weight=1.2)),
        (
            "absent and re-created",
            lambda g: (g.remove_edge("m0", "m7"), g["m3"]["m4"].update(weight=0.9)),
        ),
        (
            "chord for a relation",
            lambda g: (g.remove_edge("m0", "m7"), g.add_edge("m0", "m2", weight=1.0)),
        ),
    ],
)
def test_the_rule_admits_the_supports_that_the_law_admits(monkeypatch, name, change):
    """Admission reads the support only: the batch is a stub and nothing executes."""
    ring = list(rule.members(REHEARSAL))
    graph = _ring_graph(REHEARSAL)
    change(graph)
    monkeypatch.setattr(
        law,
        "_execute_batch_arrival_decision",
        lambda live, *, decision_trace, leaf_resonance_changes: law.BatchArrivalDecision(
            ()
        ),
    )
    try:
        law.run_ring_loss_response(
            graph,
            members=tuple(ring),
            outside=rule.outside(REHEARSAL),
            degree_one_rule=False,
        )
        admitted = True
    except ValueError:
        admitted = False
    assert rule.admitted(ring, _edges(graph)) is admitted, name
    assert admitted is (
        name in ("intact", "one absent", "one re-created", "absent and re-created")
    )


def test_a_control_that_raises_is_recorded_and_stops(monkeypatch):
    archived, _ = _case(_retained("result.xml"))

    def broken(graph, **policy):
        raise KeyError("history")

    monkeypatch.setattr(law, "run_acquired_triangle_response", broken)
    controls = {}
    with pytest.raises(ControlDeviation, match="intact: the law raised KeyError"):
        _triangle_control("intact", archived["intact"], controls)
    assert controls["intact"]["failure"]["type"] == "KeyError"


def test_failures_keep_what_the_declared_gates_name():
    identity = TNFRValueError(
        "Resonance identity gate rejected the proposed propagation: kind",
        context={"node": object(), "epi": 0.25, "gap": math.inf},
    )
    row = _failure(identity)
    assert row["type"] == "TNFRValueError" and rule.declared_gate(row)
    assert row["context"]["epi"] == 0.25
    assert all(isinstance(row["context"][key], str) for key in ("node", "gap"))
    json.dumps(row, allow_nan=False)
    declared = (
        RuntimeError("the requested Coupling did not execute exactly"),
        law.StructuralGrammarError(rule="U2", candidate="RA", message="debt"),
        RepeatWindowError(rule="U4", candidate="RA", message="window"),
        OperatorPreconditionError("Transition", "structural frequency too low"),
        TNFRValueError(
            "resonance: no compatible neighbor",
            context={"failed_condition": "u3_phase_compatibility"},
        ),
        TNFRValueError("Coupling merged phase would violate the final U3 gate"),
    )
    assert all(rule.declared_gate(_failure(exc)) for exc in declared)
    undeclared = (
        RuntimeError("observer failed"),
        TNFRValueError("Unknown alias"),
        TNFRValueError(
            "resonance: no compatible neighbor", context={"failed_condition": "alias"}
        ),
        ValueError("Expected the declared ring with at most one relation removed"),
        ValueError("Coupling merged phase would violate the final U3 gate"),
        KeyError("history"),
    )
    assert not any(rule.declared_gate(_failure(exc)) for exc in undeclared)


def test_a_changed_preparation_stops_before_the_first_call(monkeypatch):
    monkeypatch.setattr(
        law, "run_ring_loss_response", lambda *a, **k: pytest.fail("call opened")
    )
    changed = REHEARSAL | dict(u=0.9)
    monkeypatch.setattr(rule, "prepare", lambda declared: _declared_net(changed))
    record = {}
    with pytest.raises(ControlDeviation, match="preparation differs"):
        _run_arm(REHEARSAL, record)
    (sequence,) = record["sequences"]
    assert sequence["calls"] == []
    monkeypatch.undo()
    verdict = rule.judge(_plain(record), rule.predict(REHEARSAL | dict(u=0.9)))
    assert verdict["reason"] == "the arm did not start from the declared preparation"


def test_a_sequence_ends_at_a_loss_whose_relation_is_absent():
    """A second loss of a pair that the first answer did not regain."""
    twice = REHEARSAL | dict(plan="two_losses")
    record = {}
    _run_arm(twice, record)
    (sequence,) = record["sequences"]
    labels = [row["label"] for row in sequence["calls"]]
    assert labels == ["intact", "answer", "following"]
    assert sequence["halt"] == dict(step=["cut", "m0", "m7"], reason="absent relation")
    prediction = rule.predict(twice)
    assert [row["label"] for row in prediction["sequences"][0]["calls"]] == labels
    assert rule.judge(_plain(record), prediction)["verdict"] == "as_predicted"


def test_evaluation_stops_at_a_failure_that_is_not_a_declared_gate(monkeypatch):
    module, kept, opened = sys.modules[__name__], [], []

    def control(name, archived, controls):
        controls[name] = dict(reproduced=name)

    def run(declared, record):
        name = next(n for n in rule.ARMS if rule.arm(n) == declared)
        opened.append(name)
        record["sequences"] = []
        if name == "outside":
            raise Stopped("answer_0")

    monkeypatch.setattr(module, "_drift", lambda: ["src/tnfr/changed.py"])
    monkeypatch.setattr(module, "_triangle_control", control)
    monkeypatch.setattr(module, "_run_arm", run)
    with pytest.raises(Stopped):
        _evaluate(lambda name, value: kept.append((name, json.loads(value))))
    assert opened == list(rule.ARMS)[: list(rule.ARMS).index("outside") + 1]
    assert [name for name, _ in kept] == ["source_drift", "controls", *opened]
    assert list(dict(kept)["controls"]) == list(rule.TRIANGLE)

    def deviating(name, archived, controls):
        raise ControlDeviation(name)

    kept.clear()
    opened.clear()
    monkeypatch.setattr(module, "_triangle_control", deviating)
    with pytest.raises(ControlDeviation):
        _evaluate(lambda name, value: kept.append((name, json.loads(value))))
    assert opened == [] and [name for name, _ in kept] == ["source_drift", "controls"]

    def unlisted():
        raise OSError("archive unreadable")

    kept.clear()
    monkeypatch.setattr(module, "_drift", unlisted)
    monkeypatch.setattr(module, "_triangle_control", control)
    monkeypatch.setattr(module, "_run_arm", lambda declared, record: None)
    _evaluate(lambda name, value: kept.append((name, json.loads(value))))
    assert dict(kept)["source_drift"]["unavailable"]["type"] == "OSError"
    assert [name for name, _ in kept][2:] == list(rule.ARMS)
