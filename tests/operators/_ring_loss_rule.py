"""Declared arms, prediction and decision rule of the ring loss evaluation.

Frozen with the protocol. Plain arithmetic and comparisons on declared and
recorded values, with no engine, producer or file access, so these bytes and
those of the arithmetic model are the complete rule. The evidence reader
checks that the working copies still equal the archived ones.
"""

import math

from tests.operators import _ring_loss_executed_model as model

TOL = 2e-13
KIND = "form"
HOLDER = "holder"
RHO = 0.1
LIMIT = model.LIMIT
TRIANGLE = ("intact", "loss_ab", "loss_bc", "loss_ac")
TRIANGLE_STATE = ("epi", "phase", "capacity", "pressure", "kind", "history", "debt")
# Exceptions that are outcomes of the declared law on an admitted ring: a
# class in the exception's lineage, the start of its message and, where one
# is named, the failed condition in its context. A grammar rejection, a
# precondition rejection, the phase gate before a Resonance or Coupling
# dispatch, the identity gate of Resonance, the two phase gates of the
# Coupling stage and the law's postcondition on the stage. Any other failure
# leaves the response unread.
DECLARED_GATES = (
    ("StructuralGrammarError", "", None),
    ("OperatorPreconditionError", "", None),
    ("TNFRValueError", "", "u3_phase_compatibility"),
    ("TNFRValueError", "Resonance phase gate rejected the operation", None),
    (
        "TNFRValueError",
        "Resonance identity gate rejected the proposed propagation",
        None,
    ),
    ("TNFRValueError", "Coupling phase gate rejected the operation", None),
    ("TNFRValueError", "Coupling merged phase would violate the final U3 gate", None),
    ("RuntimeError", "the requested Coupling did not execute exactly", None),
)
# Every arm uses the default thresholds, weights and factors. ``lag`` is the
# declared (Emission, Reception) limit. ``layout`` says where the two maxima
# sit: one isolated node outside the ring, or member ``m0``. The arms run in
# this order, so an instrument failure stops before the later ones open.
DEFAULTS = dict(degree_one_rule=False, joint_requests=True, lag=(5, 3), winding=1)
ARMS = {
    "above": dict(n=6, u=0.45, layout="outside", plan="one_loss"),
    "below": dict(n=6, u=0.33, layout="outside", plan="intact", joint_requests=False),
    "five": dict(n=5, u=0.39, layout="outside", plan="one_loss"),
    "edge_high_out": dict(n=6, u=0.4296, layout="outside", plan="loss_and_return"),
    "edge_high_in": dict(n=6, u=0.4284, layout="outside", plan="loss_and_return"),
    "edge_low_out": dict(n=6, u=0.3646, layout="outside", plan="loss_and_return"),
    "edge_low_in": dict(n=6, u=0.3657, layout="outside", plan="loss_and_return"),
    "outside": dict(n=6, u=0.397, layout="outside", plan="every_relation"),
    "inside": dict(n=6, u=0.397, layout="inside", plan="every_relation"),
    "second_six": dict(n=6, u=0.38, layout="outside", plan="two_losses", lag=(8, 8)),
    "second_seven_low": dict(
        n=7, u=0.378, layout="outside", plan="two_losses", lag=(8, 8)
    ),
    "second_seven_high": dict(
        n=7, u=0.4, layout="outside", plan="two_losses", lag=(8, 8)
    ),
}
# Operator factors that the three modeled operators read, by configured name.
FACTORS = dict(
    IL_dnfr_factor=model.IL_DNFR,
    RA_epi_diff=model.RA_EPI,
    RA_vf_amplification=model.RA_VF,
    RA_phase_coupling=model.RA_PHASE,
    UM_theta_push=model.UM_PUSH,
    UM_vf_sync=model.UM_VF,
    UM_dnfr_reduction=model.UM_DNFR,
)


def arm(name):
    """Complete declaration of one arm."""
    return DEFAULTS | ARMS[name]


def members(declared):
    return tuple(f"m{k}" for k in range(declared["n"]))


def outside(declared):
    return (HOLDER,) if declared["layout"] == "outside" else ()


def entry(declared):
    """Declared nodal state: one winding, one capacity and one pressure."""
    size = declared["n"]
    forms = model.alternating(size) if size % 2 == 0 else model.graded(size)
    rows = {
        node: dict(
            phase=math.tau * k * declared["winding"] / size,
            capacity=declared["u"],
            pressure=RHO,
            epi=forms[k],
            kind=KIND,
        )
        for k, node in enumerate(members(declared))
    }
    maxima = dict(capacity=1.0, pressure=1.0)
    if declared["layout"] == "inside":
        rows["m0"].update(maxima)
    else:
        rows[HOLDER] = dict(phase=0.0, epi=-0.3, kind=KIND, **maxima)
    return rows


def policy(declared):
    """Policies in force on a fresh preparation, in the shape that is recorded.

    Lag limits; strict grammar and its rejection mode; preconditions; the
    clipping of the form; the selector cuts and index weights that the path
    reads; the operator factors; the candidate count and stored node sample;
    the link threshold; the policy for a member that stores no index; and the
    configured seed, which the modeled path never consumes.
    """
    return dict(
        lag=list(declared["lag"]),
        grammar=[True, "raise"],
        preconditions=True,
        clip=["hard", -1.0, 1.0],
        selector=[model.SI_HI, model.SI_LO, model.DNFR_HI],
        index_weights=[model.ALPHA, model.BETA, model.GAMMA],
        factors=dict(FACTORS),
        candidates=[0, None],
        link_threshold=model.THRESHOLD,
        absent_index="observe",
        seed=0,
    )


def plan(declared):
    """Supplied sequences of one arm.

    Each sequence starts from a fresh declared preparation, so none continues
    from the state that another one left. A step is a call of the law or the
    loss of a relation.
    """
    ring = members(declared)
    lost = ("cut", ring[0], ring[-1])
    intact, answer, after = (
        ("call", label) for label in ("intact", "answer", "following")
    )
    kind = declared["plan"]
    if kind == "intact":
        return [[intact]]
    if kind == "one_loss":
        return [[intact, lost, answer]]
    if kind == "loss_and_return":
        return [[intact, lost, answer, after]]
    if kind == "two_losses":
        second = [lost, ("call", "second_answer"), ("call", "second_following")]
        return [[intact, lost, answer, after, *second]]
    return [
        [
            ("call", f"intact_{k}"),
            ("cut", node, ring[(k + 1) % len(ring)]),
            ("call", f"answer_{k}"),
            ("call", f"following_{k}"),
        ]
        for k, node in enumerate(ring)
    ]


def prepare(declared):
    rule = "degree" if declared["degree_one_rule"] else "any"
    net = model.Net(rule=rule, joint=declared["joint_requests"])
    net.lag_limits = tuple(declared["lag"])
    net.monitored = list(members(declared))
    for node, row in entry(declared).items():
        net.add(
            node,
            row["phase"],
            row["capacity"],
            row["pressure"],
            row["epi"],
            kind=row["kind"],
        )
    ring = members(declared)
    for k, node in enumerate(ring):
        net.link(node, ring[(k + 1) % len(ring)])
    return net


def admitted(ring, edges):
    """Whether the law admits a support, from recorded ``[left, right, weight]``.

    The declared ring with at most one relation absent: every edge joins two
    consecutive members, supplied relations carry unit weight and at most one
    carries another weight, from the link threshold up to one.
    """
    size = len(ring)
    relations = {frozenset((ring[k], ring[(k + 1) % size])) for k in range(size)}
    pairs = [frozenset(edge[:2]) for edge in edges]
    if not size - 1 <= len(pairs) <= size or len(set(pairs)) != len(pairs):
        return False
    if any(pair not in relations for pair in pairs):
        return False
    weights = [edge[2] for edge in edges]
    if any(not model.THRESHOLD <= weight <= 1 for weight in weights):
        return False
    return sum(weight != 1 for weight in weights) <= 1


def _winding(net, ring):
    pairs = list(zip(ring, ring[1:] + ring[:1]))
    if any(frozenset(pair) not in net.weight for pair in pairs):
        return dict(status="undefined", winding=None, margin=None)
    steps = [model.wrap(net.theta[b] - net.theta[a]) for a, b in pairs]
    return dict(
        status="defined",
        winding=round(math.fsum(steps) / math.tau),
        margin=LIMIT - max(map(abs, steps)),
    )


def situation(net, ring):
    """Nodal state, counters, clock, support and winding reading of one moment."""
    return dict(
        state={
            node: dict(
                phase=net.theta[node],
                capacity=net.vf[node],
                pressure=net.dnfr[node],
                epi=net.epi[node],
                kind=net.kind[node],
                history=list(net.hist[node]),
                debt=net.debt[node],
            )
            for node in net.order
        },
        waits=dict(since_AL=dict(net.since_al), since_EN=dict(net.since_en)),
        clock=0.0,
        neighbors={node: list(peers) for node, peers in net.adj.items()},
        edges=sorted([*sorted(pair), w] for pair, w in net.weight.items()),
        winding=_winding(net, ring),
    )


def start(declared):
    """What a fresh preparation holds before its first call."""
    ring = list(members(declared))
    return dict(situation(prepare(declared), ring), policy=policy(declared))


def call(net, label, ring):
    """One call of the law on the model, in the shape that the evaluator records."""
    before = _winding(net, ring)
    result = net.respond()
    stage = None
    if result["status"] == "executed":
        rows = result["report"]
        stage = dict(
            targets=list(result["requests"]),
            index=dict(net.stage_index),
            phases_before=dict(net.stage_phases),
            candidates=[[row["target"], row["candidate"]] for row in rows],
            scores=[
                [row["target"], row["candidate"], row["score"]]
                for row in rows
                if row["final_gap"] <= LIMIT
            ],
            edges=sorted([*sorted(pair), w] for pair, w in result["edges"].items()),
        )
    limits = net.lag_limits or (model.AL_MAX_LAG, model.EN_MAX_LAG)
    return dict(
        label=label,
        arbitration=[net.rule == "degree", net.joint],
        winding_before=before,
        index=dict(result["index"]),
        visits=[list(visit) for visit in result["visits"]],
        # Per node: base choice, request, lag reason, the two lag counters
        # that the batch consumed, their limits and the outcome.
        decisions=[
            [
                node,
                net.base[node],
                glyph,
                None,
                net.since_al[node],
                net.since_en[node],
                *limits,
                "applied",
            ]
            for node, glyph in result["visits"]
        ],
        requests=list(result["requests"]),
        status=result["status"],
        stage=stage,
        **situation(net, ring),
    )


def predict(declared):
    """What the arithmetic model does on a declared preparation and plan.

    A sequence ends early as the evaluator ends it: at a loss whose relation
    is absent, or before a call on a support that the law does not admit.
    """
    ring, sequences = list(members(declared)), plan(declared)
    record = dict(
        ring=ring,
        plan=[[list(step) for step in steps] for steps in sequences],
        sequences=[],
    )
    for steps in sequences:
        net = prepare(declared)
        made = dict(entry=start(declared), calls=[])
        record["sequences"].append(made)
        for step in steps:
            if step[0] == "call":
                if not admitted(ring, situation(net, ring)["edges"]):
                    break
                made["calls"].append(call(net, step[1], ring))
            elif frozenset(step[1:]) in net.weight:
                net.cut(step[1], step[2])
            else:
                break
    return record


def margins(declared):
    """Smallest distance of each kind of predicted decision from its cut.

    ``index`` and ``pressure`` are the selector's cuts at the start of a
    batch, ``snapshot_gap`` and ``final_gap`` the phase limit for a requester
    and another node before and after the merge, and ``score`` the link
    threshold. The tolerance of a comparison is far below all of them.
    """
    ring, out = list(members(declared)), {}

    def note(kind, value):
        out[kind] = min(out.get(kind, value), value)

    for steps in plan(declared):
        net = prepare(declared)
        for step in steps:
            if step[0] == "cut":
                net.cut(step[1], step[2])
                continue
            index, (_, top) = net.sense(), net.maxima()
            for node in net.order:
                cut = min(
                    abs(index[node] - model.SI_HI), abs(index[node] - model.SI_LO)
                )
                note("index", cut)
                if model.SI_LO < index[node] < model.SI_HI:
                    note("pressure", model.DNFR_HI - abs(net.dnfr[node]) / top)
            row = call(net, step[1], ring)
            if row["stage"] is None:
                continue
            before = row["stage"]["phases_before"]
            for _, _, score in row["stage"]["scores"]:
                note("score", abs(score - model.THRESHOLD))
            for target in row["stage"]["targets"]:
                for other in net.order:
                    if other != target:
                        gap = abs(model.wrap(before[target] - before[other]))
                        note("snapshot_gap", abs(gap - LIMIT))
            for target, other in row["stage"]["candidates"]:
                gap = model.wrap(net.theta[target] - net.theta[other])
                note("final_gap", abs(abs(gap) - LIMIT))
    return out


def differences(measured, predicted, path="$"):
    """Paths where two trees differ: floats within ``TOL``, phases on the circle."""
    if isinstance(predicted, dict):
        if not isinstance(measured, dict) or measured.keys() != predicted.keys():
            return [path]
        return [
            item
            for key in predicted
            for item in differences(measured[key], predicted[key], f"{path}.{key}")
        ]
    if isinstance(predicted, (list, tuple)):
        if not isinstance(measured, (list, tuple)) or len(measured) != len(predicted):
            return [path]
        return [
            item
            for index, (got, want) in enumerate(zip(measured, predicted))
            for item in differences(got, want, f"{path}[{index}]")
        ]
    if type(predicted) is float and type(measured) is float:
        gap = measured - predicted
        if path.endswith(".phase") or ".phases_before." in path:
            gap = math.remainder(gap, math.tau)
        return [] if abs(gap) <= TOL else [path]
    if type(measured) is type(predicted) and measured == predicted:
        return []
    return [path]


def same(measured, predicted):
    return not differences(measured, predicted)


def triangle_view(record):
    """The part of a triangle arm that a control compares with the retained one."""

    def rows(nodal):
        return {
            node: {key: row[key] for key in TRIANGLE_STATE}
            for node, row in nodal["state"].items()
        }

    def support(raw):
        edges = sorted([*sorted(edge[:2]), edge[2]] for edge in raw["edges"])
        return dict(nodes=raw["nodes"], neighbors=raw["neighbors"], edges=edges)

    response = record["response"]
    return dict(
        entry=dict(
            state=rows(record["entry"]["nodal"]),
            waits=record["entry"]["nodal"]["waits"],
            support=support(record["entry_support"]),
        ),
        response=dict(
            status=response["status"],
            visits=[list(visit) for visit in response["visits"]],
            requests=list(response["requests"]),
            edge_created=response["edge_created"],
        ),
        scores=[
            [row["candidate"]["source"], row["candidate"]["target"], row["weight"]]
            for row in record["scores"]
        ],
        exit=dict(
            state=rows(record["exit"]["nodal"]),
            waits=record["exit"]["nodal"]["waits"],
            senses=record["exit"]["senses"],
            support=support(record["exit_support"]),
        ),
    )


GATES = dict(
    index=("index",),
    visits=("visits", "decisions"),
    requests=("arbitration", "requests", "status"),
    stage=("stage",),
    state=("state", "waits", "clock", "neighbors", "edges"),
    winding=("winding_before", "winding"),
)


def _halted(steps, calls, ring):
    """Whether a sequence had to end after its recorded calls.

    It had to when the steps that follow reach a loss whose relation is
    absent, or a call on a support that the law does not admit. Both are read
    from the support that the last recorded call left: the record's own
    account of a halt is not consulted.
    """
    made, edges = 0, None
    for step in steps:
        if step[0] == "call":
            if made == len(calls):
                return not admitted(ring, edges)
            made += 1
            if made == len(calls):
                edges = [list(edge) for edge in calls[-1]["edges"]]
        elif made == len(calls):
            pair = sorted(step[1:])
            if all(edge[:2] != pair for edge in edges):
                return True
            edges = [edge for edge in edges if edge[:2] != pair]
    return False


def checks(record, prediction):
    """Named gates of one arm; each compares one part with the prediction.

    ``entries`` holds when every recorded sequence started from the declared
    preparation. ``calls`` holds when every planned call was made and
    answered. A shorter sequence is read only when it explains itself: a
    declared gate stopped its last call, which then has no response to
    compare, or the sequence had to end at an absent relation or an
    unadmitted support. Any other gap raises ``KeyError``.
    """
    recorded, wanted = record["sequences"], prediction["sequences"]
    out = {
        "entries": all(
            same(got["entry"], want["entry"]) for got, want in zip(recorded, wanted)
        )
    }
    if not out["entries"]:
        return out
    if len(recorded) != len(wanted):
        raise KeyError("the arm does not hold its planned sequences")
    complete = True
    for got, want, steps in zip(recorded, wanted, prediction["plan"]):
        calls, expected = got["calls"], want["calls"]
        stopped = got.get("failure") is not None
        labels = [row["label"] for row in calls]
        names = [row["label"] for row in expected]
        if not labels or labels != names[: len(labels)]:
            raise KeyError("the recorded calls do not follow the declared plan")
        if len(labels) < len(names) and not stopped:
            if not _halted(steps, calls, prediction["ring"]):
                raise KeyError("planned calls are missing without a recorded cause")
        complete = complete and labels == names and not stopped
        for row, target in zip(calls[:-1] if stopped else calls, expected):
            for gate, keys in GATES.items():
                out[f"{target['label']}:{gate}"] = same(
                    [row[key] for key in keys], [target[key] for key in keys]
                )
    out["calls"] = complete
    return out


def declared_gate(failure):
    """Whether a recorded failure is one of the declared gates of the law."""
    if not isinstance(failure, dict):
        return False
    lineage = failure.get("lineage") or [failure.get("type")]
    message = str(failure.get("message", ""))
    context = failure.get("context")
    condition = context.get("failed_condition") if isinstance(context, dict) else None
    return any(
        kind in lineage
        and message.startswith(text)
        and (wanted is None or condition == wanted)
        for kind, text, wanted in DECLARED_GATES
    )


def judge(record, prediction):
    """Verdict of one arm from its raw record.

    ``undetermined``: no record, a failure that is not a declared gate, an
    incomplete record or a start that differs from the declared preparation.
    ``deviates``: a declared gate stopped a call, a sequence had to end
    early, or a named gate differs from the prediction. ``as_predicted``:
    every gate of every call agrees.
    """
    row = dict(verdict="undetermined", checks={}, reason=None)
    sequences = record.get("sequences") if isinstance(record, dict) else None
    if not isinstance(sequences, list) or not sequences:
        row["reason"] = "the arm has no record"
        return row
    if not all(isinstance(sequence, dict) for sequence in sequences):
        row["reason"] = "the arm has no record"
        return row
    failures = [s["failure"] for s in sequences if s.get("failure") is not None]
    if not all(declared_gate(failure) for failure in failures):
        row["reason"] = "the arm records a failure that is not a declared gate"
        return row
    try:
        row["checks"] = checks(record, prediction)
    except (AttributeError, IndexError, KeyError, TypeError) as exc:
        row["reason"] = f"the record is incomplete: {exc!r}"
        return row
    failed = [name for name, passed in row["checks"].items() if not passed]
    if not row["checks"]["entries"]:
        row["reason"] = "the arm did not start from the declared preparation"
    elif failed:
        gates = [
            f"declared gate at {failure.get('label')}: {failure.get('message')}"
            for failure in failures
        ]
        row.update(verdict="deviates", reason=", ".join([*gates, *failed]))
    else:
        row["verdict"] = "as_predicted"
    return row


def classify(origin, report):
    """Apply the frozen rule to raw records; trust no stored verdict.

    ``origin`` holds the four arms of the retained joint repair record and
    ``report`` the properties of this evaluation. Precedence: a triangle
    control that does not reproduce, an arm without a readable record, then
    the comparison of every arm with the prediction.
    """
    outcome = dict(verdict="undetermined", controls={}, arms={}, reason=None)
    measured = report.get("controls")
    for name in TRIANGLE:
        try:
            outcome["controls"][name] = same(
                triangle_view(measured[name]), triangle_view(origin[name])
            )
        except (AttributeError, IndexError, KeyError, TypeError):
            outcome["controls"][name] = False
    if not all(outcome["controls"].values()):
        outcome["reason"] = "a triangle control did not reproduce the retained record"
        return outcome
    for name in ARMS:
        outcome["arms"][name] = judge(report.get(name), predict(arm(name)))
    verdicts = {row["verdict"] for row in outcome["arms"].values()}
    if "undetermined" in verdicts:
        outcome["reason"] = "an arm has no readable record"
    elif verdicts == {"as_predicted"}:
        outcome["verdict"] = "as_predicted"
    else:
        outcome["verdict"] = "deviates"
        outcome["reason"] = ", ".join(
            name
            for name, row in outcome["arms"].items()
            if row["verdict"] == "deviates"
        )
    return outcome
