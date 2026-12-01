"""Prediction and decision rule for the joint repair record.

Frozen with the protocol. Plain arithmetic and comparisons on recorded values,
with no engine, producer or file access, so these bytes are the complete rule.
The evidence reader checks that the working copy still equals the archived one.
"""

import math

A, B, C = "core", "peer", "pressure_peer"
TOL = 2e-13
WINDOW = 7
# What an arm records before the law arbitrates its requests.
PRE_RESPONSE = (
    "removed",
    "entry_support",
    "entry",
    "native_cuts",
    "ra_reads",
    "decisions",
    "leaf_bits",
)
RESPONSE_INPUTS = ("batch", "visits", "requests")
STRUCTURAL = ("epi", "kind", "phase", "capacity", "pressure")
FLAGS = dict(
    bidirectional=True, sync_vf=True, stabilize_dnfr=True, functional_links=True
)
REJECTIONS = ("grammar_rejected", "precondition_rejected")
# Exceptions that are gates of the declared law. Any other failure leaves the
# reserved response unavailable.
DECLARED_GATES = (
    ("TNFRValueError", "Coupling merged phase would violate the final U3 gate"),
    ("RuntimeError", "the requested Coupling did not execute exactly"),
)
PAIR = frozenset((A, C))


def _gap(theta, phi):
    return abs(math.remainder(theta - phi, math.tau))


def _mean_phase(phases):
    return math.atan2(
        math.fsum(map(math.sin, phases)), math.fsum(map(math.cos, phases))
    )


def predict(directional):
    """Merge the two retained singleton proposals as one two-phase stage would.

    Each leaf keeps the phase and capacity write of its own proposal. B receives
    the mean of the two proposed displacements. Pressure and link weight then
    use the merged phases.
    """
    first, second = directional["a_to_c"], directional["c_to_a"]
    theta = first["phases_before"]
    assert theta == second["phases_before"] and first["senses"] == second["senses"]
    push = first["factors"]["UM_theta_push"]
    assert push == second["factors"]["UM_theta_push"]
    local, own, hub, links = {}, {}, {}, {}
    for row, leaf, other in ((first, A, C), (second, C, A)):
        assert row["flags"] == FLAGS
        (target,) = row["proposal"]["target_proposals"]
        assert target["node"] == leaf and target["compatible_neighbors"] == [B]
        assert target["write_vf"] is True and target["write_dnfr"] is True
        assert [write["node"] for write in target["phase_proposals"]] == [leaf, B]
        (link,) = target["link_candidates"]
        assert (link["source"], link["target"]) == (leaf, other)
        consensus = _mean_phase([theta[leaf], theta[B]])
        own[leaf] = push * math.remainder(consensus - theta[leaf], math.tau)
        hub[leaf] = push * math.remainder(consensus - theta[B], math.tau)
        local[leaf], links[leaf] = target, link
    forward, mirror = links[A], links[C]
    assert all(
        forward[f"{field}_{side}"] == mirror[f"{field}_{opposite}"]
        for field in ("epi", "si")
        for side, opposite in (("source", "target"), ("target", "source"))
    )
    phases = {
        A: (theta[A] + own[A]) % math.tau,
        B: (theta[B] + (hub[A] + hub[C]) / 2) % math.tau,
        C: (theta[C] + own[C]) % math.tau,
    }
    writes = {B: dict(theta_after=phases[B], vf_after=None, dnfr_after=None)}
    for leaf in (A, C):
        target = local[leaf]
        strength = 1 - _gap(phases[leaf], phases[B]) / math.pi
        writes[leaf] = dict(
            theta_after=phases[leaf],
            vf_after=target["vf_after"],
            dnfr_after=target["dnfr_before"]
            * (1 - target["dnfr_reduction_factor"] * strength),
        )
    x, y = forward["epi_source"], forward["epi_target"]
    form = 1 - abs(x - y) / (abs(x) + abs(y) + 1e-9)
    sense = 1 - abs(forward["si_source"] - forward["si_target"])
    gap = _gap(phases[A], phases[C])
    return dict(
        phases_before=theta,
        senses=first["senses"],
        writes=writes,
        gap=gap,
        weight=0.5 * (1 - gap / math.pi) + 0.25 * (form + sense),
        threshold=first["threshold"],
        limit=first["phase_limit"],
    )


def same(measured, archived):
    """Equal discrete content, and floats within the declared tolerance."""
    if isinstance(archived, dict):
        return (
            isinstance(measured, dict)
            and measured.keys() == archived.keys()
            and all(same(measured[key], archived[key]) for key in archived)
        )
    if isinstance(archived, list):
        return (
            isinstance(measured, list)
            and len(measured) == len(archived)
            and all(map(same, measured, archived))
        )
    if type(measured) is float and type(archived) is float:
        return abs(measured - archived) <= TOL
    return type(measured) is type(archived) and measured == archived


def edges(support):
    weights = {frozenset((u, v)): w for u, v, w in support["edges"]}
    assert len(weights) == len(support["edges"])
    return weights


def _order(arm, proposal):
    """Compare the raw reversed-order read with the proposal; ``None`` if absent."""
    rows = arm.get("order_control")
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        return None
    row = rows[0]
    if (
        row.get("targets") != [A, C]
        or row.get("reversed_targets") != [C, A]
        or not isinstance(row.get("reversed_node_updates"), list)
        or not isinstance(row.get("reversed_edges"), list)
    ):
        return None
    return (
        row["reversed_node_updates"] == proposal["node_updates"]
        and row["reversed_edges"] == proposal["edges"]
    )


def executed(prediction, arm):
    """Check an executed joint stage against the prediction, coordinate by coordinate."""
    response = arm["response"]
    (call,) = arm["um_calls"]
    (proposal,) = arm["proposals"]
    stage = response["stage"]
    before = call["before"]["nodal"]
    after = arm["exit"]["nodal"]
    entry, final = arm["entry_support"], arm["exit_support"]
    checks = {}
    checks["one_joint_stage"] = (
        call["targets"] == [A, C]
        and call["strict"] is True
        and call["explicit_partner"] is None
        and call["functional_links"] is True
        and stage == call["stage"]
        and (stage["glyph"], stage["schedule"], stage["nodes_processed"])
        == ("UM", "two_phase_jacobi", 2)
        and response["source"] is None
    )
    checks["stage_inputs"] = (
        before == arm["native_cuts"][-1]["state"]
        and call["support"] == entry
        and same(
            {node: row["phase"] for node, row in before["state"].items()},
            prediction["phases_before"],
        )
        and same(call["before"]["senses"], prediction["senses"])
    )
    updates = {row["node"]: row for row in proposal["node_updates"]}
    checks["writes"] = (
        proposal["targets"] == [A, C]
        and len(updates) == len(proposal["node_updates"])
        and updates.keys() == prediction["writes"].keys()
        and all(
            same(updates[node][key], value)
            for node, row in prediction["writes"].items()
            for key, value in row.items()
        )
    )
    proposed = {
        frozenset((edge["left"], edge["right"])): edge["weight"]
        for edge in proposal["edges"]
    }
    checks["edge"] = (
        len(proposal["edges"]) == 1
        and list(proposed) == [PAIR]
        and abs(proposed[PAIR] - prediction["weight"]) <= TOL
        and proposed[PAIR] >= prediction["threshold"]
    )
    scores = arm["scores"]
    checks["scores"] = (
        sorted(
            (score["candidate"]["source"], score["candidate"]["target"])
            for score in scores
        )
        == [(A, C), (C, A)]
        and all(abs(score["weight"] - prediction["weight"]) <= TOL for score in scores)
        and proposed.get(PAIR) == max(score["weight"] for score in scores)
    )
    # The commit appends each new neighbor; no surviving relation is rewritten.
    neighbors = {node: list(peers) for node, peers in entry["neighbors"].items()}
    for edge in proposal["edges"]:
        neighbors[edge["left"]].append(edge["right"])
        neighbors[edge["right"]].append(edge["left"])
    rows, later = before["state"], after["state"]
    committed = (
        edges(final) == edges(entry) | proposed
        and final["nodes"] == entry["nodes"]
        and final["neighbors"] == neighbors
        and after["clock"] == before["clock"]
        and after["waits"] == before["waits"]
        and later.keys() == rows.keys()
    )
    for node, row in rows.items():
        if not committed:
            break
        update = updates.get(node, {})
        expected = dict(epi=row["epi"], kind=row["kind"])
        for key, write in (
            ("phase", "theta_after"),
            ("capacity", "vf_after"),
            ("pressure", "dnfr_after"),
        ):
            value = update.get(write)
            expected[key] = row[key] if value is None else value
        history = row["history"] + (["UM"] if node in (A, C) else [])
        committed = {key: later[node][key] for key in STRUCTURAL} == expected and later[
            node
        ]["history"] == history[-WINDOW:]
    checks["commit"] = bool(committed)
    checks["order"] = _order(arm, proposal)
    checks["edge_present"] = PAIR in edges(final)
    return checks


def _declared_gate(failure):
    return (
        isinstance(failure, dict)
        and (failure.get("type"), failure.get("message")) in DECLARED_GATES
    )


def classify(prediction, origin, report):
    """Apply the frozen decision rule to raw records; trust no stored verdict.

    Precedence: failed control, unavailable response, declared gate, different
    stage, unavailable or differing reversed read, absent edge, then the
    comparison of every write with the prediction.
    """
    controls = {"preparation": same(report.get("preparation"), origin["preparation"])}
    for name in ("intact", "loss_ab", "loss_bc"):
        arm = report.get(name, {})
        controls[name] = "failure" not in arm and same(
            {key: arm.get(key) for key in origin[name]}, origin[name]
        )
    arm = report.get("loss_ac", {})
    old = origin["loss_ac"]
    controls["loss_ac_inputs"] = same(
        {key: arm.get(key) for key in PRE_RESPONSE},
        {key: old[key] for key in PRE_RESPONSE},
    )
    outcome = dict(verdict="undetermined", controls=controls, checks={}, reason=None)
    if not all(controls.values()):
        outcome["reason"] = "a control did not reproduce the retained record"
        return outcome
    try:
        absent = PAIR not in edges(arm["exit_support"])
    except (AssertionError, KeyError, TypeError, ValueError):
        absent = False
    failure = arm.get("failure")
    if "response" not in arm or failure is not None:
        if "response" not in arm and _declared_gate(failure) and absent:
            outcome.update(verdict="obstructed", reason=failure["message"])
        else:
            outcome["reason"] = "the reserved response is unavailable"
        return outcome
    response = arm["response"]
    if not same(
        {key: response.get(key) for key in RESPONSE_INPUTS},
        {key: old["response"][key] for key in RESPONSE_INPUTS},
    ):
        outcome["reason"] = "the requests differ from the retained batch"
        return outcome
    status = response.get("status")
    if status in REJECTIONS:
        if absent:
            outcome.update(verdict="obstructed", reason=status)
        else:
            outcome["reason"] = "a rejected stage did not leave A-C absent"
        return outcome
    if status != "executed":
        outcome["reason"] = f"unexpected status {status}"
        return outcome
    try:
        checks = outcome["checks"] = executed(prediction, arm)
    except (AssertionError, KeyError, IndexError, TypeError, ValueError) as exc:
        outcome["reason"] = f"the executed record is incomplete: {exc!r}"
        return outcome
    if not (checks["one_joint_stage"] and checks["stage_inputs"]):
        outcome["reason"] = "the recorded stage is not the declared joint stage"
    elif checks["order"] is None:
        outcome["reason"] = "the reversed-order read is unavailable"
    elif not checks["order"]:
        outcome.update(verdict="order_dependent", reason="reversed targets differ")
    elif not checks["edge_present"]:
        outcome.update(verdict="obstructed", reason="the stage left A-C absent")
    elif all(checks.values()):
        outcome["verdict"] = "repaired_as_predicted"
    else:
        outcome.update(
            verdict="repaired_with_different_writes",
            reason=", ".join(name for name, passed in checks.items() if not passed),
        )
    return outcome
