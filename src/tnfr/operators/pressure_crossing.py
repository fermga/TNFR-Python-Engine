"""One-use signed Coherence crossings on a prepared strict, aligned unit edge."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..alias import get_attr
from ..constants.aliases import ALIAS_DNFR, ALIAS_EPI
from ..utils import angle_diff
from ._argument_validation import finite_node_real
from ._epi_domain import require_real_scalar_epi
from ._oz_config import resolve_oz_strict_policy
from .grammar_debt import read_grammar_state

_POLICY = "_il_pressure_crossing_policy"
_PENDING = "_il_pressure_crossing_pending"
_SPENT = "_il_pressure_crossing_spent"


def install_pressure_crossing_policy(
    graph: Any, targets: Sequence[Any], *, request_below: float
) -> None:
    """Enroll one strict two-node edge in an IL-to-RA occurrence rule.

    Installation supplies a policy, and does not infer a crossing from an
    already-low pressure. Exact two-phase IL stages arm their target locally.
    The next eligible exact joint RA consumes fresh requests by admitting a
    joint OZ. Intervening held AL, low IL and deferred RA may carry evidence
    within the retained grammar window. Other words require a new IL source.

    The caller owns this prepared edge exclusively, with observers that
    preserve graph state, no out-of-band pressure writes or pressure refresh,
    and no second dispatcher for the same RA. Nodes keep their own receipts.
    """
    from .dissonance_selection import _prepare_request

    pair, cut, _ = _prepare_request(graph, targets, request_below)
    if any(_PENDING in graph.nodes[n] or _SPENT in graph.nodes[n] for n in pair):
        raise ValueError("crossing installation requires fresh local registers")
    graph.graph[_POLICY] = (pair, cut)


def pending_pressure_crossing(graph: Any, node: Any) -> int | None:
    """Read the recorded source IL step without issuing an action."""
    pending = graph.nodes[node].get(_PENDING)
    return pending[0] if pending is not None else None


def last_consumed_pressure_crossing(graph: Any, node: Any) -> int | None:
    """Read the IL step of this member's last successfully dispatched request."""
    return graph.nodes[node].get(_SPENT)


def _carried(data: Any, *, through: tuple[str, ...]) -> bool:
    pending = data.get(_PENDING)
    if pending is None:
        return False
    state = read_grammar_state(data)
    count = state.operator_step - pending[1]
    return 0 < count <= len(state.history) and all(
        glyph in through for glyph in state.history[-count:-1]
    )


def _record_il_crossings(graph: Any, proposals: Sequence[Any]) -> None:
    pair, cut = graph.graph[_POLICY]
    for proposal in proposals:
        if proposal.node not in pair:
            continue
        data = graph.nodes[proposal.node]
        before = proposal.payload.dnfr_before
        after = proposal.payload.dnfr_after
        step = read_grammar_state(data).operator_step
        live = finite_node_real(
            data, ALIAS_DNFR, None, operator="Coherence", label="pressure"
        )
        if live != after or not 0 < after < cut:
            data.pop(_PENDING, None)
        elif before >= cut:
            data[_PENDING] = (step, step)
        elif _carried(data, through=("AL", "RA")):
            data[_PENDING] = (data[_PENDING][0], step)
        else:
            data.pop(_PENDING, None)


def _after_crossing_resonance(graph: Any, targets: tuple[Any, ...]) -> None:
    from .dissonance import Dissonance
    from .dissonance_selection import _prepare_request, _read_post_resonance_member
    from .network_stage import GraphTransactionSnapshot, execute_dissonance_stage

    pair, cut = graph.graph[_POLICY]
    if len(targets) != 2 or set(targets) != set(pair):
        return
    if not any(_PENDING in graph.nodes[n] for n in pair):
        return
    _, _, snapshot = _prepare_request(graph, pair, cut, enrolled=True)
    fresh = []
    for node in pair:
        data = graph.nodes[node]
        pressure = finite_node_real(
            snapshot.nodes[node],
            ALIAS_DNFR,
            None,
            operator="Dissonance",
            label="pressure",
        )
        if 0 < pressure < cut and _carried(data, through=("AL", "RA")):
            fresh.append(node)
        else:
            data.pop(_PENDING, None)
    if not fresh:
        return

    floor = resolve_oz_strict_policy(snapshot.graph).min_epi
    for node in pair:
        epi = get_attr(
            snapshot.nodes[node], ALIAS_EPI, None, strict=True, conv=lambda x: x
        )
        if (
            require_real_scalar_epi(epi, operator="Dissonance", label="request form")
            < floor
        ):
            for member in fresh:
                data = graph.nodes[member]
                data[_PENDING] = (
                    data[_PENDING][0],
                    read_grammar_state(data).operator_step,
                )
            return

    readings = tuple(_read_post_resonance_member(snapshot, n) for n in pair)
    if angle_diff(readings[0][1], readings[1][1]) != 0.0:
        raise ValueError("crossing requests require aligned phases")
    # RA has committed. Reserve local sources before OZ calls its own monitors.
    # Its separate transaction restores the pending requests on any OZ failure.
    transaction = GraphTransactionSnapshot(graph)
    try:
        for node in fresh:
            data = graph.nodes[node]
            data[_SPENT] = data.pop(_PENDING)[0]
        execute_dissonance_stage(
            graph,
            Dissonance(),
            pair,
            propagate_to_network=True,
            propagation_mode="phase_weighted",
            require_exact_operator=True,
            transaction_snapshot=transaction,
        )
    except BaseException as failure:
        transaction.restore_after_failure(graph, failure)
        raise
