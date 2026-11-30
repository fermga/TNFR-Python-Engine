"""Does a partner's addressed perturbation change a sender's next exterior receipt?"""

import json
from math import fsum

from tests.operators import test_reciprocal_dissonance_renewal as pair
from tests.operators import test_recovered_pair_contact as ports
from tests.operators import test_recovered_pair_outgoing_contact as outgoing
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_EPI, ALIAS_THETA, ALIAS_VF
from tnfr.constants.canonical import DISSONANCE_AMPLIFICATION as GAIN
from tnfr.operators import Coherence, Dissonance
from tnfr.operators.grammar_debt import read_grammar_state
from tnfr.operators.network_stage import (
    TWO_PHASE_JACOBI,
    _detached_stage_graph,
    execute_dissonance_stage,
    execute_pointwise_stage,
)
from tnfr.types import require_finite_real_scalar_epi


def _read_nodes(graph):
    result = {}
    for node, data in graph.nodes(data=True):
        grammar = read_grammar_state(data)
        result[node] = dict(
            epi=require_finite_real_scalar_epi(
                get_attr(data, ALIAS_EPI, strict=True, conv=lambda value: value)
            ),
            phase=get_attr(data, ALIAS_THETA, strict=True),
            capacity=get_attr(data, ALIAS_VF, strict=True),
            pressure=get_attr(data, ALIAS_DNFR, strict=True),
            history=grammar.history,
            step=grammar.operator_step,
            debt=grammar.u2_debt,
            prior_coherence=grammar.prior_coherence,
            inbox=tuple(data.get("_oz_propagation", ())),
        )
    return result


def _check_step(before, after, glyph, debt):
    assert after["step"] == before["step"] + 1
    assert after["history"][-1] == glyph and after["debt"] == debt
    assert after["prior_coherence"] == before["prior_coherence"]


def _common_state(recovered, roles, sender, record_property):
    graph = outgoing._outgoing_graph(recovered, roles, sender, True, record_property)
    before = _read_nodes(graph)
    clock = graph.graph["_t"]
    stage = execute_pointwise_stage(
        graph,
        Coherence(),
        roles,
        require_exact_operator=True,
        phase_locking_coefficient=0.0,
    )
    pair._stage(stage, "IL")
    after = _read_nodes(graph)
    record_property(
        f"coherence_{roles[0]}_{sender}",
        json.dumps(
            dict(before=before, after=after, clock=graph.graph["_t"], glyph=stage.glyph)
        ),
    )
    assert after[ports.EXTERNAL] == before[ports.EXTERNAL]
    assert graph.graph["_t"] == clock
    for member in roles:
        assert before[member]["debt"] == 1
        _check_step(before[member], after[member], "IL", 0)
        assert after[member]["pressure"] == 0.5 * before[member]["pressure"]
        for key in ("epi", "phase", "capacity", "inbox"):
            assert after[member][key] == before[member][key]
    return graph


def _one_oz(graph, source, propagate, row):
    before = _read_nodes(graph)
    stage = execute_dissonance_stage(
        graph,
        Dissonance(),
        (source,),
        require_exact_operator=True,
        capture_contributions=True,
        propagate_to_network=propagate,
        propagation_mode="phase_weighted",
    )
    after = _read_nodes(graph)
    delivered = {c.neighbor: c.event() for c in stage.dissonance_contributions}
    row.update(
        source=source,
        propagate=propagate,
        schedule=stage.schedule,
        glyph=stage.glyph,
        delivered=delivered,
        after=after,
        clock=graph.graph["_t"],
    )
    assert (stage.schedule, stage.glyph, stage.nodes_processed) == (
        TWO_PHASE_JACOBI,
        "OZ",
        1,
    )
    local = GAIN * before[source]["pressure"]
    increment = local - before[source]["pressure"]
    assert increment > graph.graph.get("OZ_MIN_PROPAGATION", 0.05) == 0.05
    recipients = set(graph.neighbors(source)) if propagate else set()
    assert len(stage.dissonance_contributions) == len(delivered)
    assert set(delivered) == recipients
    event = dict(
        from_node=source, magnitude=increment, phase_weight=1.0, coupling_weight=1.0
    )
    for node in graph:
        old, new = before[node], after[node]
        for key in ("epi", "phase", "capacity"):
            assert new[key] == old[key]
        if node == source:
            assert old["debt"] == 0 and new["pressure"] == local
            _check_step(old, new, "OZ", 1)
        else:
            for key in ("history", "step", "debt", "prior_coherence"):
                assert new[key] == old[key]
            incoming = increment if node in recipients else 0.0
            assert new["pressure"] == fsum((old["pressure"], incoming))
        if node in recipients:
            assert delivered[node] == event
            assert new["inbox"] == old["inbox"] + (event,)
        else:
            assert new["inbox"] == old["inbox"]
    return delivered


def _relay_arm(source, roles, sender, partner, enabled, record_property):
    graph = _detached_stage_graph(source)
    outside = ports.EXTERNAL
    assert set(graph.neighbors(partner)) == {sender}
    assert set(graph.neighbors(sender)) == {partner, outside}
    assert set(graph.neighbors(outside)) == {sender}
    before = _read_nodes(graph)
    assert before == _read_nodes(source)
    (first,) = before[outside]["inbox"]
    assert (
        first["from_node"] == sender
        and first["magnitude"] == before[outside]["pressure"]
    )
    row = dict(
        roles_low_high=roles,
        sender=sender,
        partner=partner,
        entry=before,
        clock=graph.graph["_t"],
        partner_stage={},
        sender_stage={},
    )
    try:
        partner_delivery = _one_oz(graph, partner, enabled, row["partner_stage"])
        assert graph.graph["_t"] == row["clock"]
        assert row["partner_stage"]["after"][outside] == before[outside]
        sender_delivery = _one_oz(graph, sender, True, row["sender_stage"])
        assert graph.graph["_t"] == row["clock"]
        second = sender_delivery[outside]["magnitude"]
        incoming = partner_delivery[sender]["magnitude"] if enabled else 0.0
        sender_pressure = fsum((before[sender]["pressure"], incoming))
        assert second == GAIN * sender_pressure - sender_pressure
        assert _read_nodes(source) == before
        return first["magnitude"], incoming, second
    finally:
        record_property(f"relay_{roles[0]}_{sender}_{int(enabled)}", json.dumps(row))


def test_partner_contribution_changes_the_second_exterior_receipt(record_property):
    by_orientation = []
    for mirror in (False, True):
        recovered, roles = ports._recovered_pair(mirror)
        by_role = []
        for sender, partner in zip(roles, roles[::-1], strict=True):
            source = _common_state(recovered, roles, sender, record_property)
            silent, active = (
                _relay_arm(source, roles, sender, partner, enabled, record_property)
                for enabled in (False, True)
            )
            assert silent[0] == active[0]
            assert silent[1] == 0.0 < active[1]
            assert 0.0 < silent[2] < active[2]
            by_role.append((silent, active))
        by_orientation.append(by_role)
    assert by_orientation[0] == by_orientation[1]
    assert [(silent[2], active[2]) for silent, active in by_orientation[0]] == [
        (0.08852391350454536, 0.11759246855232741),
        (0.09132155898858257, 0.11949959582075814),
    ]
