"""Addressed Dissonance readout at either contact of the recovered pair."""

import json
from math import fsum

from tests.operators import test_reciprocal_dissonance_renewal as pair
from tests.operators import test_recovered_pair_contact as ports
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_DNFR
from tnfr.constants.canonical import DISSONANCE_AMPLIFICATION as GAIN
from tnfr.operators import Dissonance, Resonance
from tnfr.operators.grammar_debt import read_grammar_state
from tnfr.operators.network_stage import (
    execute_dissonance_stage,
    execute_neighbor_stage,
)


def _outgoing_graph(source, roles, contact, propagate, record_property):
    graph = ports._contact_graph(source, contact, delta=1 / 16)
    receiver = graph.nodes[ports.EXTERNAL]
    entry_receiver_grammar = read_grammar_state(receiver)
    clock = graph.graph["_t"]
    pressures = dict(zip(pair.PAIR, pair._values(graph, ALIAS_DNFR), strict=True))
    increments = {node: GAIN * p - p for node, p in pressures.items()}
    assert (
        min(increments.values()) > graph.graph.get("OZ_MIN_PROPAGATION", 0.05) == 0.05
    )
    row = dict(
        roles_low_high=roles,
        contact=contact,
        propagation=propagate,
        entry_pressures=pressures,
        gain=GAIN,
        clock=clock,
    )
    key = f"return_{roles[0]}_{contact}_{int(propagate)}"
    try:
        resonance = execute_neighbor_stage(
            graph, Resonance(), roles, require_exact_operator=True
        )
        pair._stage(resonance, "RA")
        receiver = graph.nodes[ports.EXTERNAL]
        forms = pair._forms(graph)
        assert forms == tuple(
            21 / 64 if node == contact else 5 / 16 for node in pair.PAIR
        )
        assert pair._values(graph, ALIAS_DNFR) == tuple(pressures.values())
        assert get_attr(receiver, ALIAS_DNFR, strict=True) == 0
        entry = tuple(read_grammar_state(graph.nodes[n]) for n in roles)
        inbox_start = len(receiver.get("_oz_propagation", ()))
        assert inbox_start == 0
        row.update(input_glyph=resonance.glyph, entry_epi_ab=forms)

        stage = execute_dissonance_stage(
            graph,
            Dissonance(),
            roles,
            require_exact_operator=True,
            capture_contributions=True,
            propagate_to_network=propagate,
            propagation_mode="phase_weighted",
        )
        receiver = graph.nodes[ports.EXTERNAL]
        receipts = receiver.get("_oz_propagation", ())[inbox_start:]
        delivered = get_attr(receiver, ALIAS_DNFR, strict=True)
        states = tuple(read_grammar_state(graph.nodes[n]) for n in roles)
        row.update(
            glyph=stage.glyph,
            schedule=stage.schedule,
            receipts=receipts,
            exterior_pressure=delivered,
            exterior_form=receiver["EPI"],
            exit_pressures_ab=pair._values(graph, ALIAS_DNFR),
            exit_epi_ab=pair._forms(graph),
            exit_steps=tuple(s.operator_step for s in states),
            exit_clock=graph.graph["_t"],
        )
        pair._stage(stage, "OZ")
        outside_contributions = [
            c.event()
            for c in stage.dissonance_contributions
            if c.neighbor == ports.EXTERNAL
        ]
        expected = increments[contact] if propagate else 0.0
        expected_receipts = (
            [
                dict(
                    from_node=contact,
                    magnitude=expected,
                    phase_weight=1.0,
                    coupling_weight=1.0,
                )
            ]
            if propagate
            else []
        )
        assert list(receipts) == outside_contributions == expected_receipts
        assert delivered == expected
        for n, peer in zip(roles, roles[::-1], strict=True):
            incoming = increments[peer] if propagate else 0.0
            assert get_attr(graph.nodes[n], ALIAS_DNFR, strict=True) == fsum(
                (GAIN * pressures[n], incoming)
            )
        for before, after in zip(entry, states, strict=True):
            assert before.history[-1] == "RA" and after.history[-1] == "OZ"
            assert after.operator_step == before.operator_step + 1
            assert (before.u2_debt, after.u2_debt) == (0, 1)
        assert read_grammar_state(receiver) == entry_receiver_grammar
        assert receiver["EPI"] == 3 / 8 and pair._forms(graph) == forms
        assert graph.graph["_t"] == clock
        return graph
    finally:
        record_property(key, json.dumps(row))


def test_outgoing_dissonance_identifies_the_contact_by_magnitude(record_property):
    contrasts = []
    for mirror in (False, True):
        graph, roles = ports._recovered_pair(mirror)
        per_role = []
        for contact in roles:
            readings = []
            for propagate in (False, True):
                arm = _outgoing_graph(graph, roles, contact, propagate, record_property)
                readings.append(
                    get_attr(arm.nodes[ports.EXTERNAL], ALIAS_DNFR, strict=True)
                )
            per_role.append(readings[1] - readings[0])
        assert 0 < per_role[0] < per_role[1]
        assert per_role == [0.10709072048196738, 0.11268601145004187]
        contrasts.append(per_role)
    assert contrasts[0] == contrasts[1]
