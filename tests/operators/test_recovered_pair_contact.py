"""Probe each port of a recovered pair with one registered Resonance stage."""

import json

from tests.operators import test_initially_unequal_silent_return as unequal
from tests.operators import test_post_return_opportunity as previous
from tests.operators import test_reciprocal_dissonance_renewal as pair
from tnfr.constants.aliases import ALIAS_DNFR
from tnfr.node import add_edge
from tnfr.operators import Resonance
from tnfr.operators.grammar_debt import read_grammar_state
from tnfr.operators.network_stage import _detached_stage_graph, execute_neighbor_stage

TARGET = unequal.TARGET
EXTERNAL = "external"


def _recovered_pair(mirror):
    graph, word, records, _, _, _ = previous._first_return(mirror=mirror)
    word, before_vote, _, after_il = previous._silent_suffix(graph, word)
    plans = previous._second_plans(graph, records, before_vote, after_il)
    assert all(plan.certified_durations == (unequal.SECOND,) for plan in plans)
    endpoints = unequal._emit(graph, word, plans)
    assert endpoints[0] != endpoints[1]
    pair._stage(
        execute_neighbor_stage(
            graph, Resonance(), pair.PAIR, require_exact_operator=True
        ),
        "RA",
    )
    pair._context(graph, word + ("AL", "RA"), 0)
    assert pair._forms(graph) == (TARGET, TARGET)
    assert pair._values(graph, ALIAS_DNFR) == after_il
    roles = pair.PAIR[::-1] if mirror else pair.PAIR
    low, high = after_il[::-1] if mirror else after_il
    assert (low, high) == (0.33643542073378674, 0.35401354573378674)
    assert graph.graph["_t"] == unequal.FIRST + unequal.SECOND
    return graph, roles


def _contact_graph(source, contact, delta):
    graph = _detached_stage_graph(source)
    graph.add_node(
        EXTERNAL,
        EPI=TARGET + delta,
        delta_nfr=0.0,
        nu_f=0.5,
        theta=0.0,
        epi_kind="form",
    )
    add_edge(graph, contact, EXTERNAL, weight=1.0)
    assert graph.number_of_edges() == 2 and set(graph.neighbors(EXTERNAL)) == {contact}
    return graph


def _contact_probe(source, roles, contact, delta, record_property):
    graph = _contact_graph(source, contact, delta)
    entry = tuple(read_grammar_state(graph.nodes[n]) for n in roles)
    outside = dict(graph.nodes[EXTERNAL])
    pressures = pair._values(graph, ALIAS_DNFR)
    clock = graph.graph["_t"]
    key = f"port_{roles[0]}_{contact}_{int(delta != 0)}"
    result = dict(
        low_to_high=roles,
        contact=contact,
        exterior_epi=outside["EPI"],
        delta=delta,
        entry_pressures_ab=pressures,
        entry_epi_ab=pair._forms(graph),
        clock=clock,
    )
    try:
        stage = execute_neighbor_stage(
            graph, Resonance(), roles, require_exact_operator=True
        )
        forms = pair._forms(graph)
        states = tuple(read_grammar_state(graph.nodes[n]) for n in roles)
        pooled = sum(forms) / 2
        result.update(
            glyph=stage.glyph,
            schedule=stage.schedule,
            member_epi_ab=forms,
            pooled_epi=pooled,
            final_pressures_ab=pair._values(graph, ALIAS_DNFR),
            operator_steps=tuple(s.operator_step for s in states),
            final_clock=graph.graph["_t"],
        )
        pair._stage(stage, "RA")
        assert forms == tuple(
            TARGET + delta / 4 if n == contact else TARGET for n in pair.PAIR
        )
        assert pooled == TARGET + delta / 8
        assert pair._values(graph, ALIAS_DNFR) == pressures
        assert graph.graph["_t"] == clock and dict(graph.nodes[EXTERNAL]) == outside
        for before, after in zip(entry, states, strict=True):
            assert after.operator_step == before.operator_step + 1
            assert after.history[-1] == "RA" and after.u2_debt == before.u2_debt == 0
    finally:
        record_property(key, json.dumps(result))
    by_node = dict(zip(pair.PAIR, forms, strict=True))
    return tuple(by_node[n] for n in roles), pooled


def test_contact_response_is_invariant_under_pressure_role_and_relabeling(
    record_property,
):
    by_orientation = []
    for mirror in (False, True):
        graph, roles = _recovered_pair(mirror)
        responses = {}
        for role, contact in enumerate(roles):
            for delta in (0.0, 1 / 16):
                responses[role, delta] = _contact_probe(
                    graph, roles, contact, delta, record_property
                )
        for role in (0, 1):
            assert responses[role, 1 / 16][1] - responses[role, 0.0][1] == 1 / 128
        assert responses[0, 1 / 16][0] == responses[1, 1 / 16][0][::-1]
        by_orientation.append(responses)
    assert by_orientation[0] == by_orientation[1]
