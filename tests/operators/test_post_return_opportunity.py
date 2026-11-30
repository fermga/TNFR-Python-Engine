"""Which opportunity consumes the pressure crossing at the second pooled return?"""

import hashlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

from tests.operators import test_initially_unequal_silent_return as previous
from tests.operators import test_pooled_pair_memory as stages
from tests.operators import test_reciprocal_dissonance_renewal as pair
from tests.operators.test_recurrent_pooled_return import _new_magnitude
from tnfr.constants.aliases import ALIAS_DNFR
from tnfr.operators import (
    Coherence,
    Contraction,
    Coupling,
    execute_resonance_with_dissonance_decision,
)
from tnfr.operators._oz_config import resolve_oz_strict_policy
from tnfr.operators.factor_contracts import resolve_runtime_operator_factors
from tnfr.operators.network_stage import execute_coupling_stage
from tnfr.research.directed_receipt_clock import (
    DirectedReceiptMemory,
    directed_receipt_pooled_return,
    retained_directed_silent_return,
)
from tnfr.types import Glyph

CONTROL = (
    Path(__file__).resolve().parents[2]
    / "artifacts/initially-unequal-silent-return-20261130/result.xml"
)
CONTROL_DIGEST = "c811643a29246d99391ac9a496959d9ffb0a21d15e68cb49284d04073058011b"
CUT = 0.4


def _bare_control():
    data = CONTROL.read_bytes()
    assert hashlib.sha256(data).hexdigest() == CONTROL_DIGEST
    case = ET.fromstring(data).find(
        ".//testcase[@name='test_initially_unequal_silent_return[ab-retain]']"
        "/properties/property[@name='trajectory']"
    )
    assert case is not None
    return json.loads(case.attrib["value"])


def _first_return(*, mirror=False):
    forms = (previous.TARGET - 1 / 512, previous.TARGET + 1 / 512)
    pressures = previous.PRESSURES
    if mirror:
        forms, pressures = forms[::-1], pressures[::-1]
    graph = pair._prepare(forms, pressures, capacity=0.5, initial_clock=0.0)
    factors = graph.graph["GLYPH_FACTORS"]
    del factors["OZ_dnfr_factor"]
    gain = resolve_runtime_operator_factors(factors, Glyph.OZ, graph.graph)[
        "OZ_dnfr_factor"
    ]
    initial = pair._values(graph, ALIAS_DNFR)
    word, vote, receipts, scores = stages._next_cut(graph, ("IL",), read_score=False)
    assert initial == vote.pressures and vote.requests == (True, True)
    assert scores == (None, None)
    first_pressures = pair._values(graph, ALIAS_DNFR)
    records, proposals = [], []
    for p, receipt, returned, entry in zip(
        initial, receipts, first_pressures, pair._forms(graph), strict=True
    ):
        inputs = dict(
            pre_oz_pressure=p,
            incoming_magnitude=receipt,
            gain=gain,
            returned_pressure=returned,
            entry_form=entry,
            origin=graph.graph["_t"],
        )
        records.append(DirectedReceiptMemory(**inputs))
        proposals.append(directed_receipt_pooled_return(**inputs))
    endpoints = previous._emit(graph, word, proposals)
    return graph, word + ("AL",), records, receipts, first_pressures, endpoints


def _silent_suffix(graph, word):
    handoff = execute_resonance_with_dissonance_decision(
        graph, pair.PAIR, request_below=CUT
    )
    pair._stage(handoff.resonance, "RA")
    assert (
        handoff.decision.requests == (False, False)
        and handoff.decision.stage_result is None
    )
    word += ("RA",)
    pair._context(graph, word, 0)
    assert pair._forms(graph) == (previous.TARGET,) * 2
    before = pair._values(graph, ALIAS_DNFR)
    assert before == handoff.decision.pressures
    pair._pointwise(graph, Contraction())
    contracted = pair._values(graph, ALIAS_DNFR)
    pair._stage(
        execute_coupling_stage(graph, Coupling(), pair.PAIR, preserve_relations=True),
        "UM",
    )
    before_il = pair._values(graph, ALIAS_DNFR)
    pair._pointwise(graph, Coherence(), phase_locking_coefficient=0.25)
    after_il = pair._values(graph, ALIAS_DNFR)
    assert contracted == tuple(2 * p for p in before)
    assert before_il == tuple(0.75 * p for p in contracted)
    assert after_il == tuple(0.5 * p for p in before_il)
    assert min(before_il) >= CUT > max(after_il)
    word += ("NUL", "UM", "IL")
    pair._context(graph, word, 0)
    return word, before, before_il, after_il


def _second_plans(graph, records, before_vote, after_il):
    origin = graph.graph["_t"]
    return tuple(
        retained_directed_silent_return(
            memory=memory,
            completed_duration=origin - memory.origin,
            pre_decision_pressure=pre,
            returned_pressure=p,
            entry_form=entry,
            origin=origin,
        )
        for memory, pre, p, entry in zip(
            records, before_vote, after_il, pair._forms(graph), strict=True
        )
    )


def test_which_opportunity_consumes_the_pressure_crossing(record_property):
    bare = _bare_control()
    graph, word, records, first_receipts, first_p, first_endpoints = _first_return()
    assert first_receipts == tuple(bare["first_receipts"])
    assert first_p == tuple(bare["first_pressures"])
    assert first_endpoints == tuple(bare["first_endpoints"])
    word, before_vote, before_il, after_il = _silent_suffix(graph, word)
    origin = graph.graph["_t"]
    assert origin == bare["completed_first"]
    assert before_vote == tuple(bare["second_vote"])
    assert after_il == tuple(bare["second_pressures"])
    floor = resolve_oz_strict_policy(graph.graph).min_epi
    entries = pair._forms(graph)
    assert entries == (previous.TARGET / 2,) * 2 and max(entries) < floor == 0.2
    plans = _second_plans(graph, records, before_vote, after_il)
    assert tuple(p.certified_durations for p in plans) == tuple(
        tuple(menu) for menu in bare["second_menus"]
    )
    endpoints = previous._emit(graph, word, plans)
    word += ("AL",)
    assert endpoints == tuple(bare["second_endpoints"]) and min(endpoints) > floor
    assert pair._values(graph, ALIAS_DNFR) == after_il
    now = graph.graph["_t"]
    assert now == bare["final_time"] and word + ("RA",) == tuple(bare["word"])
    cursors = tuple(len(graph.nodes[n]["_oz_propagation"]) for n in pair.PAIR)
    assert cursors == (1, 1)

    # This supplies the completion-linked policy on the same closing RA as the control.
    fired = execute_resonance_with_dissonance_decision(
        graph, pair.PAIR, request_below=CUT
    )
    pair._stage(fired.resonance, "RA")
    vote = fired.decision
    assert vote.targets == pair.PAIR and vote.request_below == CUT
    assert vote.pressures == after_il and vote.requests == (True, True)
    pair._stage(vote.stage_result, "OZ")
    word += ("RA", "OZ")
    pair._context(graph, word, 1)
    assert pair._forms(graph) == tuple(bare["final_forms"]) == (previous.TARGET,) * 2
    assert graph.graph["_t"] == now
    incoming = tuple(
        _new_magnitude(graph.nodes[n], cursor, peer)
        for n, cursor, peer in zip(pair.PAIR, cursors, pair.PAIR[::-1], strict=True)
    )
    products = tuple(records[i].gain * p for i, p in enumerate(after_il))
    outgoing = tuple(product - p for product, p in zip(products, after_il, strict=True))
    assert incoming == outgoing[::-1]
    final = pair._values(graph, ALIAS_DNFR)
    assert final == tuple(
        math.fsum((product, m)) for product, m in zip(products, incoming, strict=True)
    )
    assert final == (
        float.fromhex("0x1.1cc7d6daacb98p-1"),
        float.fromhex("0x1.25c7d6daacb98p-1"),
    )
    record_property(
        "terminal_handoff",
        json.dumps(
            dict(
                bare_control=CONTROL_DIGEST,
                first_receipts=first_receipts,
                first_pressures=first_p,
                first_endpoints=first_endpoints,
                first_duration=origin,
                pre_il_pressure=before_il,
                post_il_pressure=after_il,
                post_il_epi=entries,
                oz_min_epi=floor,
                second_menus=[p.certified_durations for p in plans],
                second_endpoints=endpoints,
                request_cut=CUT,
                terminal_time=now,
                terminal_ra_pressures=vote.pressures,
                requests=vote.requests,
                terminal_forms=pair._forms(graph),
                incoming=incoming,
                settled_pressures=final,
                bare_word=bare["word"],
                word=word,
                final_u2_debt=(1, 1),
            )
        ),
    )
