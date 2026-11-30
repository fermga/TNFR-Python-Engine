"""Two native returns from an initially unequal edge, retaining or erasing its OZ receipt."""

import json
import math
from dataclasses import asdict
from fractions import Fraction

import pytest

from tests.operators import test_pooled_pair_memory as stages
from tests.operators import test_reciprocal_dissonance_renewal as pair
from tests.operators.test_recurrent_pooled_return import _new_magnitude
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_VF
from tnfr.operators import (
    Coherence,
    Contraction,
    Coupling,
    Resonance,
    execute_resonance_with_dissonance_decision,
)
from tnfr.operators.emission_episode import execute_emission_episode
from tnfr.operators.factor_contracts import resolve_runtime_operator_factors
from tnfr.operators.grammar_debt import read_grammar_state
from tnfr.operators.network_stage import execute_coupling_stage, execute_neighbor_stage
from tnfr.research.directed_receipt_clock import (
    DirectedReceiptMemory,
    directed_receipt_pooled_return,
    retained_directed_silent_return,
)
from tnfr.research.erased_directed_receipt import recover_erased_directed_receipt
from tnfr.types import Glyph

TARGET = 5 / 16
FIRST = float.fromhex("0x1.5b9993d594272p-1")
SECOND = float.fromhex("0x1.cf776fc770344p-1")
PRESSURES = (23 / 64, 25 / 64)


def _emit(graph, word, proposals):
    duration, other = (proposal.duration for proposal in proposals)
    assert duration is not None and other == duration
    start = graph.graph["_t"]
    pressures = pair._values(graph, ALIAS_DNFR)
    assert pair._values(graph, ALIAS_VF) == (0.5, 0.5)
    assert pair._forms(graph) == (TARGET / 2,) * 2
    episode = execute_emission_episode(
        graph, pair.PAIR, duration=duration, method="euler", n_jobs=1
    )
    assert episode.nodes == episode.targets == pair.PAIR
    assert episode.exact_rates == tuple(Fraction(p) / 2 for p in pressures)
    assert episode.exact_epi_before == (TARGET / 2,) * 2
    assert episode.start_time == start
    assert Fraction(episode.final_time) == Fraction(start) + Fraction(duration)
    assert episode.flow_result.positive_flow_interval_indices == (0,)
    assert episode.flow_result.pressure_refresh_callback_invocations == 0
    assert (
        episode.flow_result.all_positive_flow_intervals_binary64_held_pressure_identified
    )
    forms = pair._forms(graph)
    assert (
        forms
        == episode.exact_epi_after
        == tuple(TARGET / 2 + duration * (p / 2) for p in pressures)
    )
    pair._context(graph, word + ("AL",), 0)
    return forms


def _silent_close(graph, word):
    nodes = pair.PAIR
    cursors = [len(graph.nodes[n]["_oz_propagation"]) for n in nodes]
    handoff = execute_resonance_with_dissonance_decision(
        graph, nodes, request_below=0.4
    )
    pair._stage(handoff.resonance, "RA")
    assert handoff.decision.requests == (False, False)
    assert handoff.decision.stage_result is None
    assert pair._forms(graph) == (TARGET,) * 2
    word += ("RA",)
    # Each local grammar advanced by exactly one RA and its addressed inbox stayed empty.
    for i, n in enumerate(nodes):
        grammar = read_grammar_state(graph.nodes[n])
        assert grammar.operator_step == len(word) and grammar.history[-1:] == ("RA",)
        assert _new_magnitude(graph.nodes[n], cursors[i], nodes[1 - i]) is None
    pair._context(graph, word, 0)
    pair._pointwise(graph, Contraction())
    pair._stage(
        execute_coupling_stage(graph, Coupling(), nodes, preserve_relations=True), "UM"
    )
    pair._pointwise(graph, Coherence(), phase_locking_coefficient=0.25)
    word += ("NUL", "UM", "IL")
    pair._context(graph, word, 0)
    return word, handoff.decision.pressures


def _second_choice(first_local, saved_receipt, duration, live):
    decoded = None
    if saved_receipt is None:
        decoded = recover_erased_directed_receipt(
            **first_local, executed_duration=duration
        )
        saved_receipt = decoded.reconstructed_magnitude
        assert saved_receipt is not None, "erasure did not identify one first receipt"
    memory = DirectedReceiptMemory(**first_local, incoming_magnitude=saved_receipt)
    second = retained_directed_silent_return(
        memory=memory, completed_duration=duration, **live
    )
    return second, asdict(decoded) if decoded is not None else None


@pytest.mark.parametrize("erase", [False, True], ids=["retain", "erase"])
@pytest.mark.parametrize("swap", [False, True], ids=["ab", "ba"])
def test_initially_unequal_silent_return(swap, erase, record_property):
    initial = PRESSURES[::-1] if swap else PRESSURES
    forms = (TARGET - 1 / 512, TARGET + 1 / 512)
    graph = pair._prepare(forms, initial, capacity=0.5, initial_clock=0.0)
    factors = graph.graph["GLYPH_FACTORS"]
    del factors["OZ_dnfr_factor"]
    gain = resolve_runtime_operator_factors(factors, Glyph.OZ, graph.graph)[
        "OZ_dnfr_factor"
    ]
    start = graph.graph["_t"]
    own_initial = pair._values(graph, ALIAS_DNFR)
    word, decision, receipts, scores = stages._next_cut(
        graph, ("IL",), read_score=False
    )
    assert scores == (None, None) and own_initial == decision.pressures == initial
    assert decision.requests == (True, True)
    assert receipts == tuple(gain * p - p for p in initial[::-1])
    assert receipts[0] != receipts[1]
    first_pressures = pair._values(graph, ALIAS_DNFR)
    own_observations = tuple(
        dict(
            pre_oz_pressure=p,
            returned_pressure=r,
            entry_form=f,
            origin=start,
            gain=gain,
        )
        for p, r, f in zip(
            own_initial, first_pressures, pair._forms(graph), strict=True
        )
    )
    first = tuple(
        directed_receipt_pooled_return(**local, incoming_magnitude=receipt)
        for local, receipt in zip(own_observations, receipts, strict=True)
    )
    assert all(
        plan.certified_durations == (FIRST, math.nextafter(FIRST, math.inf))
        for plan in first
    )
    assert all(len(plan.compatible_pairs) == 6 for plan in first)
    assert all(min(min(ab) for ab in plan.compatible_pairs) >= 0.4 for plan in first)
    held_first = _emit(graph, word, first)
    word, at_vote = _silent_close(graph, word + ("AL",))
    assert at_vote == first_pressures
    saved = (None, None) if erase else receipts
    now = graph.graph["_t"]
    elapsed = now - start
    second_pressures = pair._values(graph, ALIAS_DNFR)
    assert second_pressures == tuple((p * 2 * 0.75) * 0.5 for p in first_pressures)
    second, decoded = [], []
    for i in range(len(pair.PAIR)):
        local = dict(
            pre_decision_pressure=first_pressures[i],
            returned_pressure=second_pressures[i],
            entry_form=pair._forms(graph)[i],
            origin=now,
        )
        plan, evidence = _second_choice(own_observations[i], saved[i], elapsed, local)
        second.append(plan)
        decoded.append(evidence)
    assert all(plan.certified_durations == (SECOND,) for plan in second)
    assert all(len(plan.compatible_pairs) == 4 for plan in second)
    if erase:
        for row, actual in zip(decoded, receipts, strict=True):
            assert len(row["compatible_donors"]) == 9 and len(row["timing_donors"]) == 3
            assert row["incoming_magnitudes"] == (actual,)
    held_second = _emit(graph, word, second)
    pair._stage(
        execute_neighbor_stage(
            graph, Resonance(), pair.PAIR, require_exact_operator=True
        ),
        "RA",
    )
    word += ("AL", "RA")
    pair._context(graph, word, 0)
    assert pair._forms(graph) == (TARGET,) * 2
    assert tuple(word.count(g) for g in ("AL", "RA", "OZ")) == (2, 3, 1)
    assert Fraction(graph.graph["_t"]) == Fraction(FIRST) + Fraction(SECOND)
    record_property(
        "trajectory",
        json.dumps(
            dict(
                initial=initial,
                gain=gain,
                first_receipts=receipts,
                first_pressures=first_pressures,
                first_candidates=[p.compatible_pairs for p in first],
                first_menus=[p.certified_durations for p in first],
                first_endpoints=held_first,
                completed_first=elapsed,
                first_pooled_form=TARGET,
                second_vote=at_vote,
                second_requests=(False, False),
                second_receipts=(None, None),
                erased=erase,
                decoded=decoded,
                second_pressures=second_pressures,
                second_candidates=[p.compatible_pairs for p in second],
                second_menus=[p.certified_durations for p in second],
                second_endpoints=held_second,
                final_forms=pair._forms(graph),
                final_time=graph.graph["_t"],
                word=word,
            )
        ),
    )


def test_erased_reader_checks_the_dispatched_first_duration():
    from tnfr.constants.canonical import DISSONANCE_AMPLIFICATION as gain

    low, high = PRESSURES
    incoming = gain * high - high
    returned = math.fsum((low * gain, incoming)) * 0.75
    evidence = dict(
        pre_oz_pressure=low,
        returned_pressure=returned,
        gain=gain,
        entry_form=TARGET / 2,
        origin=0.0,
    )
    # This positive duration cannot restore the target on any compatible first lift.
    empty = recover_erased_directed_receipt(**evidence, executed_duration=1.5)
    assert empty.compatible_donors and empty.timing_donors == ()
    assert empty.reconstructed_magnitude is None
    memory = DirectedReceiptMemory(**evidence, incoming_magnitude=incoming)
    live = dict(
        pre_decision_pressure=returned,
        returned_pressure=returned * 0.75,
        entry_form=TARGET / 2,
        origin=FIRST,
    )
    with pytest.raises(ValueError, match="duration, clock or form"):
        retained_directed_silent_return(memory=memory, completed_duration=1.5, **live)
