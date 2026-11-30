"""Third local Coherence record and a fifth return with its readout masked."""

import json
import math
from dataclasses import asdict, replace
from fractions import Fraction
from itertools import product

import pytest

from tests.operators import test_bilateral_pooled_return as bilateral
from tests.operators import test_bilateral_second_return as previous
from tests.operators import test_fifth_coherence_readout as fifth
from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tests.operators import test_recurrent_pooled_return as recurrent
from tests.operators import test_three_pressure_readout as three
from tnfr.constants.aliases import ALIAS_DNFR
from tnfr.metrics.common import _dispersion_coherence
from tnfr.operators import (
    Coherence,
    Contraction,
    Coupling,
    Resonance,
    execute_resonance_with_dissonance_decision,
)
from tnfr.operators.emission_episode import execute_emission_episode
from tnfr.operators.network_stage import execute_coupling_stage, execute_neighbor_stage
from tnfr.research.pooled_pair_memory import PressurePairMemory
from tnfr.research.pooled_receipt_clock import (
    ReceiptRecoveryClock,
    ReciprocalReturnMemory,
    recurrent_pooled_return,
)

PAIR = renewal.PAIR
THIRD_PRESSURES = tuple(
    map(float.fromhex, ("0x1.b1ebc24803166p-2", "0x1.b1ebc24803167p-2"))
)


def _next_cut(graph, word, read_score, *, request_below=0.4):
    cursors = tuple(len(graph.nodes[n].get("_oz_propagation", ())) for n in PAIR)
    handoff = execute_resonance_with_dissonance_decision(
        graph, PAIR, request_below=request_below
    )
    renewal._stage(handoff.resonance, "RA")
    word += ("RA",)
    decision = handoff.decision
    if decision.stage_result is not None:
        renewal._stage(decision.stage_result, "OZ")
        word += ("OZ",)
    incoming = tuple(
        recurrent._new_magnitude(graph.nodes[n], cursors[i], PAIR[1 - i])
        for i, n in enumerate(PAIR)
    )
    renewal._pointwise(graph, Contraction())
    renewal._stage(
        execute_coupling_stage(graph, Coupling(), PAIR, preserve_relations=True), "UM"
    )
    cursor = len(graph.graph["IL_coherence_tracking"])
    renewal._pointwise(graph, Coherence(), phase_locking_coefficient=0.25)
    word += ("NUL", "UM", "IL")
    renewal._context(graph, word, 0)
    scores = (None, None)
    if read_score:
        events = graph.graph["IL_coherence_tracking"][cursor:]
        assert [(e["node"], e["scope"], e["radius"]) for e in events] == [
            (node, "stage", 1) for node in PAIR
        ]
        scores = tuple(e["C_dispersion_local_after"] for e in events)
    return word, decision, incoming, scores


def _last_emission(graph, duration, word, origin):
    pressures = renewal._values(graph, ALIAS_DNFR)
    episode = execute_emission_episode(
        graph, PAIR, duration=duration, method="euler", n_jobs=1
    )
    assert episode.exact_rates == tuple(Fraction(p) / 2 for p in pressures)
    assert episode.start_time == origin
    assert Fraction(episode.final_time) == Fraction(origin) + Fraction(duration)
    assert episode.exact_epi_before == (three.ENTRY,) * 2
    assert (
        episode.exact_epi_after
        == renewal._forms(graph)
        == (
            three.TARGET,
            math.nextafter(three.TARGET, math.inf),
        )
    )
    assert episode.flow_result.pressure_refresh_callback_invocations == 0
    assert (
        episode.flow_result.all_positive_flow_intervals_binary64_held_pressure_identified
    )
    renewal._context(graph, word + ("AL",), 0)
    renewal._stage(
        execute_neighbor_stage(graph, Resonance(), PAIR, require_exact_operator=True),
        "RA",
    )
    return word + ("AL", "RA")


def _masked_fifth_arm(offsets, retain):
    graph, gain = fifth._prepare(offsets, swap_forms=False)
    histories = (object(), object())
    plans = [None, None]
    registers = [None, None]
    rows = []
    word = ("IL",)
    for cut in range(1, 6):
        word, decision, receipts, scores = _next_cut(graph, word, cut in (2, 3))
        assert decision.requests == (cut in (1, 3, 5),) * 2
        expected = (
            bilateral.DONATION,
            None,
            recurrent.THIRD_MAGNITUDE,
            None,
            recurrent.FIFTH_MAGNITUDE,
        )[cut - 1]
        assert receipts == (expected,) * 2
        origin = graph.graph["_t"]
        returned = renewal._values(graph, ALIAS_DNFR)
        entries = renewal._forms(graph)
        assert entries == (three.ENTRY,) * 2
        start = renewal._checkpoint(graph)
        timings, choices, observations = [], [], []
        for i in range(2):
            args = dict(
                memory=plans[i],
                pre_decision_pressure=decision.pressures[i],
                incoming_magnitude=receipts[i],
                gain=gain,
                returned_pressure=returned[i],
                entry_form=entries[i],
                origin=origin,
            )
            base = recurrent_pooled_return(**args)
            timings.append(base)
            ordinary = {**args, "memory": asdict(plans[i]) if plans[i] else None}
            observations.append(
                {
                    "inputs": ordinary,
                    "status": base.reason,
                    "durations": base.certified_durations,
                    "candidates": base.peer_returned_pressures,
                }
            )
            local = dict(
                history=histories[i],
                clock=base,
                origin=origin,
                returned_pressure=returned[i],
                entry_form=entries[i],
            )
            options = base.certified_durations
            if cut == 2:
                # Only an actually executed duration can carry the receipt plan.
                selection = three._choose(
                    base, returned[i], scores[i], 0, entries[i], origin
                )
                assert selection.duration == base.duration
                options = selection.certified_durations
            elif cut == 3:
                observed = PressurePairMemory.observe(
                    history=histories[i], clock=base, dispersion=scores[i]
                )
                registers[i] = observed if retain else None
            elif cut == 4 and registers[i] is not None:
                registers[i] = registers[i].advance(**local)
            elif cut == 5:
                assert not options and base.reason == "unrepresentable_clock"
                if registers[i] is not None:
                    options = registers[i].certified_durations(**local)
            choices.append(options[0] if options else None)
        assert renewal._checkpoint(graph) == start
        assert choices[0] == choices[1]
        duration = choices[0]
        rows.append(
            {
                "ordinary": observations,
                "scores": scores,
                "choices": choices,
                "bits": tuple(r.both_upper if r else None for r in registers),
            }
        )
        if cut == 5:
            expected_duration = fifth.DURATION if retain and offsets == (0, 2) else None
            assert duration == expected_duration
            if duration is not None:
                word = _last_emission(graph, duration, word, origin)
        else:
            assert (
                duration
                == (bilateral.COMMON, three.J, recurrent.THIRD, recurrent.FOURTH)[
                    cut - 1
                ]
            )
            episode = previous._held_emission(graph, duration, word)
            word += ("AL",)
            plans = [t.memory for t in timings]
            assert all(
                p is not None and p.end_clock == episode.final_time for p in plans
            )
    assert rows[1]["scores"] == (float(three.SCORES[1]),) * 2
    third_score = float(three.SCORES[1]) if offsets == (0, 2) else 1.0
    assert rows[2]["scores"] == (third_score,) * 2
    has_fifth = duration is not None
    assert word.count("AL") == 4 + has_fifth and word.count("RA") == 5 + has_fifth
    assert word.count("OZ") == 3
    assert graph.graph["_t"] == (fifth.END if has_fifth else recurrent.FOURTH_END)
    assert renewal._forms(graph) == ((three.TARGET if has_fifth else three.ENTRY),) * 2
    renewal._context(graph, word, 0)
    return {
        "rows": rows,
        "word": word,
        "ending_clock": graph.graph["_t"],
        "forms": renewal._forms(graph),
    }


def test_remembered_third_readout_at_masked_fifth_cut(record_property):
    mixed = _masked_fifth_arm((0, 2), True)
    record_property("slow_middle_retained", json.dumps(mixed))
    diagonal = _masked_fifth_arm((3, 2), True)
    record_property("fast_middle_retained", json.dumps(diagonal))
    erased = _masked_fifth_arm((0, 2), False)
    record_property("slow_middle_erased", json.dumps(erased))
    for i, (left, right, masked) in enumerate(
        zip(mixed["rows"], diagonal["rows"], erased["rows"], strict=True)
    ):
        assert left["ordinary"][1] == right["ordinary"][1]
        assert (
            left["ordinary"] == masked["ordinary"]
            and left["scores"] == masked["scores"]
        )
        if i < 4:
            assert left["choices"] == right["choices"] == masked["choices"]
        if i >= 2:
            assert (left["bits"], right["bits"], masked["bits"]) == (
                (False, False),
                (True, True),
                (None, None),
            )
    assert mixed["word"][:-2] == diagonal["word"] == erased["word"]


def _scalar_clocks(own):
    gain = (math.pi + 1) / math.pi
    low, high = THIRD_PRESSURES
    resulting = (low, high, high)
    third = ReceiptRecoveryClock(
        three.PRESSURES,
        resulting,
        recurrent.THIRD,
        "selected",
        memory=ReciprocalReturnMemory(
            three.PRESSURES,
            resulting,
            THIRD_PRESSURES[own],
            three.ENTRY,
            recurrent.THIRD_END,
        ),
    )
    fourth_args = dict(
        origin=recurrent.THIRD_END,
        returned_pressure=recurrent.FOURTH_PRESSURES[own],
        entry_form=three.ENTRY,
    )
    fourth = recurrent_pooled_return(
        memory=third.memory,
        gain=gain,
        pre_decision_pressure=THIRD_PRESSURES[own],
        incoming_magnitude=None,
        **fourth_args,
    )
    fifth_args = dict(
        origin=recurrent.FOURTH_END,
        returned_pressure=recurrent.FIFTH_PRESSURES[own],
        entry_form=three.ENTRY,
    )
    stopped = recurrent_pooled_return(
        memory=fourth.memory,
        gain=gain,
        pre_decision_pressure=recurrent.FOURTH_PRESSURES[own],
        incoming_magnitude=recurrent.FIFTH_MAGNITUDE,
        **fifth_args,
    )
    return third, dict(clock=fourth, **fourth_args), dict(clock=stopped, **fifth_args)


def test_both_diagonals_and_mixed_pair():
    for own, peer in product((0, 1), repeat=2):
        history = object()
        third, fourth, last = _scalar_clocks(own)
        score = _dispersion_coherence((THIRD_PRESSURES[own], THIRD_PRESSURES[peer]))
        memory = PressurePairMemory.observe(
            history=history, clock=third, dispersion=score
        )
        fourth_score = _dispersion_coherence(
            (recurrent.FOURTH_PRESSURES[own], recurrent.FOURTH_PRESSURES[peer])
        )
        assert fourth_score == score
        both_upper = own == peer == 1
        assert memory.both_upper == both_upper == (own == 1 and fourth_score == 1)
        memory = memory.advance(history=history, **fourth)
        assert memory.certified_durations(history=history, **last) == (
            () if both_upper else (fifth.DURATION,)
        )


def test_rejects_unbound_or_nonpreserving_transport():
    history = object()
    third, fourth, last = _scalar_clocks(1)
    memory = PressurePairMemory.observe(history=history, clock=third, dispersion=1.0)
    with pytest.raises(ValueError, match="member history, clock or entry form"):
        memory.advance(history=object(), **fourth)
    with pytest.raises(ValueError, match="member history, clock or entry form"):
        memory.certified_durations(history=history, **last)
    collapsed = replace(
        fourth["clock"], peer_returned_pressures=(recurrent.FOURTH_PRESSURES[1],) * 2
    )
    with pytest.raises(ValueError, match="preserve both pressure classes"):
        memory.advance(history=history, **{**fourth, "clock": collapsed})
