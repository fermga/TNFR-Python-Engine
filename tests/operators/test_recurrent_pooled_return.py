"""Apply one retained local timing rule at each actual joint Resonance."""

import json
import math
from fractions import Fraction as Q

import pytest

from tests.operators import test_bilateral_pooled_return as bilateral
from tests.operators import test_bilateral_second_return as previous
from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_EPI
from tnfr.operators import (
    Coherence,
    Contraction,
    Coupling,
    execute_resonance_with_dissonance_decision,
)
from tnfr.operators.factor_contracts import resolve_runtime_operator_factors
from tnfr.operators.network_stage import execute_coupling_stage
from tnfr.research.pooled_receipt_clock import (
    common_receipt_pooled_return,
    recurrent_pooled_return,
)
from tnfr.types import Glyph, require_finite_real_scalar_epi

PAIR = renewal.PAIR
TARGET = previous.REFERENCE
THIRD = float.fromhex("0x1.79948f1f3b704p-1")
FOURTH = float.fromhex("0x1.f770bed44f404p-1")
THIRD_END = float.fromhex("0x1.292964af0ff2ep+1")
FOURTH_END = float.fromhex("0x1.a705946423c2fp+1")
THIRD_MAGNITUDE = float.fromhex("0x1.c21a4da08ed34p-4")
FIFTH_MAGNITUDE = float.fromhex("0x1.9e5d2d0c39914p-4")
FOURTH_PRESSURES = tuple(
    map(float.fromhex, ("0x1.4570d1b60250cp-2", "0x1.4570d1b60250dp-2"))
)
FIFTH_PRESSURES = tuple(
    map(float.fromhex, ("0x1.8f778e2d17530p-2", "0x1.8f778e2d17532p-2"))
)


def _prepare(offsets):
    forms = tuple(TARGET + (-1 if i == 0 else 1) / 512 for i in offsets)
    pressures = tuple(float(Q(3, 8) + i * bilateral.UNIT) for i in offsets)
    graph = renewal._prepare(forms, pressures, capacity=0.5)
    factors = graph.graph["GLYPH_FACTORS"]
    del factors["OZ_dnfr_factor"]
    gain = resolve_runtime_operator_factors(factors, Glyph.OZ, graph.graph)[
        "OZ_dnfr_factor"
    ]
    return graph, gain


def _new_magnitude(member, cursor, peer):
    arrivals = member.get("_oz_propagation", ())[cursor:]
    if not arrivals:
        return None
    (receipt,) = arrivals
    assert receipt["from_node"] == peer
    assert receipt["phase_weight"] == receipt["coupling_weight"] == 1.0
    return receipt["magnitude"]


def _local_proposal(member, memory, own_pressure, magnitude, gain, origin):
    form = get_attr(member, ALIAS_EPI, strict=True, conv=lambda x: x)
    return recurrent_pooled_return(
        memory=memory,
        pre_decision_pressure=own_pressure,
        incoming_magnitude=magnitude,
        gain=gain,
        returned_pressure=get_attr(member, ALIAS_DNFR, strict=True),
        entry_form=require_finite_real_scalar_epi(form),
        origin=origin,
    )


def _run(graph, gain, *, disable_renewed_exchange, on_refusal=None):
    word = ("IL",)
    memories = (None, None)
    records = []
    completions = 0
    emission_budget = 2 if disable_renewed_exchange else 4
    while True:
        own_pressures = renewal._values(graph, ALIAS_DNFR)
        cursors = tuple(len(graph.nodes[n].get("_oz_propagation", ())) for n in PAIR)
        handoff = execute_resonance_with_dissonance_decision(
            graph, PAIR, request_below=0.4
        )
        renewal._stage(handoff.resonance, "RA")
        word += ("RA",)
        decision = handoff.decision
        assert decision.pressures == own_pressures
        exchanged = decision.stage_result is not None
        if exchanged:
            renewal._stage(decision.stage_result, "OZ")
            word += ("OZ",)
        incoming = tuple(
            _new_magnitude(graph.nodes[n], cursors[i], PAIR[1 - i])
            for i, n in enumerate(PAIR)
        )
        assert all((m is not None) == exchanged for m in incoming)
        renewal._context(graph, word, int(exchanged))
        origin = graph.graph["_t"]
        row = {
            "origin": origin.hex(),
            "requests": decision.requests,
            "pressures": [p.hex() for p in own_pressures],
            "incoming": [m.hex() if m is not None else None for m in incoming],
        }
        records.append(row)
        # The ablation preserves the actual RA, OZ and its deliveries. Its
        # intervention is keyed to a fresh exchange with prior local memory.
        if (
            disable_renewed_exchange
            and exchanged
            and all(m is not None for m in memories)
        ):
            return records, word, "disabled"

        renewal._pointwise(graph, Contraction())
        renewal._stage(
            execute_coupling_stage(graph, Coupling(), PAIR, preserve_relations=True),
            "UM",
        )
        if on_refusal is not None:
            tracking_cursor = len(graph.graph.get("IL_coherence_tracking", ()))
        renewal._pointwise(graph, Coherence(), phase_locking_coefficient=0.25)
        word += ("NUL", "UM", "IL")
        renewal._context(graph, word, 0)
        before = renewal._checkpoint(graph)
        clocks = tuple(
            _local_proposal(graph.nodes[n], memory, p, d, gain, origin)
            for n, memory, p, d in zip(
                PAIR, memories, own_pressures, incoming, strict=True
            )
        )
        assert renewal._checkpoint(graph) == before
        row["decisions"] = [clock.reason for clock in clocks]
        row["durations"] = [
            [t.hex() for t in clock.certified_durations] for clock in clocks
        ]
        row["donors"] = [[p.hex() for p in clock.donor_pressures] for clock in clocks]
        row["returned_pressures"] = [
            [p.hex() for p in clock.peer_returned_pressures] for clock in clocks
        ]
        duration = previous._agreed_duration(clocks)
        if duration is None:
            if on_refusal is not None:
                events = graph.graph["IL_coherence_tracking"][tracking_cursor:]
                word, stop = on_refusal(graph, events, clocks, word, row)
                return records, word, stop
            return records, word, "no_agreed_duration"

        # A budget breach is a failed prediction. It cannot grant an AL.
        if completions >= emission_budget:
            pytest.fail("the local decisions would exceed this arm's Emission budget")
        episode = previous._held_emission(graph, duration, word)
        word += ("AL",)
        row["end"] = episode.final_time.hex()
        row["rates"] = [str(rate) for rate in episode.exact_rates]
        memories = tuple(clock.memory for clock in clocks)
        assert all(memory is not None for memory in memories)
        completions += 1


@pytest.mark.parametrize(
    "offsets,disabled",
    [((0, 3), False), ((3, 0), False), ((0, 3), True)],
    ids=("enabled", "enabled-swapped", "disable-renewed-exchange"),
)
def test_uniform_reaction_at_every_resonance(offsets, disabled, record_property):
    graph, gain = _prepare(offsets)
    records, word, stop = _run(graph, gain, disable_renewed_exchange=disabled)
    incoming = [bilateral.DONATION, None, THIRD_MAGNITUDE, None, FIFTH_MAGNITUDE]
    origins = [0.0, bilateral.COMMON, previous.SECOND_END, THIRD_END, FOURTH_END]
    durations = [bilateral.COMMON, previous.SECOND_DURATION, THIRD, FOURTH]
    prefixes = 3 if disabled else 5
    completed = 2 if disabled else 4
    assert len(records) == prefixes
    assert [r["origin"] for r in records] == [t.hex() for t in origins[:prefixes]]
    for row, magnitude in zip(records, incoming[:prefixes], strict=True):
        assert row["requests"] == (magnitude is not None,) * 2
        assert (
            row["incoming"] == [magnitude.hex() if magnitude is not None else None] * 2
        )
    for row, duration, end in zip(
        records[:completed],
        durations[:completed],
        origins[1 : completed + 1],
        strict=True,
    ):
        assert row["decisions"] == ["selected"] * 2
        assert row["durations"] == [[duration.hex()]] * 2
        assert row["end"] == end.hex()
    final = records[-1]
    if disabled:
        assert stop == "disabled" and "decisions" not in final
        assert len(word) == 14 and word[-2:] == ("RA", "OZ")
    else:
        assert (
            stop == "no_agreed_duration"
            and final["decisions"] == ["unrepresentable_clock"] * 2
        )
        assert final["durations"] == [[], []]
        assert final["donors"] == [[p.hex() for p in FOURTH_PRESSURES]] * 2
        assert final["returned_pressures"] == [[p.hex() for p in FIFTH_PRESSURES]] * 2
        assert len(word) == 28 and word[-5:] == ("RA", "OZ", "NUL", "UM", "IL")
    assert word.count("AL") == completed and word.count("RA") == completed + 1
    assert len(graph.graph["_oz_propagation_events"]) == 2 * word.count("OZ")
    for node in PAIR:
        assert len(graph.nodes[node]["_oz_propagation"]) == word.count("OZ")
        assert graph.nodes[node]["_structural_lineage"]["activation_count"] == completed
    renewal._context(graph, word, int(disabled))
    assert graph.graph["_t"] == origins[completed]
    assert renewal._forms(graph) == ((TARGET if disabled else TARGET / 2),) * 2
    record_property(
        "recurrent_return",
        json.dumps(
            {
                "offsets": offsets,
                "disabled": disabled,
                "stop": stop,
                "boundaries": records,
                "word": word,
                "clock": graph.graph["_t"].hex(),
                "forms": [str(Q(x)) for x in renewal._forms(graph)],
            }
        ),
    )


def test_fifth_heterogeneous_pool_and_compatible_fast_diagonal():
    first = float.fromhex("0x1.9a2581768d3aap-1")
    second = math.nextafter(first, math.inf)
    later = math.nextafter(second, math.inf)
    for t in (first, second):
        assert [TARGET / 2 + t * (p / 2) for p in FIFTH_PRESSURES] == [TARGET, TARGET]
        assert Q(FOURTH_END) + Q(t) != Q(FOURTH_END + t)
    assert Q(FOURTH_END) + Q(later) == Q(FOURTH_END + later)
    slow, fast = (TARGET / 2 + later * (p / 2) for p in FIFTH_PRESSURES)
    assert slow == TARGET and fast == math.nextafter(TARGET, math.inf)
    assert 0.5 * slow + 0.5 * fast == TARGET
    assert 0.5 * fast + 0.5 * fast > TARGET


def test_fifth_fresh_receipt_alone_admits_an_extra_donor():
    pressure = FOURTH_PRESSURES[0]
    extra = math.nextafter(FOURTH_PRESSURES[1], math.inf)
    gain = (math.pi + 1) / math.pi
    assert gain * extra - extra == FIFTH_MAGNITUDE
    fresh_only = common_receipt_pooled_return(
        pre_oz_pressure=pressure,
        incoming_magnitude=FIFTH_MAGNITUDE,
        gain=gain,
        returned_pressure=FIFTH_PRESSURES[0],
        entry_form=TARGET / 2,
        origin=FOURTH_END,
    )
    assert fresh_only.donor_pressures == (*FOURTH_PRESSURES, extra)
    assert fresh_only.peer_returned_pressures == (*FIFTH_PRESSURES, FIFTH_PRESSURES[1])
    assert fresh_only.duration is None
