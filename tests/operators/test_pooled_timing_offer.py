"""Verify a timing offer through the receipt from a pressure-requested OZ."""

import json
import math
from fractions import Fraction

import pytest

from tests.operators import test_bilateral_pooled_return as bilateral
from tests.operators import test_bilateral_second_return as previous
from tests.operators import test_fifth_coherence_readout as fifth
from tests.operators import test_pooled_pair_memory as memory
from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tests.operators import test_recurrent_pooled_return as recurrent
from tests.operators import test_three_pressure_readout as three
from tnfr.constants.aliases import ALIAS_DNFR
from tnfr.operators import (
    Coherence,
    Contraction,
    Coupling,
    Resonance,
    execute_resonance_with_dissonance_decision,
)
from tnfr.operators.emission_episode import execute_emission_episode
from tnfr.operators.network_stage import execute_coupling_stage, execute_neighbor_stage
from tnfr.research.pooled_timing_offer import plan_pooled_timing_offer

PAIR = renewal.PAIR
SILENT_PRESSURE = float.fromhex("0x1.e8293a9103794p-3")
SILENT_DURATION = float.fromhex("0x1.4fa07f3834d56p+0")


def _four_completed_returns(graph, gain):
    word = ("IL",)
    plans = (None, None)
    for cut, expected in enumerate(
        (bilateral.COMMON, three.J, recurrent.THIRD, recurrent.FOURTH), 1
    ):
        word, vote, receipts, scores = memory._next_cut(graph, word, cut == 2)
        origin = graph.graph["_t"]
        assert vote.requests == (cut in (1, 3),) * 2
        base = tuple(
            recurrent._local_proposal(graph.nodes[n], plan, p, d, gain, origin)
            for n, plan, p, d in zip(PAIR, plans, vote.pressures, receipts, strict=True)
        )
        choices = base
        if cut == 2:
            choices = tuple(
                three._choose(clock, p, score, 0, entry, origin)
                for clock, p, score, entry in zip(
                    base,
                    renewal._values(graph, ALIAS_DNFR),
                    scores,
                    renewal._forms(graph),
                    strict=True,
                )
            )
        else:
            assert scores == (None, None)
        assert all(c.duration == expected for c in choices + base)
        duration = previous._agreed_duration(choices)
        episode = previous._held_emission(graph, duration, word)
        word += ("AL",)
        plans = tuple(c.memory for c in base)
        assert all(p is not None and p.end_clock == episode.final_time for p in plans)
    return word, plans


def _close_offered_emission(graph, word, duration, origin):
    pressures = renewal._values(graph, ALIAS_DNFR)
    episode = execute_emission_episode(
        graph, PAIR, duration=duration, method="euler", n_jobs=1
    )
    assert episode.nodes == episode.targets == PAIR
    assert episode.exact_rates == tuple(Fraction(p) / 2 for p in pressures)
    assert episode.start_time == origin
    assert Fraction(episode.final_time) == Fraction(origin) + Fraction(duration)
    assert episode.exact_epi_before == (three.ENTRY,) * 2
    expected = tuple(
        (
            three.TARGET
            if p == recurrent.FIFTH_PRESSURES[0]
            else math.nextafter(three.TARGET, math.inf)
        )
        for p in pressures
    )
    assert episode.exact_epi_after == renewal._forms(graph) == expected
    flow = episode.flow_result
    assert flow.pressure_refresh_callback_invocations == 0
    assert flow.positive_flow_interval_indices == (0,)
    assert flow.all_positive_flow_intervals_binary64_held_pressure_identified
    renewal._context(graph, word + ("AL",), 0)
    renewal._stage(
        execute_neighbor_stage(graph, Resonance(), PAIR, require_exact_operator=True),
        "RA",
    )
    return word + ("AL", "RA"), expected


def _offer_arm(offsets, ranks, *, ordinary_cut=False):
    graph, gain = fifth._prepare(offsets, swap_forms=False)
    word, plans = _four_completed_returns(graph, gain)
    origin = graph.graph["_t"]
    assert origin == recurrent.FOURTH_END
    held = renewal._values(graph, ALIAS_DNFR)
    assert held == tuple(recurrent.FOURTH_PRESSURES[i] for i in ranks)
    offers = tuple(
        plan_pooled_timing_offer(
            memory=plan, pre_decision_pressure=p, gain=gain, origin=origin
        )
        for plan, p in zip(plans, held, strict=True)
    )
    assert offers[0].request_below == offers[1].request_below
    assert offers[0].request_below == recurrent.FOURTH_PRESSURES[1]
    assert tuple(offer.would_offer for offer in offers) == tuple(i == 0 for i in ranks)
    assert tuple(offer.offered_duration for offer in offers) == (fifth.DURATION,) * 2
    cut = 0.4 if ordinary_cut else offers[0].request_below
    cursors = tuple(len(graph.nodes[n]["_oz_propagation"]) for n in PAIR)
    # Only the canonical dispatcher aggregates requests. Each receiver
    # checks its own act, its own resulting fields and its fresh local inbox.
    handoff = execute_resonance_with_dissonance_decision(graph, PAIR, request_below=cut)
    renewal._stage(handoff.resonance, "RA")
    word += ("RA",)
    vote = handoff.decision
    assert vote.targets == PAIR and vote.pressures == held and vote.request_below == cut
    requested = tuple(p < cut for p in held)
    assert vote.requests == requested
    assert requested == tuple(ordinary_cut or rank == 0 for rank in ranks)
    did_exchange = vote.stage_result is not None
    assert did_exchange == any(requested)
    if did_exchange:
        renewal._stage(vote.stage_result, "OZ")
        word += ("OZ",)

    incoming = tuple(
        recurrent._new_magnitude(graph.nodes[n], cursors[i], PAIR[1 - i])
        for i, n in enumerate(PAIR)
    )
    assert incoming == (recurrent.FIFTH_MAGNITUDE if did_exchange else None,) * 2
    renewal._pointwise(graph, Contraction())
    renewal._stage(
        execute_coupling_stage(graph, Coupling(), PAIR, preserve_relations=True), "UM"
    )
    renewal._pointwise(graph, Coherence(), phase_locking_coefficient=0.25)
    word += ("NUL", "UM", "IL")
    renewal._context(graph, word, 0)
    assert graph.graph["_t"] == origin
    returned = renewal._values(graph, ALIAS_DNFR)
    assert returned == tuple(
        recurrent.FIFTH_PRESSURES[i] if did_exchange else SILENT_PRESSURE for i in ranks
    )
    entries = renewal._forms(graph)
    assert entries == (three.ENTRY,) * 2
    boundary = renewal._checkpoint(graph)
    options = tuple(
        offer.certified_durations(
            request_below=cut,
            requested=own_request,
            incoming_magnitude=receipt,
            returned_pressure=p,
            entry_form=entry,
            origin=origin,
        )
        for offer, own_request, receipt, p, entry in zip(
            offers, requested, incoming, returned, entries, strict=True
        )
    )
    assert renewal._checkpoint(graph) == boundary
    expected_options = tuple(
        (fifth.DURATION,) if did_exchange and (not ordinary_cut or i == 0) else ()
        for i in ranks
    )
    assert options == expected_options
    # The joint AL requires two independently certified, identical proposals.
    agreed = options[0][0] if options[0] and options[0] == options[1] else None
    through_read = word
    pre_ra_forms = None
    if agreed is not None:
        word, pre_ra_forms = _close_offered_emission(graph, word, agreed, origin)
    assert graph.graph["_t"] == (fifth.END if agreed is not None else origin)
    assert (
        renewal._forms(graph)
        == ((three.TARGET if agreed is not None else three.ENTRY),) * 2
    )
    assert word.count("AL") == 4 + (agreed is not None)
    assert word.count("RA") == 5 + (agreed is not None)
    assert word.count("OZ") == 2 + did_exchange
    renewal._context(graph, word, 0)
    return {
        "offsets": offsets,
        "origin": origin,
        "held": held,
        "could_offer": tuple(offer.would_offer for offer in offers),
        "candidate": tuple(offer.offered_duration for offer in offers),
        "threshold": cut,
        "requests": requested,
        "incoming": incoming,
        "post_il": returned,
        "entry_forms": entries,
        "through_read": through_read,
        "choices": options,
        "pre_ra_forms": pre_ra_forms,
        "end": graph.graph["_t"],
        "forms": renewal._forms(graph),
        "word": word,
    }


def test_timing_offer_and_member_local_confirmation(record_property):
    rows = {}
    for name, offsets, ranks, ordinary in (
        ("lower_middle", (0, 2), (0, 1), False),
        ("middle_lower", (2, 0), (1, 0), False),
        ("two_lower", (0, 0), (0, 0), False),
        ("two_upper", (3, 2), (1, 1), False),
        ("ordinary_mixed", (0, 2), (0, 1), True),
    ):
        result = _offer_arm(offsets, ranks, ordinary_cut=ordinary)
        record_property(name, json.dumps(result))
        rows[name] = result
    selective, ordinary = rows["lower_middle"], rows["ordinary_mixed"]
    for field in (
        "offsets",
        "origin",
        "held",
        "incoming",
        "post_il",
        "entry_forms",
        "through_read",
    ):
        assert selective[field] == ordinary[field], field
    assert selective["requests"] == (True, False) and ordinary["requests"] == (
        True,
        True,
    )
    assert rows["middle_lower"]["requests"] == (False, True)
    assert rows["two_lower"]["requests"] == (True, True)
    assert rows["two_upper"]["requests"] == (False, False)


def test_changed_silent_diagonal_has_a_different_recovery_time():
    # A silent upper pair follows a different pressure law than a pair that
    # emitted OZ. Absence of the offered time is not loss of all future ALs.
    fourth_high = recurrent.FOURTH_PRESSURES[1]
    assert ((fourth_high * 2) * 0.75) * 0.5 == SILENT_PRESSURE
    candidates = [SILENT_DURATION + h * math.ulp(SILENT_DURATION) for h in range(-1, 4)]
    endpoints = [three.ENTRY + t * (SILENT_PRESSURE / 2) for t in candidates]
    assert endpoints[0] < three.TARGET < endpoints[-1]
    assert endpoints[1:-1] == [three.TARGET] * 3
    valid = [
        t
        for t, form in zip(candidates, endpoints, strict=True)
        if form == three.TARGET
        and Fraction(recurrent.FOURTH_END + t)
        == Fraction(recurrent.FOURTH_END) + Fraction(t)
    ]
    assert valid == [SILENT_DURATION]
    assert (recurrent.FOURTH_END + SILENT_DURATION).hex() == "0x1.276aea001f16dp+2"


def test_nonrequester_requires_a_fresh_consistent_receipt():
    _, fourth, last = memory._scalar_clocks(1)
    gain = (math.pi + 1) / math.pi
    plan = plan_pooled_timing_offer(
        memory=fourth["clock"].memory,
        pre_decision_pressure=recurrent.FOURTH_PRESSURES[1],
        gain=gain,
        origin=last["origin"],
    )
    inputs = dict(
        request_below=plan.request_below,
        requested=False,
        incoming_magnitude=recurrent.FIFTH_MAGNITUDE,
        returned_pressure=last["returned_pressure"],
        entry_form=last["entry_form"],
        origin=last["origin"],
    )
    assert plan.certified_durations(**inputs) == (fifth.DURATION,)
    assert plan.certified_durations(**{**inputs, "incoming_magnitude": None}) == ()
    with pytest.raises(ValueError, match="OZ contribution or successor"):
        plan.certified_durations(
            **{**inputs, "incoming_magnitude": recurrent.THIRD_MAGNITUDE}
        )
    with pytest.raises(ValueError, match="OZ contribution or successor"):
        plan.certified_durations(
            **{**inputs, "returned_pressure": recurrent.FIFTH_PRESSURES[0]}
        )
    with pytest.raises(ValueError, match="another clock"):
        plan.certified_durations(**{**inputs, "origin": recurrent.THIRD_END})
    with pytest.raises(ValueError, match="local vote"):
        plan.certified_durations(**{**inputs, "requested": True})
