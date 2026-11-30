"""Choose the request rule locally at each Resonance of two clock-matched pairs."""

import json
import math
from dataclasses import replace
from fractions import Fraction
from itertools import combinations_with_replacement

import pytest

from tests.operators import test_bilateral_pooled_return as bilateral
from tests.operators import test_bilateral_second_return as previous
from tests.operators import test_fifth_coherence_readout as fifth
from tests.operators import test_pooled_pair_memory as memory
from tests.operators import test_pooled_timing_offer as offer_test
from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tests.operators import test_recurrent_pooled_return as recurrent
from tests.operators import test_three_pressure_readout as three
from tnfr.constants.aliases import ALIAS_DNFR
from tnfr.research.pooled_timing_offer import select_pooled_request_rule

PAIR = renewal.PAIR
SHIFT = 2**-51
PREFIX_DURATIONS = (bilateral.COMMON, three.J, recurrent.THIRD, recurrent.FOURTH)
PREFIX_REASONS = (
    "no_memory",
    "ordinary_vote_separates_or_abstains",
    "outside_offer_class",
    "ordinary_vote_separates_or_abstains",
)


def _ordinary_recovery(graph, plans, held, incoming, gain, origin, scores):
    clocks = tuple(
        recurrent._local_proposal(graph.nodes[n], plan, p, receipt, gain, origin)
        for n, plan, p, receipt in zip(PAIR, plans, held, incoming, strict=True)
    )
    if scores == (None, None):
        return tuple(c.certified_durations for c in clocks), clocks
    returned = renewal._values(graph, ALIAS_DNFR)
    readings = tuple(
        three._choose(clock, p, score, 0, entry, origin)
        for clock, p, score, entry in zip(
            clocks, returned, scores, renewal._forms(graph), strict=True
        )
    )
    # These preparations use the same duration with or without the second IL reading.
    assert all(r.duration == c.duration for r, c in zip(readings, clocks, strict=True))
    return tuple(r.certified_durations for r in readings), clocks


def _run_pair(initial_clock, record_property):
    graph, gain = fifth._prepare((0, 2), swap_forms=False, initial_clock=initial_clock)
    word = ("IL",)
    plans = (None, None)
    rows = []
    shifted = initial_clock == SHIFT
    arm = "shifted" if shifted else "original"
    expected_reasons = PREFIX_REASONS + (
        "no_lower_only_offer" if shifted else "lower_only_offer",
    )
    expected_durations = PREFIX_DURATIONS + (None if shifted else fifth.DURATION,)
    for cut, (reason, expected) in enumerate(
        zip(expected_reasons, expected_durations, strict=True), start=1
    ):
        origin = graph.graph["_t"]
        held = renewal._values(graph, ALIAS_DNFR)
        rules = tuple(
            select_pooled_request_rule(
                memory=plan, pre_decision_pressure=p, gain=gain, origin=origin
            )
            for plan, p in zip(plans, held, strict=True)
        )
        assert tuple(rule.reason for rule in rules) == (reason, reason)
        threshold = rules[0].request_below
        assert threshold == rules[1].request_below
        word, vote, incoming, scores = memory._next_cut(
            graph, word, read_score=(cut == 2), request_below=threshold
        )
        assert vote.pressures == held and vote.request_below == threshold
        requests = tuple(p < threshold for p in held)
        assert vote.requests == requests
        assert (vote.stage_result is not None) == any(requests)
        assert all((receipt is not None) == any(requests) for receipt in incoming)
        assert graph.graph["_t"] == origin
        assert scores == ((float(three.SCORES[1]),) * 2 if cut == 2 else (None, None))
        returned = renewal._values(graph, ALIAS_DNFR)
        forms = renewal._forms(graph)
        assert forms == (three.ENTRY,) * 2
        before = renewal._checkpoint(graph)
        offers = tuple(rule.offer for rule in rules)
        if offers[0] is None:
            assert offers[1] is None and threshold == 0.4
            options, clocks = _ordinary_recovery(
                graph, plans, held, incoming, gain, origin, scores
            )
            next_plans = tuple(clock.memory for clock in clocks)
            if expected is None:
                assert all(c.reason == "unrepresentable_clock" for c in clocks)
        else:
            assert offers[1] is not None and threshold == recurrent.FOURTH_PRESSURES[1]
            options = tuple(
                offer.certified_durations(
                    request_below=threshold,
                    requested=requested,
                    incoming_magnitude=receipt,
                    returned_pressure=p,
                    entry_form=form,
                    origin=origin,
                )
                for offer, requested, receipt, p, form in zip(
                    offers, requests, incoming, returned, forms, strict=True
                )
            )
            next_plans = (None, None)
        assert renewal._checkpoint(graph) == before
        choices = tuple(local[0] if local else None for local in options)
        agreed = (
            choices[0] if choices[0] is not None and choices[0] == choices[1] else None
        )
        assert choices == (expected, expected)
        row = dict(
            origin=origin,
            held=held,
            prior_peer_rows=tuple(
                p.peer_returned_pressures if p else () for p in plans
            ),
            rules=tuple(rule.reason for rule in rules),
            thresholds=tuple(rule.request_below for rule in rules),
            requests=requests,
            incoming=incoming,
            scores=scores,
            returned=returned,
            entry_forms=forms,
            certified=options,
            choices=choices,
            through_read=word,
        )
        if agreed is not None:
            if offers[0] is None:
                episode = previous._held_emission(graph, agreed, word)
                word += ("AL",)
                assert all(
                    p is not None and p.end_clock == episode.final_time
                    for p in next_plans
                )
            else:
                word, row["pre_ra_forms"] = offer_test._close_offered_emission(
                    graph, word, agreed, origin
                )
        row["end"] = graph.graph["_t"]
        row["word"] = word
        rows.append(row)
        record_property(f"{arm}_{cut}", json.dumps(row))
        plans = next_plans
    assert word.count("AL") == (4 if shifted else 5)
    assert word.count("RA") == (5 if shifted else 6)
    assert word.count("OZ") == 3
    expected_end = recurrent.FOURTH_END + SHIFT if shifted else fifth.END
    assert graph.graph["_t"] == expected_end
    assert renewal._forms(graph) == ((three.ENTRY if shifted else three.TARGET),) * 2
    renewal._context(graph, word, 0)
    return rows


def test_pre_vote_history_selects_rule_at_each_real_resonance(record_property):
    original = _run_pair(0.0, record_property)
    shifted = _run_pair(SHIFT, record_property)
    for cut, (first, other) in enumerate(zip(original, shifted, strict=True), start=1):
        assert Fraction(other["origin"]) - Fraction(first["origin"]) == Fraction(SHIFT)
        for key in (
            "held",
            "prior_peer_rows",
            "incoming",
            "scores",
            "returned",
            "entry_forms",
            "through_read",
        ):
            assert other[key] == first[key], key
        if cut < 5:
            for key in (
                "rules",
                "thresholds",
                "requests",
                "choices",
                "certified",
                "word",
            ):
                assert other[key] == first[key], key
            assert Fraction(other["end"]) - Fraction(first["end"]) == Fraction(SHIFT)
    assert original[-1]["requests"] == (True, False)
    assert shifted[-1]["requests"] == (True, True)


def test_changing_clock_origin_reverses_who_can_guarantee_a_duration():
    target, entry = three.TARGET, three.ENTRY
    t = fifth.DURATION
    grid = tuple(t + i * math.ulp(t) for i in range(-5, 3))
    for i, (a, b) in enumerate(
        combinations_with_replacement(recurrent.FIFTH_PRESSURES, 2)
    ):
        pools = [
            (entry + dt * (a / 2)) * 0.5 + (entry + dt * (b / 2)) * 0.5 for dt in grid
        ]
        assert pools[0] < target < pools[-1]
        # The ordered pools bracket the full equality plateau for this pair.
        plateau = [dt for dt, value in zip(grid, pools, strict=True) if value == target]
        # From T-5u through T+2u, the exact plateaus span [-2, 1],
        # [-4, 0] and [-4, -1] grid steps from T respectively.
        assert tuple(plateau) == (grid[3:7], grid[1:6], grid[1:5])[i]
        for shift in (0.0, SHIFT):
            origin = recurrent.FOURTH_END + shift
            valid = [
                dt
                for dt in plateau
                if Fraction(origin + dt) == Fraction(origin) + Fraction(dt)
            ]
            expected = (
                ((t,) if i < 2 else ()) if shift == 0 else ((grid[1],) if i > 0 else ())
            )
            assert tuple(valid) == expected
    assert grid[1].hex() == "0x1.9a2581768d3a8p-1"


def test_inconsistent_memory_cannot_silently_restore_the_ordinary_rule():
    _, fourth, last = memory._scalar_clocks(1)
    retained = fourth["clock"].memory
    inputs = dict(
        memory=retained,
        pre_decision_pressure=retained.own_returned_pressure,
        gain=(math.pi + 1) / math.pi,
        origin=last["origin"],
    )
    with pytest.raises(ValueError, match="does not match"):
        select_pooled_request_rule(**{**inputs, "origin": last["origin"] + SHIFT})
    with pytest.raises(ValueError, match="does not match"):
        select_pooled_request_rule(
            **{**inputs, "pre_decision_pressure": recurrent.FOURTH_PRESSURES[0]}
        )
    with pytest.raises(ValueError, match="retained rows"):
        select_pooled_request_rule(
            **{**inputs, "memory": replace(retained, donor_pressures=())}
        )
