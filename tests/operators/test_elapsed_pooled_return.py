"""Execute the same fifth pooled Emission on two translated structural clocks."""

import json
from fractions import Fraction

import pytest

from tests.operators import test_adaptive_pooled_request as adaptive
from tests.operators import test_bilateral_second_return as previous
from tests.operators import test_fifth_coherence_readout as fifth
from tests.operators import test_pooled_pair_memory as memory
from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tests.operators import test_recurrent_pooled_return as recurrent
from tests.operators import test_three_pressure_readout as three
from tnfr._exact_time import require_exact_binary64
from tnfr.constants.aliases import ALIAS_DNFR
from tnfr.operators import Resonance
from tnfr.operators.event_timing import build_operator_event_schedule
from tnfr.operators.network_stage import execute_neighbor_stage
from tnfr.research.pooled_clock_chart import PooledClockChart

PAIR = renewal.PAIR
CHART = PooledClockChart(epoch=Fraction(5, 2))
EARLIEST = float.fromhex("0x1.9a2581768d3aap-1")
LATER = float.fromhex("0x1.9a2581768d3abp-1")


def _local_choice(plan, pressure, receipt, gain, coordinate, returned, form, score):
    decision = CHART.recover(
        memory=plan,
        pre_decision_pressure=pressure,
        incoming_magnitude=receipt,
        gain=gain,
        returned_pressure=returned,
        entry_form=form,
        local=coordinate,
    )
    selected = decision.selected
    if score is None:
        return decision.ordinary, selected, selected.certified_durations
    # The existing second IL delivery uses the member's own observation.
    assert decision.translated is None
    reading = three._choose(
        selected,
        returned,
        score,
        0,
        form,
        require_exact_binary64(CHART.absolute(coordinate), "IL reading time"),
    )
    assert reading.duration == selected.duration
    return decision.ordinary, selected, reading.certified_durations


def _run(initial_time, arm, record_property):
    graph, gain = fifth._prepare(
        (0, 2), swap_forms=False, initial_clock=CHART.coordinate(initial_time)
    )
    word = ("IL",)
    plans = (None, None)
    absolute_time = initial_time
    rows = []
    for cut, expected in enumerate((*adaptive.PREFIX_DURATIONS, EARLIEST), 1):
        coordinate = graph.graph["_t"]
        assert CHART.absolute(coordinate) == absolute_time
        origin = require_exact_binary64(absolute_time, "absolute decision time")
        word, vote, receipts, scores = memory._next_cut(graph, word, cut == 2)
        assert vote.request_below == 0.4
        assert vote.requests == (cut in (1, 3, 5),) * 2
        through_read = word
        assert graph.graph["_t"] == coordinate
        held = renewal._values(graph, ALIAS_DNFR)
        entry = renewal._forms(graph)
        assert entry == (three.ENTRY,) * 2
        before = renewal._checkpoint(graph)
        decisions = tuple(
            _local_choice(plan, p, signal, gain, coordinate, returned, form, score)
            for plan, p, signal, returned, form, score in zip(
                plans, vote.pressures, receipts, held, entry, scores, strict=True
            )
        )
        assert renewal._checkpoint(graph) == before
        ordinary, selected, menus = zip(*decisions, strict=True)
        choices = tuple(menu[0] if menu else None for menu in menus)
        agreed = (
            choices[0] if choices[0] is not None and choices[0] == choices[1] else None
        )
        assert agreed == expected
        if cut == 5:
            assert all(c.reason == "unrepresentable_clock" for c in ordinary)
            assert menus == ((EARLIEST,),) * 2
            assert (
                tuple(c.peer_returned_pressures for c in selected)
                == (recurrent.FIFTH_PRESSURES,) * 2
            )
            assert receipts == (recurrent.FIFTH_MAGNITUDE,) * 2
        else:
            assert all(c.reason == "selected" for c in ordinary)
        episode = previous._held_emission(graph, agreed, word)
        word += ("AL",)
        end = graph.graph["_t"]
        absolute_time += Fraction(agreed)
        assert CHART.absolute(end) == absolute_time
        assert episode.start_time == coordinate and episode.final_time == end
        plans = tuple(c.memory for c in selected)
        expected_clock = Fraction(end) if cut == 5 else absolute_time
        assert all(Fraction(plan.end_clock) == expected_clock for plan in plans)
        histories = tuple(tuple(graph.nodes[node]["epi_time_history"]) for node in PAIR)
        samples = ((coordinate, three.ENTRY), (end, three.TARGET))
        assert all(history[-2:] == samples for history in histories)
        if cut == 5:
            renewal._stage(
                execute_neighbor_stage(
                    graph, Resonance(), PAIR, require_exact_operator=True
                ),
                "RA",
            )
            word += ("RA",)
            assert graph.graph["_t"] == end
            assert renewal._forms(graph) == (three.TARGET,) * 2
            assert (
                tuple(tuple(graph.nodes[n]["epi_time_history"]) for n in PAIR)
                == histories
            )
            renewal._context(graph, word, 0)
        row = dict(
            local_start=coordinate,
            local_end=end,
            absolute_start=str(Fraction(origin)),
            absolute_end=str(absolute_time),
            requests=vote.requests,
            pre_vote=vote.pressures,
            receipts=receipts,
            scores=scores,
            returned=held,
            entry=entry,
            absolute_reasons=tuple(c.reason for c in ordinary),
            absolute_menus=tuple(c.certified_durations for c in ordinary),
            certified=menus,
            choices=choices,
            rates=tuple(map(str, episode.exact_rates)),
            endpoints=tuple(map(str, episode.exact_epi_after)),
            history=histories,
            through_read=through_read,
            word=word,
        )
        rows.append(row)
        record_property(f"{arm}_{cut}", json.dumps(row))
    assert (word.count("AL"), word.count("RA"), word.count("OZ")) == (5, 6, 3)
    return rows


def test_fifth_return_with_the_same_elapsed_duration(record_property):
    shift = Fraction(1, 2**51)
    original = _run(Fraction(0), "original", record_property)
    translated = _run(shift, "shifted", record_property)
    for left, right in zip(original, translated, strict=True):
        for key in (
            "requests",
            "pre_vote",
            "receipts",
            "scores",
            "returned",
            "entry",
            "absolute_reasons",
            "absolute_menus",
            "certified",
            "choices",
            "rates",
            "endpoints",
            "through_read",
            "word",
        ):
            assert left[key] == right[key], key
        for key in ("local_start", "local_end", "absolute_start", "absolute_end"):
            assert Fraction(right[key]) - Fraction(left[key]) == shift, key
        for a, b in zip(left["history"], right["history"], strict=True):
            for (t, x), (translated_t, translated_x) in zip(a, b, strict=True):
                assert Fraction(translated_t) - Fraction(t) == shift
                assert translated_x == x
    assert Fraction(original[-1]["absolute_end"]) == Fraction(18491443080913459, 2**52)
    assert Fraction(translated[-1]["absolute_end"]) == Fraction(
        18491443080913461, 2**52
    )


def test_absolute_and_translated_endpoint_grids():
    endings = []
    for initial in (0.0, adaptive.SHIFT):
        absolute = Fraction(recurrent.FOURTH_END) + Fraction(initial)
        earlier = absolute + Fraction(EARLIEST)
        later = absolute + Fraction(LATER)
        for duration, end in ((EARLIEST, earlier), (LATER, later)):
            schedule = build_operator_event_schedule(
                (), start_time=float(absolute), flow_durations=(duration,)
            )
            assert schedule.exact_end_time == end
            assert Fraction(schedule.end_time) != end
        assert CHART.absolute(CHART.coordinate(earlier)) == earlier
        with pytest.raises(ValueError):
            CHART.coordinate(later)
        endings.append(earlier)
    assert endings[1] - endings[0] == Fraction(adaptive.SHIFT)
    assert float(endings[1]) == float(endings[0])
