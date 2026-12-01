"""Route the fresh target-local IL dispersion readout after a timing refusal."""

import json
import math
from fractions import Fraction as Q
from functools import partial

import pytest

from tests.operators import test_bilateral_second_return as previous
from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tests.operators import test_recurrent_pooled_return as recurrent
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_EPI, ALIAS_VF
from tnfr.operators import Resonance
from tnfr.operators.emission_episode import execute_emission_episode
from tnfr.operators.factor_contracts import resolve_runtime_operator_factors
from tnfr.operators.network_stage import execute_neighbor_stage
from tnfr.research.pooled_receipt_clock import (
    ReceiptRecoveryClock,
    dispersion_refined_pooled_return,
)
from tnfr.types import Glyph, require_finite_real_scalar_epi

PAIR = renewal.PAIR
TARGET = recurrent.TARGET
DURATION = float.fromhex("0x1.9a2581768d3acp-1")
END = float.fromhex("0x1.06c77a60e388dp+2")
MIXED_READING = float.fromhex("0x1.ffffffffffffep-1")


def _prepare(offsets, swap_forms, *, initial_clock=0.0):
    # Hold the two forms fixed when changing only the partner's pressure.
    forms = (TARGET - 1 / 512, TARGET + 1 / 512)
    if swap_forms:
        forms = forms[::-1]
    pressures = tuple(float(Q(3, 8) + Q(i, 2**54)) for i in offsets)
    graph = renewal._prepare(
        forms, pressures, capacity=0.5, initial_clock=initial_clock
    )
    factors = graph.graph["GLYPH_FACTORS"]
    del factors["OZ_dnfr_factor"]
    gain = resolve_runtime_operator_factors(factors, Glyph.OZ, graph.graph)[
        "OZ_dnfr_factor"
    ]
    return graph, gain


def _refine(member, stopped, score, origin):
    form = get_attr(member, ALIAS_EPI, strict=True, conv=lambda value: value)
    return dispersion_refined_pooled_return(
        stopped=stopped,
        returned_pressure=get_attr(member, ALIAS_DNFR, strict=True),
        dispersion=score,
        entry_form=require_finite_real_scalar_epi(form),
        origin=origin,
    )


def _on_refusal(graph, events, clocks, word, row, *, route, extra_budget):
    # The prior driver supplies this IL's fresh append slice in target order.
    assert len(events) == len(PAIR)
    scores = []
    for node, event in zip(PAIR, events, strict=True):
        assert (event["node"], event["scope"], event["radius"]) == (node, "stage", 1)
        scores.append(event["C_dispersion_local_after"])
    row["dispersion_local"] = [score.hex() for score in scores]
    for key in (
        "C_structural_local_before",
        "C_structural_local_after",
        "C_dispersion_local_delta",
    ):
        row[key] = [event[key].hex() for event in events]
    row["local_pressure_at_il"] = [p.hex() for p in renewal._values(graph, ALIAS_DNFR)]
    row["entry_form_at_il"] = [f.hex() for f in renewal._forms(graph)]
    if not route:
        return word, "readout_masked"

    origin = graph.graph["_t"]
    boundary = renewal._checkpoint(graph)
    refined = tuple(
        _refine(graph.nodes[node], stopped, score, origin)
        for node, stopped, score in zip(PAIR, clocks, scores, strict=True)
    )
    assert renewal._checkpoint(graph) == boundary
    row["refined_peer_pressures"] = [
        [p.hex() for p in result.peer_returned_pressures] for result in refined
    ]
    row["refined_reasons"] = [result.reason for result in refined]
    row["refined_durations"] = [
        [t.hex() for t in result.certified_durations] for result in refined
    ]
    duration = previous._agreed_duration(refined)
    if duration is None:
        return word, "no_refined_duration"
    if extra_budget == 0:
        pytest.fail("an additional Emission would exceed this arm's budget")

    rates = tuple(Q(p) / 2 for p in renewal._values(graph, ALIAS_DNFR))
    assert renewal._values(graph, ALIAS_VF) == (0.5, 0.5)
    episode = execute_emission_episode(
        graph, PAIR, duration=duration, method="euler", n_jobs=1
    )
    assert episode.nodes == episode.targets == PAIR
    assert episode.start_time == origin and episode.exact_rates == rates
    assert Q(episode.final_time) == Q(origin) + Q(duration)
    assert episode.exact_epi_before == (TARGET / 2,) * 2
    assert episode.exact_epi_after == renewal._forms(graph)
    flow = episode.flow_result
    assert flow.positive_flow_interval_indices == (0,)
    assert flow.all_positive_flow_intervals_binary64_held_pressure_identified
    assert flow.pressure_refresh_callback_invocations == 0
    row["pre_ra_forms"] = [form.hex() for form in renewal._forms(graph)]
    row["held_rates"] = [str(rate) for rate in rates]
    renewal._context(graph, word + ("AL",), 0)
    renewal._stage(
        execute_neighbor_stage(graph, Resonance(), PAIR, require_exact_operator=True),
        "RA",
    )
    return word + ("AL", "RA"), "refined_return"


@pytest.mark.parametrize(
    "offsets,swap_forms,route,extra_budget",
    [
        ((0, 3), False, True, 1),
        ((3, 0), True, True, 1),
        ((3, 3), False, True, 0),
        ((0, 0), False, True, 1),
        ((0, 3), False, False, 0),
    ],
    ids=("mixed", "mixed-swapped", "fast-fast", "slow-slow", "mixed-masked"),
)
def test_readout_on_fresh_il_refusal(
    offsets, swap_forms, route, extra_budget, record_property
):
    graph, gain = _prepare(offsets, swap_forms)
    records, word, stop = recurrent._run(
        graph,
        gain,
        disable_renewed_exchange=False,
        on_refusal=partial(_on_refusal, route=route, extra_budget=extra_budget),
    )
    assert len(records) == 5
    final = records[-1]
    assert final["decisions"] == ["unrepresentable_clock"] * 2
    assert final["durations"] == [[], []]
    assert final["origin"] == recurrent.FOURTH_END.hex()
    assert final["entry_form_at_il"] == [(TARGET / 2).hex()] * 2
    slow, fast = recurrent.FIFTH_PRESSURES
    post = tuple(slow if i == 0 else fast for i in offsets)
    assert final["local_pressure_at_il"] == [p.hex() for p in post]
    expected_score = MIXED_READING if offsets[0] != offsets[1] else 1.0
    assert final["dispersion_local"] == [expected_score.hex()] * 2
    if route:
        assert final["refined_peer_pressures"] == [[post[1].hex()], [post[0].hex()]]
        if extra_budget:
            assert final["refined_reasons"] == ["selected"] * 2
            assert final["refined_durations"] == [[DURATION.hex()]] * 2
        else:
            assert final["refined_reasons"] == ["unrepresentable_clock"] * 2
            assert final["refined_durations"] == [[], []]
    if extra_budget:
        assert stop == "refined_return" and word[-2:] == ("AL", "RA")
        pre_ra = tuple(
            TARGET if i == 0 else math.nextafter(TARGET, math.inf) for i in offsets
        )
        assert final["pre_ra_forms"] == [v.hex() for v in pre_ra]
        assert graph.graph["_t"] == END and renewal._forms(graph) == (TARGET,) * 2
    else:
        assert stop == ("no_refined_duration" if route else "readout_masked")
        assert word[-1] == "IL" and "pre_ra_forms" not in final
        assert graph.graph["_t"] == recurrent.FOURTH_END
        assert renewal._forms(graph) == (TARGET / 2,) * 2
    renewal._context(graph, word, 0)
    assert word.count("AL") == 4 + extra_budget and word.count("RA") == 5 + extra_budget
    assert len(graph.graph["_oz_propagation_events"]) == 6 and word.count("OZ") == 3
    record_property(
        "fifth_coherence_readout",
        json.dumps(
            dict(
                offsets=offsets,
                swap_forms=swap_forms,
                route=route,
                stop=stop,
                boundaries=records,
                word=word,
                clock=graph.graph["_t"].hex(),
                end_forms=[v.hex() for v in renewal._forms(graph)],
            )
        ),
    )


def test_unrecognized_score_between_the_two_recorded_levels():
    pressures = recurrent.FIFTH_PRESSURES
    stopped = ReceiptRecoveryClock(
        recurrent.FOURTH_PRESSURES, pressures, None, "unrepresentable_clock"
    )
    halfway = math.nextafter(1.0, 0.0)
    assert 1.0 - halfway == halfway - MIXED_READING == 2.0**-53
    with pytest.raises(ValueError, match="one of the two partner pressures"):
        dispersion_refined_pooled_return(
            stopped=stopped,
            returned_pressure=pressures[1],
            dispersion=halfway,
            entry_form=TARGET / 2,
            origin=recurrent.FOURTH_END,
        )
