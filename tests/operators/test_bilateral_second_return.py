"""One silent continuation from the terminal Resonance of a joint return."""

import json
import math
from fractions import Fraction as Q

import pytest

from tests.operators import test_bilateral_pooled_return as bilateral
from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_EPI, ALIAS_VF
from tnfr.operators import (
    Coherence,
    Contraction,
    Coupling,
    Resonance,
    execute_resonance_with_dissonance_decision,
)
from tnfr.operators.emission_episode import execute_emission_episode
from tnfr.operators.network_stage import execute_coupling_stage, execute_neighbor_stage
from tnfr.research.pooled_receipt_clock import (
    common_receipt_pooled_return,
    retained_silent_pooled_return,
)
from tnfr.types import require_finite_real_scalar_epi

PAIR = renewal.PAIR
REFERENCE = 5 / 16
FIRST_WORD = bilateral.PREFIX + ("AL", "RA")
SILENT_PREFIX = FIRST_WORD + ("NUL", "UM", "IL")
SECOND_DURATION = float.fromhex("0x1.cf776fc770342p-1")
SECOND_END = float.fromhex("0x1.958881ce822dap+0")
SILENT_PRESSURES = tuple(
    float.fromhex(value)
    for value in (
        "0x1.618286e512098p-2",
        "0x1.618286e512098p-2",
        "0x1.618286e512099p-2",
        "0x1.618286e51209ap-2",
    )
)


def _held_emission(graph, duration, word):
    start = graph.graph["_t"]
    rates = tuple(Q(p) / 2 for p in renewal._values(graph, ALIAS_DNFR))
    assert renewal._values(graph, ALIAS_VF) == (0.5, 0.5)
    episode = execute_emission_episode(
        graph, PAIR, duration=duration, method="euler", n_jobs=1
    )
    assert episode.nodes == episode.targets == PAIR
    assert episode.exact_rates == rates
    assert episode.start_time == start
    assert Q(episode.final_time) == Q(start) + Q(duration)
    assert episode.exact_epi_before == (REFERENCE / 2,) * 2
    assert episode.exact_epi_after == renewal._forms(graph) == (REFERENCE,) * 2
    flow = episode.flow_result
    assert flow.positive_flow_interval_indices == (0,)
    assert flow.all_positive_flow_intervals_binary64_held_pressure_identified
    assert flow.pressure_refresh_callback_invocations == 0
    renewal._context(graph, word + ("AL",), 0)
    return episode


def _silent_read(member, origin, memory):
    entry = get_attr(member, ALIAS_EPI, strict=True, conv=lambda stored: stored)
    return retained_silent_pooled_return(
        memory=memory,
        returned_pressure=get_attr(member, ALIAS_DNFR, strict=True),
        entry_form=require_finite_real_scalar_epi(entry),
        origin=origin,
    )


def _agreed_duration(clocks):
    left, right = clocks
    return left.duration if left.duration == right.duration else None


def _run_from_coherence(graph, gain, *, continue_on_silent_ra):
    """Consume two real operator completions in this one bounded invocation."""
    renewal._pointwise(graph, Coherence(), phase_locking_coefficient=0.25)
    renewal._context(graph, bilateral.PREFIX, 0)
    first = tuple(
        common_receipt_pooled_return(
            **bilateral._local_inputs(graph.nodes[node], gain, graph.graph["_t"])
        )
        for node in PAIR
    )
    duration = _agreed_duration(first)
    if duration is None:
        return first, None, (), None
    first_episode = _held_emission(graph, duration, bilateral.PREFIX)

    # This is the terminal RA of the first episode. Its commit opens exactly
    # one local request on each member before the continuation can run.
    handoff = execute_resonance_with_dissonance_decision(graph, PAIR, request_below=0.4)
    renewal._stage(handoff.resonance, "RA")
    decision = handoff.decision
    if (
        not continue_on_silent_ra
        or decision.stage_result is not None
        or any(decision.requests)
    ):
        return first, decision, (), None
    renewal._context(graph, FIRST_WORD, 0)
    assert renewal._forms(graph) == (REFERENCE,) * 2
    assert graph.graph["_t"] == first_episode.final_time

    # One new occurrence law at this actual silent RA supplies the suffix.
    # The pair of pressure readings in the decision report is never passed to
    # either local timing calculation. The second RA has no attached reaction.
    renewal._pointwise(graph, Contraction())
    renewal._stage(
        execute_coupling_stage(graph, Coupling(), PAIR, preserve_relations=True), "UM"
    )
    renewal._pointwise(graph, Coherence(), phase_locking_coefficient=0.25)
    renewal._context(graph, SILENT_PREFIX, 0)
    before = renewal._checkpoint(graph)
    second = tuple(
        _silent_read(graph.nodes[node], graph.graph["_t"], clock.memory)
        for node, clock in zip(PAIR, first, strict=True)
    )
    assert renewal._checkpoint(graph) == before
    duration = _agreed_duration(second)
    if duration is None:
        return first, decision, second, None
    episode = _held_emission(graph, duration, SILENT_PREFIX)
    renewal._stage(
        execute_neighbor_stage(graph, Resonance(), PAIR, require_exact_operator=True),
        "RA",
    )
    return first, decision, second, episode


@pytest.mark.parametrize(
    "offsets,enabled",
    [((0, 3), True), ((3, 0), True), ((0, 3), False)],
    ids=("enabled", "enabled-swapped", "disabled"),
)
def test_second_return_on_silent_resonance(offsets, enabled, record_property):
    graph, gain = bilateral._prepare(REFERENCE, offsets)
    first, decision, second, episode = _run_from_coherence(
        graph, gain, continue_on_silent_ra=enabled
    )
    assert all(
        clock.duration == bilateral.COMMON and clock.memory is not None
        for clock in first
    )
    assert decision is not None and decision.targets == PAIR
    assert decision.requests == (False, False) and decision.stage_result is None
    assert len(graph.graph["_oz_propagation_events"]) == 2
    for i, node in enumerate(PAIR):
        (receipt,) = graph.nodes[node]["_oz_propagation"]
        assert receipt["from_node"] == PAIR[1 - i]
        assert receipt["magnitude"] == bilateral.DONATION
    assert decision.pressures == tuple(
        (bilateral.PRESSURE_UNITS + bilateral.RETURN_OFFSETS[i]) * bilateral.UNIT
        for i in offsets
    )
    assert (episode is not None) == enabled
    if enabled:
        assert all(clock.certified_durations == (SECOND_DURATION,) for clock in second)
        assert episode.final_time == SECOND_END
        assert episode.exact_rates == tuple(Q(SILENT_PRESSURES[i]) / 2 for i in offsets)
        assert all(
            clock.peer_returned_pressures == SILENT_PRESSURES for clock in second
        )
    else:
        assert second == ()
    word = SILENT_PREFIX + ("AL", "RA") if enabled else FIRST_WORD
    renewal._context(graph, word, 0)
    assert all(
        graph.nodes[node]["_structural_lineage"]["activation_count"] == word.count("AL")
        for node in PAIR
    )
    assert graph.graph["_t"] == (SECOND_END if enabled else bilateral.COMMON)
    assert renewal._forms(graph) == (REFERENCE,) * 2
    record_property(
        "second_return",
        json.dumps(
            {
                "offsets": offsets,
                "continue_on_silent_ra": enabled,
                "first_durations": [row.duration.hex() for row in first],
                "terminal_ra_requests": decision.requests,
                "terminal_ra_pressures": [p.hex() for p in decision.pressures],
                "second_durations": [row.duration.hex() for row in second],
                "second_held_rates": (
                    [str(r) for r in episode.exact_rates] if enabled else []
                ),
                "oz_contributions": len(graph.graph["_oz_propagation_events"]),
                "word": word,
                "end_time": graph.graph["_t"].hex(),
                "end_forms": [str(Q(x)) for x in renewal._forms(graph)],
            }
        ),
    )


@pytest.mark.parametrize("stale", ["returned_pressure", "origin"])
def test_memory_rejects_first_round_reading_at_second_cut(stale):
    first_pressure = float(bilateral.PRESSURE_UNITS * bilateral.UNIT)
    first = common_receipt_pooled_return(
        pre_oz_pressure=3 / 8,
        incoming_magnitude=bilateral.DONATION,
        gain=(math.pi + 1) / math.pi,
        returned_pressure=first_pressure,
        entry_form=REFERENCE / 2,
        origin=0.0,
    )
    assert first.duration == bilateral.COMMON and first.memory is not None
    readings = dict(
        returned_pressure=SILENT_PRESSURES[0],
        entry_form=REFERENCE / 2,
        origin=first.duration,
    )
    readings[stale] = first_pressure if stale == "returned_pressure" else 0.0
    with pytest.raises(ValueError):
        retained_silent_pooled_return(memory=first.memory, **readings)
