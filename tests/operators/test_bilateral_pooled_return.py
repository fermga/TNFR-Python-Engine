"""Compare independent recovery choices at the same reciprocal post-IL cut."""

import json
import math
from fractions import Fraction as Q

import pytest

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
from tnfr.operators.factor_contracts import resolve_runtime_operator_factors
from tnfr.operators.network_stage import execute_coupling_stage, execute_neighbor_stage
from tnfr.research.pooled_receipt_clock import (
    common_receipt_pooled_return,
    earliest_stored_pooled_return,
)
from tnfr.types import Glyph, require_finite_real_scalar_epi

PAIR = renewal.PAIR
PREFIX = ("IL", "RA", "OZ", "NUL", "UM", "IL")
UNIT = Q(1, 2**54)
PRESSURE_UNITS = 8292015221604555
RETURN_OFFSETS = (0, 0, 1, 3)
DONATION = float.fromhex("0x1.e8ec8a4aeacc8p-4")
LOW = float.fromhex("0x1.c3e1402f40993p-1")
HIGH = math.nextafter(LOW, math.inf)
COMMON = float.fromhex("0x1.5b9993d594272p-1")
EARLIER = math.nextafter(COMMON, 0)
LATER = math.nextafter(COMMON, math.inf)
LOCAL_TIMES = {
    13 / 32: ((HIGH,), (HIGH,), (LOW, HIGH), (LOW,)),
    5
    / 16: (
        (COMMON, LATER),
        (COMMON, LATER),
        (EARLIER, COMMON, LATER),
        (math.nextafter(EARLIER, 0), EARLIER, COMMON),
    ),
}


def _prepare(reference, offsets):
    # Preserve each member's complete initial state when transposing its label.
    forms = (reference - 1 / 512, reference + 1 / 512)
    if offsets[0] > offsets[1]:
        forms = forms[::-1]
    pressures = tuple(float(Q(3, 8) + j * UNIT) for j in offsets)
    graph = renewal._prepare(forms, pressures, 0.5)
    factors = graph.graph["GLYPH_FACTORS"]
    del factors["OZ_dnfr_factor"]
    gain = resolve_runtime_operator_factors(factors, Glyph.OZ, graph.graph)[
        "OZ_dnfr_factor"
    ]
    assert gain == (math.pi + 1) / math.pi
    assert all(not graph.nodes[n].get("_oz_propagation") for n in PAIR)
    handoff = execute_resonance_with_dissonance_decision(graph, PAIR, request_below=0.4)
    renewal._stage(handoff.resonance, "RA")
    assert handoff.decision.requests == (True, True)
    renewal._stage(handoff.decision.stage_result, "OZ")
    renewal._context(graph, PREFIX[:3], 1)
    assert renewal._forms(graph) == (reference,) * 2
    for index, node in enumerate(PAIR):
        (receipt,) = graph.nodes[node]["_oz_propagation"]
        assert receipt == {
            "from_node": PAIR[1 - index],
            "magnitude": DONATION,
            "phase_weight": 1.0,
            "coupling_weight": 1.0,
        }
        assert graph.nodes[node]["_oz_precondition_context"]["dnfr"] == pressures[index]

    renewal._pointwise(graph, Contraction())
    renewal._stage(
        execute_coupling_stage(graph, Coupling(), PAIR, preserve_relations=True), "UM"
    )
    renewal._context(graph, PREFIX[:-1], 1)
    assert renewal._forms(graph) == (reference / 2,) * 2
    assert renewal._values(graph, ALIAS_VF) == (0.5,) * 2
    return graph, gain


def _local_inputs(member, gain, origin):
    # The peer's state and the earlier dispatcher's joint return are inaccessible here.
    (receipt,) = member["_oz_propagation"]
    entry = get_attr(member, ALIAS_EPI, strict=True, conv=lambda stored: stored)
    return dict(
        pre_oz_pressure=member["_oz_precondition_context"]["dnfr"],
        incoming_magnitude=receipt["magnitude"],
        gain=gain,
        returned_pressure=get_attr(member, ALIAS_DNFR, strict=True),
        entry_form=require_finite_real_scalar_epi(entry),
        origin=origin,
    )


def _emit_then_resonate(graph, duration):
    episode = execute_emission_episode(
        graph, PAIR, duration=duration, method="euler", n_jobs=1
    )
    assert episode.exact_epi_after == renewal._forms(graph)
    renewal._context(graph, PREFIX + ("AL",), 0)
    renewal._stage(
        execute_neighbor_stage(graph, Resonance(), PAIR, require_exact_operator=True),
        "RA",
    )
    renewal._context(graph, PREFIX + ("AL", "RA"), 0)
    return episode


def _finish_coherence(graph, gain, *, armed):
    """Run one final IL, then its optional one-use synchronous reaction."""
    renewal._pointwise(graph, Coherence(), phase_locking_coefficient=0.25)
    renewal._context(graph, PREFIX, 0)
    boundary = renewal._checkpoint(graph)
    inputs = tuple(_local_inputs(graph.nodes[n], gain, graph.graph["_t"]) for n in PAIR)
    proposals = tuple(common_receipt_pooled_return(**own) for own in inputs)
    # Agreement follows from the shared receipt class. Surface a violation
    # before dispatch; this check neither elects one member nor negotiates.
    (duration,) = {proposal.duration for proposal in proposals}
    assert renewal._checkpoint(graph) == boundary
    episode = (
        _emit_then_resonate(graph, duration) if armed and duration is not None else None
    )
    return inputs, proposals, boundary, episode


@pytest.mark.parametrize(
    "reference,offsets,comparison,expected_overlap,armed",
    [
        (13 / 32, (2, 3), "equal_first", (LOW,), True),
        (13 / 32, (3, 2), "equal_first", (LOW,), True),
        (13 / 32, (0, 2), "later_overlap", (HIGH,), True),
        (13 / 32, (2, 0), "later_overlap", (HIGH,), True),
        (13 / 32, (0, 3), "disjoint", (), True),
        (13 / 32, (3, 0), "disjoint", (), True),
        (5 / 16, (0, 3), "later_overlap", (COMMON,), True),
        (5 / 16, (3, 0), "later_overlap", (COMMON,), True),
        (5 / 16, (0, 3), "later_overlap", (COMMON,), False),
    ],
    ids=(
        "equal",
        "equal-swapped",
        "overlap",
        "overlap-swapped",
        "disjoint",
        "disjoint-swapped",
        "class-common",
        "class-common-swapped",
        "class-unarmed",
    ),
)
def test_independent_receivers_at_one_cut(
    reference, offsets, comparison, expected_overlap, armed, record_property
):
    graph, gain = _prepare(reference, offsets)
    origin = graph.graph["_t"]
    assert origin == 0.0
    inputs, class_clocks, before, episode = _finish_coherence(graph, gain, armed=armed)
    clocks = tuple(earliest_stored_pooled_return(**own) for own in inputs)
    for j, clock in zip(offsets, clocks, strict=True):
        assert clock.reason == "selected"
        assert clock.donor_pressures == tuple(Q(3, 8) + s * UNIT for s in range(4))
        assert clock.certified_durations == LOCAL_TIMES[reference][j]
        assert clock.duration == LOCAL_TIMES[reference][j][0]
    for clock in class_clocks:
        if reference == 5 / 16:
            assert clock.reason == "selected" and clock.certified_durations == (COMMON,)
            assert clock.duration == COMMON
        else:
            assert (
                clock.reason == "no_unanimous_return"
                and clock.certified_durations == ()
            )
            assert clock.duration is None
    first_agreement = clocks[0].duration == clocks[1].duration
    assert first_agreement == (comparison == "equal_first")
    overlap = tuple(
        sorted(set(clocks[0].certified_durations) & set(clocks[1].certified_durations))
    )
    assert overlap == expected_overlap
    reacted = reference == 5 / 16 and armed
    assert (episode is not None) == reacted
    if not reacted:
        assert renewal._checkpoint(graph) == before
    response = {
        "reference": str(Q(reference)),
        "offsets": offsets,
        "armed": armed,
        "reacted_on_il": reacted,
        "local_times": [[t.hex() for t in item.certified_durations] for item in clocks],
        "local_first": [item.duration.hex() for item in clocks],
        "comparison": comparison,
        "external_intersection": [t.hex() for t in overlap],
        "class_choices": [
            item.duration.hex() if item.duration is not None else None
            for item in class_clocks
        ],
    }
    response["duration_source"] = "common_receipt_policy" if reacted else None
    if reference == 13 / 32 and overlap:
        # Comparison control granted only after the class policy abstained.
        episode = _emit_then_resonate(graph, overlap[0])
        response["duration_source"] = "external_intersection"
    if episode is not None:
        returned = tuple((PRESSURE_UNITS + RETURN_OFFSETS[j]) * UNIT for j in offsets)
        assert episode.nodes == episode.targets == PAIR
        assert episode.exact_rates == tuple(p / 2 for p in returned)
        assert episode.exact_epi_before == (reference / 2,) * 2
        assert episode.exact_epi_after == (reference,) * 2
        assert episode.start_time == origin and episode.final_time == overlap[0]
        assert (
            episode.flow_result.all_positive_flow_intervals_binary64_held_pressure_identified
        )
        assert episode.flow_result.pressure_refresh_callback_invocations == 0
        renewal._context(graph, PREFIX + ("AL", "RA"), 0)
        assert renewal._forms(graph) == (reference,) * 2
        assert graph.graph["_t"] == episode.final_time
    else:
        renewal._context(graph, PREFIX, 0)
        assert renewal._checkpoint(graph) == before
    response["final_clock"] = graph.graph["_t"].hex()
    response["final_forms"] = [str(Q(x)) for x in renewal._forms(graph)]
    record_property("bilateral_return", json.dumps(response))


def test_certified_set_retains_holes_in_absolute_clock_admission():
    inputs = {
        "pre_oz_pressure": float(Q(3, 8) + 2 * UNIT),
        "incoming_magnitude": DONATION,
        "gain": (math.pi + 1) / math.pi,
        "returned_pressure": float((PRESSURE_UNITS + 1) * UNIT),
        "entry_form": 23 / 128,
    }
    first = float.fromhex("0x1.8fbd6a026a602p-1")
    middle = math.nextafter(first, math.inf)
    last = math.nextafter(middle, math.inf)
    all_times = earliest_stored_pooled_return(**inputs, origin=0.0)
    assert all_times.certified_durations == (first, middle, last)
    assert Q(1 + first) == 1 + Q(first)
    assert Q(1 + middle) != 1 + Q(middle)
    assert Q(1 + last) == 1 + Q(last)
    filtered = earliest_stored_pooled_return(**inputs, origin=1.0)
    assert filtered.duration == first and filtered.certified_durations == (first, last)


@pytest.mark.parametrize(
    "own,donor,expected_error",
    [
        (3 / 8, 0.35, "equal OZ magnitudes"),
        # The receipt of the member just below the cut is also compatible
        # with 0.4 itself, which would abstain on a diagonal pair.
        (0.4 - 2**-53, 0.4 - 2**-53, "every common-receipt pressure"),
    ],
)
def test_shared_rule_requires_reciprocal_information(own, donor, expected_error):
    gain = (math.pi + 1) / math.pi
    magnitude = gain * donor - donor
    settled = math.fsum((gain * own, magnitude))
    with pytest.raises(ValueError, match=expected_error):
        common_receipt_pooled_return(
            pre_oz_pressure=own,
            incoming_magnitude=magnitude,
            gain=gain,
            returned_pressure=settled * 2 * 0.75 * 0.5,
            entry_form=5 / 32,
            origin=0.0,
        )
