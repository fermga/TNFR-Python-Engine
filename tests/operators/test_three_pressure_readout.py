"""Independent radius-one observations on the second three-pressure return."""

import json
import math
from fractions import Fraction
from itertools import product

import pytest

from tests.operators import test_bilateral_pooled_return as bilateral
from tests.operators import test_bilateral_second_return as previous
from tests.operators import test_fifth_coherence_readout as fifth
from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_EPI
from tnfr.metrics.common import _dispersion_coherence
from tnfr.operators import (
    Coherence,
    Contraction,
    Coupling,
    Resonance,
    execute_resonance_with_dissonance_decision,
)
from tnfr.operators.network_stage import execute_coupling_stage, execute_neighbor_stage
from tnfr.research.pooled_receipt_clock import (
    bounded_dispersion_pooled_return,
    common_receipt_pooled_return,
    retained_silent_pooled_return,
)
from tnfr.types import require_finite_real_scalar_epi

PAIR = renewal.PAIR
PRESSURES = tuple(sorted(set(previous.SILENT_PRESSURES)))
INITIAL_OFFSETS = (0, 2, 3)
UNIT = Fraction(1, 2**53)
SCORES = (Fraction(1), 1 - UNIT, 1 - 2 * UNIT)
ORIGIN = bilateral.COMMON
TARGET = previous.REFERENCE
ENTRY = TARGET / 2
J = previous.SECOND_DURATION

# Offsets on the duration grid, measured from the unconditional second time J.
PAIR_OFFSETS = {
    (0, 0): (0, 2, 4),
    (0, 1): (0, 2, 4),
    (0, 2): (0, 2),
    (1, 1): (0, 2),
    (1, 2): (-2, 0, 2),
    (2, 2): (-2, 0),
}
ADJACENT = ((0, 1), (1, 2))


def _durations(offsets):
    return tuple(float(Fraction(J) + i * Fraction(math.ulp(J))) for i in offsets)


@pytest.fixture(scope="module")
def baselines():
    clocks = []
    for i, offset in enumerate(INITIAL_OFFSETS):
        pressure = float(
            (bilateral.PRESSURE_UNITS + bilateral.RETURN_OFFSETS[offset])
            * bilateral.UNIT
        )
        first = common_receipt_pooled_return(
            pre_oz_pressure=float(Fraction(3, 8) + offset * bilateral.UNIT),
            incoming_magnitude=bilateral.DONATION,
            gain=(math.pi + 1) / math.pi,
            returned_pressure=pressure,
            entry_form=ENTRY,
            origin=0.0,
        )
        clock = retained_silent_pooled_return(
            memory=first.memory,
            returned_pressure=PRESSURES[i],
            entry_form=ENTRY,
            origin=ORIGIN,
        )
        assert clock.certified_durations == (J,)
        clocks.append(clock)
    return clocks


def _choose(baseline, own, reading, error, entry, origin):
    return bounded_dispersion_pooled_return(
        baseline=baseline,
        returned_pressure=own,
        dispersion=reading,
        absolute_error=error,
        entry_form=entry,
        origin=origin,
    )


def test_all_six_pooled_plateaus():
    # The outer samples bracket all six plateaus by monotonicity in duration.
    for (i, j), offsets in PAIR_OFFSETS.items():
        left, right = PRESSURES[i], PRESSURES[j]
        assert Fraction(_dispersion_coherence((left, right))) == SCORES[j - i]
        pools = []
        admitted = []
        for time in _durations(range(-3, 6)):
            a = ENTRY + time * (left / 2)
            b = ENTRY + time * (right / 2)
            pooled = 0.5 * a + 0.5 * b
            pools.append(pooled)
            if pooled == TARGET and Fraction(ORIGIN + time) == Fraction(
                ORIGIN
            ) + Fraction(time):
                admitted.append(time)
        assert pools[0] < TARGET < pools[-1]
        assert tuple(admitted) == _durations(offsets)


@pytest.mark.parametrize("error", (Fraction(0), UNIT / 4, UNIT / 2))
def test_every_local_reading_cell(baselines, error):
    # Candidate sets change only at inclusive interval edges. One interior
    # report per gap plus all boundary points covers the real report axis.
    boundaries = sorted({s + d for s in SCORES for d in (-error, error)})
    readings = sorted(
        set(boundaries) | {(a + b) / 2 for a, b in zip(boundaries, boundaries[1:])}
    )
    for i, j in product(range(3), repeat=2):
        score = SCORES[abs(i - j)]
        reports = [r for r in readings if abs(r - score) <= error]
        edge = tuple(sorted((i, j)))
        if error == UNIT / 2:
            component = tuple(PAIR_OFFSETS)
        elif edge in ADJACENT:
            component = ADJACENT
        else:
            component = (edge,)
        expected_common = set.intersection(*(set(PAIR_OFFSETS[e]) for e in component))
        for reading in reports:
            result = _choose(baselines[i], PRESSURES[i], reading, error, ENTRY, ORIGIN)
            assert result.possible_peers == tuple(
                p
                for k, p in enumerate(PRESSURES)
                if abs(reading - SCORES[abs(i - k)]) <= error
            )
            assert result.compatible_pairs == tuple(
                (PRESSURES[a], PRESSURES[b]) for a, b in component
            )
            assert result.certified_durations == _durations(sorted(expected_common))
            assert result.duration == min(result.certified_durations)


def test_channel_rejects_negative_radius_and_unreachable_reading(baselines):
    with pytest.raises(ValueError):
        _choose(baselines[1], PRESSURES[1], 1, -UNIT, ENTRY, ORIGIN)
    # The middle site sees either the equal or adjacent score exactly.
    with pytest.raises(ValueError):
        _choose(baselines[1], PRESSURES[1], SCORES[2], 0, ENTRY, ORIGIN)


def test_adjacent_scores_have_no_binary64_midpoint():
    for high, low in zip(SCORES, SCORES[1:]):
        assert high - low == UNIT
        assert Fraction(math.nextafter(float(high), 0.0)) == low
        midpoint = (low + high) / 2
        assert high - midpoint == midpoint - low == UNIT / 2
        assert Fraction(float(midpoint)) in (low, high)


def _vote_and_suffix(graph):
    # Each real RA opens its vote; the same terminal RA starts the second word.
    handoff = execute_resonance_with_dissonance_decision(graph, PAIR, request_below=0.4)
    renewal._stage(handoff.resonance, "RA")
    if handoff.decision.stage_result is not None:
        renewal._stage(handoff.decision.stage_result, "OZ")
    renewal._pointwise(graph, Contraction())
    renewal._stage(
        execute_coupling_stage(graph, Coupling(), PAIR, preserve_relations=True), "UM"
    )
    cursor = len(graph.graph["IL_coherence_tracking"])
    renewal._pointwise(graph, Coherence(), phase_locking_coefficient=0.25)
    events = graph.graph["IL_coherence_tracking"][cursor:]
    assert [(e["node"], e["scope"], e["radius"]) for e in events] == [
        (node, "stage", 1) for node in PAIR
    ]
    return handoff.decision, tuple(e["C_dispersion_local_after"] for e in events)


@pytest.mark.parametrize(
    "classes,error,shifts",
    [
        ((2, 2), Fraction(0), (0, 0)),
        ((2, 2), UNIT / 2, (0, -UNIT / 2)),
        ((0, 1), Fraction(0), (0, 0)),
        ((2, 1), Fraction(0), (0, 0)),
    ],
    ids=("fast-fast-exact", "fast-fast-bounded", "slow-middle", "fast-middle"),
)
def test_second_emission_from_two_local_observations(
    classes, error, shifts, record_property
):
    offsets = tuple(INITIAL_OFFSETS[i] for i in classes)
    graph, gain = fifth._prepare(offsets, swap_forms=False)
    first_vote, _ = _vote_and_suffix(graph)
    assert first_vote.requests == (True, True)
    renewal._context(graph, bilateral.PREFIX, 0)
    first = tuple(
        common_receipt_pooled_return(
            **bilateral._local_inputs(graph.nodes[node], gain, graph.graph["_t"])
        )
        for node in PAIR
    )
    first_duration = previous._agreed_duration(first)
    assert first_duration is not None
    previous._held_emission(graph, first_duration, bilateral.PREFIX)
    second_vote, scores = _vote_and_suffix(graph)
    assert second_vote.requests == (False, False)
    renewal._context(graph, previous.SILENT_PREFIX, 0)
    origin = graph.graph["_t"]
    checkpoint = renewal._checkpoint(graph)
    readings = tuple(Fraction(s) + d for s, d in zip(scores, shifts, strict=True))
    choices = []
    for node, prior, reading in zip(PAIR, first, readings, strict=True):
        member = graph.nodes[node]
        baseline = previous._silent_read(member, origin, prior.memory)
        own = get_attr(member, ALIAS_DNFR, strict=True)
        entry = get_attr(member, ALIAS_EPI, strict=True, conv=lambda x: x)
        choices.append(
            _choose(
                baseline,
                own,
                reading,
                error,
                require_finite_real_scalar_epi(entry),
                origin,
            )
        )
    assert renewal._checkpoint(graph) == checkpoint
    duration = previous._agreed_duration(choices)
    assert duration is not None
    second = previous._held_emission(graph, duration, previous.SILENT_PREFIX)
    renewal._stage(
        execute_neighbor_stage(graph, Resonance(), PAIR, require_exact_operator=True),
        "RA",
    )
    renewal._context(graph, previous.SILENT_PREFIX + ("AL", "RA"), 0)
    expected = _durations((-2,))[0] if classes == (2, 2) and error == 0 else J
    assert first_duration == ORIGIN and duration == expected
    assert (
        tuple(Fraction(s) for s in scores)
        == (SCORES[abs(classes[0] - classes[1])],) * 2
    )
    assert second.exact_rates == tuple(Fraction(PRESSURES[i]) / 2 for i in classes)
    assert second.final_time == ORIGIN + expected == graph.graph["_t"]
    assert renewal._forms(graph) == (TARGET,) * 2
    record_property(
        "three_pressure_return",
        json.dumps(
            {
                "classes": classes,
                "own_pressures": [PRESSURES[i].hex() for i in classes],
                "scores": [s.hex() for s in scores],
                "reports": [str(reading) for reading in readings],
                "absolute_error": str(error),
                "direct_peers": [
                    [p.hex() for p in result.possible_peers] for result in choices
                ],
                "certified": [
                    [t.hex() for t in result.certified_durations] for result in choices
                ],
                "chosen": [result.duration.hex() for result in choices],
                "origin": origin.hex(),
                "end": second.final_time.hex(),
                "forms": [x.hex() for x in renewal._forms(graph)],
            }
        ),
    )
