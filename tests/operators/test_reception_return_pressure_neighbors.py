"""Exact recovery admission at B's two nearest prepared pressures."""

import json
import math
from fractions import Fraction

import pytest

from tests.operators import test_changed_resonance_reception as changed
from tests.operators import test_native_reception_crossing as crossing
from tests.operators import test_reception_return_timing as timing
from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_VF


@pytest.mark.parametrize(
    ("direction", "pressure_offset", "receiver_reference", "expected_delay"),
    [
        pytest.param(
            -math.inf,
            -Fraction(1, 2**57),
            Fraction(7, 16),
            Fraction(507 * 2**43, 2**53 - 1),
            id="immediate-predecessor",
        ),
        pytest.param(
            math.inf,
            Fraction(1, 2**56),
            Fraction(7, 16) + Fraction(1, 2**54),
            Fraction(507 * 2**42 + 2, 2**52 + 1),
            id="immediate-successor",
        ),
    ],
)
def test_neighbor_pressure_reaches_first_reception(
    record_property, direction, pressure_offset, receiver_reference, expected_delay
):
    a, b = crossing.PAIR
    pressure = math.nextafter(1 / 16, direction)
    exact_pressure = Fraction(1, 16) + pressure_offset
    assert Fraction(pressure) == exact_pressure
    graph = timing._pair(b_pressure=pressure)
    result = changed._return(graph, True)

    first = result.first
    read = timing._received(first)
    source = first.window.source_result
    episode, batch = source.episode_result, source.native_batch
    held = (Fraction(389, 2048), receiver_reference)
    donor = Fraction(1285, 4096)
    receiver_after = Fraction(3077, 8192)
    assert (episode.start_time, episode.final_time) == (0, 1)
    assert episode.exact_epi_before == (Fraction(3, 16),) * 2
    assert episode.exact_rates == (Fraction(5, 2048), 4 * exact_pressure)
    assert episode.flow_result.pressure_refresh_callback_invocations == 0
    assert episode.exact_epi_after == batch.initial.exact_epi == held
    assert not first.window.executed
    ra, il = batch.dispatches
    for row, event, node, glyph in zip(
        source.native_decisions, (ra, il), (a, b), ("RA", "IL"), strict=True
    ):
        assert row.node == event.node == node and event.returned
        assert row.selector_evaluated and row.lag_reason is None
        assert row.status == "applied" and row.grammar_decision.allowed
        assert row.requested_glyph == row.applied_glyph == event.glyph == glyph
    assert ra.before.exact_epi == held
    assert ra.after.exact_epi == il.before.exact_epi == (donor, receiver_reference)
    assert il.after.exact_epi == batch.final.exact_epi == (donor, receiver_reference)
    assert read.neighbor_epi_values == (donor,)
    assert (read.target_epi_before, read.target_epi_after) == (
        receiver_reference,
        receiver_after,
    )
    assert read.target_epi_after < read.target_epi_before

    capacities = renewal._values(graph, ALIAS_VF)
    pressures = renewal._values(graph, ALIAS_DNFR)
    assert capacities == (5 / 4, 4) and pressures == (1 / 256, exact_pressure / 2)
    rate = Fraction(capacities[1] * pressures[1])
    assert rate == 2 * exact_pressure
    deficit = Fraction(read.target_epi_before) - Fraction(read.target_epi_after)
    delay = deficit / rate
    assert delay == expected_delay
    end = 1 + delay
    assert delay.denominator % 2 == 1 and delay.denominator > 1
    assert Fraction(float(delay)) != delay and Fraction(float(end)) != end
    assert result.reason == "unrepresentable_time"
    assert result.receiver == b and result.reference_epi == receiver_reference
    assert result.duration is None and result.continuation is None
    assert graph.graph["_t"] == 1 and renewal._forms(graph) == (donor, receiver_after)
    assert crossing._state(graph, a).history == ("IL", "AL", "RA")
    assert crossing._state(graph, b).history == ("IL", "AL", "IL", "EN")
    for key in ("since_AL", "since_EN"):
        assert graph.graph["history"][key] == {a: 1, b: 1}
    record_property(
        "pressure_neighbor",
        json.dumps(
            {
                "prepared_pressure": pressure.hex(),
                "first_en_before": str(Fraction(read.target_epi_before)),
                "first_en_after": str(Fraction(read.target_epi_after)),
                "recovery_rate": str(rate),
                "required_delay": str(delay),
                "required_end": str(end),
                "reason": result.reason,
                "last_clock": graph.graph["_t"],
            }
        ),
    )
