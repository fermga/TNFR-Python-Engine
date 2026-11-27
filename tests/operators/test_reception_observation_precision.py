"""Local event identification across adjacent represented peer capacities."""

import json
import math
from fractions import Fraction

from tests.operators import test_local_reception_identification as identification
from tests.operators import test_native_reception_crossing as crossing


def test_adjacent_peer_capacities_hide_a_receipt(record_property):
    a, b = crossing.PAIR
    capacity, pressure = 19 / 16, 1 / 256
    peer_pressure = 1 / 32
    shared_form = 3 / 8 + capacity * pressure
    boundary = Fraction(2 * capacity) / Fraction(5, 16)
    low = float(boundary)
    high = math.nextafter(low, math.inf)
    assert Fraction(low) < boundary < Fraction(high)
    observations, audit = [], []
    for peer_capacity, received in ((low, True), (high, False)):
        graph = identification._prepare(
            a_capacity=capacity,
            b_capacity=peer_capacity,
            a_pressure=pressure,
            b_pressure=peer_pressure,
            a_form=3 / 8,
            b_form=shared_form - peer_capacity * peer_pressure,
            a_since_en=2,
        )
        first, local_ra = identification._step(graph, 1)
        source = first.window.source_result
        assert source.episode_result.exact_epi_after == (shared_form, shared_form)
        assert tuple(row.applied_glyph for row in source.native_decisions) == (
            "RA",
            "IL",
        )
        ra, peer_il = source.native_batch.dispatches
        assert (ra.node, peer_il.node) == (a, b) and ra.returned and peer_il.returned
        assert ra.before.exact_epi == ra.after.exact_epi == (shared_form, shared_form)
        assert first.before.selected_sources == ()
        assert first.after.selected_sources == ((a,) if received else ())
        assert first.after.candidate_capacities == (2 * capacity,)
        assert first.after.target_capacity == peer_capacity
        capacity_ratios = (capacity / peer_capacity, (2 * capacity) / peer_capacity)
        assert capacity_ratios == (5 / 32, 5 / 16)
        margin = Fraction(2 * capacity) - Fraction(5, 16) * Fraction(peer_capacity)
        assert (margin >= 0) == received
        if received:
            assert first.reason == "newly_compatible" and first.reception.executed
            (read,) = first.reception.stage_result.reception_observations
            assert (read.node, read.source_nodes, read.neighbor_epi_values) == (
                b,
                (a,),
                (shared_form,),
            )
            assert read.target_epi_before == read.target_epi_after == shared_form
        else:
            assert first.reason == "not_compatible" and first.reception is None
        history = crossing._state(graph, b).history
        assert history == ("IL", "AL", "IL") + (("EN",) if received else ())

        second, local_en = identification._step(graph, 1 / 4)
        source = second.window.source_result
        assert second.reason == "no_resonance" and second.reception is None
        reader, peer = source.native_decisions
        assert (reader.node, reader.requested_glyph, reader.applied_glyph) == (
            a,
            "EN",
            "EN",
        )
        assert reader.lag_reason == "en_lag" and reader.since_en == 4
        assert not reader.selector_evaluated and peer.applied_glyph == "IL"
        event, _ = source.native_batch.dispatches
        assert event.node == a and event.returned
        own = shared_form + capacity * 2 * pressure / 4
        neighbor = shared_form + peer_capacity * (peer_pressure / 2) / 4
        assert event.before.exact_epi == (own, neighbor)
        assert event.after.exact_epi == ((own + neighbor) / 2, neighbor)
        assert event.after.exact_epi[0] != own
        assert crossing._state(graph, a).history == ("IL", "AL", "RA", "AL", "EN")
        assert graph.graph["_t"] == 5 / 4

        # With one incident edge and A visited first, the captured value of B
        # just before each dispatch is the actual neighbor form in the blend.
        observations.append(
            {
                "local_windows": (local_ra, local_en),
                "incoming_form_at_ra": float(ra.before.exact_epi[1]),
                "incoming_form_at_en": float(event.before.exact_epi[1]),
            }
        )
        audit.append(
            {
                "peer_capacity_hex": peer_capacity.hex(),
                "rounded_capacity_ratios": capacity_ratios,
                "margin": str(margin),
                "occurrence": first.reason,
                "peer_history_at_first_boundary": history,
            }
        )
    assert observations[0] == observations[1]
    record_property(
        "capacity_boundary",
        json.dumps({"common_record_of_A": observations[0], "audit": audit}),
    )
