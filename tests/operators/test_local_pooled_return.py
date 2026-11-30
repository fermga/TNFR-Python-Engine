"""A receiver selects a stored-form return from its own fresh OZ evidence."""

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
from tnfr.research.pooled_receipt_clock import earliest_stored_pooled_return
from tnfr.types import Glyph, require_finite_real_scalar_epi

PAIR = renewal.PAIR
PREFIX = ("IL", "RA", "OZ", "NUL", "UM", "IL")
ULP = Q(1, 2**54)
UNITS = 8292015221604555
DONATION = float.fromhex("0x1.e8ec8a4aeacc8p-4")
COMMON = float.fromhex("0x1.a11eb166b1c89p-1")
LOW = float.fromhex("0x1.04b32ee02f1d5p+0")
HIGH = math.nextafter(LOW, math.inf)


def _prepare(reference, donor_offset):
    forms = (reference - 1 / 256, reference + 1 / 256)
    pressures = (3 / 8, float(Q(3, 8) + donor_offset * ULP))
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
    for index, node in enumerate(PAIR):
        source = 1 - index
        (arrival,) = graph.nodes[node]["_oz_propagation"]
        assert arrival == {
            "from_node": PAIR[source],
            "magnitude": gain * pressures[source] - pressures[source],
            "phase_weight": 1.0,
            "coupling_weight": 1.0,
        }
    assert renewal._forms(graph) == (reference,) * 2
    renewal._pointwise(graph, Contraction())
    renewal._stage(
        execute_coupling_stage(graph, Coupling(), PAIR, preserve_relations=True), "UM"
    )
    renewal._pointwise(graph, Coherence(), phase_locking_coefficient=0.25)
    renewal._context(graph, PREFIX, 0)
    assert renewal._forms(graph) == (reference / 2,) * 2
    assert renewal._values(graph, ALIAS_VF) == (0.5,) * 2
    return graph, gain


@pytest.mark.parametrize(
    "reference,donor_offset,mode,al_offsets,ra_offset",
    [
        (3 / 8, 0, "selected", (0, 0), 0),
        (3 / 8, 2, "selected", (0, 0), 0),
        (3 / 8, 3, "selected", (0, 1), 0),
        (3 / 8, 0, "predecessor", (-1, -1), -1),
        (3 / 8, 3, "predecessor", (-1, 0), 0),
        (15 / 32, 0, "peer_specific", (0, 0), 0),
        (15 / 32, 3, "peer_specific", (-1, 0), 0),
    ],
    ids=(
        "common-0",
        "common-2",
        "common-3",
        "previous-0",
        "previous-3",
        "own-0",
        "own-3",
    ),
)
def test_first_local_stored_return(
    reference, donor_offset, mode, al_offsets, ra_offset, record_property
):
    graph, gain = _prepare(reference, donor_offset)
    node = graph.nodes["A"]
    context = node["_oz_precondition_context"]
    (arrival,) = node["_oz_propagation"]
    assert context["dnfr"] == 3 / 8 and context["epi"] == reference
    assert arrival["magnitude"] == DONATION and graph.graph["_t"] == 0.0
    entry = require_finite_real_scalar_epi(
        get_attr(node, ALIAS_EPI, strict=True, conv=lambda stored: stored)
    )
    before = renewal._checkpoint(graph)
    result = earliest_stored_pooled_return(
        pre_oz_pressure=context["dnfr"],
        incoming_magnitude=arrival["magnitude"],
        gain=gain,
        returned_pressure=get_attr(node, ALIAS_DNFR, strict=True),
        entry_form=entry,
        origin=graph.graph["_t"],
    )
    assert renewal._checkpoint(graph) == before
    assert result.donor_pressures == tuple(Q(3, 8) + j * ULP for j in range(4))
    assert result.peer_returned_pressures == tuple(
        (UNITS + k) * ULP for k in (0, 0, 1, 3)
    )
    if mode == "peer_specific":
        assert result.duration is None and result.reason == "no_common_return"
        # After the local abstention, supply a clock specific to the hidden peer.
        elapsed = HIGH if donor_offset == 0 else LOW
    else:
        assert result.reason == "selected" and result.duration == COMMON
        elapsed = (
            math.nextafter(result.duration, 0.0)
            if mode == "predecessor"
            else result.duration
        )
    episode = execute_emission_episode(
        graph, PAIR, duration=elapsed, method="euler", n_jobs=1
    )
    peer_units = UNITS + (0, 0, 1, 3)[donor_offset]
    rates = (UNITS * ULP / 2, peer_units * ULP / 2)
    assert episode.exact_rates == rates
    assert episode.nodes == episode.targets == PAIR
    assert episode.start_time == 0 and episode.final_time == elapsed
    assert episode.exact_epi_before == (entry,) * 2
    assert (
        episode.flow_result.all_positive_flow_intervals_binary64_held_pressure_identified
    )
    assert episode.flow_result.pressure_refresh_callback_invocations == 0
    held_forms = tuple(Q(entry) + Q(elapsed) * rate for rate in rates)
    assert all(0 < entry < x < Q(1, 2) for x in held_forms)
    stored_forms = tuple(Q(reference) + k * ULP for k in al_offsets)
    assert episode.exact_epi_after == renewal._forms(graph) == stored_forms
    renewal._context(graph, PREFIX + ("AL",), 0)
    renewal._stage(
        execute_neighbor_stage(graph, Resonance(), PAIR, require_exact_operator=True),
        "RA",
    )
    renewal._context(graph, PREFIX + ("AL", "RA"), 0)
    assert renewal._forms(graph) == (Q(reference) + ra_offset * ULP,) * 2
    assert graph.graph["_t"] == elapsed
    record_property(
        "pooled_return",
        json.dumps(
            {
                "mode": mode,
                "donor_offset": donor_offset,
                "reference": str(Q(reference)),
                "donation": arrival["magnitude"].hex(),
                "reason": result.reason,
                "selected": (
                    result.duration.hex() if result.duration is not None else None
                ),
                "elapsed": elapsed.hex(),
                "exact_crossing": str(Q(reference) / sum(rates)),
                "held_mean_residual": str(sum(held_forms) / 2 - Q(reference)),
                "stored_mean_residual": str(sum(stored_forms) / 2 - Q(reference)),
                "after_ra": str(Q(renewal._forms(graph)[0])),
            }
        ),
    )


def test_origin_can_remove_the_only_common_duration():
    inputs = {
        "pre_oz_pressure": 3 / 8,
        "incoming_magnitude": DONATION,
        "gain": (math.pi + 1) / math.pi,
        "returned_pressure": float(UNITS * ULP),
        "entry_form": 3 / 16,
    }
    assert earliest_stored_pooled_return(**inputs, origin=0.0).duration == COMMON
    assert Q(1.0 + COMMON) != 1 + Q(COMMON)
    result = earliest_stored_pooled_return(**inputs, origin=1.0)
    assert result.duration is None and result.reason == "unrepresentable_clock"


def test_origin_can_select_a_later_member_of_a_common_interval():
    earlier = float.fromhex("0x1.e6a3cef7cf69fp-1")
    later = math.nextafter(earlier, math.inf)
    inputs = {
        "pre_oz_pressure": 3 / 8,
        "incoming_magnitude": DONATION,
        "gain": (math.pi + 1) / math.pi,
        "returned_pressure": float(UNITS * ULP),
        "entry_form": 7 / 32,
    }
    assert earliest_stored_pooled_return(**inputs, origin=0.0).duration == earlier
    assert Q(1.0 + earlier) != 1 + Q(earlier)
    assert Q(1.0 + later) == 1 + Q(later)
    result = earliest_stored_pooled_return(**inputs, origin=1.0)
    assert result.reason == "selected" and result.duration == later


def test_receipt_must_be_consistent_with_receiver_pressure():
    with pytest.raises(ValueError):
        earliest_stored_pooled_return(
            pre_oz_pressure=3 / 8,
            incoming_magnitude=DONATION,
            gain=(math.pi + 1) / math.pi,
            returned_pressure=math.nextafter(float(UNITS * ULP), math.inf),
            entry_form=3 / 16,
            origin=0.0,
        )
