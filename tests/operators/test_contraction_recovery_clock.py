"""First joint recovery of the EPI lost at a supplied half-scale Contraction."""

import json
import math
from fractions import Fraction as Q
from typing import NamedTuple

import pytest

from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_EPI, ALIAS_VF
from tnfr.operators import (
    Coherence,
    Contraction,
    Coupling,
    execute_resonance_with_dissonance_decision,
)
from tnfr.operators.emission_episode import execute_emission_episode
from tnfr.operators.factor_contracts import resolve_runtime_operator_factors
from tnfr.operators.grammar_debt import read_grammar_state
from tnfr.operators.network_stage import execute_coupling_stage
from tnfr.types import Glyph, require_finite_real_scalar_epi

PAIR = renewal.PAIR
POOLED_FORM = 24003 / 65536
# Predicted binary64 pressure after two reciprocal default-gain OZ sends
# from 3/8 each, followed by NUL, UM and IL in their actual evaluation order.
OZ_RETURNED_PRESSURE = float.fromhex("0x1.d758b3dc180cbp-2")


class _LocalReturn(NamedTuple):
    entry: Q
    reference: Q
    rate: Q
    duration: Q


def _local_return(member, scale):
    # This suffix, in the supplied word, identifies the last half-scale NUL.
    # UM and IL preserve its EPI. No other member or saved pre-NUL form enters.
    assert read_grammar_state(member).history[-3:] == ("NUL", "UM", "IL")
    value = get_attr(member, ALIAS_EPI, strict=True, conv=lambda stored: stored)
    entry = Q(require_finite_real_scalar_epi(value))
    reference = entry / scale
    capacity = get_attr(member, ALIAS_VF, strict=True)
    pressure = get_attr(member, ALIAS_DNFR, strict=True)
    rate = Q(capacity * pressure)
    assert rate > 0 and 0 < entry < reference
    return _LocalReturn(entry, reference, rate, (reference - entry) / rate)


def _joint_duration(timings, start):
    if timings[0].duration != timings[1].duration:
        return "unequal_local_returns", None
    duration = timings[0].duration
    represented = float(duration)
    if Q(represented) != duration or Q(start + represented) != Q(start) + duration:
        return "unrepresentable_common_return", None
    return "common_return", represented


@pytest.mark.parametrize(
    "mean,pressures,expected_times,expected_decision",
    (
        pytest.param(
            POOLED_FORM,
            (127 / 256,) * 2,
            (Q(63, 64),) * 2,
            "common_return",
            id="uniform-abstention",
        ),
        pytest.param(
            POOLED_FORM,
            (63 / 128, 1 / 2),
            (Q(127, 128), Q(8001, 8192)),
            "unequal_local_returns",
            id="same-mean-split-rates",
        ),
        pytest.param(
            POOLED_FORM,
            (3 / 8,) * 2,
            (Q(314185447636992, 394857867695455),) * 2,
            "unrepresentable_common_return",
            id="uniform-oz-nonbinary-time",
        ),
        pytest.param(
            OZ_RETURNED_PRESSURE,
            (3 / 8,) * 2,
            (Q(1),) * 2,
            "common_return",
            id="uniform-oz-representable-control",
        ),
    ),
)
def test_recover_each_members_contraction_loss(
    mean, pressures, expected_times, expected_decision, record_property
):
    forms = (mean - 1 / 256, mean + 1 / 256)
    graph = renewal._prepare(forms, pressures, 0.5)
    factors = graph.graph["GLYPH_FACTORS"]
    del factors["OZ_dnfr_factor"]  # Restore the engine's default on this fixture.
    gain = resolve_runtime_operator_factors(factors, Glyph.OZ, graph.graph)
    assert gain["OZ_dnfr_factor"] == (math.pi + 1) / math.pi
    scale = Q(
        resolve_runtime_operator_factors(factors, Glyph.NUL, graph.graph)["NUL_scale"]
    )
    assert graph.graph["EDGE_AWARE_ENABLED"] and graph.graph["CLIP_MODE"] == "hard"
    assert scale == Q(1, 2)

    handoff = execute_resonance_with_dissonance_decision(graph, PAIR, request_below=0.4)
    renewal._stage(handoff.resonance, "RA")
    word = ("IL", "RA")
    decision = handoff.decision
    assert decision.targets == PAIR and decision.pressures == pressures
    assert decision.requests == tuple(p < 0.4 for p in pressures)
    if any(decision.requests):
        renewal._stage(decision.stage_result, "OZ")
        word += ("OZ",)
        for target, source in zip(PAIR, reversed(PAIR), strict=True):
            (arrival,) = graph.nodes[target]["_oz_propagation"]
            assert arrival["from_node"] == source
            assert arrival["coupling_weight"] == arrival["phase_weight"] == 1
            assert arrival["magnitude"] == (3 / 8) * gain["OZ_dnfr_factor"] - 3 / 8
        returned_pressures = (OZ_RETURNED_PRESSURE,) * 2
    else:
        assert decision.stage_result is None
        assert all(not graph.nodes[node].get("_oz_propagation") for node in PAIR)
        returned_pressures = tuple(0.75 * p for p in pressures)
    renewal._context(graph, word, int(any(decision.requests)))
    observed_pre_nul = renewal._forms(graph)
    assert observed_pre_nul == (mean, mean)

    renewal._pointwise(graph, Contraction())
    contracted = renewal._forms(graph)
    assert contracted == (Q(mean) * scale,) * 2
    renewal._stage(
        execute_coupling_stage(graph, Coupling(), PAIR, preserve_relations=True), "UM"
    )
    assert renewal._forms(graph) == contracted
    renewal._pointwise(graph, Coherence(), phase_locking_coefficient=0.25)
    word += ("NUL", "UM", "IL")
    renewal._context(graph, word, 0)
    assert renewal._forms(graph) == contracted
    assert renewal._values(graph, ALIAS_DNFR) == returned_pressures
    assert renewal._values(graph, ALIAS_VF) == (0.5, 0.5)
    assert graph.graph["_t"] == 0

    prefix = renewal._checkpoint(graph)
    readings = tuple(_local_return(graph.nodes[node], scale) for node in PAIR)
    assert tuple(row.reference for row in readings) == observed_pre_nul
    assert tuple(row.rate for row in readings) == tuple(
        Q(p) / 2 for p in returned_pressures
    )
    assert tuple(row.duration for row in readings) == expected_times
    outcome, duration = _joint_duration(readings, graph.graph["_t"])
    assert outcome == expected_decision
    if duration is None:
        assert renewal._checkpoint(graph) == prefix
    else:
        episode = execute_emission_episode(
            graph, PAIR, duration=duration, method="euler", n_jobs=1
        )
        assert episode.nodes == episode.targets == PAIR
        assert (
            episode.start_time == 0
            and episode.final_time == graph.graph["_t"] == readings[0].duration
        )
        assert episode.exact_rates == tuple(row.rate for row in readings)
        assert episode.exact_epi_before == tuple(row.entry for row in readings)
        assert episode.effective_boosts == tuple(
            row.reference - row.entry for row in readings
        )
        assert episode.exact_epi_after == renewal._forms(graph) == observed_pre_nul
        assert renewal._values(graph, ALIAS_DNFR) == returned_pressures
        assert renewal._values(graph, ALIAS_VF) == (0.5, 0.5)
        flow = episode.flow_result
        assert flow.all_positive_flow_intervals_binary64_held_pressure_identified
        assert flow.positive_flow_interval_indices == (0,)
        assert flow.pressure_refresh_callback_invocations == 0
        assert all(
            graph.nodes[n]["_structural_lineage"]["activation_count"] == 1 for n in PAIR
        )
        word += ("AL",)
    renewal._context(graph, word, 0)
    record_property(
        "contraction_recovery",
        json.dumps(
            {
                "word": word,
                "pre_nul": str(Q(mean)),
                "initial_pressures": [str(Q(p)) for p in pressures],
                "entry_pressures": [str(Q(p)) for p in returned_pressures],
                "rates": [str(row.rate) for row in readings],
                "first_local_times": [str(row.duration) for row in readings],
                "decision": outcome,
                "final_time": str(Q(graph.graph["_t"])),
            }
        ),
    )
