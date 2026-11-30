"""An identical incoming OZ receipt can hide two different recovery decisions."""

import json
import math
from fractions import Fraction as Q

import pytest

from tests.operators import test_contraction_recovery_clock as individual
from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tnfr._exact_time import require_exact_binary64
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_THETA, ALIAS_VF
from tnfr.operators import (
    Coherence,
    Contraction,
    Coupling,
    Resonance,
    execute_resonance_with_dissonance_decision,
)
from tnfr.operators.emission_episode import execute_emission_episode
from tnfr.operators.factor_contracts import resolve_runtime_operator_factors
from tnfr.operators.grammar_debt import read_grammar_state
from tnfr.operators.network_stage import execute_coupling_stage, execute_neighbor_stage
from tnfr.types import Glyph

PAIR = renewal.PAIR
PREFIX = ("IL", "RA", "OZ", "NUL", "UM", "IL")
ULP = Q(1, 2**54)
PRESSURE_UNITS = 8292015221604554
REFERENCE = (PRESSURE_UNITS - 2) * ULP
DONATION = float.fromhex("0x1.e8ec8a4aeacc0p-4")


def _prefix(partner_offset):
    pressures = (3 / 8, float(Q(3, 8) - partner_offset * ULP))
    forms = (float(REFERENCE) - 1 / 256, float(REFERENCE) + 1 / 256)
    graph = renewal._prepare(forms, pressures, 0.5)
    factors = graph.graph["GLYPH_FACTORS"]
    del factors["OZ_dnfr_factor"]
    gain = resolve_runtime_operator_factors(factors, Glyph.OZ, graph.graph)
    assert gain["OZ_dnfr_factor"] == (math.pi + 1) / math.pi
    scale = Q(
        resolve_runtime_operator_factors(factors, Glyph.NUL, graph.graph)["NUL_scale"]
    )
    assert scale == Q(1, 2)
    for node in PAIR:
        assert "_oz_precondition_context" not in graph.nodes[node]
        assert not graph.nodes[node].get("_oz_propagation")

    handoff = execute_resonance_with_dissonance_decision(graph, PAIR, request_below=0.4)
    renewal._stage(handoff.resonance, "RA")
    decision = handoff.decision
    assert decision.targets == PAIR and decision.pressures == pressures
    assert decision.requests == (True, True)
    renewal._stage(decision.stage_result, "OZ")
    renewal._context(graph, PREFIX[:3], 1)
    assert renewal._forms(graph) == (REFERENCE,) * 2
    for index, node in enumerate(PAIR):
        donor = 1 - index
        (receipt,) = graph.nodes[node]["_oz_propagation"]
        assert receipt == {
            "from_node": PAIR[donor],
            "magnitude": pressures[donor] * gain["OZ_dnfr_factor"] - pressures[donor],
            "phase_weight": 1,
            "coupling_weight": 1,
        }
        assert graph.nodes[node]["_oz_precondition_context"] == {
            "epi": REFERENCE,
            "dnfr": pressures[index],
            "vf": 1,
            "degree": 1,
            "validation_passed": True,
        }

    renewal._pointwise(graph, Contraction())
    assert renewal._forms(graph) == (REFERENCE * scale,) * 2
    renewal._stage(
        execute_coupling_stage(graph, Coupling(), PAIR, preserve_relations=True), "UM"
    )
    renewal._pointwise(graph, Coherence(), phase_locking_coefficient=0.25)
    renewal._context(graph, PREFIX, 0)
    assert renewal._forms(graph) == (REFERENCE * scale,) * 2
    return graph, scale


def test_same_dissonance_receipt_changes_pooled_clock_admission(record_property):
    own_observations = []
    transferred_duration = None
    later_time = Q(2 * PRESSURE_UNITS - 4, 2 * PRESSURE_UNITS - 5)
    for label, offset, predicted_delay in (
        ("exact_four", 4, Q(1)),
        ("exact_five", 5, later_time),
        ("ordinary_five", 5, later_time),
    ):
        graph, scale = _prefix(offset)
        receiver = graph.nodes[PAIR[0]]
        (receipt,) = receiver["_oz_propagation"]
        assert receipt["magnitude"] == DONATION
        own = individual._local_return(receiver, scale)
        pressures = renewal._values(graph, ALIAS_DNFR)
        capacities = renewal._values(graph, ALIAS_VF)
        origin = Q(graph.graph["_t"])
        assert origin == 0 and capacities == (0.5,) * 2
        assert pressures == (PRESSURE_UNITS * ULP, (PRESSURE_UNITS - offset) * ULP)
        assert own.reference == REFERENCE and own.entry == REFERENCE / 2
        own_observations.append(
            (
                dict(receiver["_oz_precondition_context"]),
                dict(receipt),
                read_grammar_state(receiver),
                own,
                pressures[0],
                capacities[0],
                renewal._values(graph, ALIAS_THETA)[0],
                origin,
            )
        )

        # The comparator has both live rates. The receiver has only its own
        # row and the recorded incoming contribution retained above.
        rates = tuple(Q(v * p) for v, p in zip(capacities, pressures, strict=True))
        delay = (own.reference - own.entry) / (sum(rates) / 2)
        assert delay == predicted_delay
        crossing_forms = tuple(own.entry + delay * rate for rate in rates)
        assert all(0 < own.entry < x < Q(1, 2) for x in crossing_forms)
        assert sum(crossing_forms) / 2 == REFERENCE
        before = renewal._checkpoint(graph)
        if Q(float(delay)) != delay:
            assert offset == 5 and float(delay) == 1
            with pytest.raises(ValueError, match="exactly representable"):
                require_exact_binary64(delay, "pooled recovery duration")
            elapsed = None
        else:
            assert offset == 4
            elapsed = delay

        if label == "ordinary_five":
            assert transferred_duration == 1
            elapsed = transferred_duration
        response = {}
        if elapsed is None:
            assert renewal._checkpoint(graph) == before
            outcome = "unrepresentable_duration"
        else:
            duration = require_exact_binary64(elapsed, "supplied duration")
            end = require_exact_binary64(origin + elapsed, "supplied clock")
            held_forms = tuple(own.entry + elapsed * rate for rate in rates)
            assert all(own.entry < x < Q(1, 2) for x in held_forms)
            episode = execute_emission_episode(
                graph, PAIR, duration=duration, method="euler", n_jobs=1
            )
            assert episode.nodes == episode.targets == PAIR
            assert episode.start_time == origin and episode.final_time == end
            assert episode.exact_rates == rates
            assert episode.exact_epi_before == (own.entry,) * 2
            actual_forms = episode.exact_epi_after
            assert renewal._forms(graph) == actual_forms
            held_residual = sum(held_forms) / 2 - REFERENCE
            stored_residual = sum(actual_forms) / 2 - REFERENCE
            if label == "exact_four":
                assert (
                    held_forms
                    == actual_forms
                    == (
                        (PRESSURE_UNITS - 1) * ULP,
                        (PRESSURE_UNITS - 3) * ULP,
                    )
                )
                assert held_residual == stored_residual == 0
                transferred_duration = Q(episode.final_time) - Q(episode.start_time)
                outcome = "exact_pooled_recovery"
            else:
                assert actual_forms == (
                    (PRESSURE_UNITS - 1) * ULP,
                    (PRESSURE_UNITS - 4) * ULP,
                )
                assert held_residual == -ULP / 4 and stored_residual == -ULP / 2
                outcome = "ordinary_supplied_window"
            response = {
                "supplied_duration": str(elapsed),
                "after_al": [str(x) for x in actual_forms],
                "held_mean_residual": str(held_residual),
                "stored_mean_residual": str(stored_residual),
            }
            assert (
                episode.flow_result.all_positive_flow_intervals_binary64_held_pressure_identified
            )
            assert episode.flow_result.pressure_refresh_callback_invocations == 0
            renewal._context(graph, PREFIX + ("AL",), 0)
            stage = execute_neighbor_stage(
                graph, Resonance(), PAIR, require_exact_operator=True
            )
            renewal._stage(stage, "RA")
            renewal._context(graph, PREFIX + ("AL", "RA"), 0)
            assert renewal._forms(graph) == (REFERENCE,) * 2
            assert graph.graph["_t"] == end

        record_property(
            label,
            json.dumps(
                {
                    "receiver_pre_oz_pressure": str(
                        Q(receiver["_oz_precondition_context"]["dnfr"])
                    ),
                    "arrival_from": receipt["from_node"],
                    "arrival_magnitude": receipt["magnitude"].hex(),
                    "reference": str(own.reference),
                    "returned_pressures": [str(Q(p)) for p in pressures],
                    "delay": str(delay),
                    "outcome": outcome,
                    "final_time": str(Q(graph.graph["_t"])),
                    "final_forms": [str(Q(x)) for x in renewal._forms(graph)],
                    **response,
                }
            ),
        )
    assert own_observations[0] == own_observations[1] == own_observations[2]
