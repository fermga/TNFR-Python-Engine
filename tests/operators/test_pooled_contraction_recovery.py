"""When a retained two-member pressure read predicts the return of pooled form."""

import json
from fractions import Fraction as Q

from tests.operators import test_contraction_recovery_clock as individual
from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tnfr._exact_time import require_exact_binary64
from tnfr.alias import get_attr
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
REFERENCE = Q(23625, 65536)
PREFIX = ("IL", "RA", "NUL", "UM", "IL")


def _prefix(partner_pressure):
    forms = (float(REFERENCE) - 1 / 256, float(REFERENCE) + 1 / 256)
    pressures = (251 / 512, partner_pressure)
    graph = renewal._prepare(forms, pressures, 0.5)
    factors = graph.graph["GLYPH_FACTORS"]
    del factors["OZ_dnfr_factor"]
    scale = Q(
        resolve_runtime_operator_factors(factors, Glyph.NUL, graph.graph)["NUL_scale"]
    )
    assert scale == Q(1, 2)
    handoff = execute_resonance_with_dissonance_decision(graph, PAIR, request_below=0.4)
    renewal._stage(handoff.resonance, "RA")
    decision = handoff.decision
    assert decision.targets == PAIR and decision.pressures == pressures
    assert decision.requests == (False, False) and decision.stage_result is None
    assert renewal._forms(graph) == (REFERENCE,) * 2
    renewal._pointwise(graph, Contraction())
    assert renewal._forms(graph) == (REFERENCE / 2,) * 2
    renewal._stage(
        execute_coupling_stage(graph, Coupling(), PAIR, preserve_relations=True), "UM"
    )
    assert renewal._forms(graph) == (REFERENCE / 2,) * 2
    renewal._pointwise(graph, Coherence(), phase_locking_coefficient=0.25)
    renewal._context(graph, PREFIX, 0)
    assert renewal._forms(graph) == (REFERENCE / 2,) * 2
    return graph, decision, scale


def test_pooled_recovery_reads_partner_before_held_emission(record_property):
    first_clock = None
    own_observations = []
    # Partner pressure, correct collective time, actual endpoints, pooled error.
    arms = (
        (
            "slower_partner",
            249 / 512,
            Q(63, 64),
            (Q(94689, 262144), Q(94311, 262144)),
            Q(0),
        ),
        (
            "faster_partner",
            253 / 512,
            Q(125, 128),
            (Q(188625, 524288), Q(189375, 524288)),
            Q(0),
        ),
        (
            "transferred_clock",
            253 / 512,
            Q(125, 128),
            (Q(94689, 262144), Q(95067, 262144)),
            Q(189, 131072),
        ),
    )
    for label, partner_pressure, expected_clock, endpoints, pooled_error in arms:
        graph, decision, scale = _prefix(partner_pressure)
        member = graph.nodes[PAIR[0]]
        own = individual._local_return(member, scale)
        own_observations.append(
            (
                own,
                read_grammar_state(member),
                get_attr(member, ALIAS_VF, strict=True),
                get_attr(member, ALIAS_DNFR, strict=True),
                get_attr(member, ALIAS_THETA, strict=True),
                tuple(member.get("_oz_propagation", ())),
            )
        )
        assert own.reference == REFERENCE and own.duration == Q(7875, 8032)
        assert all(not graph.nodes[n].get("_oz_propagation") for n in PAIR)

        # A's own inverse supplies the target. The caller retains the pressure
        # pair returned by the earlier real RA decision. On abstention, the
        # suffix returns 3/4 of each pressure and both capacities are 1/2.
        rates = tuple(Q(p) * 3 / 8 for p in decision.pressures)
        pooled_delay = (own.reference - own.entry) / (sum(rates) / 2)
        assert pooled_delay == expected_clock
        partner_local_delay = (own.reference - own.entry) / rates[1]
        assert min(own.duration, partner_local_delay) < pooled_delay
        assert pooled_delay < max(own.duration, partner_local_delay)
        if first_clock is None:
            first_clock = pooled_delay
        elapsed = first_clock if label == "transferred_clock" else pooled_delay
        origin = Q(graph.graph["_t"])
        assert origin == 0
        duration = require_exact_binary64(elapsed, "pooled recovery control duration")
        end = require_exact_binary64(
            origin + elapsed, "pooled recovery control endpoint"
        )
        assert all(0 < own.entry < x < Q(1, 2) for x in endpoints)
        assert tuple(own.entry + elapsed * r for r in rates) == endpoints

        episode = execute_emission_episode(
            graph, PAIR, duration=duration, method="euler", n_jobs=1
        )
        assert episode.nodes == episode.targets == PAIR
        assert (
            episode.start_time == origin
            and episode.final_time == graph.graph["_t"] == end
        )
        assert episode.exact_rates == rates
        assert episode.exact_epi_before == (own.entry,) * 2
        assert episode.exact_epi_after == renewal._forms(graph) == endpoints
        assert (
            episode.flow_result.all_positive_flow_intervals_binary64_held_pressure_identified
        )
        assert episode.flow_result.pressure_refresh_callback_invocations == 0
        assert sum(endpoints) / 2 - own.reference == pooled_error
        renewal._context(graph, PREFIX + ("AL",), 0)
        stage = execute_neighbor_stage(
            graph, Resonance(), PAIR, require_exact_operator=True
        )
        renewal._stage(stage, "RA")
        pooled = renewal._forms(graph)
        assert pooled == (own.reference + pooled_error,) * 2
        assert graph.graph["_t"] == end
        renewal._context(graph, PREFIX + ("AL", "RA"), 0)
        record_property(
            label,
            json.dumps(
                {
                    "pressures_at_ra": [str(Q(p)) for p in decision.pressures],
                    "reference": str(own.reference),
                    "local_delays": [str(own.duration), str(partner_local_delay)],
                    "pooled_delay": str(pooled_delay),
                    "supplied_delay": str(elapsed),
                    "end_time": str(Q(end)),
                    "after_al": [str(Q(x)) for x in episode.exact_epi_after],
                    "after_ra": [str(Q(x)) for x in pooled],
                    "pooled_residual": str(pooled_error),
                }
            ),
        )

    assert own_observations[0] == own_observations[1] == own_observations[2]
