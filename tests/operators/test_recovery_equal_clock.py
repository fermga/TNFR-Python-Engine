"""Two genuine Receptions can time the same recovery yet select different actions."""

import json
from fractions import Fraction

from tests.operators import test_native_reception_crossing as crossing
from tests.operators import test_reception_return_timing as timing
from tests.operators import test_reciprocal_dissonance_renewal as pair
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_VF
from tnfr.metrics.sense_index import compute_Si
from tnfr.operators import (
    execute_native_emission_with_reception_crossing,
    execute_native_reception_return,
)


def test_equal_recovery_clocks_separate_direct_and_relayed_reception(record_property):
    a, b = crossing.PAIR
    reference = Fraction(7, 16)
    recovered_a = Fraction(331495, 1048576)
    mixed = (reference + recovered_a) / 2
    start = Fraction(1531, 1024)
    common_delay = Fraction(127257, 262144)
    records = {}

    for arm in ("direct", "relayed"):
        graph = timing._pair()
        direct = arm == "direct"
        result = execute_native_reception_return(
            graph,
            crossing.POLICY,
            initial_duration=1,
            method="euler",
            n_jobs=1,
            recovery_action="receive" if direct else "native",
            receive_changed_resonance=not direct,
        )
        assert result.reason == "returned" and graph.graph["_t"] == start
        assert timing._received(result.first).node == b
        if direct:
            assert result.continuation is None
            reception = result.recovery_reception
            donor, capacities, pressures = recovered_a, (5 / 4, 4), (1 / 256, 1 / 32)
            choices, visit, reason = ("RA", "IL"), 2, "already_compatible"
            assert crossing._state(graph, a).history[-1] == "AL"
        else:
            assert result.continuation.reason == "changed_resonance"
            reception = result.continuation.reception
            donor, capacities, pressures = mixed, (5 / 2, 4), (1 / 256, 1 / 64)
            choices, visit, reason = ("IL", "IL"), 3, "no_resonance"
        assert reception.executed and crossing._state(graph, b).history[-1] == "EN"
        (read,) = reception.stage_result.reception_observations
        assert read.node == b and read.source_nodes == (a,)
        assert read.neighbor_epi_values == (donor,)
        assert read.target_epi_before == reference
        received = (reference + donor) / 2
        assert read.target_epi_after == received
        assert pair._forms(graph) == (donor, received)
        live_capacities = pair._values(graph, ALIAS_VF)
        live_pressures = pair._values(graph, ALIAS_DNFR)
        assert (live_capacities, live_pressures) == (capacities, pressures)
        rates = tuple(
            Fraction(c * p)
            for c, p in zip(live_capacities, live_pressures, strict=True)
        )
        deficit = Fraction(read.target_epi_before) - Fraction(read.target_epi_after)
        delay = deficit / rates[1]
        assert delay == common_delay and float(delay) == delay

        # This one later window is supplied using the last EN's own numbers.
        compute_Si(graph, inplace=True, n_jobs=1)
        follow = execute_native_emission_with_reception_crossing(
            graph, crossing.POLICY, duration=float(delay), method="euler", n_jobs=1
        )
        source = follow.window.source_result
        episode, batch = source.episode_result, source.native_batch
        at_return = donor + delay * rates[0]
        assert episode.nodes == episode.targets == (a, b)
        assert (episode.start_time, episode.final_time) == (start, start + common_delay)
        assert episode.exact_rates == rates
        assert episode.flow_result.pressure_refresh_callback_invocations == 0
        assert episode.exact_epi_before == (donor, received)
        assert (
            episode.exact_epi_after == batch.initial.exact_epi == (at_return, reference)
        )
        assert batch.completed and batch.clock_preserved and not follow.window.executed
        assert len(source.native_decisions) == len(batch.dispatches) == 2
        for row, event, node, glyph in zip(
            source.native_decisions, batch.dispatches, (a, b), choices, strict=True
        ):
            assert row.node == event.node == node
            assert row.since_al == row.since_en == visit
            assert row.selector_evaluated and row.lag_reason is None
            assert row.requested_glyph == row.applied_glyph == event.glyph == glyph
            assert (
                row.grammar_decision.allowed
                and row.status == "applied"
                and event.returned
            )
        assert follow.reason == reason and follow.reception is None
        if direct:
            assert (
                follow.before.selected_sources == follow.after.selected_sources == (a,)
            )
        expected_a = (reference + at_return) / 2 if direct else at_return
        assert batch.final.exact_epi == pair._forms(graph) == (expected_a, reference)
        assert pair._values(graph, ALIAS_VF) == (5 / 2, 4)
        expected_pressures = (1 / 256, 1 / 64) if direct else (1 / 512, 1 / 128)
        assert pair._values(graph, ALIAS_DNFR) == expected_pressures
        assert graph.graph["_t"] == start + common_delay
        records[arm] = {
            "deficit": str(deficit),
            "receiver_rate": str(rates[1]),
            "delay": str(delay),
            "clock": str(Fraction(episode.final_time)),
            "recovered_forms": [str(x) for x in episode.exact_epi_after],
            "returned_actions": list(choices),
            "ordinary_crossing": follow.reason,
        }
    record_property("equal_recovery_clocks", json.dumps(records))
