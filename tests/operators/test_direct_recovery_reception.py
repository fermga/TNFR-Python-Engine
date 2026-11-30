"""Can recovery open a direct Reception before either member acts again?"""

import json
from fractions import Fraction

from tests.operators import test_native_reception_crossing as crossing
from tests.operators import test_reception_return_timing as timing
from tests.operators import test_reciprocal_dissonance_renewal as pair
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_VF
from tnfr.operators import (
    execute_native_reception_return,
    observe_reception_compatibility,
)


def test_direct_recovery_read_against_withheld_read(record_property):
    a, b = crossing.PAIR
    reference = Fraction(7, 16)
    first_donor = Fraction(1285, 4096)
    received = (reference + first_donor) / 2
    rates = (Fraction(5, 1024), Fraction(1, 8))
    delay = (reference - received) / rates[1]
    donor_at_recovery = first_donor + rates[0] * delay
    direct_output = (reference + donor_at_recovery) / 2
    receiver_outputs = {}
    records = {}

    for action in ("observe", "receive"):
        graph = timing._pair()
        result = execute_native_reception_return(
            graph,
            crossing.POLICY,
            initial_duration=1,
            method="euler",
            n_jobs=1,
            recovery_action=action,
        )
        first = timing._received(result.first)
        assert first.node == b and first.source_nodes == (a,)
        assert first.neighbor_epi_values == (first_donor,)
        assert first.target_epi_before == result.reference_epi == reference
        assert first.target_epi_after == received < reference
        assert result.reason == "returned" and result.continuation is None
        assert result.receiver == first.node and result.duration == delay

        episode = result.recovery_episode
        assert episode.nodes == episode.targets == (a, b)
        assert episode.start_time == 1
        assert episode.final_time == graph.graph["_t"] == 1 + delay
        assert episode.exact_rates == rates
        assert episode.exact_epi_before == (first_donor, received)
        assert episode.exact_epi_after == (donor_at_recovery, reference)
        assert episode.flow_result.pressure_refresh_callback_invocations == 0
        assert pair._values(graph, ALIAS_VF) == (5 / 4, 4)
        assert pair._values(graph, ALIAS_DNFR) == (1 / 256, 1 / 32)
        eligible = observe_reception_compatibility(graph, b, crossing.POLICY)
        assert eligible.candidates == eligible.selected_sources == (a,)

        reception = result.recovery_reception
        b_word = ("IL", "AL", "IL", "EN", "AL")
        if action == "receive":
            assert reception.executed and reception.compatibility == eligible
            stage = reception.stage_result
            assert stage.glyph == "EN" and stage.nodes_processed == 1
            (read,) = stage.reception_observations
            assert read.node == first.node and read.source_nodes == (a,)
            assert read.source_selection_origin == "compatibility_policy"
            assert read.neighbor_epi_values == (donor_at_recovery,)
            assert (read.target_epi_before, read.target_epi_after) == (
                reference,
                direct_output,
            )
            expected = direct_output
            b_word += ("EN",)
        else:
            assert reception is None
            expected = reference

        final_forms = tuple(map(Fraction, pair._forms(graph)))
        assert final_forms == (donor_at_recovery, expected)
        receiver_outputs[action] = final_forms[1]
        assert crossing._state(graph, a).history == ("IL", "AL", "RA", "AL")
        assert crossing._state(graph, b).history == b_word
        for counter in ("since_AL", "since_EN"):
            assert graph.graph["history"][counter] == {a: 1, b: 1}
        records[action] = {
            "clock": str(Fraction(episode.final_time)),
            "recovered_forms": [str(x) for x in episode.exact_epi_after],
            "final_forms": [str(x) for x in final_forms],
            "receiver_word": b_word,
        }

    observed = receiver_outputs["receive"] - receiver_outputs["observe"]
    assert observed == (donor_at_recovery - reference) / 2 < 0
    records["difference"] = str(observed)
    record_property("matched_recovery_reception", json.dumps(records))
