"""Can the receiver identify its old form or act on its return during held AL?"""

import json
from dataclasses import asdict
from fractions import Fraction

from tests.operators import test_local_reception_identification as identification
from tests.operators import test_native_reception_crossing as crossing
from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tnfr.constants.aliases import (
    ALIAS_D2EPI,
    ALIAS_DEPI,
    ALIAS_DNFR,
    ALIAS_SI,
    ALIAS_THETA,
    ALIAS_VF,
)


def _receiver_view(graph):
    """Receiver coordinates at an actual boundary, excluding the dispatch report."""
    _, b = crossing.PAIR
    node = graph.nodes[b]
    assert all(key not in node for key in ("epi_history", "_epi_history"))
    assert "_reception_sources" not in node
    return {
        "time": graph.graph["_t"],
        "form": renewal._forms(graph)[1],
        "capacity": renewal._values(graph, ALIAS_VF)[1],
        "pressure": renewal._values(graph, ALIAS_DNFR)[1],
        "phase": renewal._values(graph, ALIAS_THETA)[1],
        "sense": renewal._values(graph, ALIAS_SI)[1],
        "solver_rate": renewal._values(graph, ALIAS_DEPI)[1],
        "solver_acceleration": renewal._values(graph, ALIAS_D2EPI)[1],
        "samples": tuple(node["epi_time_history"]),
        "grammar": asdict(crossing._state(graph, b)),
        "activation_count": node["_structural_lineage"]["activation_count"],
        "lags": tuple(
            graph.graph["history"][key][b] for key in ("since_AL", "since_EN")
        ),
    }


def test_local_return_reference_and_native_decision(record_property):
    a, b = crossing.PAIR
    right = 3077 / 8192
    duration = 507 / 1024
    rows = {}
    for label, a_form, b_form in (
        ("reference", 3 / 16, 3 / 16),
        ("different_donor", 9 / 64, 13 / 64),
        ("rounded_pair", 3 / 16, 3 / 16 + 2**-54),
    ):
        graph = identification._prepare(
            a_capacity=5 / 8, a_form=a_form, b_form=b_form, b_pressure=1 / 16
        )
        assert not graph.graph.get("COLLECT_OPERATOR_METRICS", False)
        assert not graph.graph.get("COLLECT_RA_METRICS", False)
        first, _ = identification._step(graph, 1)
        assert first.reason == "newly_compatible" and first.reception.executed
        assert first.before.selected_sources == () and first.after.selected_sources == (
            a,
        )
        a_row, b_row = first.window.source_result.native_decisions
        assert (a_row.applied_glyph, b_row.applied_glyph) == ("RA", "IL")
        (read,) = first.reception.stage_result.reception_observations
        assert (read.node, read.source_nodes) == (b, (a,))
        assert (
            not read.source_tracking_enabled
            and not read.reception_sources_present_after
        )
        old = b_form + 1 / 4
        donor = 1221 / 4096 if label == "different_donor" else 1285 / 4096
        assert read.target_epi_before == old and read.target_epi_after == right
        assert read.neighbor_epi_values == (donor,) and read.neighbor_epi_mean == donor
        pair_after_en = renewal._forms(graph)
        assert pair_after_en == (donor, right)
        projected = _receiver_view(graph)
        assert projected["samples"] == () and projected["lags"] == (1, 1)
        assert crossing._state(graph, b).history == ("IL", "AL", "IL", "EN")

        second, _ = identification._step(graph, duration)
        source = second.window.source_result
        episode = source.episode_result
        assert second.reason == "already_compatible" and second.reception is None
        assert (episode.start_time, episode.final_time) == (1, 1 + duration)
        assert episode.exact_epi_before == pair_after_en
        assert episode.exact_rates == (5 / 1024, 1 / 8)
        assert episode.exact_epi_after == (donor + duration * 5 / 1024, 7 / 16)
        a_row, b_row = source.native_decisions
        assert (a_row.applied_glyph, b_row.applied_glyph) == ("RA", "IL")
        for row in (a_row, b_row):
            assert row.selector_evaluated and row.lag_reason is None
            assert row.since_al == row.since_en == 2
            assert row.selection.acceleration_window == (1, 1 + duration)
        endpoint = _receiver_view(graph)
        assert endpoint["form"] == 7 / 16
        assert endpoint["samples"] == ((1, right), (1 + duration, 7 / 16))
        assert crossing._state(graph, b).history == ("IL", "AL", "IL", "EN", "AL", "IL")
        assert (endpoint["form"] == old) == (label == "reference")
        ideal_elapsed = (Fraction(old) - Fraction(right)) / Fraction(1, 8)
        rows[label] = {
            "observer_pre_en_form": old,
            "observed_donor": donor,
            "forms_after_en": pair_after_en,
            "receiver_after_en": projected,
            "supplied_duration": duration,
            "receiver_after_decision": endpoint,
            "ideal_return_duration": str(ideal_elapsed),
            "reference_reached": endpoint["form"] == old,
        }

    reference, different, rounded = rows.values()
    for key in ("receiver_after_en", "receiver_after_decision"):
        assert reference[key] == different[key] == rounded[key]
    assert reference["forms_after_en"] == rounded["forms_after_en"]
    assert different["ideal_return_duration"] == str(Fraction(635, 1024))
    assert reference["ideal_return_duration"] == str(Fraction(507, 1024))
    assert rounded["ideal_return_duration"] == str(
        Fraction(507, 1024) + Fraction(1, 2**51)
    )
    record_property("return_observation", json.dumps(rows))
