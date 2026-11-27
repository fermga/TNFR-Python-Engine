"""One omitted OZ on an otherwise unchanged reciprocal Emission sequence."""

import pytest

from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tnfr.constants.aliases import ALIAS_DNFR
from tnfr.operators import Coherence, Contraction, Coupling, Dissonance
from tnfr.operators.network_stage import (
    execute_coupling_stage,
    execute_dissonance_stage,
)
from tnfr.operators.preconditions import OperatorPreconditionError

OMISSION = ("RA", "NUL", "UM", "IL", "AL")
NEITHER = (False, False)
BOTH = (True, True)
ONLY_B = (False, True)


def _omit_first_dissonance(graph, form, pressures):
    word = ("IL",)
    renewal._resonate(graph, (form, form), pressures, 0.5, word)
    renewal._pointwise(graph, Contraction())
    renewal._context(graph, word + OMISSION[:2], 0)
    assert renewal._values(graph, ALIAS_DNFR) == tuple(2 * p for p in pressures)
    renewal._stage(
        execute_coupling_stage(
            graph, Coupling(), renewal.PAIR, preserve_relations=True
        ),
        "UM",
    )
    renewal._context(graph, word + OMISSION[:3], 0)
    renewal._pointwise(graph, Coherence(), phase_locking_coefficient=0.25)
    renewal._context(graph, word + OMISSION[:4], 0)
    retained = tuple(3 * p / 4 for p in pressures)
    assert renewal._values(graph, ALIAS_DNFR) == retained

    rates = tuple(p / 2 for p in retained)
    forms = tuple(form / 2 + rate for rate in rates)
    episode = renewal._episode(graph)
    assert episode.nodes == episode.targets == renewal.PAIR
    assert (episode.start_time, episode.final_time, graph.graph["_t"]) == (0, 1, 1)
    assert episode.exact_rates == episode.effective_boosts == rates
    assert episode.exact_epi_before == (form / 2,) * 2
    assert episode.exact_epi_after == renewal._forms(graph) == forms
    flow = episode.flow_result
    assert flow.all_positive_flow_intervals_binary64_held_pressure_identified
    assert flow.positive_flow_interval_indices == (0,)
    assert flow.pressure_refresh_callback_invocations == 0
    assert not graph.graph.get("_oz_propagation_events")
    for node in renewal.PAIR:
        assert not graph.nodes[node].get("_oz_propagation")
        assert graph.nodes[node]["_structural_lineage"]["activation_count"] == 1
    renewal._context(graph, word + OMISSION, 0)
    return forms, retained


@pytest.mark.parametrize(
    "form,pressures,resumed,refusal",
    [
        (
            3 / 8,
            (3 / 8, 3 / 8),
            (
                (NEITHER, 63 / 256, 147 / 512),
                (NEITHER, 441 / 2048, 1029 / 4096),
                (NEITHER, 3087 / 16384, 7203 / 32768),
                (NEITHER, 21609 / 131072, 50421 / 262144),
            ),
            True,
        ),
        (
            13 / 32,
            (13 / 32, 13 / 32),
            ((BOTH, 39 / 128, 169 / 512), (BOTH, 39 / 128, 325 / 1024)),
            False,
        ),
        (
            13 / 32,
            (3 / 8, 7 / 16),
            (
                (ONLY_B, 147 / 512, 329 / 1024),
                (NEITHER, 1029 / 4096, 2345 / 8192),
                (NEITHER, 7203 / 32768, 16583 / 65536),
                (NEITHER, 50421 / 262144, 116753 / 524288),
                (NEITHER, 352947 / 2097152, 819959 / 4194304),
            ),
            True,
        ),
    ],
    ids=("below-cutoff", "bilateral-after-omission", "same-mean-one-donor"),
)
def test_single_omission_changes_renewal(form, pressures, resumed, refusal):
    assert sum(pressures) / 2 == form
    graph = renewal._prepare((form, form), pressures, 0.5)
    forms, pressures = _omit_first_dissonance(graph, form, pressures)
    word = ("IL",) + OMISSION

    for start, (sends, expected_pressure, expected_form) in enumerate(resumed, start=1):
        base, pressures = renewal._prefix(
            graph, forms, pressures, 0.5, word, propagate=True, sends=sends
        )
        forms = renewal._complete(graph, base, pressures, 0.5, word, start)
        assert renewal._values(graph, ALIAS_DNFR) == renewal._close(
            (expected_pressure,) * 2
        )
        assert renewal._forms(graph) == renewal._close((expected_form,) * 2)
        word += renewal.WORD

    if refusal:
        renewal._resonate(graph, forms, pressures, 0.5, word)
        before = renewal._checkpoint(graph)
        with pytest.raises(
            OperatorPreconditionError, match="Configured EPI floor not met"
        ) as error:
            execute_dissonance_stage(
                graph,
                Dissonance(),
                renewal.PAIR,
                propagate_to_network=True,
                propagation_mode="phase_weighted",
            )
        assert error.value.operator == "Dissonance"
        assert renewal._checkpoint(graph) == before
        renewal._context(graph, word + ("RA",), 0)
        assert graph.graph["_t"] == 1 + len(resumed)
