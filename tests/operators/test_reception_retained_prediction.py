"""Can C's local record after a real Reception predict a later neutral instant?"""

import logging
from fractions import Fraction as Q
from unittest.mock import patch

from tests.operators.test_emission_episode_admission import _form
from tests.operators.test_emission_triple_mutation import NODES, A, B, C, _triple
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_VF
from tnfr.dynamics.selectors import apply_native_operator_batch
from tnfr.metrics.sense_index import compute_Si
from tnfr.operators import _reception_kernel, execute_emission_episode
from tnfr.operators.grammar_debt import read_grammar_state


def _receive_at_entry(pressure):
    graph = _triple(with_ac=True)
    graph.nodes[A]["delta_nfr"] = float(pressure)
    compute_Si(graph, inplace=True, n_jobs=1)
    decisions, endpoints = [], []
    # Observe the actual pre-write read without supplying a source list to C.
    with patch.object(
        _reception_kernel,
        "apply_reception_read_snapshot",
        wraps=_reception_kernel.apply_reception_read_snapshot,
    ) as integrate:
        apply_native_operator_batch(
            graph, graph.graph["history"], decision_trace=decisions, epi_trace=endpoints
        )
    integrate.assert_called_once()
    node, mix, snapshot = integrate.call_args.args
    assert node.G is graph and node.n == snapshot.node == C
    assert not snapshot.source_tracking_enabled and snapshot.source_nodes is None
    assert dict(zip(snapshot.neighbors, snapshot.neighbor_epi_values, strict=True)) == {
        A: 1 / 4,
        B: 11 / 32,
    }
    assert snapshot.target_epi == 11 / 32 and snapshot.neighbor_epi_mean == 19 / 64
    assert mix == graph.graph["GLYPH_FACTORS"]["EN_mix"] == 0.24145300700522387

    a, b, c = decisions
    assert tuple(row.node for row in decisions) == NODES
    assert a.requested_glyph == "ZHIR" and a.status == "abstained"
    assert a.applied_glyph is None and not a.mutation_interval_committed
    assert b.applied_glyph == "IL" and c.applied_glyph == "EN"
    assert c.lag_reason == "en_lag" and c.since_en == 4 and c.grammar_decision.allowed
    (batch,) = endpoints
    assert batch.completed and batch.clock_preserved
    assert [(d.node, d.glyph) for d in batch.dispatches] == [(B, "IL"), (C, "EN")]
    en = batch.dispatches[-1]
    assert en.returned and en.before.exact_epi == (Q(1, 4), Q(11, 32), Q(11, 32))
    new_c = Q(_form(graph, C))
    assert new_c == Q(1497140137265973, 2**52)
    assert en.after.exact_epi == (Q(1, 4), Q(11, 32), new_c)
    assert get_attr(graph.nodes[A], ALIAS_DNFR) == pressure
    assert read_grammar_state(graph.nodes[C]).history == ("AL", "IL", "EN")
    assert graph.nodes[C]["source_glyph"] == "EN"
    assert not graph.nodes[C].get("epi_time_history")
    assert "_reception_sources" not in graph.nodes[C]
    return graph


def test_equal_post_reception_records_allow_different_future_neutral_times():
    fast = _receive_at_entry(Q(1, 4))
    slow = _receive_at_entry(Q(1, 8))

    # Compare the whole receiver storage at the cut before either hold begins.
    logging.getLogger(__name__).info("Receiver immediately after EN: %r", fast.nodes[C])
    assert fast.nodes[C] is not slow.nodes[C] and fast.nodes[C] == slow.nodes[C]
    for counter, expected in (("since_AL", 1), ("since_EN", 0)):
        assert fast.graph["history"][counter][C] == slow.graph["history"][counter][C]
        assert fast.graph["history"][counter][C] == expected
    assert fast.graph["_t"] == slow.graph["_t"] == 1

    initial_mean = Q(19, 64)
    gap = Q(_form(fast, C)) - initial_mean
    horizon = Q(3, 4)
    roots, contrasts = [], []
    for graph, expected_rate in ((fast, Q(1, 8)), (slow, Q(1, 16))):
        a, b, c = (Q(_form(graph, n)) for n in NODES)
        rate = Q(get_attr(graph.nodes[A], ALIAS_VF)) * Q(
            get_attr(graph.nodes[A], ALIAS_DNFR)
        )
        assert rate == expected_rate and (a + b) / 2 == initial_mean
        root = 2 * gap / rate
        assert root > 0 and a + rate * root < graph.graph["EPI_LATENT_MAX"]
        episode = execute_emission_episode(
            graph, (A,), duration=float(horizon), method="euler", n_jobs=1
        )
        assert episode.targets == (A,) and episode.nodes == NODES
        assert episode.exact_epi_before == (a, b, c)
        assert episode.exact_rates == (rate, 0, 0)
        assert episode.exact_epi_after == (a + rate * horizon, b, c)
        assert graph.graph["_t"] == episode.final_time == 1 + horizon
        assert read_grammar_state(graph.nodes[C]).history == ("AL", "IL", "EN")
        end_a, end_b, end_c = (Q(_form(graph, n)) for n in NODES)
        # Passive endpoint contrast: no second visit or EN is offered.
        contrast = (end_a + end_b) / 2 - end_c
        assert contrast == -gap + rate * horizon / 2
        roots.append(root)
        contrasts.append(contrast)

    assert roots == [16 * gap, 32 * gap]
    assert roots[0] < horizon < roots[1]
    assert contrasts[0] > 0 > contrasts[1]
    logging.getLogger(__name__).info(
        "Neutral delays %s; endpoint contrasts %s", roots, contrasts
    )
