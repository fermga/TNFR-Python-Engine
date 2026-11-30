"""Observe how the receiver and its neighbors determine the neutral Reception time."""

import logging
from copy import deepcopy
from fractions import Fraction as Q
from unittest.mock import patch

import pytest

from tests.operators.test_emission_episode_admission import _form
from tests.operators.test_emission_triple_mutation import NODES, A, B, C, _triple
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_THETA, ALIAS_VF
from tnfr.dynamics.selectors import apply_native_operator_batch
from tnfr.metrics.sense_index import compute_Si
from tnfr.operators import _reception_kernel, execute_emission_episode
from tnfr.operators.grammar_debt import read_grammar_state


@pytest.mark.parametrize(
    (
        "receiver_form",
        "neighbor_form",
        "expected_root",
        "offered_delay",
        "expected_contrast",
        "expected_roundoff",
    ),
    [
        pytest.param(Q(41, 128), Q(11, 32), Q(1, 4), None, 0, 0, id="early-root"),
        pytest.param(Q(11, 32), Q(11, 32), Q(1, 2), None, 0, 0, id="late-root"),
        pytest.param(
            Q(11, 32),
            Q(11, 32),
            Q(1, 2),
            Q(1, 4),
            Q(-3, 128),
            Q(-1, 2**57),
            id="late-receiver-at-early-time",
        ),
        pytest.param(
            Q(11, 32),
            Q(25, 64),
            Q(1, 4),
            None,
            0,
            0,
            id="fixed-receiver-raised-neighbor",
        ),
    ],
)
def test_native_reception_reads_the_predicted_contrast(
    receiver_form,
    neighbor_form,
    expected_root,
    offered_delay,
    expected_contrast,
    expected_roundoff,
):
    graph = _triple(with_ac=True)
    graph.nodes[C]["EPI"] = float(receiver_form)
    baseline = deepcopy(dict(graph.nodes(data=True)))
    waits = deepcopy(graph.graph["history"])
    assert baseline[B]["EPI"] == Q(11, 32)
    graph.nodes[B]["EPI"] = float(neighbor_form)
    assert graph.nodes[A] == baseline[A] and graph.nodes[C] == baseline[C]
    assert graph.nodes[B] == {**baseline[B], "EPI": float(neighbor_form)}
    assert graph.graph["history"] == waits
    x_a, x_b, x_c = (Q(_form(graph, n)) for n in NODES)
    rates = tuple(
        Q(get_attr(graph.nodes[n], ALIAS_VF)) * Q(get_attr(graph.nodes[n], ALIAS_DNFR))
        for n in NODES
    )
    assert rates == (Q(3, 16), 0, 0)
    initial_contrast = (x_a + x_b) / 2 - x_c
    slope = (rates[0] + rates[1]) / 2 - rates[2]
    assert initial_contrast < 0 and slope == Q(3, 32)
    root = -initial_contrast / slope
    assert root == expected_root
    delay = root if offered_delay is None else offered_delay
    time = Q(graph.graph["_t"]) + delay

    episode = execute_emission_episode(
        graph, (A,), duration=float(delay), method="euler", n_jobs=1
    )
    forms = (x_a + rates[0] * delay, x_b, x_c)
    assert episode.targets == (A,) and episode.nodes == NODES
    assert episode.exact_epi_before == (x_a, x_b, x_c)
    assert episode.exact_rates == rates and episode.exact_epi_after == forms
    assert episode.final_time == graph.graph["_t"] == time
    assert read_grammar_state(graph.nodes[C]).history == ("AL", "IL")
    assert graph.graph["history"]["since_EN"][C] == 3
    compute_Si(graph, inplace=True, n_jobs=1)

    decisions, endpoints = [], []
    # The batch reports each returned action and its form change. Observe the
    # sealed read handed to the actual EN kernel to identify its input forms.
    with patch.object(
        _reception_kernel,
        "apply_reception_read_snapshot",
        wraps=_reception_kernel.apply_reception_read_snapshot,
    ) as integrate:
        apply_native_operator_batch(
            graph, graph.graph["history"], decision_trace=decisions, epi_trace=endpoints
        )
    integrate.assert_called_once()
    node, mix, read = integrate.call_args.args
    assert node.G is graph and node.n == read.node == C
    assert read.source_nodes is None and read.target_epi == x_c
    assert read.neighbors == tuple(graph[C])
    assert dict(zip(read.neighbors, read.neighbor_epi_values, strict=True)) == {
        A: forms[0],
        B: forms[1],
    }
    mean = (forms[0] + forms[1]) / 2
    assert read.neighbor_epi_mean == mean
    contrast = Q(read.neighbor_epi_mean) - Q(read.target_epi)
    assert contrast == expected_contrast == initial_contrast + slope * delay
    assert mix == graph.graph["GLYPH_FACTORS"]["EN_mix"] == 0.24145300700522387

    a, b, c = decisions
    assert tuple(row.node for row in decisions) == NODES
    assert tuple(row.applied_glyph for row in decisions) == ("ZHIR", "IL", "EN")
    assert all(
        row.status == "applied" and row.grammar_decision.allowed for row in decisions
    )
    assert a.selection.base_candidate == "ZHIR" and a.mutation_interval_committed
    assert a.selection.normalized_metrics[0] == pytest.approx(0.23632666129301907)
    assert a.mutation_certificate.observed_depi_dt == rates[0]
    assert get_attr(graph.nodes[A], ALIAS_THETA) == 1 / 4
    assert b.selection.base_candidate == "IL"
    assert c.requested_glyph == "EN" and c.lag_reason == "en_lag" and c.since_en == 4
    assert read_grammar_state(graph.nodes[C]).history == ("AL", "IL", "EN")

    (batch,) = endpoints
    assert batch.completed and batch.clock_preserved and batch.final.exact_time == time
    assert all(row.returned for row in batch.dispatches)
    en = batch.dispatches[-1]
    assert en.node == C and en.glyph == "EN" and en.before.exact_epi == forms
    actual = Q(_form(graph, C))
    assert en.after.exact_epi == (forms[0], forms[1], actual)
    assert actual - x_c == en.exact_increment[2]
    ideal = x_c + Q(mix) * contrast
    assert actual - ideal == expected_roundoff
    logging.getLogger(__name__).info(
        "t=%s, C read %s from %s, mean=%s, contrast=%s, EN mix=%r, "
        "C after=%r, exact roundoff=%s",
        time,
        read.neighbor_epi_values,
        read.neighbors,
        mean,
        contrast,
        mix,
        float(actual),
        actual - ideal,
    )
