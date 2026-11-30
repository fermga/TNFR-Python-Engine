"""Bracket the change in neighbor contrast during a supplied shared Emission."""

from fractions import Fraction as Q

import pytest

from tests.operators import test_native_pair_reception_recovery as recovery
from tests.operators.test_emission_episode_admission import _form
from tests.operators.test_joint_emission_onset import _state
from tnfr.constants import get_param
from tnfr.operators import execute_emission_episode
from tnfr.operators._reception_kernel import capture_reception_read_snapshot
from tnfr.operators.grammar_debt import read_grammar_state
from tnfr.operators.network_stage import _detached_stage_graph

A, C = recovery.A, recovery.C
RATES = {A: Q(1, 4), C: Q(1170698040742801, 2**57)}
ORIGIN = Q(9, 8)
EARLY, LATE = Q(1, 4), Q(1, 2)


def _neighbor_contrasts(graph, forms):
    """Observe the two live input fields without invoking Reception."""
    before = _state(graph)
    assert graph.number_of_edges() == 1 and graph[A][C]["weight"] == 1
    contrasts = {}
    for node, peer in ((A, C), (C, A)):
        read = capture_reception_read_snapshot(graph, node, track_sources=False)
        assert read.node == node and read.neighbors == (peer,)
        assert read.target_epi == _form(graph, node) == forms[node]
        assert read.neighbor_epi_values == (forms[peer],)
        assert read.neighbor_epi_mean == forms[peer]
        contrasts[node] = Q(read.neighbor_epi_mean) - Q(read.target_epi)
    assert contrasts[A] == -contrasts[C]
    assert _state(graph) == before
    return contrasts


@pytest.mark.parametrize(
    ("source_first", "initial_a", "initial_c", "root_numerator", "a_roundoff"),
    [
        (False, 0.2568171063904888, 0.34753275908575204, 13073503349601880, Q(0)),
        (True, 0.24762568908451751, 0.3383413417797807, 13073503349601876, Q(1, 2**55)),
    ],
    ids=("A-then-C", "C-then-A"),
)
def test_supplied_shared_emission_reverses_pair_contrast(
    source_first, initial_a, initial_c, root_numerator, a_roundoff
):
    origin = recovery._prepare(source_first)
    batch, _ = recovery._receive(origin, recovery.DEFAULT_MIX)
    nodes = tuple(origin)
    initial = {A: Q(initial_a), C: Q(initial_c)}
    assert tuple(event.glyph for event in batch.dispatches) == ("EN", "EN")
    assert batch.final.exact_epi == tuple(initial[n] for n in nodes)
    assert Q(origin.graph["_t"]) == ORIGIN
    cut = _state(origin)
    coords = recovery._coordinates(origin)
    grammar = {n: read_grammar_state(origin.nodes[n]) for n in nodes}
    history_window = get_param(origin, "GLYPH_HYSTERESIS_WINDOW")
    assert history_window > 0
    idle = _detached_stage_graph(origin)
    idle_cut = _state(idle)
    initial_contrasts = _neighbor_contrasts(idle, initial)
    assert initial_contrasts[A] > 0
    root = initial_contrasts[A] / (RATES[A] - RATES[C])
    assert root == Q(root_numerator, 34858098978221167)
    assert Q(float(root)) != root and Q(float(ORIGIN + root)) != ORIGIN + root
    assert initial[A] + root * RATES[A] == initial[C] + root * RATES[C]
    ceiling = Q(origin.graph["EPI_LATENT_MAX"])
    assert ceiling == Q(1, 2)
    assert EARLY < root < LATE < min((ceiling - initial[n]) / RATES[n] for n in nodes)

    for delay, c_roundoff in ((EARLY, Q(15, 2**59)), (LATE, -Q(1, 2**58))):
        branch = _detached_stage_graph(origin)
        assert _neighbor_contrasts(branch, initial) == initial_contrasts
        episode = execute_emission_episode(
            branch, nodes, duration=float(delay), method="euler", n_jobs=1
        )
        assert episode.nodes == episode.targets == nodes
        assert episode.start_time == ORIGIN
        assert episode.final_time == branch.graph["_t"] == ORIGIN + delay
        assert episode.exact_rates == tuple(RATES[n] for n in nodes)
        assert episode.exact_epi_before == tuple(initial[n] for n in nodes)
        flow = episode.flow_result
        assert flow.events == () and flow.pressure_refresh_callback_invocations == 0
        assert flow.all_positive_flow_intervals_binary64_held_pressure_identified
        (interval,) = flow.flow_interval_evidence
        assert interval.resolved_substeps == 1

        ideal = {n: initial[n] + delay * RATES[n] for n in nodes}
        represented = {A: ideal[A] + a_roundoff, C: ideal[C] + c_roundoff}
        assert episode.exact_epi_after == tuple(represented[n] for n in nodes)
        contrast = _neighbor_contrasts(branch, represented)[A]
        ideal_gap = initial_contrasts[A] - delay * (RATES[A] - RATES[C])
        assert contrast - ideal_gap == c_roundoff - a_roundoff
        assert contrast * (root - delay) > 0

        assert branch.graph["history"]["since_AL"] == {A: 1, C: 2}
        assert branch.graph["history"]["since_EN"] == {A: 0, C: 0}
        after = recovery._coordinates(branch)
        for n in nodes:
            assert initial[n] < represented[n] < ceiling
            assert after[n][:3] == coords[n][:3] and after[n][3] == coords[n][3] + 1
            recorded = read_grammar_state(branch.nodes[n])
            assert recorded.operator_step == grammar[n].operator_step + 1
            assert recorded.history == (*grammar[n].history, "AL")[-history_window:]
        assert _state(origin) == cut

    assert idle.graph["_t"] == ORIGIN
    assert _neighbor_contrasts(idle, initial) == initial_contrasts
    assert _state(idle) == idle_cut and _state(origin) == cut
