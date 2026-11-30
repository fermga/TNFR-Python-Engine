"""Read-only contracts on two supplied levels of one post-EN reference row."""

from fractions import Fraction as Q

import pytest

from tests.operators import test_emission_episode_admission as admission
from tnfr.errors import TNFRValueError
from tnfr.operators._operator_growth_trigger import _read_operator_growth_input
from tnfr.operators.emission_episode import _admit_emission_episode
from tnfr.operators.grammar_debt import reset_grammar_state_from_history
from tnfr.operators.grammar_dynamics import _check_violations
from tnfr.operators.native_emission_window import NativeEmissionWindowGrowth


@pytest.fixture(params=[Q(1, 2), Q(1)], ids=["halfway", "full"])
def recovery(request):
    """Supply endpoints analytically; no flow, selector or dispatch is run."""
    fraction = request.param
    start = (Q(1285, 4096), Q(3077, 8192))
    reference_b = Q(7, 16)
    rates = (Q(5, 1024), Q(1, 8))
    duration = fraction * (reference_b - start[1]) / rates[1]
    flow = tuple(rate * duration for rate in rates)
    held = (start[0] + flow[0], start[1] + flow[1])
    # RA mixes the two held forms equally on A. IL leaves B's form intact.
    final = ((held[0] + held[1]) / 2, held[1])
    jump = (final[0] - held[0], Q(0))
    net = (final[0] - start[0], final[1] - start[1])
    report = NativeEmissionWindowGrowth(
        nodes=admission.NODES,
        exact_start_time=Q(1),
        exact_end_time=1 + duration,
        exact_duration=duration,
        exact_epi_before=start,
        exact_epi_after=final,
        exact_flow_increment=flow,
        exact_jump_increment=jump,
        exact_jump_variation=tuple(map(abs, jump)),
        exact_net_increment=net,
        exact_net_growth_rate=tuple(increment / duration for increment in net),
    )
    graph = admission._graph()
    graph.graph.update(_t=float(1 + duration), ZHIR_THRESHOLD_XI=1.0)
    for counts in graph.graph["history"].values():
        counts.update(dict.fromkeys(admission.NODES, 2))
    for node, form, capacity, pressure, word in zip(
        admission.NODES,
        final,
        (2.5, 4.0),
        (1 / 256, 1 / 64),
        (("IL", "AL", "RA", "AL", "RA"), ("IL", "AL", "IL", "EN", "AL", "IL")),
        strict=True,
    ):
        data = graph.nodes[node]
        data.update(
            EPI=float(form),
            nu_f=capacity,
            delta_nfr=pressure,
            glyph_history=list(word),
            _emission_activated=True,
            _structural_lineage={"activation_count": 2},
        )
        reset_grammar_state_from_history(data)
    return fraction, graph, report


def test_recovery_levels_have_distinct_growth_inputs_and_same_grammar(recovery):
    fraction, graph, report = recovery
    # This reader consumes a detached accounting projection. Only a real source
    # could authorize a stage; this test supplies no source and issues no gate.
    a, b = (
        _read_operator_growth_input(graph, node, report) for node in admission.NODES
    )
    assert a.exact_rate == (Q(389, 2048) if fraction == Q(1, 2) else Q(261, 2048))
    assert b.exact_rate == Q(1, 8)
    for item in (a, b):
        assert item.exact_rate < item.exact_xi == 1
        allowed, violations = _check_violations(graph, item.node, "ZHIR")
        assert not allowed
        assert "U4b" in {v.rule for v in violations if v.severity == "error"}


@pytest.mark.parametrize("offer", [Q(1, 2), Q(1), Q(5, 4), Q(1531, 1024)])
def test_same_future_al_offer_reads_different_headroom(recovery, offer):
    fraction, graph, report = recovery
    headroom_duration = Q(1531, 1024) if fraction == Q(1, 2) else Q(1)
    rate_a, rate_b = Q(5, 512), Q(1, 16)
    a, b = report.exact_epi_after
    assert a + offer * rate_a < Q(1, 2)
    assert b + headroom_duration * rate_b == Q(1, 2)

    def admit():
        return _admit_emission_episode(
            graph,
            admission.NODES,
            duration=float(offer),
            method="euler",
            n_jobs=1,
            window=None,
        )

    if offer < headroom_duration:
        _, _, _, proposals, rates, _, _ = admit()
        assert rates == (rate_a, rate_b)
        assert tuple(Q(item.payload.epi_after) for item in proposals) == (
            a + offer * rate_a,
            b + offer * rate_b,
        )
    else:
        with pytest.raises(TNFRValueError, match="AL requires latent state") as error:
            admit()
        assert Q(error.value.context["epi"]) == b + offer * rate_b
        assert error.value.context["epi_threshold"] == 0.5

    assert Q(graph.graph["_t"]) == report.exact_end_time
    assert tuple(Q(graph.nodes[n]["EPI"]) for n in admission.NODES) == (a, b)
    assert all(
        graph.nodes[n]["_structural_lineage"]["activation_count"] == 2
        for n in admission.NODES
    )
