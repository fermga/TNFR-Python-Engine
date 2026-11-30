"""Pressure contrast through OZ/NUL/UM/IL and the information in its receipts."""

import json
import math
from fractions import Fraction

import pytest

from tests.operators import test_adaptive_pooled_request as adaptive
from tests.operators import test_bilateral_second_return as previous
from tests.operators import test_elapsed_pooled_return as elapsed
from tests.operators import test_fifth_coherence_readout as fifth
from tests.operators import test_pooled_pair_memory as memory
from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tests.operators import test_recurrent_pooled_return as recurrent
from tests.operators import test_three_pressure_readout as three
from tnfr.alias import set_dnfr
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_VF
from tnfr.operators import (
    Coherence,
    Contraction,
    Coupling,
    Resonance,
    execute_resonance_with_dissonance_decision,
)
from tnfr.operators.emission_episode import execute_emission_episode
from tnfr.operators.network_stage import execute_coupling_stage, execute_neighbor_stage
from tnfr.research.directed_receipt_clock import directed_receipt_pooled_return

PAIR = renewal.PAIR
R = 1 / 64
D0 = elapsed.EARLIEST
U = math.ulp(D0)
V = math.ulp(three.TARGET)
COMMON = float.fromhex("0x1.86ed4b981e928p-1")
ARMS = (
    ("baseline", (0.0, 0.0), 0, False, (D0,), three.TARGET),
    ("balanced_exact", (-R, R), 0, False, (), three.ENTRY),
    ("balanced_one", (-R, R), 1, False, (D0 - 2 * U, D0, D0 + 2 * U), three.TARGET - V),
    ("balanced_read", (-R, R), 0, True, (D0,), three.TARGET),
    ("common_plus", (R, R), 0, False, (COMMON, COMMON + 2 * U), three.TARGET),
)


def _prefix():
    graph, gain = fifth._prepare(
        (0, 2), swap_forms=False, initial_clock=elapsed.CHART.coordinate(Fraction(0))
    )
    word, plans = ("IL",), (None, None)
    for cut, expected in enumerate(adaptive.PREFIX_DURATIONS, 1):
        start = graph.graph["_t"]
        word, vote, incoming, scores = memory._next_cut(graph, word, cut == 2)
        assert vote.requests == (cut in (1, 3),) * 2
        decisions = tuple(
            elapsed._local_choice(plan, p, receipt, gain, start, returned, form, score)
            for plan, p, receipt, returned, form, score in zip(
                plans,
                vote.pressures,
                incoming,
                renewal._values(graph, ALIAS_DNFR),
                renewal._forms(graph),
                scores,
                strict=True,
            )
        )
        assert tuple(d[2][0] for d in decisions) == (expected, expected)
        episode = previous._held_emission(graph, decisions[0][2][0], word)
        word += ("AL",)
        plans = tuple(d[1].memory for d in decisions)
        assert all(
            Fraction(p.end_clock) == elapsed.CHART.absolute(episode.final_time)
            for p in plans
        )
    return graph, gain, word, plans


def _predicted_stages(pre, gain):
    products = tuple(p * gain for p in pre)
    outgoing = tuple(product - p for product, p in zip(products, pre, strict=True))
    oz = tuple(math.fsum(pair) for pair in zip(products, outgoing[::-1], strict=True))
    nul = tuple(2 * p for p in oz)
    um = tuple(0.75 * p for p in nul)
    return outgoing, (oz, nul, um, tuple(0.5 * p for p in um))


def _admit_and_read(graph, word, gain, pre):
    cursors = tuple(len(graph.nodes[n]["_oz_propagation"]) for n in PAIR)
    stages = []
    handoff = execute_resonance_with_dissonance_decision(graph, PAIR, request_below=0.4)
    renewal._stage(handoff.resonance, "RA")
    vote = handoff.decision
    assert vote.pressures == pre and vote.requests == (True, True)
    renewal._stage(vote.stage_result, "OZ")
    incoming = tuple(
        recurrent._new_magnitude(graph.nodes[n], cursors[i], PAIR[1 - i])
        for i, n in enumerate(PAIR)
    )
    stages.append(renewal._values(graph, ALIAS_DNFR))
    renewal._pointwise(graph, Contraction())
    stages.append(renewal._values(graph, ALIAS_DNFR))
    renewal._stage(
        execute_coupling_stage(graph, Coupling(), PAIR, preserve_relations=True), "UM"
    )
    stages.append(renewal._values(graph, ALIAS_DNFR))
    cursor = len(graph.graph["IL_coherence_tracking"])
    renewal._pointwise(graph, Coherence(), phase_locking_coefficient=0.25)
    events = graph.graph["IL_coherence_tracking"][cursor:]
    assert [(e["node"], e["scope"], e["radius"]) for e in events] == [
        (n, "stage", 1) for n in PAIR
    ]
    readings = tuple(e["C_dispersion_local_after"] for e in events)
    stages.append(renewal._values(graph, ALIAS_DNFR))
    word += ("RA", "OZ", "NUL", "UM", "IL")
    renewal._context(graph, word, 0)
    outgoing, predicted = _predicted_stages(pre, gain)
    assert incoming == outgoing[::-1] and tuple(stages) == predicted
    return word, incoming, stages, readings


def _arm(deltas, tolerance, deliver, menu, final_form):
    graph, gain, word, plans = _prefix()
    start = graph.graph["_t"]
    assert elapsed.CHART.absolute(start) == Fraction(recurrent.FOURTH_END)
    original = renewal._values(graph, ALIAS_DNFR)
    assert original == recurrent.FOURTH_PRESSURES
    for n, p, delta in zip(PAIR, original, deltas, strict=True):
        if delta:
            assert Fraction(p + delta) == Fraction(p) + Fraction(delta)
            set_dnfr(graph, n, p + delta)
    pre = renewal._values(graph, ALIAS_DNFR)
    word, incoming, stages, readings = _admit_and_read(graph, word, gain, pre)
    assert graph.graph["_t"] == start
    returned = tuple(stages[-1])
    forms = renewal._forms(graph)
    assert forms == (three.ENTRY,) * 2
    assert renewal._values(graph, ALIAS_VF) == (0.5, 0.5)
    boundary = renewal._checkpoint(graph)
    if any(deltas):
        for plan, p, m, s, form in zip(
            plans, pre, incoming, returned, forms, strict=True
        ):
            with pytest.raises(ValueError, match="pre-decision pressure differs"):
                elapsed.CHART.recover(
                    memory=plan,
                    pre_decision_pressure=p,
                    incoming_magnitude=m,
                    gain=gain,
                    returned_pressure=s,
                    entry_form=form,
                    local=start,
                )
    observations = tuple(
        directed_receipt_pooled_return(
            pre_oz_pressure=p,
            incoming_magnitude=m,
            gain=gain,
            returned_pressure=s,
            entry_form=form,
            origin=start,
            observation_spacings=tolerance,
            dispersion=reading if deliver else None,
        )
        for p, m, s, form, reading in zip(
            pre, incoming, returned, forms, readings, strict=True
        )
    )
    assert renewal._checkpoint(graph) == boundary
    menus = tuple(o.certified_durations for o in observations)
    assert menus == (menu,) * 2
    choices = tuple(o.duration for o in observations)
    agreed = choices[0] if choices[0] is not None and choices[0] == choices[1] else None
    if deltas == (-R, R):
        assert readings == (float.fromhex("0x1.f1116c8004bcap-1"),) * 2
        if tolerance == 0 and not deliver:
            assert all(o.local_durations == () for o in observations)
        if deliver:
            assert tuple(o.compatible_pairs for o in observations) == (
                (returned,),
                (returned[::-1],),
            )
    pre_ra = None
    if agreed is not None:
        episode = execute_emission_episode(
            graph, PAIR, duration=agreed, method="euler", n_jobs=1
        )
        word += ("AL",)
        renewal._context(graph, word, 0)
        assert episode.exact_rates == tuple(Fraction(p) / 2 for p in returned)
        assert (
            episode.flow_result.all_positive_flow_intervals_binary64_held_pressure_identified
        )
        assert episode.flow_result.pressure_refresh_callback_invocations == 0
        assert Fraction(episode.final_time) - Fraction(start) == Fraction(agreed)
        pre_ra = renewal._forms(graph)
        assert (
            pre_ra
            == episode.exact_epi_after
            == tuple(three.ENTRY + agreed * (p / 2) for p in returned)
        )
        renewal._stage(
            execute_neighbor_stage(
                graph, Resonance(), PAIR, require_exact_operator=True
            ),
            "RA",
        )
        word += ("RA",)
    assert graph.graph["_t"] == (start + agreed if agreed is not None else start)
    assert renewal._forms(graph) == (final_form,) * 2
    renewal._context(graph, word, 0)
    assert (word.count("AL"), word.count("RA"), word.count("OZ")) == (
        4 + bool(agreed),
        5 + bool(agreed),
        3,
    )
    return dict(
        pre=pre,
        requests=(True, True),
        incoming=incoming,
        stages=stages,
        readings=readings,
        delivered=deliver,
        compatible=tuple(o.compatible_pairs for o in observations),
        donors=tuple(o.donor_pressures for o in observations),
        peer_returned=tuple(o.peer_returned_pressures for o in observations),
        private=tuple(o.local_durations for o in observations),
        menus=menus,
        choices=choices,
        tolerance=tolerance,
        start=start,
        end=graph.graph["_t"],
        pre_ra=pre_ra,
        final=renewal._forms(graph),
        word=word,
    )


def test_carry_contrast_through_directed_receipts(record_property):
    rows = {}
    for name, delta, tolerance, deliver, expected, final in ARMS:
        row = _arm(delta, tolerance, deliver, expected, final)
        rows[name] = row
        record_property(name, json.dumps(row))
    base, balanced = rows["baseline"], rows["balanced_exact"]
    for key in ("pre", "requests", "incoming", "stages", "readings", "start"):
        assert balanced[key] == rows["balanced_one"][key] == rows["balanced_read"][key]
    assert sum(map(Fraction, base["pre"])) == sum(map(Fraction, balanced["pre"]))
    for before, after in zip(base["stages"], balanced["stages"], strict=True):
        assert sum(map(Fraction, before)) == sum(map(Fraction, after))
    assert tuple(
        Fraction(p) - Fraction(b)
        for p, b in zip(balanced["stages"][-1], base["stages"][-1], strict=True)
    ) == (-Fraction(3, 256), Fraction(3, 256))
    assert balanced["incoming"][0] != balanced["incoming"][1]
    assert sum(map(Fraction, rows["common_plus"]["stages"][-1])) > sum(
        map(Fraction, base["stages"][-1])
    )


def test_each_private_receipt_has_an_indistinguishable_fifth_refusal():
    low, high = recurrent.FOURTH_PRESSURES
    a, b = low - R, high + R
    q = math.ulp(a)
    gain = (math.pi + 1) / math.pi
    start = recurrent.FOURTH_END - 2.5
    signal, states = _predicted_stages((a, b), gain)
    for pair, owner, expected in (
        ((a, b), 0, (D0,)),
        ((a, b - q), 0, ()),
        ((a + q, b), 1, ()),
    ):
        witness_signal, witness_states = _predicted_stages(pair, gain)
        assert pair[owner] == (a, b)[owner]
        assert witness_signal[1 - owner] == signal[1 - owner]
        assert witness_states[-1][owner] == states[-1][owner]
        grid = [D0 + k * U for k in range(-12, 13)]
        p1, p2 = witness_states[-1]
        pooled = [
            0.5 * (three.ENTRY + dt * (p1 / 2)) + 0.5 * (three.ENTRY + dt * (p2 / 2))
            for dt in grid
        ]
        assert pooled[0] < three.TARGET < pooled[-1]
        valid = tuple(
            t
            for t, y in zip(grid, pooled, strict=True)
            if y == three.TARGET
            and Fraction(start + t) == Fraction(start) + Fraction(t)
        )
        assert valid == expected


def test_directed_reader_rejects_a_score_unreachable_at_its_own_cut():
    low, high = recurrent.FOURTH_PRESSURES
    pressures = (low - R, high + R)
    gain = (math.pi + 1) / math.pi
    outgoing, stages = _predicted_stages(pressures, gain)
    inputs = dict(
        pre_oz_pressure=pressures[0],
        incoming_magnitude=outgoing[1],
        gain=gain,
        returned_pressure=stages[-1][0],
        entry_form=three.ENTRY,
        origin=recurrent.FOURTH_END - 2.5,
    )
    # An exact unit score would require equal returned pressures.
    with pytest.raises(ValueError):
        directed_receipt_pooled_return(**inputs, dispersion=1.0)
    with pytest.raises(ValueError):
        directed_receipt_pooled_return(**inputs, observation_spacings=2)
