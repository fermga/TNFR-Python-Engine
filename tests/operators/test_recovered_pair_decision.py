"""Test whether matched second returns choose the same next operator."""

import json

from tests.operators import test_bilateral_pooled_return as bilateral
from tests.operators import test_bilateral_second_return as previous
from tests.operators import test_fifth_coherence_readout as fifth
from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tests.operators import test_recurrent_pooled_return as recurrent
from tests.operators import test_three_pressure_readout as three
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_DNFR
from tnfr.operators import execute_resonance_with_dissonance_decision
from tnfr.operators.grammar_debt import read_grammar_state
from tnfr.research.pooled_receipt_clock import common_receipt_pooled_return

PAIR = renewal.PAIR


def _matched_return_and_decision(classes):
    offsets = tuple(three.INITIAL_OFFSETS[i] for i in classes)
    graph, gain = fifth._prepare(offsets, swap_forms=False)
    first_vote, _ = three._vote_and_suffix(graph)
    assert first_vote.requests == (True, True)
    renewal._context(graph, bilateral.PREFIX, 0)
    first = tuple(
        common_receipt_pooled_return(
            **bilateral._local_inputs(graph.nodes[node], gain, graph.graph["_t"])
        )
        for node in PAIR
    )
    first_duration = previous._agreed_duration(first)
    assert first_duration == bilateral.COMMON
    previous._held_emission(graph, first_duration, bilateral.PREFIX)

    second_vote, scores = three._vote_and_suffix(graph)
    assert second_vote.requests == (False, False)
    renewal._context(graph, previous.SILENT_PREFIX, 0)
    origin = graph.graph["_t"]
    choices = []
    for node, prior, score, entry in zip(
        PAIR, first, scores, renewal._forms(graph), strict=True
    ):
        member = graph.nodes[node]
        baseline = previous._silent_read(member, origin, prior.memory)
        pressure = get_attr(member, ALIAS_DNFR, strict=True)
        choices.append(three._choose(baseline, pressure, score, 0, entry, origin))
    duration = previous._agreed_duration(choices)
    assert duration == three.J
    episode = previous._held_emission(graph, duration, previous.SILENT_PREFIX)

    # The same commit closes the second AL and opens the third pressure vote.
    cursors = tuple(len(graph.nodes[n]["_oz_propagation"]) for n in PAIR)
    retained = renewal._values(graph, ALIAS_DNFR)
    handoff = execute_resonance_with_dissonance_decision(graph, PAIR, request_below=0.4)
    renewal._stage(handoff.resonance, "RA")
    decision = handoff.decision
    assert decision.targets == PAIR
    assert decision.pressures == retained == tuple(three.PRESSURES[i] for i in classes)
    assert decision.request_below == 0.4 and decision.requests == (True, True)
    renewal._stage(decision.stage_result, "OZ")
    word = previous.SILENT_PREFIX + ("AL", "RA", "OZ")
    renewal._context(graph, word, 1)

    # OZ preconditions captured the two actual post-RA forms before OZ wrote.
    contexts = tuple(graph.nodes[n]["_oz_precondition_context"] for n in PAIR)
    assert tuple(c["dnfr"] for c in contexts) == retained
    forms = tuple(c["epi"] for c in contexts)
    assert forms == renewal._forms(graph) == (three.TARGET,) * 2
    assert scores == (float(three.SCORES[1]),) * 2
    assert episode.final_time == graph.graph["_t"] == previous.SECOND_END
    incoming = tuple(
        recurrent._new_magnitude(graph.nodes[n], cursors[i], PAIR[1 - i])
        for i, n in enumerate(PAIR)
    )
    assert incoming == (recurrent.THIRD_MAGNITUDE,) * 2
    return {
        "classes": classes,
        "labels": PAIR,
        "form": tuple(x.hex() for x in forms),
        "clock": graph.graph["_t"].hex(),
        "duration": duration.hex(),
        "last_dispersion": tuple(x.hex() for x in scores),
        "middle_possible_peers": tuple(p.hex() for p in choices[1].possible_peers),
        "retained_pressures": tuple(p.hex() for p in decision.pressures),
        "request_below": decision.request_below.hex(),
        "requests": decision.requests,
        "joint_glyph": decision.stage_result.glyph,
        "incoming": tuple(x.hex() for x in incoming),
        "successor_pressures": tuple(
            p.hex() for p in renewal._values(graph, ALIAS_DNFR)
        ),
        "word": word,
        "u2_debt": tuple(read_grammar_state(graph.nodes[n]).u2_debt for n in PAIR),
    }


def test_matched_second_returns_choose_dissonance(record_property):
    slow_middle = _matched_return_and_decision((0, 1))
    record_property("slow_middle", json.dumps(slow_middle))
    fast_middle = _matched_return_and_decision((2, 1))
    record_property("fast_middle", json.dumps(fast_middle))

    for field in (
        "labels",
        "form",
        "clock",
        "duration",
        "last_dispersion",
        "middle_possible_peers",
        "request_below",
        "requests",
        "joint_glyph",
        "incoming",
        "word",
        "u2_debt",
    ):
        assert slow_middle[field] == fast_middle[field], field
    assert slow_middle["middle_possible_peers"] == (
        three.PRESSURES[0].hex(),
        three.PRESSURES[2].hex(),
    )
    lower = "0x1.2147d6daacb99p-1"
    upper = "0x1.2147d6daacb9ap-1"
    assert slow_middle["successor_pressures"] == (lower, upper)
    assert fast_middle["successor_pressures"] == (upper, upper)
