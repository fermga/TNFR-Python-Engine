"""Audit the middle member's native state with the later IL scores masked."""

import importlib
import json
from datetime import datetime, timezone

from tests.operators import test_bilateral_pooled_return as bilateral
from tests.operators import test_bilateral_second_return as previous
from tests.operators import test_fifth_coherence_readout as fifth
from tests.operators import test_pooled_pair_memory as memory
from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tests.operators import test_recurrent_pooled_return as recurrent
from tests.operators import test_three_pressure_readout as three
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_EMISSION_TIMESTAMP
from tnfr.operators import Coherence
from tnfr.utils._structural_signature import structural_proof_signature

PAIR = renewal.PAIR
WALL_STAMP = datetime(2000, 1, 1, tzinfo=timezone.utc)


class _MatchedWallClock:
    @staticmethod
    def now(tz):
        return WALL_STAMP.astimezone(tz)


def _observe(graph):
    member = graph.nodes["B"]
    # The exact signature preserves float bits and nested container structure.
    # Names and readable field values are retained separately as audit evidence.
    signature = structural_proof_signature(member, identity_sensitive=False)
    stamp = get_attr(member, ALIAS_EMISSION_TIMESTAMP, strict=True, conv=str)
    assert (
        member["_structural_lineage"]["origin"] == member["_emission_origin"] == stamp
    )
    assert stamp == WALL_STAMP.isoformat()
    evidence = {
        "clock": graph.graph["_t"].hex(),
        "pressures": tuple(p.hex() for p in renewal._values(graph, ALIAS_DNFR)),
        "middle": {key: repr(value) for key, value in sorted(member.items())},
    }
    return signature, evidence


def _run_arm(offsets, monkeypatch):
    graph, gain = fifth._prepare(offsets, swap_forms=False)
    plans = (None, None)
    word = ("IL",)
    snapshots = {}
    proposals = []
    original_pointwise = renewal._pointwise

    # Intercept the test driver only. The real graph operation and all native
    # writes run once, in their original order, with their original arguments.
    def observe_around_il(target, operator, **options):
        audited = cut >= 3 and isinstance(operator, Coherence)
        if audited:
            snapshots[f"before_{cut}"] = _observe(target)
        result = original_pointwise(target, operator, **options)
        if audited:
            snapshots[f"after_{cut}"] = _observe(target)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(renewal, "_pointwise", observe_around_il)
        for cut in range(1, 6):
            word, vote, receipts, scores = memory._next_cut(graph, word, cut == 2)
            assert vote.requests == (cut in (1, 3, 5),) * 2
            origin = graph.graph["_t"]
            base = tuple(
                recurrent._local_proposal(graph.nodes[n], plan, p, d, gain, origin)
                for n, plan, p, d in zip(
                    PAIR, plans, vote.pressures, receipts, strict=True
                )
            )
            choices = base
            if cut == 2:
                assert scores == (float(three.SCORES[1]),) * 2
                choices = tuple(
                    three._choose(clock, p, score, 0, entry, origin)
                    for clock, p, score, entry in zip(
                        base,
                        renewal._values(graph, ALIAS_DNFR),
                        scores,
                        renewal._forms(graph),
                        strict=True,
                    )
                )
            else:
                assert scores == (None, None)
            assert tuple(c.duration for c in choices) == tuple(c.duration for c in base)
            duration = previous._agreed_duration(choices)
            proposals.append(tuple(c.duration for c in choices))
            if cut == 5:
                assert all(
                    not c.certified_durations and c.reason == "unrepresentable_clock"
                    for c in base
                )
                break
            assert (
                duration
                == (bilateral.COMMON, three.J, recurrent.THIRD, recurrent.FOURTH)[
                    cut - 1
                ]
            )
            episode = previous._held_emission(graph, duration, word)
            word += ("AL",)
            plans = tuple(c.memory for c in base)
            assert all(
                p is not None and episode.final_time == p.end_clock for p in plans
            )
    assert graph.graph["_t"] == recurrent.FOURTH_END
    assert renewal._forms(graph) == (three.ENTRY,) * 2
    assert (word.count("AL"), word.count("RA"), word.count("OZ")) == (4, 5, 3)
    assert list(snapshots) == [
        "before_3",
        "after_3",
        "before_4",
        "after_4",
        "before_5",
        "after_5",
    ]
    return snapshots, {"proposals": proposals, "word": word}


def test_middle_native_record_with_third_fourth_and_fifth_scores_masked(
    monkeypatch, record_property
):
    # First AL writes UTC metadata to node storage. Match the external wall
    # clock across arms without changing the graph's structural clock.
    episode_module = importlib.import_module("tnfr.operators.emission_episode")
    monkeypatch.setattr(episode_module, "datetime", _MatchedWallClock)
    arms = []
    for name, offsets in (("slow_middle", (0, 2)), ("fast_middle", (3, 2))):
        snapshots, run = _run_arm(offsets, monkeypatch)
        nested = {label: evidence for label, (_, evidence) in snapshots.items()}
        record_property(name, json.dumps({**run, "checkpoints": nested}))
        arms.append(snapshots)

    mixed, diagonal = arms
    for label, (signature, observed) in mixed.items():
        other_signature, other = diagonal[label]
        assert signature == other_signature, f"B's stored state differs at {label}"
        assert observed["clock"] == other["clock"]
        assert observed["middle"] == other["middle"]
        low, high = observed["pressures"]
        assert float.fromhex(low) < float.fromhex(high)
        assert other["pressures"] == (high, high)
