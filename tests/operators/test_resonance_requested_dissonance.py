"""A new completed joint RA is the occasion for a single pressure decision."""

import pytest

from tests.operators import test_pressure_requested_dissonance as supplied
from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_VF
from tnfr.errors import TNFRValueError
from tnfr.operators import (
    Resonance,
    dissonance_selection,
    execute_pressure_requested_dissonance,
    execute_resonance_with_dissonance_decision,
)
from tnfr.operators.network_stage import STAGE_SCHEDULE_KEY, execute_neighbor_stage
from tnfr.operators.preconditions import OperatorPreconditionError

PAIR = renewal.PAIR


@pytest.fixture
def member_reads(monkeypatch):
    """Count decision reads, including repeated abstentions with no graph writes."""
    read_member = dissonance_selection._read_post_resonance_member
    reads = []

    def record_read(graph, node):
        reads.append(node)
        return read_member(graph, node)

    monkeypatch.setattr(
        dissonance_selection, "_read_post_resonance_member", record_read
    )
    return reads


def _effects(graph):
    # Compare deterministic, member-addressed effects between independent
    # preparations. Use the full checkpoint for before/after on a single graph.
    transfers = tuple(
        tuple(
            (event["from_node"], event["magnitude"])
            for event in graph.nodes[node].get("_oz_propagation", ())
        )
        for node in PAIR
    )
    return (
        renewal._forms(graph),
        renewal._values(graph, ALIAS_VF),
        renewal._values(graph, ALIAS_DNFR),
        transfers,
        graph.graph[STAGE_SCHEDULE_KEY],
        graph._last_operator_applied,
        graph.graph["_t"],
    )


@pytest.mark.parametrize(
    "pressures,targets,votes",
    [
        (supplied.UNIFORM, PAIR, supplied.NEITHER),
        (supplied.MIXED, PAIR[::-1], (False, True)),
        ((3 / 8, 3 / 8), PAIR, supplied.BOTH),
    ],
    ids=("abstain", "only-A-in-reverse-order", "both-request"),
)
def test_one_completion_matches_explicit_stages(
    pressures, targets, votes, member_reads
):
    # The first two preparations have the same mean but different decisions.
    graph = renewal._prepare(supplied.FORMS, pressures, 0.5)
    reference = renewal._prepare(supplied.FORMS, pressures, 0.5)
    for current in (graph, reference):
        del current.graph["GLYPH_FACTORS"]["OZ_dnfr_factor"]
    integrated = execute_resonance_with_dissonance_decision(
        graph, targets, request_below=0.4
    )
    assert tuple(member_reads) == targets
    member_reads.clear()
    standalone = execute_neighbor_stage(reference, Resonance(), targets)
    assert member_reads == []
    expected = execute_pressure_requested_dissonance(
        reference, targets, request_below=0.4
    )
    assert tuple(member_reads) == targets
    member_reads.clear()

    assert integrated.resonance == standalone
    renewal._stage(integrated.resonance, "RA")
    decision = integrated.decision
    assert decision == expected
    assert decision.targets == targets and decision.requests == votes
    assert decision.pressures == tuple(pressures[PAIR.index(n)] for n in targets)
    if any(votes):
        renewal._stage(decision.stage_result, "OZ")
        word = ("IL", "RA", "OZ")
    else:
        assert decision.stage_result is None
        word = ("IL", "RA")
    for current in (graph, reference):
        renewal._context(current, word, int(any(votes)))
        assert current.graph["_t"] == 0
    assert _effects(graph) == _effects(reference)

    # The result is detached data. Reading it twice supplies no second
    # occasion, including after a true abstention when RA is still latest.
    settled = renewal._checkpoint(graph)
    assert integrated.decision.requests == votes
    assert renewal._checkpoint(graph) == settled
    assert member_reads == []
    if not any(votes):
        # The just-completed genuine RA is still last for both. A new call
        # must attempt a fresh RA even when reusing the old result would
        # silently produce another abstention.
        graph.graph["RA_MAX_DISSONANCE"] = 3 / 8
        before_retry = renewal._checkpoint(graph)
        with pytest.raises(TNFRValueError, match="RA requires controlled dissonance"):
            execute_resonance_with_dissonance_decision(
                graph, targets, request_below=0.4
            )
        assert renewal._checkpoint(graph) == before_retry
        assert integrated.decision == expected
        assert member_reads == []


def test_separate_earlier_ra_histories_cannot_substitute_for_a_joint_completion(
    member_reads,
):
    graph = renewal._prepare(supplied.FORMS, supplied.MIXED, 0.5)
    for node in PAIR:
        result = execute_neighbor_stage(graph, Resonance(), (node,))
        assert result.glyph == "RA" and result.nodes_processed == 1
    renewal._context(graph, ("IL", "RA"), 0)
    # B's retained pressure still satisfies OZ but now exceeds RA admission.
    graph.graph["RA_MAX_DISSONANCE"] = supplied.MEAN
    before = renewal._checkpoint(graph)
    with pytest.raises(TNFRValueError, match="RA requires controlled dissonance"):
        execute_resonance_with_dissonance_decision(graph, PAIR, request_below=0.4)
    assert renewal._checkpoint(graph) == before
    assert member_reads == []

    manual = execute_pressure_requested_dissonance(graph, PAIR, request_below=0.4)
    assert tuple(member_reads) == PAIR
    assert manual.requests == supplied.ONLY_A
    renewal._stage(manual.stage_result, "OZ")
    renewal._context(graph, ("IL", "RA", "OZ"), 1)


def test_late_oz_refusal_preserves_the_completed_resonance():
    graphs = [renewal._prepare((3 / 8, 1 / 8), (3 / 8, 3 / 8), 0.5) for _ in range(2)]
    graph, reference = graphs
    for current in graphs:
        current.graph["GLYPH_FACTORS"]["RA_epi_diff"] = 0.25
    renewal._stage(execute_neighbor_stage(reference, Resonance(), PAIR), "RA")
    with pytest.raises(
        OperatorPreconditionError, match="Configured EPI floor not met"
    ) as caught:
        execute_resonance_with_dissonance_decision(graph, PAIR, request_below=0.4)
    assert caught.value.operator == "Dissonance"
    assert renewal._forms(graph) == (5 / 16, 3 / 16)
    renewal._context(graph, ("IL", "RA"), 0)
    assert _effects(graph) == _effects(reference)


@pytest.mark.parametrize("invalid", ("cut", "pair", "grammar"))
def test_invalid_handoff_input_precedes_resonance(invalid):
    graph = renewal._prepare(supplied.FORMS, supplied.MIXED, 0.5)
    if invalid == "grammar":
        graph.graph["GRAMMAR_CANON"] = {"enabled": False}
    targets = PAIR[:1] if invalid == "pair" else PAIR
    cut = 0.0 if invalid == "cut" else 0.4
    before = renewal._checkpoint(graph)
    with pytest.raises(ValueError):
        execute_resonance_with_dissonance_decision(graph, targets, request_below=cut)
    assert renewal._checkpoint(graph) == before


def test_sequential_resonance_override_cannot_open_a_decision(monkeypatch):
    graph = renewal._prepare(supplied.FORMS, supplied.MIXED, 0.5)

    def unexpected_execute(self, subject, node, **kwargs):
        pytest.fail(f"Joint decision invoked a sequential RA at {node!r}")

    monkeypatch.setattr(Resonance, "_execute", unexpected_execute)
    before = renewal._checkpoint(graph)
    with pytest.raises(ValueError):
        execute_resonance_with_dissonance_decision(graph, PAIR, request_below=0.4)
    assert renewal._checkpoint(graph) == before
