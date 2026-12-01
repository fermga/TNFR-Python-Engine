"""Failure boundaries for the opt-in Resonance to Coupling response."""

import pytest

from tests.operators.test_dissonance_arrival_selection import _prepare_offer
from tests.operators.test_emission_triple_mutation import A, B, C
from tnfr.operators.dissonance_selection import BatchArrivalDecision
from tnfr.operators.grammar_types import StructuralGrammarError
from tnfr.operators.preconditions import OperatorPreconditionError
from tnfr.research import resonance_coupling as law


@pytest.fixture
def path():
    graph = _prepare_offer(1 / 2)
    graph.remove_edge(A, B)
    return graph


def _stub_batch(monkeypatch, marked, *, fail=False):
    def batch(graph, *, decision_trace, leaf_resonance_changes):
        assert leaf_resonance_changes == {A: False, B: False}
        graph.nodes[C]["delta_nfr"] = 0.125
        for leaf in marked:
            leaf_resonance_changes[leaf] = True
        if fail:
            raise RuntimeError("batch cleanup failed")
        return BatchArrivalDecision(())

    monkeypatch.setattr(law, "_execute_batch_arrival_decision", batch)


@pytest.mark.parametrize(
    "cause,status",
    [
        (RuntimeError("UM execution failed"), None),
        (
            StructuralGrammarError(rule="U1", candidate="UM", message="test veto"),
            "grammar_rejected",
        ),
        (OperatorPreconditionError("Coupling", "test veto"), "precondition_rejected"),
    ],
)
def test_failed_request_rolls_back_to_the_completed_batch(
    path, monkeypatch, cause, status
):
    _stub_batch(monkeypatch, (A,))
    path.nodes[B]["Si"] = 0.75
    old_history = tuple(path.nodes[A]["glyph_history"])
    old_edges = tuple(path.edges(data="weight"))

    def refresh(graph, **kwargs):
        graph.nodes[B]["Si"] = 0.25

    def fail_stage(graph, operator, targets, **kwargs):
        assert targets == (A,) and graph.nodes[B]["Si"] == 0.25
        graph.add_edge(A, B, weight=0.5)
        graph.nodes[A]["glyph_history"].append("UM")
        raise cause

    monkeypatch.setattr(law, "compute_Si", refresh)
    monkeypatch.setattr(law, "execute_coupling_stage", fail_stage)
    if status is None:
        with pytest.raises(RuntimeError, match="UM execution failed"):
            law.run_resonance_coupling(path)
    else:
        result = law.run_resonance_coupling(path)
        assert result.status == status and result.requests == (A,)
        assert result.source == A and result.stage is None

    assert tuple(path.edges(data="weight")) == old_edges
    assert tuple(path.nodes[A]["glyph_history"]) == old_history
    assert path.nodes[B]["Si"] == 0.75
    assert path.nodes[C]["delta_nfr"] == 0.125


@pytest.mark.parametrize("batch_fails", [False, True])
def test_ambiguous_or_unfinished_batch_cannot_spend_a_request(
    path, monkeypatch, batch_fails
):
    _stub_batch(monkeypatch, (A, B), fail=batch_fails)

    def unexpected(*args, **kwargs):
        pytest.fail("a response requires a unique request and completed batch")

    monkeypatch.setattr(law, "compute_Si", unexpected)
    monkeypatch.setattr(law, "execute_coupling_stage", unexpected)
    if batch_fails:
        with pytest.raises(RuntimeError, match="batch cleanup failed"):
            law.run_resonance_coupling(path)
    else:
        result = law.run_resonance_coupling(path)
        assert result.status == "ambiguous_requests"
        assert result.requests == (A, B)
        assert result.source is None and result.stage is None
    assert path.nodes[C]["delta_nfr"] == 0.125 and not path.has_edge(A, B)


@pytest.mark.parametrize("backend", ["vectorized", "fallback"])
def test_one_synthetic_request_refreshes_owned_si_before_um(monkeypatch, backend):
    """Trace the response wiring without an acquisition, cut, visit or real UM."""
    from types import SimpleNamespace

    import networkx as nx

    from tnfr.alias import get_attr
    from tnfr.config import inject_defaults
    from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_SI, ALIAS_VF
    from tnfr.metrics import sense_index
    from tnfr.metrics.trig_cache import get_trig_cache

    graph = nx.path_graph(3)
    inject_defaults(graph)
    graph.graph.update(
        GRAMMAR_CANON={"enabled": True},
        GRAMMAR_REJECTION_MODE="raise",
        VALIDATE_OPERATOR_PRECONDITIONS=True,
    )
    for node in graph:
        graph.nodes[node].update(theta=0.3 * node, EPI=0.1)
        graph.nodes[node][ALIAS_VF[0]] = 1.0
        graph.nodes[node][ALIAS_DNFR[0]] = 0.1 * node
    if backend == "fallback":
        monkeypatch.setattr(sense_index, "np", None)
    else:
        pytest.importorskip("numpy")
    expected = sense_index.compute_Si(graph, inplace=False, n_jobs=1)
    exposed = get_trig_cache(graph)
    try:
        exposed.cos[0] = 99.0
    except TypeError:
        pass

    def batch(graph, *, decision_trace, leaf_resonance_changes):
        leaf_resonance_changes[0] = True
        return BatchArrivalDecision(())

    paths = []

    def read(graph, *, inplace, n_jobs):
        profile = {}
        result = sense_index.compute_Si(
            graph, inplace=inplace, n_jobs=n_jobs, profile=profile
        )
        paths.append(profile["path"])
        return result

    def observe(graph, operator, targets, **kwargs):
        assert targets == (0,)
        assert {
            node: get_attr(graph.nodes[node], ALIAS_SI) for node in graph
        } == pytest.approx(expected)
        return SimpleNamespace(
            glyph="UM", schedule=law.TWO_PHASE_JACOBI, nodes_processed=1
        )

    monkeypatch.setattr(law, "_execute_batch_arrival_decision", batch)
    monkeypatch.setattr(law, "compute_Si", read)
    monkeypatch.setattr(law, "execute_coupling_stage", observe)
    assert law.run_resonance_coupling(graph).status == "executed"
    assert paths == [backend]
