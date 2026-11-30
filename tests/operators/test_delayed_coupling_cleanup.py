"""Failure boundaries of the opt-in delayed Coupling research runner."""

from types import SimpleNamespace

import pytest

from tests.operators.test_dissonance_arrival_selection import _prepare_offer
from tests.operators.test_emission_triple_mutation import A, B, C
from tnfr.operators.dissonance_selection import BatchArrivalDecision
from tnfr.research import delayed_coupling as law


@pytest.fixture
def path():
    graph = _prepare_offer(1 / 2)
    graph.remove_edge(A, B)
    graph.nodes[B]["theta"] = 0.0
    return graph


def test_foreign_sample_survives_collision(path, monkeypatch):
    sample = (C, 0.25, 0.5)
    path.nodes[B][law._SAMPLE] = sample
    monkeypatch.setattr(
        law,
        "execute_batch_arrival_decision",
        lambda *a, **kw: pytest.fail("unexpected batch"),
    )
    with pytest.raises(ValueError, match="fresh register"):
        law.run_delayed_coupling(path, nonform=0.7)
    assert path.nodes[B][law._SAMPLE] is sample
    assert law._SAMPLE not in path.nodes[A] and law._SAMPLE not in path.nodes[C]


def test_batch_failure_releases_samples_and_preserves_prefix(path, monkeypatch):
    def fail_batch(graph, *, decision_trace):
        for leaf in (A, B):
            assert graph.nodes[leaf][law._SAMPLE] == (
                C,
                graph.nodes[C]["EPI"],
                graph.nodes[leaf]["EPI"],
            )
        assert law._SAMPLE not in graph.nodes[C]
        graph.nodes[A]["delta_nfr"] = 0.125
        raise RuntimeError("simulated batch failure")

    monkeypatch.setattr(law, "execute_batch_arrival_decision", fail_batch)
    with pytest.raises(RuntimeError, match="simulated batch failure"):
        law.run_delayed_coupling(path, nonform=0.7)
    assert path.nodes[A]["delta_nfr"] == 0.125
    assert all(law._SAMPLE not in data for _, data in path.nodes(data=True))


def test_coupling_failure_restores_post_batch_state(path, monkeypatch):
    def completed_batch(graph, *, decision_trace):
        graph.nodes[A]["delta_nfr"] = 0.125
        decision_trace.extend(
            SimpleNamespace(node=n, applied_glyph=g)
            for n, g in ((A, "RA"), (B, "IL"), (C, "RA"))
        )
        return BatchArrivalDecision(())

    def refresh(graph, **kwargs):
        graph.nodes[B]["Si"] = 0.25

    def fail_stage(graph, operator, targets, **kwargs):
        assert targets == (B,) and graph.nodes[B]["Si"] == 0.25
        graph.add_edge(A, B, weight=1.0)
        graph.nodes[B]["delta_nfr"] = 0.0625
        raise RuntimeError("simulated UM failure")

    old_b = dict(path.nodes[B])
    monkeypatch.setattr(law, "execute_batch_arrival_decision", completed_batch)
    monkeypatch.setattr(law, "compute_Si", refresh)
    edge = SimpleNamespace(left=B, right=A, weight=1.0)
    monkeypatch.setattr(
        law, "propose_coupling_stage", lambda *a, **kw: SimpleNamespace(edges=(edge,))
    )
    monkeypatch.setattr(law, "execute_coupling_stage", fail_stage)
    with pytest.raises(RuntimeError, match="simulated UM failure"):
        law.run_delayed_coupling(path, nonform=0.7)
    assert path.nodes[A]["delta_nfr"] == 0.125
    assert path.nodes[B] == old_b and not path.has_edge(A, B)
    assert all(law._SAMPLE not in data for _, data in path.nodes(data=True))
