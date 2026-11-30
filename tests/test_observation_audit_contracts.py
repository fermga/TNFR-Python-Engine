"""Independent observations and work bounds from the engine optimization audit."""

import math
from fractions import Fraction

import networkx as nx
import numpy as np
import pytest

from tnfr.constants.aliases import ALIAS_EPI, ALIAS_SI, ALIAS_VF
from tnfr.dynamics import unified_mathematical_cache_orchestrator as dispatch
from tnfr.dynamics.structural_cache import StructuralCoherenceCache
from tnfr.metrics.coherence import coherence_matrix
from tnfr.metrics.sense_index import compute_Si, compute_Si_node
from tnfr.metrics.trig_cache import get_trig_cache
from tnfr.mathematics import BEPIElement
from tnfr.types import ensure_bepi, serialize_bepi, serialize_bepi_json
from tnfr.multiscale.hierarchical import HierarchicalTNFRNetwork, ScaleDefinition
from tnfr.parallel.distributed import (
    _compute_si_chunk,
    _merge_si_chunks,
    _prepare_si_chunks,
)
from tnfr.physics.canonical import (
    compute_structural_potential,
    compute_structural_potential_report,
)


def test_dispatch_owner_cold_warm_mutations_force_and_unavailable(monkeypatch):
    graph = nx.path_graph(6)
    for _, data in graph.nodes(data=True):
        data.update(EPI=0.2, theta=0.0, nu_f=1.0, delta_nfr=0.0)
    graph.graph["_t"] = 7.0
    engine = dispatch.TNFRUnifiedMathematicalCacheOrchestrator(
        enable_predictive_prefetch=False, enable_adaptive_topology=False
    )
    engine.structural_cache = StructuralCoherenceCache()
    monkeypatch.setattr(dispatch, "_global_orchestrator", engine)

    def query(graph):
        return dispatch.orchestrate_tnfr_computation(graph, "structural_potential")

    cold, first = query(graph)
    cold.phi_s[4] = -7
    warm, second = query(graph)
    assert (
        warm.phi_s[4] == 0
        and first["total_cache_misses"] == second["total_cache_hits"] == 1
    )
    assert engine.get_orchestration_statistics()["cache_hits"] == 1
    assert first["elapsed_seconds"] >= 0 and first["total_time_saved"] == 0
    graph.nodes[5]["delta_nfr"] = 1
    assert query(graph)[0].phi_s[4] == 1

    def rewire(g):
        g.remove_edge(0, 1)
        g.add_edge(0, 2)

    def reorder(g):
        data = dict(g.nodes[0])
        neighbors = tuple(g.edges(0, data=True))
        g.remove_node(0)
        g.add_node(0, **data)
        g.add_edges_from(neighbors)

    for change in (
        lambda g: g.nodes[5].update(theta=1e-5),
        lambda g: g.edges[4, 5].update(weight=2.0),
        rewire,
        reorder,
    ):
        change(graph)
        observed, counters = query(graph)
        assert counters["total_cache_misses"] == 1
        expected = StructuralCoherenceCache().get_structural_fields(
            graph, force_recompute=True
        )
        for field in (
            "phi_s",
            "grad_phi",
            "k_phi",
            "xi_c",
            "coherence",
            "phase_sync",
            "state_time",
            "topology_hash",
            "spectral_basis_signature",
            "coordination_nodes",
        ):
            assert getattr(observed, field) == getattr(expected, field)
        for field in ("eigenvalues", "eigenvectors"):
            np.testing.assert_equal(getattr(observed, field), getattr(expected, field))
        assert tuple(observed.phi_s) == tuple(graph)
    clone = graph.copy()
    clone.nodes[5]["delta_nfr"] = 3.0
    assert query(clone)[0].phi_s == compute_structural_potential(clone)
    _, forced = dispatch.orchestrate_tnfr_computation(
        graph, "structural_fields", force_recompute=True
    )
    assert forced["total_cache_misses"] == 1
    before = engine.get_orchestration_statistics()
    with pytest.raises(ValueError, match="unsupported"):
        dispatch.orchestrate_tnfr_computation(graph, "unknown")
    with pytest.raises(ValueError, match="parameters"):
        dispatch.orchestrate_tnfr_computation(graph, "structural_fields", {"alpha": 3})
    engine.structural_cache = None
    with pytest.raises(RuntimeError, match="unavailable"):
        query(graph)
    assert (
        engine.get_orchestration_statistics()["cache_misses"] == before["cache_misses"]
    )


@pytest.mark.parametrize(
    "name", ["__phi_s_rmae__", "__phi_s_fallback_exact__", "__phi_s_landmark_ratio__"]
)
@pytest.mark.parametrize("reverse", [False, True])
def test_landmark_diagnostics_never_replace_a_node(name, reverse):
    nodes = [name, "source"] if not reverse else ["source", name]
    graph = nx.path_graph(nodes)
    graph.nodes["source"]["delta_nfr"] = 3.0
    exact = {name: 3.0, "source": 0.0}
    opts = dict(landmark_ratio=0.5, validate=True, error_epsilon=0, max_refinements=0)
    assert compute_structural_potential(graph) == exact
    result = compute_structural_potential_report(graph, **opts)
    assert result.potential == exact and result.diagnostics.rmae == 0
    result.potential[name] = -1
    assert compute_structural_potential_report(graph, **opts).potential == exact
    with pytest.raises(ValueError, match="compute_structural_potential_report"):
        compute_structural_potential(graph, **opts)


def test_trig_mutation_and_warm_support_pass(monkeypatch):
    from tnfr.utils import cache

    graph = nx.path_graph(2)
    nx.set_node_attributes(graph, 0.0, "theta")
    graph.graph["SI_WEIGHTS"] = {"alpha": 0, "beta": 1, "gamma": 0}
    assert compute_Si(graph, inplace=False) == {0: 1.0, 1: 1.0}
    view = get_trig_cache(graph)
    for name in ("cos", "sin", "theta", "theta_checksums", "index"):
        getattr(view, name).clear()
    for name in ("cos_values", "sin_values", "theta_values", "edge_src", "edge_dst"):
        getattr(view, name)[:] = -1
    original = cache._edge_source_snapshot
    seen = []

    def count(graph):
        seen.append(graph)
        return original(graph)

    monkeypatch.setattr(cache, "_edge_source_snapshot", count)
    assert compute_Si(graph, inplace=False) == {0: 1.0, 1: 1.0}
    assert seen == [graph]
    graph.nodes[1]["theta"] = math.pi
    assert compute_Si(graph, inplace=False) == {0: 0.0, 1: 0.0}
    assert get_trig_cache(graph).theta[1] == math.pi


@pytest.mark.parametrize(
    ("key", "bad"),
    [
        ("phase_dispersion", 2),
        ("phase_dispersion", True),
        ("alpha", float("nan")),
        ("alpha", -1),
        ("alpha", 0.5),
        ("vfmax", -1),
        ("dnfrmax", float("inf")),
    ],
)
def test_scalar_si_rejects_before_writing(key, bad):
    data = {ALIAS_SI[0]: 0.25}
    opts = dict(alpha=0, beta=1, gamma=0, vfmax=0, dnfrmax=0, phase_dispersion=0)
    assert compute_Si_node(0, data, inplace=False, **opts) == 1
    opts[key] = bad
    with pytest.raises((TypeError, ValueError)):
        compute_Si_node(0, data, inplace=True, **opts)
    assert data == {ALIAS_SI[0]: 0.25}


@pytest.mark.parametrize("use_numpy", [False, True])
@pytest.mark.parametrize(
    ("aliases", "bad"), [(ALIAS_EPI, "bad"), (ALIAS_VF, -1), (ALIAS_SI, True)]
)
def test_affinity_rejection_and_boolean_configuration(use_numpy, aliases, bad):
    graph = nx.path_graph(2)
    graph.graph["COHERENCE"] = {"enabled": "false"}
    assert coherence_matrix(graph, use_numpy=use_numpy) == (None, None)
    graph.graph["COHERENCE"]["enabled"] = "true"
    graph.nodes[0][aliases[-1]] = 0.5
    graph.nodes[0][aliases[0]] = bad
    with pytest.raises((TypeError, ValueError)):
        coherence_matrix(graph, use_numpy=use_numpy)
    assert "history" not in graph.graph
    graph.nodes[0].clear()
    assert coherence_matrix(graph, use_numpy=use_numpy)[1] == [(0, 1, 1.0), (1, 0, 1.0)]


@pytest.mark.parametrize("use_numpy", [False, True])
@pytest.mark.parametrize("diag", [False, True])
def test_sparse_summary_includes_masked_zeros(use_numpy, diag):
    graph = nx.MultiDiGraph()
    graph.add_nodes_from("dcba")
    graph.add_edges_from([("a", "b"), ("b", "a"), ("a", "b"), ("c", "c"), ("d", "a")])
    for n, phase in zip(graph, [0, math.pi, 0, math.pi / 3]):
        graph.nodes[n]["theta"] = phase
    cfg = {
        "weights": {"phase": 1, "vf": 0, "epi": 0, "si": 0},
        "self_on_diag": diag,
        "store_mode": "dense",
        "scope": "neighbors",
        "threshold": 0.5,
    }
    graph.graph["COHERENCE"] = cfg
    _, dense = coherence_matrix(graph, use_numpy=use_numpy)
    dense_stats = graph.graph["history"]["W_stats"][-1]
    dense_wi = graph.graph["history"]["W_i"][-1]
    cfg["store_mode"] = "sparse"
    _, triples = coherence_matrix(graph, use_numpy=use_numpy)
    expected = [
        (i, j, value)
        for i, row in enumerate(dense)
        for j, value in enumerate(row)
        if i != j and value and value >= cfg["threshold"]
    ]
    assert [(i, j) for i, j, _ in triples] == [(i, j) for i, j, _ in expected]
    assert [v for _, _, v in triples] == pytest.approx([v for _, _, v in expected])
    stats = graph.graph["history"]["W_stats"][-1]
    assert stats["n_edges"] == 12
    for key in ("mean", "min", "max"):
        assert stats[key] == pytest.approx(dense_stats[key])
    assert graph.graph["history"]["W_i"][-1] == pytest.approx(dense_wi)


def test_cross_scale_authoritative_alias_and_unavailable_direction():
    system = HierarchicalTNFRNetwork(
        [ScaleDefinition("a", 2, 1), ScaleDefinition("b", 2, 1)], seed=7
    )
    a, b = system.networks_by_scale.values()
    for _, data in a.nodes(data=True):
        data.pop("phase", None)
        data["theta"] = 0.0
    for _, data in b.nodes(data=True):
        data["theta"], data["phase"] = math.pi, 0.0
    report = system.evolve_multiscale(steps=0)
    assert report.cross_scale_coupling == report.cross_scale_synchrony == 0
    for _, data in b.nodes(data=True):
        del data["theta"]
        data["phase"] = 0.0
    assert system.evolve_multiscale(steps=0).cross_scale_synchrony == 1
    b.nodes[1]["phase"] = math.pi
    report = system.evolve_multiscale(steps=0)
    assert report.cross_scale_synchrony is None and report.cross_scale_coupling == 0


@pytest.mark.parametrize("chunk_size", [2, 8, 32])
def test_disjoint_si_work_and_population_normalization(chunk_size):
    graph = nx.path_graph(32, create_using=nx.DiGraph)
    for n, data in graph.nodes(data=True):
        data.update(theta=n * 0.01, nu_f=n, delta_nfr=0)
    expected = compute_Si(graph, inplace=False)
    chunks = _prepare_si_chunks(graph, chunk_size, {})
    rows = [row[0] for data, _ in chunks for row in data]
    assert rows == list(graph)
    got = _merge_si_chunks(rows, [_compute_si_chunk(*job) for job in chunks])
    assert got == pytest.approx(expected, abs=2e-15)
    assert list(got) == rows


def test_spectral_dispatch_aliases_preserve_basis_and_uncached_failures(monkeypatch):
    from tnfr.dynamics.fft_cache_coordinator import FFTCacheCoordinator

    graph = nx.path_graph(4)
    engine = dispatch.TNFRUnifiedMathematicalCacheOrchestrator(
        enable_predictive_prefetch=False, enable_adaptive_topology=False
    )
    engine.fft_cache = FFTCacheCoordinator()
    basis, cold = engine.orchestrate_computation(graph, "spectral_basis", {})
    assert cold.total_cache_misses == 1
    with pytest.warns(DeprecationWarning, match="spectral_basis"):
        alias, warm = engine.orchestrate_computation(graph, "fft_convolution", {})
    assert warm.total_cache_hits == 1 and basis.signature == alias.signature
    assert not np.shares_memory(basis.eigenvectors, alias.eigenvectors)
    graph.edges[1, 2]["weight"] = 2.0
    updated, fresh = engine.orchestrate_computation(graph, "spectral_basis", {})
    assert fresh.total_cache_misses == 1 and updated.signature != basis.signature
    engine.fft_cache = None
    with pytest.raises(RuntimeError, match="unavailable"):
        engine.orchestrate_computation(graph, "spectral_basis", {})


def test_returned_field_has_current_spectral_availability(monkeypatch):
    graph = nx.path_graph(3)
    for _, data in graph.nodes(data=True):
        data.update(theta=0, nu_f=1, delta_nfr=0, EPI=1)
    owner = StructuralCoherenceCache()
    assert owner.get_structural_fields(graph).eigenvectors is not None
    monkeypatch.setattr(owner, "_maybe_fetch_spectral_basis", lambda graph: None)
    reduced = owner.get_structural_fields(graph)
    assert reduced.eigenvectors is None and reduced.eigenvalues is None
    assert reduced.spectral_basis_signature == ""


@pytest.mark.parametrize("backend", ["ray", "dask"])
def test_scheduler_receives_each_chunk_with_only_its_local_halo(monkeypatch, backend):
    from types import SimpleNamespace
    from tnfr.parallel import distributed as runtime

    graph = nx.MultiDiGraph()
    graph.add_edges_from([(1, 2), (1, 2), (1, 1), (3, 2), (2, 4)])
    for i, data in graph.nodes(data=True):
        data.update(theta=i * 0.2, nu_f=i, delta_nfr=-i)
    expected = compute_Si(graph, inplace=False)
    calls = []

    def bind(fn):
        def enqueue(rows, coordinates):
            assert all(isinstance(row, tuple) and len(row) == 5 for row in rows)
            halo = {n for _, neighbors, *_ in rows for n in neighbors}
            assert set(coordinates["cos_th"]) == set(coordinates["sin_th"]) == halo
            calls.extend(row[0] for row in rows)
            return fn(rows, coordinates)

        return enqueue

    if backend == "ray":
        monkeypatch.setattr(runtime, "HAS_RAY", True)
        monkeypatch.setattr(
            runtime,
            "ray",
            SimpleNamespace(
                remote=lambda fn: SimpleNamespace(remote=bind(fn)),
                get=lambda values: values,
            ),
        )
    else:
        monkeypatch.setattr(runtime, "HAS_DASK", True)
        monkeypatch.setattr(
            runtime,
            "dask",
            SimpleNamespace(delayed=bind, compute=lambda *values: values),
        )
    output = runtime.TNFRDistributedEngine(backend).compute_si_distributed(
        graph, chunk_size=1
    )
    assert output["backend"] == backend
    assert calls == list(graph)
    assert output["si_values"] == pytest.approx(expected)


def test_field_report_separates_an_exact_fallback_on_zero_length():
    graph = nx.Graph()
    graph.add_edge("__phi_s_rmae__", "centre", length=1)
    graph.add_edge("centre", "source", length=0)
    graph.nodes["source"]["delta_nfr"] = 3
    report = compute_structural_potential_report(
        graph, landmark_ratio=0.5, validate=True
    )
    assert report.potential == {"__phi_s_rmae__": 3.0, "centre": 0.0, "source": 0.0}
    assert report.diagnostics.fallback_exact and report.diagnostics.rmae == 0


def test_profile_callback_cannot_change_support_inside_an_observation():
    graph = nx.path_graph(3)
    for node, data in graph.nodes(data=True):
        data["theta"] = [0.0, 0.0, math.pi][node]
    graph.graph["SI_WEIGHTS"] = {"alpha": 0, "beta": 1, "gamma": 0}
    original = compute_Si(graph, inplace=False)

    class Rewire(dict):
        def __setitem__(self, key, value):
            if key == "path":
                graph.remove_edge(0, 1)
                graph.add_edge(0, 2)
            super().__setitem__(key, value)

    assert compute_Si(graph, inplace=False, profile=Rewire()) == original
    cold = nx.Graph()
    cold.graph["SI_WEIGHTS"] = graph.graph["SI_WEIGHTS"]
    cold.add_nodes_from(graph.nodes(data=True))
    cold.add_edges_from(graph.edges)
    observed = compute_Si(graph, inplace=False)
    assert observed == compute_Si(cold, inplace=False) and observed != original


@pytest.mark.parametrize("encode", [ensure_bepi, serialize_bepi, serialize_bepi_json])
@pytest.mark.parametrize("use_numpy", [False, True])
def test_affinity_recovers_signed_scalar_from_live_and_stored_bepi(encode, use_numpy):
    graph = nx.complete_graph(3)
    graph.graph["COHERENCE"] = {
        "store_mode": "dense",
        "weights": {"epi": 1, "phase": 0, "vf": 0, "si": 0},
    }
    for node, value in enumerate([-0.5, 0.0, 0.5]):
        graph.nodes[node][ALIAS_EPI[0]] = encode(value)
    _, matrix = coherence_matrix(graph, use_numpy=use_numpy)
    np.testing.assert_array_equal(matrix, [[1, 0.5, 0], [0.5, 1, 0.5], [0, 0.5, 1]])


@pytest.mark.parametrize(
    "bad",
    [
        True,
        np.bool_(True),
        "0",
        float("nan"),
        float("inf"),
        Fraction(1, 10**1000),
        BEPIElement((1.0, 2.0), (1.0, 2.0), (0.0, 1.0)),
        ensure_bepi(1j),
        {"continuous": [False, False], "discrete": [0, 0], "grid": [0, 1]},
        {"continuous": [Fraction(1, 10**1000)] * 2, "discrete": [0, 0], "grid": [0, 1]},
    ],
)
def test_affinity_rejects_invalid_authoritative_bepi_before_history(bad):
    graph = nx.path_graph(2)
    graph.nodes[0][ALIAS_EPI[-1]] = 1.0
    graph.nodes[0][ALIAS_EPI[0]] = bad
    with pytest.raises((ValueError, TypeError)):
        coherence_matrix(graph)
    assert "history" not in graph.graph
