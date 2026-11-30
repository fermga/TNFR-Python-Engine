"""Evidence contracts for the parallel and distributed computation facades."""

from __future__ import annotations

import math
import sys
from fractions import Fraction

import networkx as nx
import pytest

from tnfr.constants.aliases import ALIAS_THETA, ALIAS_VF
from tnfr.metrics.sense_index import compute_Si
from tnfr.parallel import FractalPartitioner
from tnfr.parallel.distributed import (
    TNFRDistributedEngine,
    _compute_si_chunk,
    _prepare_si_chunks,
    _distributed_compute_kwargs,
    _merge_si_chunks,
)
from tnfr.parallel.engine import TNFRParallelEngine
from tnfr.parallel.partitioner import _PartitionGeometry


def _graph(graph_type=nx.Graph):
    graph = graph_type()
    graph.add_edge("a", "b", weight=2.0)
    graph.nodes["a"].update(nu_f=1.0, phase=0.1, delta_nfr=-0.2)
    graph.nodes["b"].update(nu_f=0.5, phase=0.3, delta_nfr=0.4)
    return graph


@pytest.mark.parametrize("value", [0, -1, 1.5, True])
def test_parallel_engine_rejects_invalid_worker_counts(value):
    with pytest.raises((TypeError, ValueError), match="positive integer"):
        TNFRParallelEngine(max_workers=value)


def test_parallel_engine_rejects_invented_execution_mode():
    with pytest.raises(ValueError, match="execution_mode"):
        TNFRParallelEngine(execution_mode="gpu")


@pytest.mark.parametrize("value", [-1, 1.5, True])
def test_worker_recommendation_rejects_invalid_graph_size(value):
    with pytest.raises((TypeError, ValueError), match="nonnegative integer"):
        TNFRParallelEngine(max_workers=2).recommend_workers(value)


def test_parallel_si_is_a_nonmutating_node_mapping():
    graph = _graph()
    values = TNFRParallelEngine(max_workers=1).compute_si_parallel(graph)
    assert list(values) == list(graph)
    assert all(0.0 <= value <= 1.0 for value in values.values())
    assert all("Si" not in graph.nodes[node] for node in graph)


@pytest.mark.parametrize("backend", ["gpu", "", 1, True])
def test_distributed_engine_rejects_unknown_backend(backend):
    with pytest.raises(ValueError, match="backend must be one of"):
        TNFRDistributedEngine(backend=backend)


@pytest.mark.parametrize("chunk_size", [0, -1, 1.5, True])
def test_distributed_engine_rejects_invalid_chunk_size(chunk_size):
    with pytest.raises((TypeError, ValueError), match="chunk_size"):
        TNFRDistributedEngine(backend="multiprocessing").compute_si_distributed(
            _graph(), chunk_size=chunk_size
        )


@pytest.mark.parametrize(
    "graph_type", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
)
def test_chunk_worker_matches_global_si_without_reconstructing_graph_kind(graph_type):
    graph = _graph(graph_type)
    expected = compute_Si(graph, inplace=False, n_jobs=1)
    chunks = _prepare_si_chunks(graph, 1, {"inplace": False, "n_jobs": 1})
    actual = _merge_si_chunks(
        list(graph), [_compute_si_chunk(*args) for args in chunks]
    )
    assert actual == pytest.approx(expected)
    assert type(graph) is graph_type


def test_chunk_worker_propagates_metric_errors(monkeypatch):
    import tnfr.metrics.sense_index as sense_index

    def fail(*args, **kwargs):
        raise RuntimeError("measured failure")

    monkeypatch.setattr(sense_index, "_compute_si_python_chunk", fail)
    with pytest.raises(RuntimeError, match="measured failure"):
        _compute_si_chunk(*_prepare_si_chunks(_graph(), 1, {})[0])


@pytest.mark.parametrize(
    "kwargs",
    [{"inplace": True}, {"n_jobs": 2}, {"profile": {}}],
)
def test_remote_kwargs_reject_unobservable_or_nested_execution(kwargs):
    with pytest.raises(ValueError):
        _distributed_compute_kwargs(kwargs)


def test_merge_rejects_duplicate_missing_and_foreign_nodes():
    with pytest.raises(RuntimeError, match="duplicated"):
        _merge_si_chunks(["a"], ({"a": 0.2}, {"a": 0.3}))
    with pytest.raises(RuntimeError, match="omitted"):
        _merge_si_chunks(["a", "b"], ({"a": 0.2},))
    with pytest.raises(RuntimeError, match="foreign"):
        _merge_si_chunks(["a"], ({"a": 0.2, "b": 0.3},))


def test_local_fallback_reports_compute_path_without_claiming_observed_parallelism():
    result = TNFRDistributedEngine(backend="multiprocessing").compute_si_distributed(
        _graph(), chunk_size=1, n_jobs=1
    )
    assert result["backend"] == "compute_Si"
    assert result["selected_backend"] == "multiprocessing"
    assert result["parallel_execution_observed"] is None


def test_simulation_rejects_silently_ignored_operator_sequences():
    engine = TNFRDistributedEngine(backend="multiprocessing")
    with pytest.raises(NotImplementedError, match="atomic cross-partition"):
        engine.simulate_large_network(4, 0.5, [["AL", "SHA"]])


def test_simulation_seed_makes_generated_graph_statistics_reproducible():
    engine = TNFRDistributedEngine(backend="multiprocessing")
    first = engine.simulate_large_network(20, 0.2, [], chunk_size=5, seed=17)
    second = engine.simulate_large_network(20, 0.2, [], chunk_size=5, seed=17)
    assert first["network_stats"] == second["network_stats"]


def test_partitioner_exposes_affinity_name_and_legacy_alias():
    partitioner = FractalPartitioner(affinity_threshold=0.7)
    assert partitioner.affinity_threshold == pytest.approx(0.7)
    assert partitioner.coherence_threshold == pytest.approx(0.7)

    partitioner.coherence_threshold = 0.4
    assert partitioner.affinity_threshold == pytest.approx(0.4)

    with pytest.raises(ValueError, match="must agree"):
        FractalPartitioner(
            coherence_threshold=0.2,
            affinity_threshold=0.8,
        )


@pytest.mark.parametrize("threshold", [-0.1, 1.1, math.nan, math.inf, True, "0.3"])
def test_partitioner_rejects_invalid_affinity_threshold(threshold):
    with pytest.raises(ValueError, match=r"finite real in \[0, 1\]"):
        FractalPartitioner(affinity_threshold=threshold)


def test_partitioner_affinity_alias_matches_canonical_method():
    graph = nx.path_graph(2)
    nx.set_node_attributes(graph, 1.0, ALIAS_VF[0])
    nx.set_node_attributes(graph, 0.0, ALIAS_THETA[0])
    partitioner = FractalPartitioner(use_spatial_index=False)

    affinity = partitioner._compute_community_affinity(graph, {0}, 1)
    assert affinity == pytest.approx(1.0)
    assert partitioner._compute_community_coherence(graph, {0}, 1) == pytest.approx(
        affinity
    )


def test_partitioner_spatial_index_respects_phase_wrap():
    partitioner = FractalPartitioner()
    if not partitioner.use_spatial_index:
        pytest.skip("SciPy KDTree is unavailable")

    graph = nx.empty_graph(3)
    phases = {0: math.pi - 0.01, 1: -math.pi + 0.01, 2: 0.0}
    nx.set_node_attributes(graph, 1.0, ALIAS_VF[0])
    nx.set_node_attributes(graph, phases, ALIAS_THETA[0])
    geometry = _PartitionGeometry.from_graph(graph, spatial=True)

    index_by_node = geometry.order
    coords = geometry.tree.data
    wrap_distance = math.dist(coords[index_by_node[0]], coords[index_by_node[1]])
    opposite_distance = math.dist(coords[index_by_node[0]], coords[index_by_node[2]])
    assert wrap_distance < opposite_distance


@pytest.mark.parametrize("threshold", [-0.1, 1.1, math.nan, math.inf, True, "0.3"])
def test_partitioner_rejects_invalid_coherence_threshold(threshold):
    with pytest.raises(ValueError, match="finite real in \\[0, 1\\]"):
        FractalPartitioner(coherence_threshold=threshold)


@pytest.mark.parametrize(
    ("aliases", "value", "message"),
    [
        (ALIAS_VF, -0.1, "nu_f.*nonnegative"),
        (ALIAS_VF, math.nan, "nu_f.*finite real"),
        (ALIAS_VF, math.inf, "nu_f.*finite real"),
        (ALIAS_VF, True, "nu_f.*finite real"),
        (ALIAS_THETA, math.nan, "phase.*finite real"),
        (ALIAS_THETA, -math.inf, "phase.*finite real"),
        (ALIAS_THETA, False, "phase.*finite real"),
    ],
)
def test_partitioner_rejects_invalid_canonical_coordinates(aliases, value, message):
    graph = nx.empty_graph(1)
    graph.nodes[0][aliases[0]] = value
    with pytest.raises(ValueError, match=message):
        FractalPartitioner(use_spatial_index=False).partition_network(graph)


def test_partitioner_canonical_zero_precedes_invalid_legacy_aliases():
    graph = nx.path_graph(2)
    for node in graph:
        graph.nodes[node].update(
            {
                ALIAS_VF[0]: 0.0,
                ALIAS_VF[-1]: math.nan,
                ALIAS_THETA[0]: 0.0,
                ALIAS_THETA[-1]: math.inf,
            }
        )
    partitioner = FractalPartitioner(use_spatial_index=False)
    partitions = partitioner.partition_network(graph)
    assert len(partitions) == 1
    assert partitioner._compute_community_coherence(graph, {0}, 1) == pytest.approx(1.0)


@pytest.mark.parametrize("spatial", [False, True])
def test_partition_captures_each_coordinate_once_per_call(monkeypatch, spatial):
    from tnfr.parallel import partitioner as owner

    graph = nx.path_graph(30)
    original = owner._coordinates
    visits = []

    def observe(graph, node):
        visits.append(node)
        return original(graph, node)

    monkeypatch.setattr(owner, "_coordinates", observe)
    partitioner = FractalPartitioner(use_spatial_index=spatial, adaptive=False)
    partitioner.partition_network(graph)
    assert visits == list(graph)
    visits.clear()
    graph.nodes[0][ALIAS_VF[0]] = -1.0
    with pytest.raises(ValueError, match="nonnegative"):
        partitioner.partition_network(graph)
    assert visits == [0]


@pytest.mark.parametrize("frequency", [sys.float_info.max, math.ulp(0.0)])
def test_spatial_index_admits_very_large_and_tiny_finite_frequency_scales(frequency):
    partitioner = FractalPartitioner(adaptive=False)
    if not partitioner.use_spatial_index:
        pytest.skip("SciPy KDTree is unavailable")
    graph = nx.path_graph(4)
    nx.set_node_attributes(graph, frequency, ALIAS_VF[0])
    geometry = _PartitionGeometry.from_graph(graph, spatial=True)
    assert list(geometry.tree.data[:, 0]) == [0.0] * len(graph)
    assert set.union(
        *(nodes for nodes, _ in partitioner.partition_network(graph))
    ) == set(graph)
    graph.nodes[0][ALIAS_VF[0]] = 0.0
    geometry = _PartitionGeometry.from_graph(graph, spatial=True)
    assert list(geometry.tree.data[:, 0]) == pytest.approx(
        [-math.sqrt(3)] + [1 / math.sqrt(3)] * 3
    )


def test_spatial_query_with_more_tied_points_than_neighbors_respects_limit():
    graph = nx.empty_graph(60)
    if not FractalPartitioner().use_spatial_index:
        pytest.skip("SciPy KDTree is unavailable")
    geometry = _PartitionGeometry.from_graph(graph, spatial=True)
    for node in graph:
        choices = geometry.candidates(graph, node, set(graph), k=3)
        assert len(choices) == 3
        assert node not in choices


def test_community_affinity_of_opposing_extreme_phase_coordinates_is_finite():
    graph = nx.path_graph(2)
    magnitude = sys.float_info.max
    nx.set_node_attributes(graph, {0: magnitude, 1: -magnitude}, ALIAS_THETA[0])
    p = FractalPartitioner(use_spatial_index=False)
    cosine_of_twice_phase = 1.0 - 2.0 * math.sin(magnitude) ** 2
    assert p._compute_community_affinity(graph, {0}, 1) == pytest.approx(
        0.6 + 0.4 * cosine_of_twice_phase, abs=1e-15
    )
    assert set.union(*(nodes for nodes, _ in p.partition_network(graph))) == set(graph)


@pytest.mark.parametrize("alias", [ALIAS_THETA[0], ALIAS_VF[0]])
def test_partitioner_rejects_nonzero_input_lost_in_binary64(alias):
    graph = nx.empty_graph(1)
    graph.nodes[0][alias] = Fraction(1, 2**1200)
    with pytest.raises(ValueError, match="underflows"):
        FractalPartitioner(use_spatial_index=False).partition_network(graph)


@pytest.mark.parametrize(
    "pair", [(1e15, math.nextafter(1e15, math.inf)), (0.0, 4e-162)]
)
def test_two_distinct_frequencies_have_unit_standardized_distance_from_the_mean(pair):
    if not FractalPartitioner().use_spatial_index:
        pytest.skip("SciPy KDTree is unavailable")
    graph = nx.path_graph(2)
    nx.set_node_attributes(graph, dict(enumerate(pair)), ALIAS_VF[0])
    geometry = _PartitionGeometry.from_graph(graph, spatial=True)
    assert list(geometry.tree.data[:, 0]) == [-1.0, 1.0]


def test_interleaved_partitions_keep_their_own_neighbor_index(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    p = FractalPartitioner(max_partition_size=3, adaptive=False)
    if not p.use_spatial_index:
        pytest.skip("SciPy KDTree is unavailable")

    def graph_for(label, size):
        graph = nx.empty_graph([(label, i) for i in range(size)])
        for node in graph:
            graph.nodes[node]["phase"] = math.pi * (node[1] % 2)
        return graph

    graphs = (graph_for("left", 9), graph_for("right", 12))
    expected = [[nodes for nodes, _ in p.partition_network(graph)] for graph in graphs]
    arrivals = Barrier(2)
    detect = p._detect_tnfr_communities

    def interleave(graph, geometry):
        arrivals.wait(timeout=10)
        return detect(graph, geometry)

    monkeypatch.setattr(p, "_detect_tnfr_communities", interleave)
    with ThreadPoolExecutor(max_workers=2) as pool:
        runs = list(pool.map(p.partition_network, graphs))
    assert [[nodes for nodes, _ in run] for run in runs] == expected
