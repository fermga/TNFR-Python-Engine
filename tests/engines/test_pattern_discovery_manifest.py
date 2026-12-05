"""Tests for TNFREmergentPatternEngine manifest export and self-optimization integration."""

import json
import tempfile
from pathlib import Path

import networkx as nx
import pytest

from tnfr.engines.pattern_discovery import TNFREmergentPatternEngine


@pytest.fixture
def sample_network():
    """Create a small TNFR network for testing."""
    G = nx.karate_club_graph()
    for node in G.nodes():
        G.nodes[node]["vf"] = 1.0 + 0.1 * node
        G.nodes[node]["phase"] = 0.0
        G.nodes[node]["EPI"] = 1.0
    return G


def test_detector_options_reach_their_own_methods(sample_network, monkeypatch):
    engine = TNFREmergentPatternEngine()
    received = {}

    def record(method):
        def detector(graph, **parameters):
            assert graph is sample_network
            received[method] = parameters
            return []

        return detector

    expected = {
        "discover_eigenmode_resonances": {
            "time_window": 2.5,
            "frequency_resolution": 16,
        },
        "discover_spectral_cascades": {"cascade_depth": 3},
        "discover_entropy_flow_patterns": {"history_length": 7},
        "discover_topological_invariants": {},
        "discover_fractal_scaling_patterns": {"scale_range": (1, 4)},
    }
    for method in expected:
        monkeypatch.setattr(engine, method, record(method))
    engine.discover_all_patterns(
        sample_network,
        time_window=2.5,
        frequency_resolution=16,
        cascade_depth=3,
        history_length=7,
        scale_range=(1, 4),
    )
    assert received == expected
    engine.discover_all_patterns(sample_network)
    assert received == {method: {} for method in expected}
    with pytest.raises(TypeError, match="unrecognized"):
        engine.discover_all_patterns(sample_network, unrecognized=True)


@pytest.mark.parametrize(
    ("graph", "trace", "determinant", "components", "diameter"),
    [
        (nx.path_graph(5), 8, 5, 1, 4),
        (nx.cycle_graph(5), 10, 25, 1, 2),
        (nx.disjoint_union(nx.path_graph(3), nx.empty_graph(2)), 4, 3, 3, None),
        (nx.empty_graph(5), 0, 1, 5, None),
    ],
)
def test_topology_uses_the_unweighted_combinatorial_laplacian(
    graph, trace, determinant, components, diameter
):
    nx.set_edge_attributes(graph, 0.0, "weight")
    (result,) = TNFREmergentPatternEngine().discover_topological_invariants(graph)
    signature = result.mathematical_signature
    assert signature["laplacian"] == "unweighted_combinatorial"
    assert signature["spectral_trace"] == pytest.approx(trace)
    assert signature["spectral_determinant"] == pytest.approx(determinant)
    assert signature["num_components"] == components
    assert signature["diameter"] == diameter


def test_topological_snapshots_at_zero_time_have_full_temporal_overlap():
    engine = TNFREmergentPatternEngine()
    (left,) = engine.discover_topological_invariants(nx.path_graph(5))
    (right,) = engine.discover_topological_invariants(nx.cycle_graph(10))
    assert engine.analyze_pattern_interactions([left, right]) == {
        (left.pattern_type, right.pattern_type): 0.5
    }


def test_topological_trace_counts_parallel_edges_and_cancels_loops():
    graph = nx.MultiGraph()
    graph.add_nodes_from(range(3))
    graph.add_edges_from([(0, 1), (0, 1), (1, 1)])
    (result,) = TNFREmergentPatternEngine().discover_topological_invariants(graph)
    assert result.mathematical_signature["spectral_trace"] == pytest.approx(4)
    assert result.mathematical_signature["spectral_determinant"] == pytest.approx(4)
    assert result.mathematical_signature["euler_characteristic"] == 0


def test_box_cover_matches_full_distances_with_only_bounded_searches(monkeypatch):
    graph = nx.relabel_nodes(nx.path_graph(80), lambda node: (17 * node) % 83)
    distances = dict(nx.all_pairs_shortest_path_length(graph))
    scales = range(2, 10)
    counts = []
    for scale in scales:
        uncovered = set(graph)
        count = 0
        while uncovered:
            seed = next(iter(uncovered))
            box = {node for node in uncovered if distances[seed][node] <= scale}
            uncovered -= box
            count += 1
        counts.append(count)

    monkeypatch.setattr(
        "tnfr.engines.pattern_discovery.mathematical_patterns.HAS_SCIPY", False
    )
    searches = []
    single_source = nx.single_source_shortest_path_length

    def bounded(source, seed, *, cutoff):
        searches.append(cutoff)
        return single_source(source, seed, cutoff=cutoff)

    def forbid_all_pairs(*args, **kwargs):
        pytest.fail("the cover needs only bounded balls around its seeds")

    monkeypatch.setattr(nx, "all_pairs_shortest_path_length", forbid_all_pairs)
    monkeypatch.setattr(nx, "single_source_shortest_path_length", bounded)
    result = TNFREmergentPatternEngine().discover_fractal_scaling_patterns(graph)
    assert len(result) == 1
    signature = result[0].mathematical_signature
    assert signature["scales"] == list(scales)
    assert signature["box_counts"] == counts
    assert [searches.count(scale) for scale in scales] == counts


def test_box_cover_requires_positive_scales_and_connected_undirected_support():
    engine = TNFREmergentPatternEngine()
    with pytest.raises(ValueError, match="positive"):
        engine.discover_fractal_scaling_patterns(nx.path_graph(20), (0, 8))
    assert engine.discover_fractal_scaling_patterns(nx.empty_graph(20)) == []
    assert (
        engine.discover_fractal_scaling_patterns(nx.path_graph(20).to_directed()) == []
    )
    assert engine.discover_fractal_scaling_patterns(nx.path_graph(4)) == []
    assert engine.discover_fractal_scaling_patterns(nx.complete_graph(20)) == []


def test_export_pattern_manifest_creates_files(sample_network):
    """Test that export_pattern_manifest creates manifest and summary files."""
    engine = TNFREmergentPatternEngine()
    discovery_result = engine.discover_all_patterns(sample_network)

    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir)
        result = engine.export_pattern_manifest(
            G=sample_network,
            discovery_result=discovery_result,
            output_dir=output_dir,
            partition_id="test_partition_001",
        )

        # Verify return structure
        assert "manifest_absolute" in result
        assert "summary_absolute" in result
        assert result["manifest_absolute"].exists()
        assert result["summary_absolute"].exists()


def test_manifest_structure_is_valid(sample_network):
    """Test that exported manifest has correct structure."""
    engine = TNFREmergentPatternEngine()
    discovery_result = engine.discover_all_patterns(sample_network)

    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir)
        result = engine.export_pattern_manifest(
            G=sample_network,
            discovery_result=discovery_result,
            output_dir=output_dir,
            partition_id="test_partition_002",
        )

        # Load and validate manifest
        with open(result["manifest_absolute"]) as f:
            manifest = json.load(f)

        # Check required fields
        assert manifest["operation_type"] == "pattern_discovery"
        assert manifest["partition_id"] == "test_partition_002"
        assert "timestamp" in manifest
        assert "network_metadata" in manifest
        assert "telemetry" in manifest
        assert "discovered_patterns" in manifest
        assert "discovery_statistics" in manifest

        # Check network metadata
        assert manifest["network_metadata"]["node_count"] == len(sample_network.nodes())
        assert manifest["network_metadata"]["edge_count"] == len(sample_network.edges())

        # Check patterns are serialized
        assert isinstance(manifest["discovered_patterns"], list)


def test_summary_structure_is_valid(sample_network):
    """Test that exported summary has correct structure."""
    engine = TNFREmergentPatternEngine()
    discovery_result = engine.discover_all_patterns(sample_network)

    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir)
        result = engine.export_pattern_manifest(
            G=sample_network,
            discovery_result=discovery_result,
            output_dir=output_dir,
            partition_id="test_partition_003",
        )

        # Load and validate summary
        with open(result["summary_absolute"]) as f:
            summary = json.load(f)

        # Check required fields
        assert summary["operation_type"] == "pattern_discovery"
        assert summary["partition_id"] == "test_partition_003"
        assert "pattern_count" in summary
        assert "coherence" in summary
        assert "sense_index" in summary
        assert "compression_potential" in summary
        assert "predictive_accuracy" in summary


def test_sdk_wrapper_accepts_pattern_discovery_manifests(sample_network):
    """Test that SDK wrapper can process pattern discovery manifests."""
    engine = TNFREmergentPatternEngine()
    discovery_result = engine.discover_all_patterns(sample_network)

    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir)
        result = engine.export_pattern_manifest(
            G=sample_network,
            discovery_result=discovery_result,
            output_dir=output_dir,
            partition_id="test_partition_004",
        )

        # Import SDK function
        from tnfr.sdk import run_pattern_discovery_optimization

        opt_result = run_pattern_discovery_optimization(
            manifest_path=result["manifest_absolute"],
            manifest_summary_path=result["summary_absolute"],
            base_name="test_opt",
            output_root=output_dir / "optimization",
        )
        assert opt_result is not None
        runner = opt_result["runner_summary"]
        assert runner["success_count"] == 1
        assert runner["failure_count"] == 0
        assert opt_result["promotable"] == {}
        assert opt_result["validation_summary"]["status_counts"]["pending"] == 1
        assert not opt_result["validation_summary"]["recommendation_effects_evaluated"]
        for entry in runner["partition_results"]:
            assert entry["telemetry_deltas"]["delta_c"] == 0.0


def test_manifest_telemetry_includes_coherence(sample_network):
    """Test that telemetry includes coherence and sense_index."""
    engine = TNFREmergentPatternEngine()
    discovery_result = engine.discover_all_patterns(sample_network)

    with tempfile.TemporaryDirectory() as tmpdir:
        output_dir = Path(tmpdir)
        result = engine.export_pattern_manifest(
            G=sample_network,
            discovery_result=discovery_result,
            output_dir=output_dir,
            partition_id="test_partition_005",
        )

        with open(result["manifest_absolute"]) as f:
            manifest = json.load(f)

        # Check telemetry fields
        assert "telemetry" in manifest
        telemetry = manifest["telemetry"]

        # Coherence and sense_index should be present (may be None if physics unavailable)
        assert "coherence" in telemetry
        assert "sense_index" in telemetry
        assert isinstance(telemetry["coherence"], float)
        assert isinstance(telemetry["sense_index"], float)
