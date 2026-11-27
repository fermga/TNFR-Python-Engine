"""TNFR-aware affinity partitioning for parallel computation.

Communities are grown with a bounded heuristic that combines structural-frequency
proximity and circular phase alignment. The affinity is a partitioning score; it
does not estimate canonical coherence C(t), which depends on DeltaNFR and dEPI.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from ..types import NodeId, TNFRGraph

from ..mathematics.unified_numerical import NUMPY_AVAILABLE as HAS_NUMPY
from ..mathematics.unified_numerical import np

try:
    from scipy.spatial import KDTree

    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False
    KDTree = None  # type: ignore

from .._exact_time import bounded_represented_real, finite_represented_real
from ..constants.aliases import ALIAS_THETA, ALIAS_VF

# ---------------------------------------------------------------------------
# Network density / clustering thresholds for partition sizing
# ---------------------------------------------------------------------------
_DENSITY_DENSE_THRESHOLD = 0.5
_DENSITY_MEDIUM_THRESHOLD = 0.1
_CLUSTERING_HIGH_THRESHOLD = 0.6
_CLUSTERING_LOW_THRESHOLD = 0.2
_DEFAULT_AFFINITY_THRESHOLD = 0.3


def _validated_affinity_threshold(value: Any, *, label: str) -> float:
    """Return a finite positive-alignment threshold in [0, 1]."""
    try:
        return bounded_represented_real(value, label, minimum=0, maximum=1)[0]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a finite real in [0, 1]") from exc


def _node_attribute(
    attributes: dict[str, Any], node: NodeId, aliases: tuple[str, ...], default: float
) -> float:
    value = next((attributes[key] for key in aliases if key in attributes), default)
    label = "nu_f" if aliases == ALIAS_VF else "phase"
    try:
        resolved, _ = finite_represented_real(value, label)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{label} for node {node!r} must be a finite real: {exc}"
        ) from exc
    if aliases == ALIAS_VF and resolved < 0.0:
        raise ValueError(f"{label} for node {node!r} must be nonnegative")
    return resolved


def _coordinates(graph: TNFRGraph, node: NodeId) -> tuple[float, float]:
    attributes = graph.nodes[node]
    return (
        _node_attribute(attributes, node, ALIAS_VF, 1.0),
        _node_attribute(attributes, node, ALIAS_THETA, 0.0),
    )


def _mean_affinity(
    values: dict[NodeId, tuple[float, float]], community: set[NodeId], candidate: NodeId
) -> float:
    if not community:
        return 0.0
    frequency, phase = values[candidate]
    terms = []
    for member in community:
        other_frequency, other_phase = values[member]
        difference = phase - other_phase
        if math.isfinite(difference):
            alignment = float(np.cos(difference)) if HAS_NUMPY else math.cos(difference)
        else:
            # The unit vectors stay finite when their phase difference overflows.
            dot = math.cos(phase) * math.cos(other_phase) + math.sin(phase) * math.sin(
                other_phase
            )
            alignment = max(-1.0, min(1.0, dot))
        proximity = 1.0 / (1.0 + abs(frequency - other_frequency))
        terms.append(0.6 * proximity + 0.4 * alignment)
    return math.fsum(terms) / len(terms)


@dataclass
class _PartitionGeometry:
    """Coordinates and optional nearest-neighbor index for one partition call."""

    values: dict[NodeId, tuple[float, float]]
    nodes: tuple[NodeId, ...]
    order: dict[NodeId, int]
    tree: KDTree | None

    @classmethod
    def from_graph(cls, graph: TNFRGraph, spatial: bool) -> _PartitionGeometry:
        values = {node: _coordinates(graph, node) for node in graph}
        nodes = tuple(values)
        order = {node: index for index, node in enumerate(nodes)}
        tree = None
        if spatial and HAS_SCIPY and HAS_NUMPY and nodes:
            frequencies, phases = np.asarray(list(values.values()), dtype=float).T
            low, high = float(frequencies.min()), float(frequencies.max())
            if low == high:
                z = np.zeros_like(frequencies)
            else:
                # The represented nonnegative range fits even when a raw sum
                # or squared spread does not. Translation also retains a small
                # difference between almost equal frequencies on a large offset.
                with np.errstate(under="ignore"):
                    offsets = (frequencies - low) / (high - low)
                    z = (offsets - offsets.mean()) / offsets.std()
            tree = KDTree(np.column_stack((z, np.cos(phases), np.sin(phases))))
        return cls(values, nodes, order, tree)

    def candidates(
        self, graph: TNFRGraph, seed: NodeId, available: set[NodeId], k: int = 50
    ) -> set[NodeId]:
        if self.tree is None:
            return available.intersection(graph.neighbors(seed)) - {seed}
        index = self.order[seed]
        _, nearest = self.tree.query(
            self.tree.data[index], k=min(k + 1, len(self.nodes))
        )
        # Identical coordinates can displace the seed from the returned k+1.
        neighbors = [self.nodes[i] for i in np.atleast_1d(nearest) if i != index]
        return available.intersection(neighbors[:k])


class FractalPartitioner:
    """Partition TNFR networks by frequency-and-phase affinity.

    The partitioner groups nodes with similar structural frequencies and aligned
    circular phases. This operational affinity is independent of canonical C(t);
    manifests compute C(t) separately from the resulting subgraphs.

    Parameters
    ----------
    max_partition_size : int, default=100
        Maximum number of nodes per partition. Larger partitions reduce
        communication overhead but may limit parallelism. If None, uses
        adaptive partitioning based on network density.
    coherence_threshold : float, optional
        Compatibility name for affinity_threshold. The default is 0.3 when
        neither name is supplied.
    affinity_threshold : float, optional
        Minimum frequency-and-phase affinity for adding a node. Higher values
        create tighter communities but may result in more partitions.
    use_spatial_index : bool, default=True
        Whether to build a KDTree for structural-coordinate candidate queries.
        Index construction is O(n log n); total partitioning complexity also
        depends on repeated community scoring. Requires SciPy.
    adaptive : bool, default=True
        Whether to use adaptive partitioning that adjusts partition size
        based on network density and clustering coefficient.

    Examples
    --------
    >>> import networkx as nx
    >>> from tnfr.parallel import FractalPartitioner
    >>> G = nx.Graph()
    >>> G.add_edges_from([("a", "b"), ("b", "c")])
    >>> for node in G.nodes():
    ...     G.nodes[node]["nu_f"] = 1.0
    ...     G.nodes[node]["phase"] = 0.0
    >>> partitioner = FractalPartitioner(max_partition_size=50)
    >>> partitions = partitioner.partition_network(G)
    >>> len(partitions) >= 1
    True

    Notes
    -----
    The optional KDTree has O(n log n) construction and O(log n + k) query
    cost under its usual assumptions. Community growth still evaluates repeated
    candidates, so these bounds are not an end-to-end partitioning bound.
    """

    def __init__(
        self,
        max_partition_size: int | None = 100,
        coherence_threshold: float | None = None,
        use_spatial_index: bool = True,
        adaptive: bool = True,
        *,
        affinity_threshold: float | None = None,
    ):
        if max_partition_size is not None and (
            not isinstance(max_partition_size, int)
            or isinstance(max_partition_size, bool)
            or max_partition_size <= 0
        ):
            raise ValueError("max_partition_size must be a positive integer or None")

        legacy_threshold = (
            None
            if coherence_threshold is None
            else _validated_affinity_threshold(
                coherence_threshold, label="coherence_threshold"
            )
        )
        canonical_threshold = (
            None
            if affinity_threshold is None
            else _validated_affinity_threshold(
                affinity_threshold, label="affinity_threshold"
            )
        )
        if (
            legacy_threshold is not None
            and canonical_threshold is not None
            and legacy_threshold != canonical_threshold
        ):
            raise ValueError(
                "coherence_threshold and affinity_threshold must agree when both "
                "are provided"
            )
        self.max_partition_size = max_partition_size
        self.affinity_threshold = (
            canonical_threshold
            if canonical_threshold is not None
            else (
                legacy_threshold
                if legacy_threshold is not None
                else _DEFAULT_AFFINITY_THRESHOLD
            )
        )
        self.use_spatial_index = use_spatial_index and HAS_SCIPY and HAS_NUMPY
        self.adaptive = adaptive

    @property
    def affinity_threshold(self) -> float:
        """Return the operational partition-affinity threshold."""
        return self._affinity_threshold

    @affinity_threshold.setter
    def affinity_threshold(self, value: float) -> None:
        self._affinity_threshold = _validated_affinity_threshold(
            value, label="affinity_threshold"
        )

    @property
    def coherence_threshold(self) -> float:
        """Compatibility alias for affinity_threshold; this is not C(t)."""
        return self.affinity_threshold

    @coherence_threshold.setter
    def coherence_threshold(self, value: float) -> None:
        self.affinity_threshold = _validated_affinity_threshold(
            value, label="coherence_threshold"
        )

    def partition_network(self, graph: TNFRGraph) -> list[tuple[set[Any], TNFRGraph]]:
        """Partition a network into affinity-grouped subgraphs.

        Parameters
        ----------
        graph : TNFRGraph
            TNFR network to partition. Missing structural frequency and phase
            default to 1 and 0, respectively.

        Returns
        -------
        list[tuple[set[Any], TNFRGraph]]
            list of (node_set, subgraph) tuples for parallel processing.

        Notes
        -----
        Maintains TNFR structural invariants:
        - Communities grouped by the declared frequency-and-phase affinity
        - Circular phase alignment contributes to the grouping score
        - Frequency alignment respected

        Optionally builds a KDTree for candidate queries; this does not establish
        an end-to-end O(n log n) partitioning bound. Adaptive sizing uses
        declared density and clustering heuristics.
        """

        if len(graph) == 0:
            return []
        geometry = _PartitionGeometry.from_graph(graph, self.use_spatial_index)

        # Determine the configured heuristic partition size
        if self.adaptive:
            partition_size = self._compute_adaptive_partition_size(graph)
        else:
            partition_size = self.max_partition_size or 100
        if self.max_partition_size is not None:
            partition_size = min(partition_size, self.max_partition_size)

        communities = self._detect_tnfr_communities(graph, geometry)

        # Create balanced partitions
        partitions = []
        current_partition: set[NodeId] = set()

        for community in communities:
            # An affinity group may exceed the capacity. Split it
            # in stable graph order while preserving each induced subgraph.
            ordered = sorted(community, key=geometry.order.__getitem__)
            for start in range(0, len(ordered), partition_size):
                chunk = set(ordered[start : start + partition_size])
                if len(current_partition) + len(chunk) <= partition_size:
                    current_partition.update(chunk)
                else:
                    if current_partition:
                        subgraph = graph.subgraph(current_partition).copy()
                        partitions.append((current_partition, subgraph))
                    current_partition = chunk

        # Add final partition
        if current_partition:
            subgraph = graph.subgraph(current_partition).copy()
            partitions.append((current_partition, subgraph))

        return partitions

    def _compute_adaptive_partition_size(self, graph: TNFRGraph) -> int:
        """Compute a heuristic partition size from declared graph characteristics.

        Adapts partition size based on:
        - Network density (sparse vs dense)
        - Clustering coefficient (community structure)
        - Total network size

        Returns
        -------
        int
            Recommended partition size for this network
        """
        import networkx as nx

        n_nodes = len(graph)

        # Base size from configuration or defaults
        if self.max_partition_size:
            base_size = self.max_partition_size
        else:
            # Default adaptive sizing
            if n_nodes < 100:
                base_size = n_nodes  # Don't partition small networks
            elif n_nodes < 1000:
                base_size = 100
            else:
                base_size = 200

        # Adjust based on density
        density = nx.density(graph)

        if density > _DENSITY_DENSE_THRESHOLD:
            # Dense networks: smaller partitions reduce communication overhead
            size_multiplier = 0.5
        elif density > _DENSITY_MEDIUM_THRESHOLD:
            # Medium density: balanced partitioning
            size_multiplier = 1.0
        else:
            # Sparse networks: larger partitions okay
            size_multiplier = 1.5

        # Adjust based on clustering
        try:
            avg_clustering = nx.average_clustering(graph)
            if avg_clustering > _CLUSTERING_HIGH_THRESHOLD:
                # High clustering permits smaller partitions with fewer cut edges
                size_multiplier *= 0.8
            elif avg_clustering < _CLUSTERING_LOW_THRESHOLD:
                # Low clustering: use larger partitions
                size_multiplier *= 1.2
        except (
            AttributeError,
            ZeroDivisionError,
            ValueError,
            TypeError,
            nx.NetworkXNotImplemented,
        ):
            # If clustering calculation fails, skip adjustment
            pass

        adapted_size = int(base_size * size_multiplier)
        # Ensure reasonable bounds
        return max(10, min(adapted_size, 500))

    def _detect_tnfr_communities(
        self, graph: TNFRGraph, geometry: _PartitionGeometry
    ) -> list[set[NodeId]]:
        """Grow disjoint affinity groups in graph insertion order."""
        communities = []
        available = set(geometry.nodes)
        for seed in geometry.nodes:
            if seed in available:
                community = self._grow_affinity_community(
                    graph, seed, available, geometry
                )
                communities.append(community)
                available.difference_update(community)
        return communities

    def _grow_affinity_community(
        self,
        graph: TNFRGraph,
        seed: NodeId,
        available: set[NodeId],
        geometry: _PartitionGeometry,
    ) -> set[NodeId]:
        """Grow from the best admissible candidate; use graph order to break ties."""
        community = {seed}
        candidates = geometry.candidates(graph, seed, available)
        while candidates:
            scored = (
                (_mean_affinity(geometry.values, community, node), node)
                for node in candidates
            )
            affinity, best_candidate = max(
                scored, key=lambda item: (item[0], -geometry.order[item[1]])
            )
            if affinity <= self.affinity_threshold:
                break
            community.add(best_candidate)
            candidates.remove(best_candidate)
            candidates.update(
                geometry.candidates(graph, best_candidate, available) - community
            )
        return community

    def _grow_coherent_community(
        self, graph: TNFRGraph, seed: NodeId, available: set[NodeId]
    ) -> set[NodeId]:
        """Grow from graph neighbors when called outside a partition operation."""
        geometry = _PartitionGeometry.from_graph(graph, spatial=False)
        return self._grow_affinity_community(graph, seed, available, geometry)

    def _compute_community_affinity(
        self, graph: TNFRGraph, community: set[NodeId], candidate: NodeId
    ) -> float:
        """Mean of the selected 60/40 frequency-proximity and phase-alignment blend."""
        values = (
            {node: _coordinates(graph, node) for node in community | {candidate}}
            if community
            else {}
        )
        return _mean_affinity(values, community, candidate)

    def _compute_community_coherence(
        self, graph: TNFRGraph, community: set[Any], candidate: Any
    ) -> float:
        """Compatibility alias for community affinity; this is not C(t)."""
        return self._compute_community_affinity(graph, community, candidate)

    def partition_with_manifest(
        self,
        graph: TNFRGraph,
        output_dir: Path,
        partition_id: str,
    ) -> dict[str, Any]:
        """Partition network and export manifest for self-optimization.

        Parameters
        ----------
        graph : TNFRGraph
            TNFR network to partition.
        output_dir : Path
            Directory where manifests will be written.
        partition_id : str
            Unique identifier for this fractal partition operation.

        Returns
        -------
        dict[str, Any]
            Dictionary with keys:
            - 'partitions': list[(node_set, subgraph)] from partition_network
            - 'manifest_absolute': Path to partition manifest
            - 'summary_absolute': Path to partition summary

        Notes
        -----
        Manifest format compatible with self_opt_support pipeline:
        - operation_type: 'fractal_partition'
        - partition_id: unique identifier
        - communities: metadata with separately computed canonical C(t)
        - telemetry: global coherence, sense_index, phase metrics
        - network_metadata: node count, edge count, partition count

        The entries index references one graph payload per returned partition.
        Node IDs retain their scalar JSON types. Graph attributes, triad, and
        JSON history are preserved; unsupported runtime state raises ValueError.
        """
        from datetime import datetime, timezone
        from pathlib import Path

        from ..engines.manifest import collect_manifest_telemetry, write_manifest_bundle

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Perform partitioning
        partitions = self.partition_network(graph)

        telemetry = collect_manifest_telemetry(graph)

        # Extract network metadata
        node_order = {node: i for i, node in enumerate(graph)}
        node_count = len(node_order)
        edge_count = graph.number_of_edges()

        # Serialize partition communities
        communities_serialized = []
        graph_payloads = []
        for partition_idx, (node_set, subgraph) in enumerate(partitions):
            community_telemetry = collect_manifest_telemetry(subgraph)
            graph_payloads.append(
                (
                    f"{partition_id}:p{partition_idx}",
                    subgraph,
                    community_telemetry,
                )
            )

            community_data = {
                "partition_index": partition_idx,
                "node_count": len(node_set),
                "edge_count": subgraph.number_of_edges(),
                "node_ids": sorted(node_set, key=node_order.__getitem__),
                "community_C_t": community_telemetry["coherence"],
                "community_coherence": community_telemetry["coherence"],
                "coherence_metric_kind": "canonical_C_t",
            }
            communities_serialized.append(community_data)

        # Build manifest
        manifest = {
            "operation_type": "fractal_partition",
            "partition_id": partition_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "network_metadata": {
                "node_count": node_count,
                "edge_count": edge_count,
                "partition_count": len(partitions),
            },
            "telemetry": telemetry,
            "communities": communities_serialized,
            "partitioner_config": {
                "max_partition_size": self.max_partition_size,
                "affinity_threshold": self.affinity_threshold,
                "coherence_threshold": self.coherence_threshold,
                "use_spatial_index": self.use_spatial_index,
                "adaptive": self.adaptive,
            },
        }

        # Write summary
        summary = {
            "operation_type": "fractal_partition",
            "partition_id": partition_id,
            "partition_count": len(partitions),
            "C_t": telemetry.get("coherence"),
            "coherence": telemetry.get("coherence"),
            "coherence_metric_kind": "canonical_C_t",
            "sense_index": telemetry.get("sense_index"),
            "average_community_size": node_count / len(partitions) if partitions else 0,
        }
        return {
            "partitions": partitions,
            **write_manifest_bundle(
                output_dir,
                "fractal_partition_manifest.json",
                "fractal_partition_summary.json",
                manifest,
                summary,
                graph_payloads,
            ),
        }
