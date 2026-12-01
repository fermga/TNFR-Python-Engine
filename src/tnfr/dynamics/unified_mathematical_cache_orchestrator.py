"""Experimental compatibility dispatcher for structural fields and spectral services.

Structural aliases return the full detached field entry. Historical FFT query
names return the spectral basis; new callers should request spectral_basis.
Lookup counts describe the owner selected for this call. An elapsed duration
does not establish a time or memory saving.
"""

import threading
import time
import warnings
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

from typing_extensions import TypedDict, Unpack

try:
    import networkx as nx

    HAS_NETWORKX = True
except ImportError:
    HAS_NETWORKX = False
    if not TYPE_CHECKING:
        nx = None

# Import all cache systems
try:
    from ..utils.cache import TNFRHierarchicalCache, get_global_cache
    from .advanced_cache_optimizer import (
        CacheOptimizationStrategy,
        TNFRAdvancedCacheOptimizer,
        get_cache_optimizer,
    )
    from .fft_cache_coordinator import FFTCacheCoordinator, get_fft_cache_coordinator
    from .multi_modal_cache import TNFRUnifiedMultiModalCache, get_unified_cache
    from .structural_cache import StructuralCoherenceCache, get_structural_cache

    HAS_ALL_CACHES = True
except ImportError:
    HAS_ALL_CACHES = False

# Import mathematical engines
try:
    from .emergent_centralization import TNFREmergentCentralizationEngine
    from .spectral_structural_fusion import TNFRSpectralStructuralFusionEngine

    HAS_FUSION_ENGINES = True
except ImportError:
    HAS_FUSION_ENGINES = False


class CacheMathematicalDependency(Enum):
    """Mathematical dependencies between cached computations."""

    SPECTRAL_TO_STRUCTURAL = (
        "spectral_to_structural"  # Eigendecomposition → Φ_s, |∇φ|, K_φ, ξ_C
    )
    SPECTRAL_TO_FFT = "spectral_to_fft"  # Eigendecomposition → FFT arithmetic
    COORDINATION_TO_CACHE = "coordination_to_cache"  # Centrality → cache placement
    TEMPORAL_TO_SPATIAL = "temporal_to_spatial"  # Time evolution → spatial patterns
    PHASE_TO_FREQUENCY = "phase_to_frequency"  # Phase synchrony → frequency locking


@dataclass
class MathematicalCacheEntry:
    """Cache entry with mathematical dependency tracking."""

    data: Any
    computation_signature: str
    mathematical_dependencies: set[str] = field(default_factory=set)
    temporal_scale: float = 1.0  # dt scale
    spatial_scale: int = 1  # node count scale
    coherence_requirements: dict[str, float] = field(default_factory=dict)
    last_accessed: float = field(default_factory=time.time)
    access_count: int = 0


@dataclass
class CacheOrchestrationResult:
    """Result of cache orchestration operation."""

    total_cache_hits: int = 0
    total_cache_misses: int = 0
    cross_cache_sharing_events: int = 0
    mathematical_consistency_checks: int = 0
    predictive_prefetch_successes: int = 0
    cache_topology_adaptations: int = 0
    total_time_saved: float = 0.0
    total_memory_saved_mb: float = 0.0
    elapsed_seconds: float = 0.0


class TNFRUnifiedMathematicalCacheOrchestrator:
    """
    Route supported operations to their data owners. The legacy consistency
    switch is accepted for source compatibility. Each owner always checks its
    mathematical input dependencies before reuse.
    """

    def __init__(
        self,
        enable_mathematical_consistency: bool = True,
        enable_predictive_prefetch: bool = True,
        enable_adaptive_topology: bool = True,
    ):
        self.enable_mathematical_consistency = enable_mathematical_consistency
        self.enable_predictive_prefetch = enable_predictive_prefetch
        self.enable_adaptive_topology = enable_adaptive_topology

        # Cache system instances
        if HAS_ALL_CACHES:
            self.global_cache: "TNFRHierarchicalCache | None" = get_global_cache()
            self.unified_cache: "TNFRUnifiedMultiModalCache | None" = (
                get_unified_cache()
            )
            self.structural_cache: "StructuralCoherenceCache | None" = (
                get_structural_cache()
            )
            self.fft_cache: "FFTCacheCoordinator | None" = get_fft_cache_coordinator()
            self.cache_optimizer: "TNFRAdvancedCacheOptimizer | None" = (
                get_cache_optimizer()
            )
        else:
            self.global_cache = None
            self.unified_cache = None
            self.structural_cache = None
            self.fft_cache = None
            self.cache_optimizer = None

        # Fusion engines
        if HAS_FUSION_ENGINES:
            self.fusion_engine: "TNFRSpectralStructuralFusionEngine | None" = (
                TNFRSpectralStructuralFusionEngine()
            )
            self.centralization_engine: "TNFREmergentCentralizationEngine | None" = (
                TNFREmergentCentralizationEngine()
            )
        else:
            self.fusion_engine = None
            self.centralization_engine = None

        # Performance tracking
        self.orchestration_stats = CacheOrchestrationResult()

        # Thread safety
        self._lock = threading.RLock()

    def orchestrate_computation(
        self,
        G: Any,
        computation_type: str,
        parameters: dict[str, Any],
        force_recompute: bool = False,
    ) -> tuple[Any, CacheOrchestrationResult]:
        """Delegate reuse to the selected owner; unsupported parameters fail explicitly."""
        start = time.perf_counter()
        observation = CacheOrchestrationResult()
        data: Any
        if parameters:
            raise ValueError(
                f"unsupported parameters for {computation_type}: {sorted(parameters)!r}"
            )
        if G is None:
            raise ValueError("a graph is required")

        def record_lookup(hit: bool) -> None:
            observation.total_cache_hits += int(hit)
            observation.total_cache_misses += int(not hit)

        with self._lock:
            if computation_type in {
                "structural_potential",
                "phase_gradient",
                "phase_curvature",
                "structural_fields",
            }:
                from .structural_cache import HAS_NETWORKX, HAS_PHYSICS

                if self.structural_cache is None or not (HAS_PHYSICS and HAS_NETWORKX):
                    raise RuntimeError("structural field service unavailable")
                if self.enable_adaptive_topology:
                    observation.cache_topology_adaptations = self._adapt_cache_topology(
                        G
                    )
                basis = None
                if self.enable_predictive_prefetch and self.fusion_engine is not None:
                    basis = self.fusion_engine._ensure_spectral_basis(
                        G, force_recompute=force_recompute
                    )
                    observation.predictive_prefetch_successes = int(basis is not None)
                data = self.structural_cache.get_structural_fields(
                    G,
                    force_recompute=force_recompute,
                    spectral_basis=basis,
                    _on_lookup=record_lookup,
                )
            elif computation_type in {
                "spectral_basis",
                "fft_convolution",
                "harmonic_analysis",
                "spectral_filtering",
            }:
                if self.fft_cache is None:
                    raise RuntimeError("spectral basis service unavailable")
                if computation_type != "spectral_basis":
                    warnings.warn(
                        f"{computation_type} returned a spectral basis; request spectral_basis",
                        DeprecationWarning,
                        stacklevel=2,
                    )
                data = self.fft_cache.get_spectral_basis(
                    G, force_recompute=force_recompute, _on_lookup=record_lookup
                )
            elif computation_type == "cache_optimization":
                if self.cache_optimizer is None:
                    raise RuntimeError("cache optimization service unavailable")
                data = self.cache_optimizer.optimize_cache_strategy(
                    G, [CacheOptimizationStrategy.CROSS_ENGINE_SHARING]
                )
            else:
                raise ValueError(f"unsupported TNFR computation: {computation_type}")
            observation.elapsed_seconds = time.perf_counter() - start
            totals = self.orchestration_stats
            totals.total_cache_hits += observation.total_cache_hits
            totals.total_cache_misses += observation.total_cache_misses
            totals.predictive_prefetch_successes += (
                observation.predictive_prefetch_successes
            )
            totals.cache_topology_adaptations += observation.cache_topology_adaptations
            totals.elapsed_seconds += observation.elapsed_seconds
        return data, observation

    def _adapt_cache_topology(self, G: Any) -> int:
        """Adapt cache placement based on network topology."""
        if not self.centralization_engine or G is None:
            return 0

        try:
            # Discover coordination nodes and adapt cache accordingly
            patterns = self.centralization_engine.discover_centralization_patterns(G)
            if patterns:
                best_pattern = max(patterns, key=lambda p: p.efficiency_gain)
                if self.fusion_engine:
                    self.fusion_engine.coordinate_cache_with_central_nodes(
                        G, best_pattern.coordination_nodes, strategy="mathematical"
                    )
                return 1
        except Exception:
            pass

        return 0

    def get_orchestration_statistics(self) -> dict[str, Any]:
        """Get comprehensive orchestration statistics."""
        return {
            "cache_hits": self.orchestration_stats.total_cache_hits,
            "cache_misses": self.orchestration_stats.total_cache_misses,
            "cross_cache_sharing": self.orchestration_stats.cross_cache_sharing_events,
            "consistency_checks": self.orchestration_stats.mathematical_consistency_checks,
            "predictive_successes": self.orchestration_stats.predictive_prefetch_successes,
            "topology_adaptations": self.orchestration_stats.cache_topology_adaptations,
            "total_time_saved": self.orchestration_stats.total_time_saved,
            "total_memory_saved_mb": self.orchestration_stats.total_memory_saved_mb,
            "cached_signatures": 0,
            "elapsed_seconds": self.orchestration_stats.elapsed_seconds,
            "mathematical_dependencies": 0,  # this dispatcher owns no shared reuse key
            "available_systems": {
                "global_cache": self.global_cache is not None,
                "unified_cache": self.unified_cache is not None,
                "structural_cache": self.structural_cache is not None,
                "fft_cache": self.fft_cache is not None,
                "cache_optimizer": self.cache_optimizer is not None,
                "fusion_engine": self.fusion_engine is not None,
                "centralization_engine": self.centralization_engine is not None,
            },
        }

    def clear_all_caches(self) -> None:
        """Clear all cache systems for clean slate."""
        with self._lock:
            if self.structural_cache:
                self.structural_cache.clear_cache()

            if self.fft_cache:
                self.fft_cache.reset_local()

            # Reset orchestration stats
            self.orchestration_stats = CacheOrchestrationResult()


# Global orchestrator instance
_global_orchestrator = None


def get_unified_mathematical_cache_orchestrator() -> (
    TNFRUnifiedMathematicalCacheOrchestrator
):
    """Get or create the global unified cache orchestrator."""
    global _global_orchestrator
    if _global_orchestrator is None:
        _global_orchestrator = TNFRUnifiedMathematicalCacheOrchestrator()
    return _global_orchestrator


class _ComputationOptions(TypedDict, total=False):
    force_recompute: bool


def orchestrate_tnfr_computation(
    G: Any,
    computation_type: str,
    parameters: dict[str, Any] | None = None,
    **kwargs: Unpack[_ComputationOptions],
) -> tuple[Any, dict[str, Any]]:
    """Convenience function for orchestrated TNFR computation."""
    orchestrator = get_unified_mathematical_cache_orchestrator()
    result, stats = orchestrator.orchestrate_computation(
        G, computation_type, parameters or {}, **kwargs
    )
    return result, asdict(stats)
