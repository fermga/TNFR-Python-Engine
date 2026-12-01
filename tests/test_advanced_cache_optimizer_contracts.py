"""Bookkeeping contracts of the advanced cache optimizer.

Cache owners are replaced by small recording stand-ins, so no spectral basis or
field is computed. The savings the optimizer reports are estimates from its
configured coefficients; these controls check dispatch, accounting and bounds,
not that any saving was measured.
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import pytest

from tnfr.dynamics import advanced_cache_optimizer as owner
from tnfr.dynamics.advanced_cache_optimizer import (
    CacheOptimizationStrategy,
    TNFRAdvancedCacheOptimizer,
    record_computation,
)


class _CacheStandIn:
    """Report declared statistics and remember each warm-up request."""

    def __init__(
        self,
        *,
        spectral_hits: int = 0,
        hits: int = 0,
        entry_types: dict[str, int] | None = None,
        total_size_mb: float = 0.0,
    ) -> None:
        self.spectral_hits, self.hits = spectral_hits, hits
        self.entry_types, self.total_size_mb = entry_types or {}, total_size_mb
        self.warmed: list[tuple[str, Any]] = []

    def get_stats(self) -> dict[str, int]:
        return {"spectral_hits": self.spectral_hits}

    def get_cache_stats(self) -> dict[str, int]:
        return {"hits": self.hits}

    def get_cache_info(self) -> dict[str, Any]:
        return {
            "entry_types": dict(self.entry_types),
            "total_size_mb": self.total_size_mb,
        }

    def get_spectral_basis(self, graph: Any) -> None:
        self.warmed.append(("spectral", graph))

    def get_structural_fields(self, graph: Any) -> None:
        self.warmed.append(("structural", graph))


def _optimizer(**owners: Any) -> TNFRAdvancedCacheOptimizer:
    optimizer = TNFRAdvancedCacheOptimizer()
    for name in ("unified_cache", "fft_cache", "structural_cache"):
        setattr(optimizer, name, owners.get(name))
    return optimizer


def _neutral(result: owner.CacheOptimizationResult) -> bool:
    return (
        result.cache_hits_improved == 0
        and result.memory_saved_mb == 0.0
        and result.computation_time_saved == 0.0
        and result.prefetch_accuracy == 0.0
        and result.compression_ratio == 1.0
    )


def test_an_observed_alternation_warms_only_its_recorded_continuation():
    spectral, structural = _CacheStandIn(), _CacheStandIn()
    optimizer = _optimizer(fft_cache=spectral, structural_cache=structural)
    graph = nx.path_graph(3)
    for name in ("spectral_basis", "field_readout", "spectral_basis", "field_readout"):
        optimizer.record_computation(name)

    # The recent tail (spectral_basis, field_readout) was followed once before,
    # by spectral_basis; nothing recorded ever followed it with a field request.
    (result,) = optimizer.optimize_cache_strategy(
        graph, [CacheOptimizationStrategy.PREDICTIVE_PREFETCH]
    )
    assert spectral.warmed == [("spectral", graph)]
    assert structural.warmed == []
    assert result.cache_hits_improved == 1
    assert result.nodes_processed == 3
    assert 0.0 < result.prefetch_accuracy <= 1.0
    assert optimizer.get_optimization_stats()["prefetch_queue_size"] == 0

    # Without a new recorded computation the same request repeats the warm-up;
    # a disabled optimizer never touches a cache owner.
    disabled = _optimizer(fft_cache=spectral, structural_cache=structural)
    disabled.enable_predictive_prefetch = False
    for name in ("spectral_basis", "field_readout", "spectral_basis", "field_readout"):
        disabled.record_computation(name)
    (skipped,) = disabled.optimize_cache_strategy(
        graph, [CacheOptimizationStrategy.PREDICTIVE_PREFETCH]
    )
    assert _neutral(skipped) and spectral.warmed == [("spectral", graph)]


def test_a_failing_cache_owner_does_not_abort_the_request():
    class _Failing(_CacheStandIn):
        def get_spectral_basis(self, graph: Any) -> None:
            raise RuntimeError("basis unavailable")

    optimizer = _optimizer(fft_cache=_Failing())
    for name in ("spectral_basis", "field_readout", "spectral_basis", "field_readout"):
        optimizer.record_computation(name)
    (result,) = optimizer.optimize_cache_strategy(
        nx.path_graph(2), [CacheOptimizationStrategy.PREDICTIVE_PREFETCH]
    )
    assert result.cache_hits_improved == 0
    assert result.computation_time_saved == 0.0
    assert optimizer.get_optimization_stats()["prefetch_queue_size"] == 0


def test_results_follow_the_requested_order_and_totals_are_their_sums():
    optimizer = _optimizer(
        unified_cache=_CacheStandIn(
            entry_types={"spectral_decomp": 10, "structural_fields": 10, "other": 10},
            total_size_mb=64.0,
        ),
        fft_cache=_CacheStandIn(spectral_hits=3),
        structural_cache=_CacheStandIn(hits=5),
    )
    for index in range(12):
        optimizer.record_computation(f"step_{index % 3}")
    requested = [
        CacheOptimizationStrategy.SPECTRAL_PERSISTENCE,
        CacheOptimizationStrategy.PATTERN_COMPRESSION,
        CacheOptimizationStrategy.CROSS_ENGINE_SHARING,
        CacheOptimizationStrategy.TEMPORAL_LOCALITY,
        CacheOptimizationStrategy.DEPENDENCY_PRESERVATION,
        CacheOptimizationStrategy.IMPORTANCE_WEIGHTING,
        CacheOptimizationStrategy.PATTERN_COMPRESSION,
    ]
    graph = nx.cycle_graph(6)

    results = optimizer.optimize_cache_strategy(graph, requested, target_memory_mb=48.0)

    assert [result.strategy for result in results] == requested
    assert all(result.nodes_processed == 6 for result in results)
    assert all(result.optimization_time >= 0.0 for result in results)
    assert all(result.memory_saved_mb >= 0.0 for result in results)
    assert all(result.computation_time_saved >= 0.0 for result in results)
    assert all(result.compression_ratio >= 1.0 for result in results)
    # The two identical requests are evaluated independently and agree.
    assert results[1].compression_ratio == results[6].compression_ratio
    assert results[1].memory_saved_mb == results[6].memory_saved_mb
    stats = optimizer.get_optimization_stats()
    assert stats["total_optimizations"] == len(requested)
    time_total = memory_total = 0.0
    for result in results:
        time_total += result.computation_time_saved
        memory_total += result.memory_saved_mb
    assert stats["total_time_saved"] == time_total
    assert stats["total_memory_saved_mb"] == memory_total
    assert stats["recent_computations"] == 12
    assert stats["cache_instances"] == {
        "core_cache": optimizer.core_cache is not None,
        "unified_cache": True,
        "fft_cache": True,
        "structural_cache": True,
    }


@pytest.mark.parametrize("strategy", tuple(CacheOptimizationStrategy))
def test_absent_owners_and_an_empty_history_report_no_saving(strategy):
    optimizer = _optimizer()
    optimizer.enable_pattern_compression = False
    (result,) = optimizer.optimize_cache_strategy(nx.path_graph(4), [strategy])
    assert result.strategy is strategy
    assert _neutral(result)
    stats = optimizer.get_optimization_stats()
    assert stats["total_optimizations"] == 1
    assert stats["total_time_saved"] == stats["total_memory_saved_mb"] == 0.0


def test_compression_estimate_never_reports_expansion_as_a_saving():
    optimizer = _optimizer()
    strategy = [CacheOptimizationStrategy.PATTERN_COMPRESSION]
    ratios = []
    for nodes in (1, 6, 399, 400, 401, 5000):
        (result,) = optimizer.optimize_cache_strategy(nx.empty_graph(nodes), strategy)
        assert result.nodes_processed == nodes
        assert result.compression_ratio >= 1.0
        if result.compression_ratio == 1.0:
            # No estimated compression: neither memory nor I/O time is claimed.
            assert _neutral(result)
        else:
            assert result.memory_saved_mb > 0.0
        ratios.append(result.compression_ratio)
    assert ratios == sorted(ratios)
    assert ratios[0] == 1.0 < ratios[-1]
    assert optimizer.get_optimization_stats()["total_memory_saved_mb"] >= 0.0


def test_eviction_estimate_stays_within_the_declared_excess():
    unified = _CacheStandIn(total_size_mb=100.0)
    optimizer = _optimizer(unified_cache=unified)
    strategy = [CacheOptimizationStrategy.IMPORTANCE_WEIGHTING]
    graph = nx.path_graph(2)

    (over,) = optimizer.optimize_cache_strategy(graph, strategy, target_memory_mb=90.0)
    assert 0.0 < over.memory_saved_mb <= 10.0
    (far_over,) = optimizer.optimize_cache_strategy(
        graph, strategy, target_memory_mb=1.0
    )
    assert over.memory_saved_mb <= far_over.memory_saved_mb <= 100.0
    for target in (100.0, 250.0, None):
        (within,) = optimizer.optimize_cache_strategy(
            graph, strategy, target_memory_mb=target
        )
        assert within.memory_saved_mb == 0.0


def test_decorator_records_on_the_shared_instance_and_keeps_the_call(monkeypatch):
    monkeypatch.setattr(owner, "_global_cache_optimizer", None)

    @record_computation("spectral_basis")
    def scaled(value, *, factor=2):
        return value * factor

    assert scaled(3) == 6 and scaled(4, factor=5) == 20
    shared = owner.get_cache_optimizer()
    assert owner.get_cache_optimizer() is shared
    assert shared.get_optimization_stats()["recent_computations"] == 2
    assert owner.create_advanced_cache_optimizer(max_patterns=7) is not shared
    assert owner.create_advanced_cache_optimizer(max_patterns=7).max_patterns == 7
