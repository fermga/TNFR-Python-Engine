from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from typing import Any, TypeAlias

from ._delayed_remesh_kernel import (
    DelayedRemeshNodeProposal as DelayedRemeshNodeProposal,
)
from ._delayed_remesh_kernel import DelayedRemeshPlan as DelayedRemeshPlan
from ._delayed_remesh_kernel import DelayedRemeshResult as DelayedRemeshResult
from ._delayed_remesh_kernel import (
    DelayedRemeshStabilityEvidence as DelayedRemeshStabilityEvidence,
)

__all__ = [
    "DelayedRemeshNodeProposal",
    "DelayedRemeshPlan",
    "DelayedRemeshResult",
    "DelayedRemeshStabilityEvidence",
    "apply_network_remesh",
    "plan_network_remesh",
    "apply_topological_remesh",
    "apply_remesh_if_globally_stable",
    "apply_network_remesh_with_memory",
    "compute_structural_signature",
    "detect_recursive_patterns",
    "identify_pattern_origin",
]

CommunityGraph: TypeAlias = Any

def plan_network_remesh(
    G: CommunityGraph,
    *,
    include_stability_evidence: bool = False,
    metric_weights: Mapping[Hashable, Any] | Sequence[Any] | None = None,
) -> DelayedRemeshPlan: ...
def apply_network_remesh(
    G: CommunityGraph,
    *,
    include_stability_evidence: bool = False,
    metric_weights: Mapping[Hashable, Any] | Sequence[Any] | None = None,
) -> DelayedRemeshResult: ...
def apply_topological_remesh(
    G: CommunityGraph,
    mode: str | None = None,
    *,
    k: int | None = None,
    p_rewire: float = 0.2,
    seed: int | None = None,
) -> None: ...
def apply_remesh_if_globally_stable(
    G: CommunityGraph, stable_step_window: int | None = None, **kwargs: Any
) -> None: ...
def apply_network_remesh_with_memory(
    G: CommunityGraph,
    *,
    enable_structural_memory: bool = ...,
    similarity_threshold: float = ...,
    similarity_metric: str = ...,
    propagation_strength: float = ...,
    min_cluster_size: int = ...,
) -> None: ...
def compute_structural_signature(G: CommunityGraph, node: Hashable) -> Any: ...
def detect_recursive_patterns(
    G: CommunityGraph,
    threshold: float = ...,
    metric: str = ...,
    min_cluster_size: int = ...,
) -> list[list[Hashable]]: ...
def identify_pattern_origin(
    G: CommunityGraph, cluster: Sequence[Hashable]
) -> Hashable | None: ...
