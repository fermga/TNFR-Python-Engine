from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, MutableMapping

from tnfr.types import DeltaNFRHook, NodeId, TNFRGraph
from tnfr.utils.cache import DnfrCache as DnfrCache

__all__: tuple[str, ...]

def _write_dnfr_metadata(
    G: TNFRGraph,
    *,
    weights: Mapping[str, float],
    hook_name: str,
    note: str | None = ...,
) -> None: ...
def _resolve_dnfr_weights(G: TNFRGraph) -> Mapping[str, float]: ...
def _compute_delta_nfr_from_relative_sources(
    G: TNFRGraph,
    *,
    nodes: Iterable[NodeId],
    phase: Iterable[object],
    neighbors: Iterable[Iterable[int]],
    phase_sources: Iterable[object],
    profile: MutableMapping[str, object] | None = ...,
) -> None: ...
def default_compute_delta_nfr(
    G: TNFRGraph,
    *,
    cache_size: int | None = ...,
    n_jobs: int | None = ...,
    profile: MutableMapping[str, Any] | None = ...,
) -> None: ...
def dnfr_epi_vf_mixed(G: TNFRGraph, *, n_jobs: int | None = ...) -> None: ...
def dnfr_laplacian(G: TNFRGraph, *, n_jobs: int | None = ...) -> None: ...
def dnfr_phase_only(G: TNFRGraph, *, n_jobs: int | None = ...) -> None: ...
def set_delta_nfr_hook(
    G: TNFRGraph,
    func: DeltaNFRHook,
    *,
    name: str | None = ...,
    note: str | None = ...,
) -> None: ...
def __getattr__(name: str) -> Any: ...
