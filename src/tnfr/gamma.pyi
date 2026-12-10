from __future__ import annotations

from typing import Any, Callable, Mapping, NamedTuple

from .metrics.trig_cache import TrigCache
from .types import GammaSpec, NodeId, TNFRGraph

__all__: tuple[str, ...]

class GammaEntry(NamedTuple):
    fn: Callable[[TNFRGraph, NodeId, float | int, GammaSpec], float]
    needs_kuramoto: bool

DEFAULT_GAMMA: Mapping[str, Any]
GAMMA_REGISTRY: dict[str, GammaEntry]
_BUILTIN_GAMMA_ENTRIES: dict[str, GammaEntry]

def _get_gamma_spec(
    G: TNFRGraph, *, strict: bool = ..., cache: bool = ...
) -> GammaSpec: ...
def _uses_builtin_gamma(spec: GammaSpec) -> bool: ...
def _gamma_params(cfg: GammaSpec, **defaults: float) -> tuple[float, ...]: ...
def _kuramoto_from_trig(trig: TrigCache) -> tuple[float, float]: ...
def kuramoto_R_psi(G: TNFRGraph) -> tuple[float, float]: ...
def gamma_none(G: TNFRGraph, node: NodeId, t: float | int, cfg: GammaSpec) -> float: ...
def gamma_kuramoto_linear(
    G: TNFRGraph, node: NodeId, t: float | int, cfg: GammaSpec
) -> float: ...
def gamma_kuramoto_bandpass(
    G: TNFRGraph, node: NodeId, t: float | int, cfg: GammaSpec
) -> float: ...
def gamma_kuramoto_tanh(
    G: TNFRGraph, node: NodeId, t: float | int, cfg: GammaSpec
) -> float: ...
def gamma_harmonic(
    G: TNFRGraph, node: NodeId, t: float | int, cfg: GammaSpec
) -> float: ...
def eval_gamma(
    G: TNFRGraph,
    node: NodeId,
    t: float | int,
    *,
    strict: bool = ...,
    log_level: int | None = ...,
) -> float: ...
def eval_gamma_vectorized(
    G: TNFRGraph, theta_arr: Any, t: float, np_mod: Any, *, strict: bool = ...
) -> Any: ...
