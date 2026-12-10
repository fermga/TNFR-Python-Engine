from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

from tnfr.types import TNFRGraph

__all__: tuple[str, ...]

def _gamma_integration_policy(graph: TNFRGraph, method: str) -> tuple[bool, bool]: ...
def _validate_clock_grid(
    t0: float, dt_step: float, steps: int, *, require_midpoint: bool = ...
) -> float: ...

class AbstractIntegrator:
    def integrate(
        self,
        graph: TNFRGraph,
        *,
        dt: float | None = ...,
        t: float | None = ...,
        method: str | None = ...,
        n_jobs: int | None = ...,
    ) -> None: ...

class DefaultIntegrator(AbstractIntegrator):
    def __init__(self) -> None: ...

def _node_state(nd: dict[str, Any]) -> tuple[float, float, float, float]: ...
def prepare_integration_params(
    G: TNFRGraph,
    dt: float | None = ...,
    t: float | None = ...,
    method: Literal["euler", "rk4"] | None = ...,
) -> tuple[float, int, float, Literal["euler", "rk4"]]: ...
def rk4_coupled_step(
    state: tuple[float, ...],
    rhs: Callable[[float, tuple[float, ...]], tuple[float, ...]],
    *,
    t: float,
    dt: float,
) -> tuple[float, ...]: ...
def update_epi_via_nodal_equation(
    G: TNFRGraph,
    *,
    dt: float | None = ...,
    t: float | None = ...,
    method: Literal["euler", "rk4"] | None = ...,
    n_jobs: int | None = ...,
) -> None: ...
def _integration_clip_policy(
    graph: TNFRGraph,
) -> tuple[float, float, Literal["hard", "soft"], float]: ...
