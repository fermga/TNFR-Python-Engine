"""Static signatures for the byte-pinned local-capacity history owner."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, tzinfo
from fractions import Fraction as Q

import networkx as nx

from ..dynamics.relational import RelationalExchangeModel
from ..mathematics._rational_interval import I
from ..physics.relational_sine_support import SineSupportExchangeComparison

MODEL: RelationalExchangeModel

TIMES: tuple[Q, Q, Q]

PARENT: int

CONTEXT: dict[str, str | bool]

PRESSURE_ERROR_BUDGET: Q

class _EventClock:
    @classmethod
    def now(cls, tz: tzinfo | None = None) -> datetime: ...

def capture(graph: nx.Graph) -> SineSupportExchangeComparison: ...
def numerical_field(
    source: SineSupportExchangeComparison,
) -> Callable[[float, tuple[float, ...]], tuple[float, ...]]: ...
def capture_source(
    source: SineSupportExchangeComparison,
) -> SineSupportExchangeComparison: ...
def _fresh_pressure_bounds(source: SineSupportExchangeComparison) -> tuple[I, ...]: ...
def refresh_pressure(graph: nx.Graph) -> SineSupportExchangeComparison: ...
def _admit_execution_settings(graph: nx.Graph) -> None: ...
def declared_preparation() -> nx.Graph[int]: ...
def _state(graph: nx.Graph) -> tuple[float, ...]: ...
def encode_result(value: object) -> object: ...
def evaluate_local_history(graph: nx.Graph) -> dict[str, object]: ...
