from __future__ import annotations

import abc
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

from ..operators import apply_glyph as apply_glyph
from ..operators.emission_observation import _EmissionSelectionContext
from ..operators.native_positive_window import _NativeSourceBinding
from ..selector import _selector_parallel_jobs as _selector_parallel_jobs
from ..types import GlyphCode as GlyphCode
from ..types import GlyphSelector, HistoryState, NodeId, TNFRGraph
from .native_epi_source import NativeEPIBatchObservation, _NativeEPIBatchCapture
from .native_operator_observation import (
    NativeOperatorDecision as NativeOperatorDecision,
)
from .native_operator_observation import (
    NativeSelectorObservation as NativeSelectorObservation,
)

__all__ = [
    "GlyphCode",
    "AbstractSelector",
    "DefaultGlyphSelector",
    "NativeOperatorDecision",
    "NativeSelectorObservation",
    "apply_native_operator_batch",
    "ParametricGlyphSelector",
    "default_glyph_selector",
    "parametric_glyph_selector",
    "_SelectorPreselection",
    "_configure_selector_weights",
    "_apply_selector",
    "_apply_glyphs",
    "_selector_parallel_jobs",
    "_prepare_selector_preselection",
    "_resolve_preselected_glyph",
    "_choose_glyph",
]

class AbstractSelector(ABC, metaclass=abc.ABCMeta):
    def prepare(self, graph: TNFRGraph, nodes: Sequence[NodeId]) -> None: ...
    @abstractmethod
    def select(self, graph: TNFRGraph, node: NodeId) -> GlyphCode: ...
    def __call__(self, graph: TNFRGraph, node: NodeId) -> GlyphCode: ...

def _configure_selector_weights(G: TNFRGraph) -> Mapping[str, float]: ...
@dataclass
class _SelectorPreselection:
    kind: str
    metrics: Mapping[Any, tuple[float, float, float]]
    base_choices: Mapping[Any, GlyphCode]
    thresholds: Mapping[str, float] | None = ...
    margin: float | None = ...
    weights: Mapping[str, float] | None = ...
    acceleration_source: str = ...
    acceleration_window: tuple[Any, Any] | None = ...

class DefaultGlyphSelector(AbstractSelector):
    def __init__(self) -> None: ...
    def prepare(self, graph: TNFRGraph, nodes: Sequence[NodeId]) -> None: ...
    def select(
        self,
        graph: TNFRGraph,
        node: NodeId,
        *,
        _selection_details: dict[str, Any] | None = ...,
    ) -> GlyphCode: ...

class ParametricGlyphSelector(AbstractSelector):
    def __init__(self) -> None: ...
    def prepare(
        self,
        graph: TNFRGraph,
        nodes: Sequence[NodeId],
        *,
        _episode_selection_context: Any = ...,
    ) -> None: ...
    def select(
        self,
        graph: TNFRGraph,
        node: NodeId,
        *,
        _selection_details: dict[str, Any] | None = ...,
    ) -> GlyphCode: ...

default_glyph_selector: DefaultGlyphSelector
parametric_glyph_selector: ParametricGlyphSelector

def _choose_glyph(
    G: TNFRGraph,
    n: NodeId,
    selector: GlyphSelector,
    use_canon: bool,
    h_al: MutableMapping[Any, int],
    h_en: MutableMapping[Any, int],
    al_max: int,
    en_max: int,
) -> GlyphCode: ...
def _prepare_selector_preselection(
    G: TNFRGraph, selector: GlyphSelector, nodes: Sequence[NodeId]
) -> _SelectorPreselection | None: ...
def _resolve_preselected_glyph(
    G: TNFRGraph,
    n: NodeId,
    selector: GlyphSelector,
    preselection: _SelectorPreselection | None,
    *,
    _selection_details: dict[str, Any] | None = ...,
) -> GlyphCode: ...
def _apply_glyphs(
    G: TNFRGraph,
    selector: GlyphSelector,
    hist: HistoryState,
    *,
    _decision_trace: list[NativeOperatorDecision] | None = ...,
    _epi_capture: _NativeEPIBatchCapture | None = ...,
    _source_guard: Any = ...,
    _episode_selection_context: Any = ...,
) -> None: ...
def apply_native_operator_batch(
    graph: TNFRGraph,
    history: HistoryState,
    *,
    decision_trace: list[NativeOperatorDecision] | None = ...,
    epi_trace: list[NativeEPIBatchObservation] | None = ...,
) -> None: ...
def _apply_selector(G: TNFRGraph) -> GlyphSelector: ...

_NATIVE_SOURCE_BINDINGS: tuple[tuple[str, object], ...]
_NATIVE_SOURCE_SELECTOR_BINDINGS: tuple[
    tuple[type[AbstractSelector], tuple[tuple[str, object], ...]], ...
]

@dataclass(frozen=True, slots=True)
class _GlyphBatchAdmission:
    window: int
    use_canon: bool
    al_max: int
    en_max: int
    nodes: tuple[NodeId, ...]
    h_al: MutableMapping[NodeId, int]
    h_en: MutableMapping[NodeId, int]
    next_al: dict[NodeId, int]
    next_en: dict[NodeId, int]

def _native_selector_kind(selector: GlyphSelector) -> str: ...
def _validate_decision_trace(trace: list[NativeOperatorDecision] | None) -> None: ...
def _preflight_glyph_batch(
    G: TNFRGraph, hist: HistoryState, *, waiting_emission: bool = ...
) -> _GlyphBatchAdmission: ...

_Completion = TypeVar("_Completion")

def _apply_last_waiting_emission_batch(
    graph: TNFRGraph,
    history: HistoryState,
    pair: tuple[NodeId, NodeId],
    complete: Callable[
        [str, int, MutableMapping[Any, int], MutableMapping[Any, int], int], _Completion
    ],
) -> _Completion: ...
def _apply_native_operator_batch(
    graph: TNFRGraph,
    history: HistoryState,
    *,
    decision_trace: list[NativeOperatorDecision] | None = ...,
    epi_trace: list[NativeEPIBatchObservation] | None = ...,
    _source_guard: _NativeSourceBinding | None = ...,
    _episode_selection_context: _EmissionSelectionContext | None = ...,
) -> None: ...
