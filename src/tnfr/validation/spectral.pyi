from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from ..mathematics.operators import CoherenceOperator, FrequencyOperator
from ..mathematics.spaces import HilbertSpace
from .base import ValidationOutcome, Validator

@dataclass(slots=True)
class NFRValidator(Validator[np.ndarray]):
    hilbert_space: HilbertSpace
    coherence_operator: CoherenceOperator
    coherence_threshold: float
    frequency_operator: FrequencyOperator | None = ...
    atol: float = ...
    @property
    def spectral_operator(self) -> CoherenceOperator: ...
    @property
    def spectral_expectation_threshold(self) -> float: ...
    def validate(
        self,
        subject: Sequence[complex] | np.ndarray,
        /,
        *,
        enforce_frequency_positivity: bool | None = ...,
    ) -> ValidationOutcome[np.ndarray]: ...
    def validate_state(
        self,
        state: Sequence[complex] | np.ndarray,
        *,
        enforce_frequency_positivity: bool | None = ...,
    ) -> tuple[bool, dict[str, Any]]: ...
    def report(self, outcome: ValidationOutcome[np.ndarray]) -> str: ...

__all__ = ("NFRValidator",)
