from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

__all__ = ["StateProjector", "BasicStateProjector"]

ComplexVector = npt.NDArray[np.complex128]

class StateProjector(Protocol):
    def __call__(
        self,
        epi: float,
        nu_f: float,
        theta: float,
        dim: int,
        rng: np.random.Generator | None = None,
    ) -> ComplexVector: ...

@dataclass
class BasicStateProjector:
    dtype: np.dtype[np.complex128] = ...
    atol: float = ...
    def __call__(
        self,
        epi: float,
        nu_f: float,
        theta: float,
        dim: int,
        rng: np.random.Generator | None = None,
    ) -> ComplexVector: ...
