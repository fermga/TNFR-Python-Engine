"""Held Emission endpoints and the closing half-weight Resonance on a pair."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

from .._binary64 import uses_ieee_binary64_rounding
from .._exact_time import represented_fraction
from ..dynamics._euler_kernel import euler_update
from ..operators._neighbor_epi_kernel import neighbor_epi_blend_value


@dataclass(frozen=True, slots=True)
class HeldPressureResponse:
    """Individual held endpoints and their pooled form under both arithmetics."""

    exact_endpoints: tuple[Fraction, Fraction]
    exact_mean: Fraction
    stored_endpoints: tuple[float, float]
    stored_mean: float


def held_pressure_response(
    *, entry_form: float, duration: float, pressures: tuple[float, float]
) -> HeldPressureResponse:
    """Predict the unforced, unclipped pair response to a fixed elapsed duration.

    The prepared scalar members have the same entry form and capacity 1/2.
    The caller binds the elapsed interval, holds both pressures and establishes
    live AL and RA admission. No timing decision or graph operation occurs here.
    """
    if not uses_ieee_binary64_rounding():
        raise ValueError("held pressure response requires nearest-even binary64")
    if type(pressures) is not tuple or len(pressures) != 2:
        raise TypeError("two held pressures must be supplied as a tuple")
    entry = represented_fraction(entry_form, "entry form")
    elapsed = represented_fraction(duration, "elapsed duration")
    left, right = pressures
    p_left = represented_fraction(left, "first pressure")
    p_right = represented_fraction(right, "second pressure")
    if elapsed <= 0 or not (
        0.3 <= 2 * entry_form < 0.5 and 0.3 <= left <= 0.5 and 0.3 <= right <= 0.5
    ):
        raise ValueError("held inputs are outside the pooled return chart")
    exact = (entry + elapsed * p_left / 2, entry + elapsed * p_right / 2)
    if max(exact) >= Fraction(1, 2):
        raise ValueError("exact endpoint leaves the pooled return chart")
    stored = (
        euler_update(entry_form, duration, left / 2),
        euler_update(entry_form, duration, right / 2),
    )
    if max(stored) >= 0.5:
        raise ValueError("stored endpoint leaves the pooled return chart")
    return HeldPressureResponse(
        exact, (exact[0] + exact[1]) / 2, stored, neighbor_epi_blend_value(*stored, 0.5)
    )
