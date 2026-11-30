"""Infer a missing first OZ receipt from one member's surviving observations."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

from .._binary64 import uses_ieee_binary64_rounding
from .._exact_time import finite_represented_real
from ..constants.canonical import DISSONANCE_AMPLIFICATION
from .directed_receipt_clock import directed_receipt_pooled_return
from .pooled_receipt_clock import _compatible_donors, _returned_pressure


@dataclass(frozen=True, slots=True)
class ErasedDirectedReceipt:
    """Donor candidates at the first suffix and after the executed timing decision."""

    compatible_donors: tuple[float, ...]
    timing_donors: tuple[float, ...]
    incoming_magnitudes: tuple[float, ...]

    @property
    def reconstructed_magnitude(self) -> float | None:
        """The missing directed magnitude when every surviving history agrees."""
        return (
            self.incoming_magnitudes[0] if len(self.incoming_magnitudes) == 1 else None
        )


def recover_erased_directed_receipt(
    *,
    pre_oz_pressure: float,
    returned_pressure: float,
    gain: float,
    entry_form: float,
    origin: float,
    executed_duration: float,
) -> ErasedDirectedReceipt:
    """Invert the first local OZ/suffix update on the full represented donor chart.

    This decoder assumes the ordinary two-request directed policy, exact pooled
    recovery, masked IL dispersion and dispatch of the earliest certified duration.
    The caller binds the member's own initial and post-suffix pressures and its
    completed first emission to this uninterrupted history. If several magnitudes
    survive, reconstruction abstains. No other member's observation is required.
    """
    if not uses_ieee_binary64_rounding():
        raise ValueError(
            "directed receipt reconstruction requires nearest-even binary64"
        )
    own, _ = finite_represented_real(pre_oz_pressure, "pre-OZ pressure")
    returned, exact_returned = finite_represented_real(
        returned_pressure, "returned pressure"
    )
    gain, exact_gain = finite_represented_real(gain, "gain")
    entry, _ = finite_represented_real(entry_form, "entry form")
    start, exact_start = finite_represented_real(origin, "origin")
    duration, exact_duration = finite_represented_real(
        executed_duration, "executed duration"
    )
    if (
        gain != DISSONANCE_AMPLIFICATION
        or not 0.3 <= own < 0.4
        or not 0.3 <= 2 * entry < 0.5
        or not 0 < returned <= 0.5
        or start < 0
        or not 0.5 <= duration <= 2
        or Fraction(start + duration) != exact_start + exact_duration
    ):
        raise ValueError("unsupported first directed receipt preparation or clock")

    # On [0.3, 0.5] every donor b lies on the 2^-54 grid. Subtracting b
    # from its rounded gain product is exact (Sterbenz). The gain product,
    # OZ sum and effective 3/4 suffix product each round with error <= q.
    # Thus |returned - 3/4 * (own_product + (gain-1)*b)| <= (5/2)*q.
    q = Fraction(1, 2**54)
    factor = Fraction(3, 4)
    radius = (2 * factor + 1) * q
    own_product = gain * own
    center = exact_returned - factor * Fraction(own_product)
    slope = factor * (exact_gain - 1)
    low = max(Fraction(0.3), (center - radius) / slope)
    high = min(Fraction(0.5), (center + radius) / slope)
    candidates = []
    for rank in range(math.ceil(low / q), math.floor(high / q) + 1):
        donor = float(rank * q)
        incoming = gain * donor - donor
        if _returned_pressure(own_product, incoming) == returned:
            candidates.append((donor, incoming))

    outgoing = own_product - own
    surviving = set()
    if max(_compatible_donors(own, outgoing, gain)) < 0.4:
        for incoming in sorted({magnitude for _, magnitude in candidates}):
            if max(_compatible_donors(own, incoming, gain)) >= 0.4:
                continue
            first = directed_receipt_pooled_return(
                pre_oz_pressure=own,
                incoming_magnitude=incoming,
                gain=gain,
                returned_pressure=returned,
                entry_form=entry,
                origin=start,
            )
            if first.duration == duration:
                surviving.add(incoming)
    return ErasedDirectedReceipt(
        tuple(donor for donor, _ in candidates),
        tuple(donor for donor, magnitude in candidates if magnitude in surviving),
        tuple(sorted(surviving)),
    )
