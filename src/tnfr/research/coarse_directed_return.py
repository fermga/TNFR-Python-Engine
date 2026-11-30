"""Possible second returns from a coarsened local pressure record on the prepared edge."""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

from .._exact_time import represented_fraction
from .erased_directed_receipt import recover_erased_directed_receipt
from .pooled_receipt_clock import (
    _returned_pressure,
    _stored_return_durations,
    _suffix_pressure,
)

_UNIT = Fraction(1, 2**54)
_CELL_WIDTH = 16 * _UNIT


def saved_pressure_cell(pressure: float) -> float:
    """Return the midpoint of a 16-spacing pre-OZ cell, with the lower end included."""
    exact = represented_fraction(pressure, "pre-OZ pressure")
    if not 0.3 <= pressure < 0.4:
        raise ValueError("pressure lies outside the two-request chart")
    index = math.floor(exact / _CELL_WIDTH + Fraction(1, 2))
    return float(index * _CELL_WIDTH)


@dataclass(frozen=True, slots=True)
class LocalSilentHistory:
    """One ordered pre-OZ pair consistent with the receiver's entire saved view."""

    own_pre_oz: float
    peer_pre_oz: float
    incoming_magnitude: float
    peer_at_vote: float
    durations: tuple[float, ...]


def coarse_silent_histories(
    *,
    cell: float,
    pressure_at_vote: float,
    returned_pressure: float,
    gain: float,
    entry_form: float,
    origin: float,
    executed_duration: float,
) -> tuple[LocalSilentHistory, ...]:
    """Enumerate the receiver's local lifts after one verified silent RA.

    The first cut uses the exact directed earliest-duration policy. At the
    second, both dispersions and the first receipt are hidden. The caller
    establishes that the second eligible vote closed with no OZ, the native
    unit-edge operators completed, and the start clock is exactly representable
    after the first AL. Each possible own pressure gets the full public donor
    chart. No peer cell is supplied. An intersection of these menus tests one
    local view; bilateral agreement may require a connected set of views.
    """
    midpoint = represented_fraction(cell, "pressure cell")
    if midpoint % _CELL_WIDTH:
        raise ValueError(
            "pressure cell midpoint must be aligned to the 16-spacing grid"
        )
    represented_fraction(pressure_at_vote, "pressure at vote")
    represented_fraction(returned_pressure, "returned pressure")
    if (
        not 0.4 <= pressure_at_vote <= 0.5
        or _suffix_pressure(pressure_at_vote) != returned_pressure
    ):
        raise ValueError("pressure readings contradict the silent suffix")
    center_rank = int(midpoint / _UNIT)
    first_rank = max(center_rank - 8, math.ceil(Fraction(0.3) / _UNIT))
    stop_rank = min(center_rank + 8, math.ceil(Fraction(0.4) / _UNIT))
    if first_rank >= stop_rank:
        raise ValueError("pressure cell does not intersect the two-request chart")

    histories = []
    for rank in range(first_rank, stop_rank):
        own = float(rank * _UNIT)
        decoded = recover_erased_directed_receipt(
            pre_oz_pressure=own,
            returned_pressure=pressure_at_vote,
            gain=gain,
            entry_form=entry_form,
            origin=origin,
            executed_duration=executed_duration,
        )
        for peer in decoded.timing_donors:
            peer_at_vote = _returned_pressure(gain * peer, gain * own - own)
            # First timing admission already bounded both pressures above by 0.5.
            if peer_at_vote < 0.4:
                continue
            rates = (returned_pressure / 2, _suffix_pressure(peer_at_vote) / 2)
            durations, _ = _stored_return_durations(
                entry_form, origin + executed_duration, rates, rates
            )
            histories.append(
                LocalSilentHistory(
                    own, peer, gain * peer - peer, peer_at_vote, durations
                )
            )
    return tuple(histories)
