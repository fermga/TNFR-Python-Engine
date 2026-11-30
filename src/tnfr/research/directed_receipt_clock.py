"""Common pooled timing from two directed Dissonance contributions on a unit edge."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .._exact_time import represented_fraction
from ..metrics.common import _dispersion_coherence
from .pooled_receipt_clock import (
    _compatible_donors,
    _returned_pressure,
    _stored_return_durations,
    _suffix_pressure,
    earliest_stored_pooled_return,
)


@dataclass(frozen=True, slots=True)
class DirectedReceiptClock:
    """Private and bilateral menus at the supplied native clock and EPI precision."""

    own_pressure_class: tuple[float, ...]
    donor_pressures: tuple[float, ...]
    peer_returned_pressures: tuple[float, ...]
    compatible_pairs: tuple[tuple[float, float], ...]
    local_durations: tuple[float, ...]
    certified_durations: tuple[float, ...]

    @property
    def duration(self) -> float | None:
        return self.certified_durations[0] if self.certified_durations else None


@dataclass(frozen=True, slots=True)
class DirectedReceiptMemory:
    """One member's observations at its first exact, receipt-only decision."""

    pre_oz_pressure: float
    incoming_magnitude: float
    gain: float
    returned_pressure: float
    entry_form: float
    origin: float


def _timing_menus(
    compatible: tuple[tuple[float, float], ...],
    own_pairs: tuple[tuple[float, float], ...],
    entry_form: float,
    origin: float,
    tolerance: float,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    menus = {}
    for pair in compatible:
        allowed: tuple[float, ...] = ()
        if max(pair) <= 0.5:
            rates = (pair[0] / 2, pair[1] / 2)
            allowed, _ = _stored_return_durations(
                entry_form, origin, rates, rates, absolute_error=tolerance
            )
        menus[pair] = set(allowed)
    local = set.intersection(*(menus[pair] for pair in own_pairs))
    common = set.intersection(*menus.values())
    return tuple(sorted(local)), tuple(sorted(common))


def directed_receipt_pooled_return(
    *,
    pre_oz_pressure: float,
    incoming_magnitude: float,
    gain: float,
    returned_pressure: float,
    entry_form: float,
    origin: float,
    observation_spacings: int = 0,
    dispersion: float | None = None,
) -> DirectedReceiptClock:
    """Infer durations safe for both members from a reciprocal exchange.

    The caller binds a fresh addressed contribution to this receiver, the
    deterministic joint OZ, the NUL/UM/IL suffix and its returned pressure.
    Both members use the same clock, entry form, 1/2 capacity and observation
    precision. All compatible pre-OZ pressures must request under the ordinary
    strict cut at 0.4. The closed EPI interval is centered at twice the entry
    form, with radius zero or one binary64 spacing there.

    Each member knows its outgoing magnitude from its own pre-OZ pressure
    and knows the other magnitude by receipt. Each can reconstruct both
    inverse classes, with the roles reversed across the edge. Every pairing
    in their Cartesian product is possible from the magnitudes alone.
    If supplied, dispersion is the exact fresh local radius-one IL score
    delivered separately at both sites. The shared menu certifies every
    successor pair compatible with these public observations. The private
    menu also uses the receiver's own measured successor pressure.
    """
    if type(observation_spacings) is not int or observation_spacings not in (0, 1):
        raise ValueError("observation_spacings must be zero or one")
    if dispersion is not None:
        represented_fraction(dispersion, "dispersion")
        if not 0 <= dispersion <= 1:
            raise ValueError("dispersion must be in the unit interval")
    own = earliest_stored_pooled_return(
        pre_oz_pressure=pre_oz_pressure,
        incoming_magnitude=incoming_magnitude,
        gain=gain,
        returned_pressure=returned_pressure,
        entry_form=entry_form,
        origin=origin,
    )
    outgoing = gain * pre_oz_pressure - pre_oz_pressure
    own_class = _compatible_donors(pre_oz_pressure, outgoing, gain)
    if (
        pre_oz_pressure not in own_class
        or max(own_class) >= 0.4
        or max(own.donor_pressures) >= 0.4
    ):
        raise ValueError("every compatible directed contributor must request OZ")
    own_successors = sorted(
        {_returned_pressure(gain * p, incoming_magnitude) for p in own_class}
    )
    peers = sorted(set(own.peer_returned_pressures))
    compatible = tuple(
        (left, right)
        for left in own_successors
        for right in peers
        if dispersion is None or _dispersion_coherence((left, right)) == dispersion
    )
    own_pairs = tuple(pair for pair in compatible if pair[0] == returned_pressure)
    if not own_pairs:
        raise ValueError("no partner fits the local dispersion and returned pressure")
    tolerance = observation_spacings * math.ulp(2.0 * entry_form)
    local, common = _timing_menus(compatible, own_pairs, entry_form, origin, tolerance)
    return DirectedReceiptClock(
        own_class,
        own.donor_pressures,
        own.peer_returned_pressures,
        compatible,
        local,
        common,
    )


def retained_directed_silent_return(
    *,
    memory: DirectedReceiptMemory,
    completed_duration: float,
    pre_decision_pressure: float,
    returned_pressure: float,
    entry_form: float,
    origin: float,
) -> DirectedReceiptClock:
    """Transport the receiver's first directed receipt through one silent RA.

    The caller binds both cuts to this member on one uninterrupted unit edge,
    verifies execution of the first selected AL and the closing eligible RA,
    and observes that a request would have delivered a fresh positive receipt
    before that round closed. The observed silence selects two nonrequests.
    Both cuts use exact stored EPI and withhold IL dispersion. The local
    pressures at the vote and after the native NUL/UM/IL suffix are distinct
    observations. The two original donor classes remain in receipt order.
    """
    if not isinstance(memory, DirectedReceiptMemory):
        raise ValueError("a first directed receipt is required")
    for label, value in (
        ("completed duration", completed_duration),
        ("pre-decision pressure", pre_decision_pressure),
        ("returned pressure", returned_pressure),
        ("entry form", entry_form),
        ("origin", origin),
    ):
        represented_fraction(value, label)
    first = directed_receipt_pooled_return(
        pre_oz_pressure=memory.pre_oz_pressure,
        incoming_magnitude=memory.incoming_magnitude,
        gain=memory.gain,
        returned_pressure=memory.returned_pressure,
        entry_form=memory.entry_form,
        origin=memory.origin,
    )
    if (
        first.duration != completed_duration
        or memory.origin + completed_duration != origin
        or entry_form != memory.entry_form
    ):
        raise ValueError("duration, clock or form differs from the first common return")
    if pre_decision_pressure != memory.returned_pressure or pre_decision_pressure < 0.4:
        raise ValueError("pre-decision pressure contradicts the retained silent vote")
    if _suffix_pressure(pre_decision_pressure) != returned_pressure:
        raise ValueError("post-IL pressure differs from the silent suffix")

    # Filter the pre-vote values before any rounding in the silent suffix.
    successors = set()
    local_successors = set()
    for left, right in first.compatible_pairs:
        if min(left, right) >= 0.4:
            pair = (_suffix_pressure(left), _suffix_pressure(right))
            successors.add(pair)
            if left == pre_decision_pressure:
                local_successors.add(pair)
    if not local_successors:
        raise ValueError("no paired history fits the observed silent vote")
    compatible = tuple(sorted(successors))
    own_pairs = tuple(sorted(local_successors))
    peers = tuple(sorted({right for _, right in compatible}))
    local, common = _timing_menus(compatible, own_pairs, entry_form, origin, 0.0)
    return DirectedReceiptClock(
        first.own_pressure_class,
        first.donor_pressures,
        peers,
        compatible,
        local,
        common,
    )
