"""A receiver-local timing offer through a selectively requested joint OZ.

The caller supplies the uninterrupted prepared unit edge, a fresh closing RA,
the executed vote threshold and each receiver's own request. A delivered
magnitude must come from its neighbor's newly appended OZ contribution with
unit phase and coupling weights. The clock stays fixed through OZ/NUL/UM/IL.
Held capacities at AL are one half. This reader neither controls dispatch
nor obtains its peer's pressure, request or timing proposal.
"""

from __future__ import annotations

from dataclasses import dataclass

from .._binary64 import uses_ieee_binary64_rounding
from .._exact_time import represented_fraction
from ..constants.canonical import DISSONANCE_AMPLIFICATION
from .pooled_receipt_clock import (
    ReciprocalReturnMemory,
    _returned_pressure,
    _stored_return_durations,
    _suffix_pressure,
)


def _local_menu(
    entry: float, origin: float, own: float, peers: tuple[float, ...]
) -> tuple[float, ...]:
    own_rate = own * 0.5
    durations, _ = _stored_return_durations(
        entry, origin, (own_rate, min(peers) * 0.5), (own_rate, max(peers) * 0.5)
    )
    return durations


@dataclass(frozen=True, slots=True)
class PooledTimingOffer:
    """One member's forecast, conditional on taking the reciprocal OZ branch."""

    offered_duration: float
    _memory: ReciprocalReturnMemory
    _donors: tuple[float, float]
    _successors: tuple[float, float]
    _magnitude: float

    @property
    def request_below(self) -> float:
        """The strict cut that selects exactly the certified lower donor."""
        return self._donors[1]

    @property
    def would_offer(self) -> bool:
        return self._memory.own_returned_pressure < self.request_below

    def certified_durations(
        self,
        *,
        request_below: float,
        requested: bool,
        incoming_magnitude: float | None,
        returned_pressure: float,
        entry_form: float,
        origin: float,
    ) -> tuple[float, ...]:
        """Endorse the offered time only if every locally compatible peer admits it."""
        for label, value in (
            ("executed request threshold", request_below),
            ("returned pressure", returned_pressure),
            ("entry form", entry_form),
            ("origin", origin),
        ):
            represented_fraction(value, label)
        if origin != self._memory.end_clock or entry_form != self._memory.entry_form:
            raise ValueError("offer belongs to another clock or entry form")
        own = self._memory.own_returned_pressure
        if (
            request_below <= 0
            or type(requested) is not bool
            or requested != (own < request_below)
        ):
            raise ValueError("local vote differs from the executed strict threshold")
        own_successor = self._successors[self._donors.index(own)]
        if incoming_magnitude is None:
            # A reader can be denied delivery even when both physical OZ
            # contributions were committed. Absence cannot certify this offer.
            if returned_pressure != own_successor and (
                requested or returned_pressure != _suffix_pressure(own)
            ):
                raise ValueError("returned pressure fits neither observed branch")
            return ()
        represented_fraction(incoming_magnitude, "received OZ magnitude")
        if incoming_magnitude != self._magnitude or returned_pressure != own_successor:
            raise ValueError(
                "local OZ contribution or successor differs from its forecast"
            )
        # OZ applies to both targets when either requests. Receipt proves a
        # joint exchange. Only a nonrequester can infer that its peer requested.
        peers = tuple(
            successor
            for donor, successor in zip(self._donors, self._successors, strict=True)
            if requested or donor < request_below
        )
        if not peers:
            raise ValueError("a joint OZ cannot occur under this threshold")
        if self.offered_duration in _local_menu(
            entry_form, origin, returned_pressure, peers
        ):
            return (self.offered_duration,)
        return ()


@dataclass(frozen=True, slots=True)
class PooledRequestRule:
    """A local choice before voting, evaluated on the prepared unit edge."""

    reason: str
    offer: PooledTimingOffer | None = None

    @property
    def request_below(self) -> float:
        """Return the ordinary study cut or the derived lower-only cut."""
        return 0.4 if self.offer is None else self.offer.request_below


def _admit_offer_inputs(
    *,
    memory: ReciprocalReturnMemory | None,
    pre_decision_pressure: float,
    gain: float,
    origin: float,
) -> tuple[float, ...]:
    if not uses_ieee_binary64_rounding():
        raise ValueError("pooled timing offers require nearest-even binary64")
    for label, value in (
        ("own pre-decision pressure", pre_decision_pressure),
        ("OZ gain", gain),
        ("origin", origin),
    ):
        represented_fraction(value, label)
    if (
        origin < 0
        or gain != DISSONANCE_AMPLIFICATION
        or not 0.3 <= pre_decision_pressure <= 0.5
    ):
        raise ValueError("unsupported pooled timing offer preparation")
    if memory is None:
        return ()
    if not isinstance(memory, ReciprocalReturnMemory):
        raise ValueError("an executed reciprocal return memory is required")
    for label, value in (
        ("entry form", memory.entry_form),
        ("retained end clock", memory.end_clock),
        ("retained own pressure", memory.own_returned_pressure),
    ):
        represented_fraction(value, label)
    if (
        origin != memory.end_clock
        or pre_decision_pressure != memory.own_returned_pressure
    ):
        raise ValueError("pressure or clock does not match the executed memory")
    if not 0.3 <= 2 * memory.entry_form < 0.5:
        raise ValueError("unsupported pooled timing offer preparation")
    rows = memory.peer_returned_pressures
    if (
        not rows
        or len(rows) != len(memory.donor_pressures)
        or pre_decision_pressure not in rows
    ):
        raise ValueError("retained rows must include the receiver and its donor class")
    for source, returned in zip(memory.donor_pressures, rows, strict=True):
        represented_fraction(source, "retained donor pressure")
        represented_fraction(returned, "retained returned pressure")
        if not (0.3 <= source <= 0.5 and 0.3 <= returned <= 0.5):
            raise ValueError("retained pressures are outside the common return chart")
    return tuple(sorted(set(rows)))


def _forecast_offer(
    memory: ReciprocalReturnMemory, donors: tuple[float, ...], gain: float
) -> PooledRequestRule:
    if len(donors) != 2:
        return PooledRequestRule("outside_offer_class")
    low, high = donors
    magnitude = gain * low - low
    if magnitude < 0.05 or gain * high - high != magnitude:
        return PooledRequestRule("outside_offer_class")
    slow = _returned_pressure(gain * low, magnitude)
    fast = _returned_pressure(gain * high, magnitude)
    if not 0.3 <= slow < fast <= 0.5:
        return PooledRequestRule("outside_offer_class")
    successors = (slow, fast)
    low_menu = _local_menu(memory.entry_form, memory.end_clock, slow, successors)
    high_menu = _local_menu(memory.entry_form, memory.end_clock, fast, successors)
    if not low_menu or high_menu:
        return PooledRequestRule("no_lower_only_offer")
    offer = PooledTimingOffer(low_menu[0], memory, (low, high), successors, magnitude)
    return PooledRequestRule("lower_only_offer", offer)


def select_pooled_request_rule(
    *,
    memory: ReciprocalReturnMemory | None,
    pre_decision_pressure: float,
    gain: float,
    origin: float,
) -> PooledRequestRule:
    """Select the pre-vote cut from a member's executed common-return history.

    On the opening RA a missing memory selects the ordinary rule. At a later
    RA the caller binds the prior plan to the actual duration, pressure and
    clock. In its full retained class every ordered pairing is possible.
    Change the rule only where ordinary votes would all request OZ, the two
    donor types would send the same contribution, and only the lower type
    can guarantee a clock-valid return for every compatible peer.
    """
    donors = _admit_offer_inputs(
        memory=memory,
        pre_decision_pressure=pre_decision_pressure,
        gain=gain,
        origin=origin,
    )
    if memory is None:
        return PooledRequestRule("no_memory")
    if donors[-1] >= 0.4:
        return PooledRequestRule("ordinary_vote_separates_or_abstains")
    return _forecast_offer(memory, donors, gain)


def plan_pooled_timing_offer(
    *,
    memory: ReciprocalReturnMemory,
    pre_decision_pressure: float,
    gain: float,
    origin: float,
) -> PooledTimingOffer:
    """Derive a low-member-only offer from the last executed timing memory."""
    if not isinstance(memory, ReciprocalReturnMemory):
        raise ValueError("an executed reciprocal return memory is required")
    donors = _admit_offer_inputs(
        memory=memory,
        pre_decision_pressure=pre_decision_pressure,
        gain=gain,
        origin=origin,
    )
    choice = _forecast_offer(memory, donors, gain)
    if choice.offer is None:
        raise ValueError("this cut does not have a lower-member-only timing offer")
    return choice.offer
