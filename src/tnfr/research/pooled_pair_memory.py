"""Carry one exact local dispersion observation across two pooled returns.

The caller owns an opaque token for each uninterrupted member history. It
supplies that member's actual recurrent timing decisions, observations and
committed word. The register checks the timing and pressure associations
used in transport. It reads no graph and starts no operator.
"""

from __future__ import annotations

from dataclasses import dataclass

from .._exact_time import represented_fraction
from ..metrics.common import _dispersion_coherence
from .pooled_receipt_clock import (
    ReceiptRecoveryClock,
    ReciprocalReturnMemory,
    _stored_return_durations,
)


@dataclass(frozen=True, slots=True)
class PressurePairMemory:
    """Whether both pressures are upper, bound to the receiver's executed plan."""

    both_upper: bool
    _history: object
    _plan: ReciprocalReturnMemory

    @classmethod
    def observe(
        cls, *, history: object, clock: ReceiptRecoveryClock, dispersion: float
    ) -> PressurePairMemory:
        """At a successful return, read the member's fresh two-pressure IL score."""
        plan = clock.memory
        if (
            plan is None
            or clock.duration is None
            or clock.reason != "selected"
            or plan.donor_pressures != clock.donor_pressures
            or plan.peer_returned_pressures != clock.peer_returned_pressures
        ):
            raise ValueError("a selected return with local memory is required")
        represented_fraction(dispersion, "local dispersion")
        pressures = sorted(set(plan.peer_returned_pressures))
        own = plan.own_returned_pressure
        if (
            len(pressures) != 2
            or not 0.3 <= pressures[0] < pressures[1] <= 0.5
            or own not in pressures
        ):
            raise ValueError("the local history requires two distinct pressures")
        peers = [p for p in pressures if _dispersion_coherence((own, p)) == dispersion]
        if len(peers) != 1:
            raise ValueError("the exact score must identify one partner pressure")
        return cls(own == peers[0] == pressures[1], history, plan)

    def _transport(
        self,
        history: object,
        clock: ReceiptRecoveryClock,
        origin: float,
        returned_pressure: float,
        entry_form: float,
    ) -> tuple[float, float]:
        if (
            history is not self._history
            or origin != self._plan.end_clock
            or entry_form != self._plan.entry_form
        ):
            raise ValueError("different member history, clock or entry form")
        prior = sorted(set(self._plan.peer_returned_pressures))
        mapped = clock.peer_returned_pressures
        if (
            clock.donor_pressures != tuple(prior)
            or len(mapped) != 2
            or not 0.3 <= mapped[0] < mapped[1] <= 0.5
        ):
            raise ValueError("the return must preserve both pressure classes in order")
        own = self._plan.own_returned_pressure
        if own not in prior or mapped[prior.index(own)] != returned_pressure:
            raise ValueError("own returned pressure differs from the transported row")
        return mapped[0], mapped[1]

    def advance(
        self,
        *,
        history: object,
        clock: ReceiptRecoveryClock,
        origin: float,
        returned_pressure: float,
        entry_form: float,
    ) -> PressurePairMemory:
        """Transport the bit to another selected return of this receiver."""
        self._transport(history, clock, origin, returned_pressure, entry_form)
        plan = clock.memory
        if (
            plan is None
            or clock.duration is None
            or plan.end_clock != origin + clock.duration
            or plan.entry_form != entry_form
            or plan.own_returned_pressure != returned_pressure
            or plan.donor_pressures != clock.donor_pressures
            or plan.peer_returned_pressures != clock.peer_returned_pressures
        ):
            raise ValueError("the new timing plan does not match the local return")
        return PressurePairMemory(self.both_upper, history, plan)

    def certified_durations(
        self,
        *,
        history: object,
        clock: ReceiptRecoveryClock,
        origin: float,
        returned_pressure: float,
        entry_form: float,
    ) -> tuple[float, ...]:
        """On a clock refusal, certify times for every pair sharing the bit."""
        low, high = self._transport(
            history, clock, origin, returned_pressure, entry_form
        )
        if clock.duration is not None or clock.reason != "unrepresentable_clock":
            raise ValueError("memory refinement requires a current clock refusal")
        slow, fast = low * 0.5, high * 0.5
        if self.both_upper:
            minimum = maximum = (fast, fast)
        else:
            # Both members must agree for slow/slow and either mixed orientation.
            minimum, maximum = (slow, slow), (slow, fast)
        durations, _ = _stored_return_durations(entry_form, origin, minimum, maximum)
        return durations
