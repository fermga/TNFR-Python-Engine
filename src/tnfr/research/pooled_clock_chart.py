"""One fixed structural-time chart for a prepared, unforced pooled return.

Initialize the graph in the chart before its first operator. Every native
clock and structural history sample then uses the same binary64 coordinate.
The caller establishes that the law is invariant under translation and
checks each committed interval. No event is rescheduled by these conversions.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

from .._exact_time import represented_fraction, require_exact_binary64
from .pooled_receipt_clock import (
    ReceiptRecoveryClock,
    ReciprocalReturnMemory,
    recurrent_pooled_return,
)


@dataclass(frozen=True, slots=True)
class ChartRecovery:
    """Local decisions with their respective absolute or native clock bases."""

    ordinary: ReceiptRecoveryClock
    translated: ReceiptRecoveryClock | None

    @property
    def selected(self) -> ReceiptRecoveryClock:
        return self.ordinary if self.translated is None else self.translated


@dataclass(frozen=True, slots=True)
class PooledClockChart:
    """Represent absolute time as an exact epoch plus a native coordinate."""

    epoch: Fraction

    def __post_init__(self) -> None:
        if type(self.epoch) is not Fraction:
            raise TypeError("clock chart epoch must be an exact Fraction")

    def coordinate(self, absolute: Fraction) -> float:
        """Admit an absolute boundary only if its native coordinate is exact."""
        if type(absolute) is not Fraction:
            raise TypeError("absolute clock boundary must be an exact Fraction")
        return require_exact_binary64(absolute - self.epoch, "native clock coordinate")

    def absolute(self, local: float) -> Fraction:
        """Lift a stored native timestamp without rounding the absolute sum."""
        return self.epoch + represented_fraction(local, "native clock coordinate")

    def translate_memory(
        self, memory: ReciprocalReturnMemory, local: float
    ) -> ReciprocalReturnMemory:
        """Translate the time label of an absolute-clock plan at its actual end."""
        if not isinstance(memory, ReciprocalReturnMemory):
            raise TypeError("a completed reciprocal return memory is required")
        if self.absolute(local) != represented_fraction(memory.end_clock, "plan end"):
            raise ValueError("the native clock does not match the absolute plan end")
        return replace(memory, end_clock=local)

    def recover(
        self,
        *,
        memory: ReciprocalReturnMemory | None,
        pre_decision_pressure: float,
        incoming_magnitude: float | None,
        gain: float,
        returned_pressure: float,
        entry_form: float,
        local: float,
    ) -> ChartRecovery:
        """Try the ordinary return, translating only a retained clock refusal.

        The incoming memory, when present, belongs to a return completed at
        the absolute cut. The ordinary menu keeps its absolute clock basis.
        Its first proposal must also be executable at the actual native
        origin. A translated menu and its new memory use the native clock.
        """
        absolute = self.absolute(local)
        ordinary_origin = require_exact_binary64(absolute, "ordinary return origin")

        def proposal(
            retained: ReciprocalReturnMemory | None, origin: float
        ) -> ReceiptRecoveryClock:
            return recurrent_pooled_return(
                memory=retained,
                pre_decision_pressure=pre_decision_pressure,
                incoming_magnitude=incoming_magnitude,
                gain=gain,
                returned_pressure=returned_pressure,
                entry_form=entry_form,
                origin=origin,
            )

        ordinary = proposal(memory, ordinary_origin)
        if ordinary.duration is not None:
            self.coordinate(
                absolute + represented_fraction(ordinary.duration, "duration")
            )
        elif ordinary.reason == "unrepresentable_clock" and memory is not None:
            return ChartRecovery(
                ordinary, proposal(self.translate_memory(memory, local), local)
            )
        return ChartRecovery(ordinary, None)
