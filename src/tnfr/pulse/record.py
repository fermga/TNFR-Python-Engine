"""The record of a run of the pulse law.

A run of the law leaves events, and every reader of
:mod:`tnfr.pulse.readers` reads them. The staged law of
:mod:`tnfr.pulse.resonance` and the exact kernel of :mod:`tnfr.pulse.kernel`
are two executions of one law, and they write the same record of what
occurred: for every instant its time, the units that emitted and what each
did with its period, the pairs that the write read with the weight and the
relation before and after, and the steps of capacity that the instant moved.

The record names no operator. :mod:`tnfr.pulse.language` reads the words of
a run from it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final

__all__ = [
    "AGAIN",
    "BREAK",
    "FIRST",
    "KEEP",
    "OUTCOMES",
    "TAKE",
    "PulseEvent",
    "PulseInstant",
    "PulseRun",
]

#: A unit emits for the first time: its memory holds no earlier emission.
FIRST: Final[str] = "first"
#: A unit emits again at the time of its last emission, in another instant.
AGAIN: Final[str] = "again"
#: A unit emits inside the gate and takes the time since its last emission
#: as its period.
TAKE: Final[str] = "take"
#: A unit emits before the gate while it holds the period that it has alone.
KEEP: Final[str] = "keep"
#: A unit emits before the gate while it holds a period that it took: it
#: returns to the period that it has alone.
BREAK: Final[str] = "break"
#: What a unit that emits does with its period.
OUTCOMES: Final[tuple[str, ...]] = (FIRST, AGAIN, TAKE, KEEP, BREAK)


@dataclass(frozen=True, slots=True)
class PulseEvent:
    """One event of a run of the kernel: the emissions that one rise opens.

    ``targets`` are the units that emitted, in the order of the units, and
    ``forms_before`` and ``forms_after`` the forms of all the units around
    the event. It holds the fields of
    :class:`tnfr.pulse.emission.FloorEmissionEvent` that the readers read.
    """

    time: float
    targets: tuple[Any, ...]
    forms_before: tuple[float, ...]
    forms_after: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class PulseInstant:
    """What occurred at one instant of a run.

    ``emitters`` are the units that emitted at the instant, in the order of
    their events, and ``outcomes`` says what each did with its period: one
    of :data:`OUTCOMES`. ``writes`` lists the pairs that the write read, as
    ``(left, right, weight, before, after)``: the weight that it read and
    the relation of the pair before and after it. ``steps`` lists the units
    whose rate the exchange moved when the instant closed, each with its
    steps: positive for a unit that rose and negative for an emitter. A run
    that stops inside an instant leaves its ``steps`` empty.
    """

    number: int
    time: float
    emitters: tuple[Any, ...]
    outcomes: tuple[str, ...]
    writes: tuple[tuple[Any, Any, float, float, float], ...]
    steps: tuple[tuple[Any, float], ...] = ()


@dataclass(frozen=True, slots=True)
class PulseRun:
    """Record of one run of the exact kernel.

    The fields of the same name are those of
    :class:`tnfr.pulse.resonance.FloorResonanceResult`: ``events`` with the
    number of the instant of each in ``instants``, ``rewrites`` with the
    pairs rewritten after each event as ``(left, right, weight,
    conductance)``, the forms, the relations, the rates and the memory at
    ``end_time``, the count of the ``refusals`` and of the ``breaks`` of the
    gate, and the ``exchanges`` of the instants that moved capacity.
    ``record`` holds one :class:`PulseInstant` for every instant of the run,
    and ``start_time`` the clock at which it began.

    ``searches`` counts the searches of a first crossing and ``flows`` the
    evaluations of the closed form that they spent.
    """

    units: tuple[Any, ...]
    events: tuple[PulseEvent, ...]
    instants: tuple[int, ...]
    rewrites: tuple[tuple[tuple[Any, Any, float, float], ...], ...]
    start_time: float
    end_time: float
    forms: tuple[float, ...]
    relations: tuple[tuple[Any, Any, float], ...]
    memory: tuple[tuple[float | None, float], ...]
    rates: tuple[float, ...]
    refusals: int
    breaks: int
    exchanges: tuple[tuple[int, tuple[tuple[Any, float], ...]], ...]
    record: tuple[PulseInstant, ...]
    searches: int = 0
    flows: int = 0
