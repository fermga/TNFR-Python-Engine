"""A declared run of the pulse law and its report.

``PulseStudy`` declares one run of the reference law on a small medium: how
many units, which pairs can relate, the numbers that the set supplies, the
rates and the stages of the start, and the horizon. ``run_pulse_study`` runs
it and returns a report of plain values. The law runs in closed form, on the
exact kernel of :mod:`tnfr.pulse.kernel`, unless the study declares the
execution through the registered stages of the engine, which
:func:`tnfr.pulse.law.run_pulse` owns and which takes about half a second
for every event. The report holds what the readers of
:mod:`tnfr.pulse.readers` give: the emissions of
every unit, its structural frequency and its stage, the rates and the
relations at the end, the cut of the medium into parts, the coherence that
it holds, the nodal balance and the word of every unit.

A declaration names its full conductance and its share of a step. The set
takes the full conductance :data:`tnfr.pulse.FULL_CONDUCTANCE`, at which
one relation holds a unit as far as its gate lets it, and the share is a
supplied number that nothing derives. A report is a finite observation of
one run. It is no checkpoint and no certificate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from tnfr.pulse.emission import _real
from tnfr.pulse.kernel import run_pulse_exact
from tnfr.pulse.law import (
    BOOST,
    FLOOR,
    QUARTER_TURN,
    REGISTERED_RISE,
    SINK_FORM,
    SINK_RATIO,
    PulseMedium,
    PulseNumbers,
    form_at_stage,
    prepare_medium,
    run_pulse,
)
from tnfr.pulse.readers import (
    emission_times,
    nodal_balance,
    parts_of,
    relational_coherence,
    stages,
    structural_frequencies,
    words_of,
)
from tnfr.pulse.record import PulseRun
from tnfr.pulse.resonance import FloorResonanceResult

__all__ = [
    "EXECUTIONS",
    "TOPOLOGIES",
    "PulseStudy",
    "describe_run",
    "run_pulse_study",
]

#: The pairs that can relate in a declared study.
TOPOLOGIES: tuple[str, ...] = ("complete", "ring", "path", "none")
#: How a declared study runs the law: in closed form on the exact kernel, or
#: through the registered stages of the engine at a declared step.
EXECUTIONS: tuple[str, ...] = ("exact", "stages")


@dataclass(frozen=True, slots=True)
class PulseStudy:
    """Declaration of one run of the reference law on a small medium.

    ``units`` are numbered from zero. ``topology`` says which pairs can
    relate: every pair, the pairs of a ring, those of a path, or none.
    ``full`` is the full conductance of a pair, which the set holds at
    :data:`tnfr.pulse.FULL_CONDUCTANCE`, ``share`` the share of a step, which
    the set supplies, and ``rise`` the step of the exchange. ``rates`` gives every unit its rate,
    one for all when omitted, and ``stages`` the stage of its start, a share
    of its cycle, spread evenly over one turn when omitted. ``horizon`` is
    the length of the run. ``execution`` says how the law runs: ``"exact"``,
    in closed form, or ``"stages"``, through the registered stages of the
    engine, with ``step`` as the length of one advance of the flow. The
    exact execution reads no step.
    """

    units: int
    horizon: float
    full: float
    share: float
    topology: str = "complete"
    rise: float = REGISTERED_RISE
    rates: tuple[float, ...] | None = None
    stages: tuple[float, ...] | None = None
    step: float = 0.02
    execution: str = "exact"

    def __post_init__(self) -> None:
        if isinstance(self.units, bool) or not isinstance(self.units, int):
            raise TypeError("units must be an integer")
        if self.units < 1:
            raise ValueError("a study needs one unit or more")
        if self.topology not in TOPOLOGIES:
            raise ValueError(f"topology must be one of {', '.join(TOPOLOGIES)}")
        if self.execution not in EXECUTIONS:
            raise ValueError(f"execution must be one of {', '.join(EXECUTIONS)}")
        for name in ("rates", "stages"):
            values = getattr(self, name)
            if values is None:
                continue
            values = tuple(_real(value, name) for value in values)
            if len(values) != self.units:
                raise ValueError(f"{name} needs one value per unit")
            object.__setattr__(self, name, values)
        object.__setattr__(
            self, "horizon", _real(self.horizon, "horizon", positive=True)
        )
        object.__setattr__(self, "step", _real(self.step, "step", positive=True))

    @property
    def numbers(self) -> PulseNumbers:
        """The numbers that the declaration supplies to the law."""
        return PulseNumbers(full=self.full, share=self.share, rise=self.rise)

    def pairs(self) -> tuple[tuple[int, int], ...]:
        """The pairs of units that can relate."""
        count = self.units
        if self.topology == "complete":
            return tuple(
                (left, right)
                for left in range(count)
                for right in range(left + 1, count)
            )
        if self.topology == "none" or count < 2:
            return ()
        chain = tuple((unit, unit + 1) for unit in range(count - 1))
        if self.topology == "ring" and count > 2:
            return chain + ((0, count - 1),)
        return chain

    def start(self) -> tuple[dict[int, float], dict[int, float]]:
        """The rates and the forms of the start."""
        count = self.units
        rates = self.rates if self.rates is not None else (1.0,) * count
        spread = (
            self.stages
            if self.stages is not None
            else tuple(unit / count for unit in range(count))
        )
        forms = {unit: form_at_stage(spread[unit]) for unit in range(count)}
        return dict(enumerate(rates)), forms

    def to_dict(self) -> dict[str, Any]:
        """The declaration as plain values."""
        return {
            "units": self.units,
            "topology": self.topology,
            "full": self.full,
            "share": self.share,
            "rise": self.rise,
            "rates": None if self.rates is None else list(self.rates),
            "stages": None if self.stages is None else list(self.stages),
            "horizon": self.horizon,
            "execution": self.execution,
            "step": self.step if self.execution == "stages" else None,
        }


def _keyed(values: Mapping[Any, Any]) -> dict[str, Any]:
    return {str(unit): value for unit, value in values.items()}


def describe_run(
    medium: PulseMedium,
    result: FloorResonanceResult | PulseRun,
    start_forms: Mapping[Any, float],
    start_time: float = 0.0,
    *,
    parts_since: float | None = None,
) -> dict[str, Any]:
    """Return what the readers give of one run, as plain values.

    ``start_forms`` and ``start_time`` are those of the run. The cut into
    parts is read from ``parts_since`` on, and from the middle of the run
    when it is omitted, so that the units of a part have shared every
    emission of that stretch. Units become text keys, in their order.
    """
    numbers = medium.numbers
    if parts_since is None:
        parts_since = 0.5 * (_real(start_time, "start time") + result.end_time)
    parts = parts_of(result, since=parts_since)
    coherence = relational_coherence(
        medium.graph, medium.pairs, numbers.full, parts=parts
    )
    balance = nodal_balance(result, start_forms, start_time)
    return {
        "law": "pulse",
        "chart": {
            "sink_form": SINK_FORM,
            "boost": BOOST,
            "floor": FLOOR,
            "sink_ratio": SINK_RATIO,
            "quarter_turn": QUARTER_TURN,
        },
        "numbers": {"full": numbers.full, "share": numbers.share, "rise": numbers.rise},
        "units": list(medium.units),
        "pairs": [list(pair) for pair in medium.pairs],
        "start_time": start_time,
        "end_time": result.end_time,
        "emissions": _keyed(
            {unit: list(times) for unit, times in emission_times(result).items()}
        ),
        "frequencies": _keyed(structural_frequencies(result, since=parts_since)),
        "stages": _keyed(stages(result)),
        "rates": _keyed(dict(zip(result.units, result.rates))),
        "relations": [[left, right, value] for left, right, value in result.relations],
        "parts": {"since": parts_since, "cut": [list(part) for part in parts]},
        "coherence": {
            "medium": coherence.value,
            "by_unit": _keyed(dict(coherence.by_unit)),
            "inside": list(coherence.inside),
            "between": coherence.between,
        },
        "balance": _keyed(
            {
                unit: {
                    "emissions": one.emissions,
                    "change": one.change,
                    "by_events": one.by_events,
                    "by_flow": one.by_flow,
                }
                for unit, one in balance.items()
            }
        ),
        "words": _keyed(
            {unit: " ".join(word) for unit, word in words_of(result).items()}
        ),
    }


def run_pulse_study(study: PulseStudy) -> dict[str, Any]:
    """Run the declared study and return its declaration and its report."""
    if not isinstance(study, PulseStudy):
        raise TypeError("study must be a PulseStudy")
    rates, forms = study.start()
    medium = prepare_medium(rates, forms, study.pairs(), study.numbers)
    result: FloorResonanceResult | PulseRun
    if study.execution == "stages":
        result = run_pulse(medium, horizon=study.horizon, step=study.step)
    else:
        result = run_pulse_exact(medium, horizon=study.horizon)
    return {"study": study.to_dict(), "report": describe_run(medium, result, forms)}
