"""The pulse law: the reference law of the canon.

A unit reorganizes in events. Between two events the forms of a medium
flow along its relations and toward the sinks, and a unit emits when its
pressure falls to a floor. The structural frequency of a unit is the rate
of its events, its phase the stage of its own cycle, and the relations of a
medium are written by the resonance of its units.
``theory/PULSE_FOUNDATIONS.md`` states the base, and
``theory/FLOOR_EMISSION_ORGANIZATION.md`` the rules of the set as it stands.

:mod:`tnfr.pulse.law` runs the set as it stands in its canonical chart,
through the registered stages of the engine, and :mod:`tnfr.pulse.kernel`
runs the same law in closed form, with no stage and no step.
:mod:`tnfr.pulse.emission`, :mod:`tnfr.pulse.resonance` and
:mod:`tnfr.pulse.domains` own the flow and the emission, the memory, the
write and the exchange, and the remesh. Their options beyond the set are
research options. :mod:`tnfr.pulse.readers` reads what the law does not
store: the nodal balance, the rate of the events and the stage of a unit,
and what a set of units adds up to as one. The law is a selected one: it is not shown to be the only
law that fits the base, and nothing in it is compared with data.
"""

from __future__ import annotations

from tnfr.pulse.domains import FloorDomainMedium, domain_at_rest, remesh_floor_domains
from tnfr.pulse.emission import (
    FloorEmissionEvent,
    FloorEmissionResult,
    prepare_floor_units,
    run_floor_emission,
    set_capacity_by_total_conductance,
)
from tnfr.pulse.kernel import PulseKernel, run_pulse_exact
from tnfr.pulse.law import (
    BOOST,
    FLOOR,
    FULL_CONDUCTANCE,
    QUARTER_TURN,
    RAISED,
    REGISTERED_RISE,
    SINK_FORM,
    SINK_RATIO,
    PulseMedium,
    PulseNumbers,
    form_at_stage,
    form_ceiling,
    memory_of,
    prepare_medium,
    run_pulse,
)
from tnfr.pulse.record import PulseEvent, PulseInstant, PulseRun
from tnfr.pulse.resonance import (
    FloorResonanceResult,
    resonance_weight,
    run_floor_resonance,
)

__all__ = [
    "BOOST",
    "FLOOR",
    "FULL_CONDUCTANCE",
    "QUARTER_TURN",
    "RAISED",
    "REGISTERED_RISE",
    "SINK_FORM",
    "SINK_RATIO",
    "FloorDomainMedium",
    "FloorEmissionEvent",
    "FloorEmissionResult",
    "FloorResonanceResult",
    "PulseEvent",
    "PulseInstant",
    "PulseKernel",
    "PulseMedium",
    "PulseNumbers",
    "PulseRun",
    "domain_at_rest",
    "form_at_stage",
    "form_ceiling",
    "memory_of",
    "prepare_floor_units",
    "prepare_medium",
    "remesh_floor_domains",
    "resonance_weight",
    "run_floor_emission",
    "run_floor_resonance",
    "run_pulse",
    "run_pulse_exact",
    "set_capacity_by_total_conductance",
]
