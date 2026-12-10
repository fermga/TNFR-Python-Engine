"""Give three joined units a rhythm with one local rule.

Each unit falls toward a held sink of its own. When its form reaches its
floor the registered Emission (AL) raises it. With a reception mix, the
units related to an emitter then execute the registered Reception (EN) with
that emitter as their source. No selector takes part: each rule reads the
unit itself or the emitters among its relations.

The support, the sink, the floor, the boost and the initial forms are
supplied. The rule is the first set of ``theory/FLOOR_EMISSION_ORGANIZATION.md``,
with a floor on the form of a unit: an option of the pulse law that the set
as it stands does not hold. ``pulse_two_units.py`` runs the set as it stands.
Install the repository before running this example.
"""

from __future__ import annotations

from typing import Any

import networkx as nx

from tnfr.pulse import prepare_floor_units, run_floor_emission

SINK, FLOOR, BOOST = -0.6, -0.1, 0.5
COUPLING = 0.3
FORMS = (0.35, 0.15, 0.0)


def floor_emission_rhythm(reception: float | None = None) -> dict[str, Any]:
    """Run a triangle of equal units and report who emitted and when."""
    graph = prepare_floor_units(
        nx.complete_graph(3),
        coupling=COUPLING,
        sink=SINK,
        forms=FORMS,
        boost=BOOST,
        reception=reception,
    )
    result = run_floor_emission(
        graph,
        floor=FLOOR,
        boost=BOOST,
        horizon=6.0,
        step=0.02,
        reception=reception,
    )
    return {
        "units": result.units,
        "emissions": [(event.time, event.targets) for event in result.events],
        "receivers": [event.receivers for event in result.events],
        "forms": result.forms,
        "end_time": result.end_time,
    }


def main() -> None:
    """Print the emissions of the triangle without Reception."""
    report = floor_emission_rhythm()
    for time, targets in report["emissions"]:
        print(f"t = {time:7.4f}  Emission at {targets}")
    print(f"forms at t = {report['end_time']:.1f}: {report['forms']}")


if __name__ == "__main__":
    main()
