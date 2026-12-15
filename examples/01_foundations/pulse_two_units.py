"""Run the reference law of the canon on two units.

Two equal units that can relate start a fifth of a turn apart, with no
relation. Unit ``b`` stands ahead and emits first. Its emission writes a
relation, because the stages of the two units lie within a quarter of a
turn, and the exchange raises ``a`` by one step. Unit ``a`` then emits early
and is lowered in turn, and from there the two emit as one: the medium is one
part and holds its whole relation.

No selector and no supplied word takes part. Each operator occurs at an
event of the law: Emission (AL) when a unit reaches its floor, Expansion
(VAL) with Coherence (IL) and Silence (SHA) in the exchange. The readers
give what the law does not store: the emissions of every unit, the parts of
the medium, the coherence that it holds on its relations and the word of
every unit.

The run above executes the registered stages of the engine, each event in
about half a second. The same law also runs in closed form, on the exact
kernel, with no stage and no step of the flow: the example runs it as well
and says how far the two executions stand from each other.

The law is the pulse law, stated in ``theory/PULSE_FOUNDATIONS.md``. It is a
selected law, and nothing here is compared with data. The full conductance
is that of the set, at which one relation holds a unit as far as its gate
lets it, and the share of a step is a supplied number. A rate of one is one
emission per unit of the structural clock, which is not laboratory seconds.
Install the repository before running this example.
"""

from __future__ import annotations

from typing import Any

import tnfr.pulse as pulse
from tnfr.pulse import readers
from tnfr.pulse.study import describe_run

FULL, SHARE = pulse.FULL_CONDUCTANCE, 1.0
RATES = {"a": 1.0, "b": 1.0}
STAGES = {"a": 0.0, "b": 0.2}
HORIZON, STEP = 4.2, 0.02


def pulse_two_units(execution: str = "stages") -> dict[str, Any]:
    """Run the two units and return the report of the run.

    ``execution`` is ``"stages"``, the registered stages of the engine, or
    ``"exact"``, the closed form of the kernel.
    """
    numbers = pulse.PulseNumbers(full=FULL, share=SHARE)
    forms = {unit: pulse.form_at_stage(stage) for unit, stage in STAGES.items()}
    medium = pulse.prepare_medium(RATES, forms, [("a", "b")], numbers)
    before = readers.relational_coherence(medium.graph, medium.pairs, FULL).value
    result: Any
    if execution == "stages":
        result = pulse.run_pulse(medium, horizon=HORIZON, step=STEP)
    else:
        result = pulse.run_pulse_exact(medium, horizon=HORIZON)
    report = describe_run(medium, result, forms, parts_since=1.5)
    report["coherence"]["at_start"] = before
    return report


def apart(staged: dict[str, Any], exact: dict[str, Any]) -> float:
    """The largest distance between the emissions of the two executions."""
    return max(
        abs(one - other)
        for unit in staged["emissions"]
        for one, other in zip(staged["emissions"][unit], exact["emissions"][unit])
    )


def main() -> None:
    """Print the emissions, the parts, the coherence and the words of the run."""
    report = pulse_two_units()
    for unit, times in report["emissions"].items():
        print(f"Emissions of {unit}:", [round(time, 2) for time in times])
    print("Parts at the end:", report["parts"]["cut"])
    coherence = report["coherence"]
    print(
        f"Coherence of the medium: {coherence['at_start']:.2f} -> {coherence['medium']:.2f}"
    )
    for unit, word in report["words"].items():
        print(f"Word of {unit}:", word)
    exact = pulse_two_units("exact")
    same = all(exact[key] == report[key] for key in ("words", "parts")) and all(
        len(exact["emissions"][unit]) == len(times)
        for unit, times in report["emissions"].items()
    )
    print(
        "In closed form:",
        "the same emissions, parts and words" if same else "another run",
        f"(emissions within {apart(report, exact):.0e})",
    )


if __name__ == "__main__":
    main()
