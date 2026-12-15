"""CLI adapter for a declared run of the pulse law."""

from __future__ import annotations

import argparse
from argparse import ArgumentTypeError
from pathlib import Path

from .study import _emit
from .utils import finite_real_argument


def _real_list(token: str) -> tuple[float, ...]:
    """Admit a comma-separated list of decimal scalars."""
    if not isinstance(token, str) or not token.strip():
        raise ArgumentTypeError("argument must be a comma-separated list of numbers")
    return tuple(finite_real_argument(part.strip()) for part in token.split(","))


def cmd_pulse(args: argparse.Namespace) -> int:
    """Run the declared study of the reference law and emit its report."""
    from ..pulse.law import FULL_CONDUCTANCE, REGISTERED_RISE
    from ..pulse.study import PulseStudy, run_pulse_study

    study = PulseStudy(
        units=args.units,
        horizon=args.horizon,
        full=FULL_CONDUCTANCE if args.full is None else args.full,
        share=args.share,
        topology=args.pairs,
        rise=REGISTERED_RISE if args.rise is None else args.rise,
        rates=args.rates,
        stages=args.stages,
        step=args.step,
        execution=args.execution,
    )
    _emit(run_pulse_study(study), args.output)
    return 0


def add_pulse_parser(sub: argparse._SubParsersAction) -> None:
    """Register the command that runs the reference law of the canon."""
    from ..pulse.study import EXECUTIONS, TOPOLOGIES

    pulse = sub.add_parser(
        "pulse",
        help="Run the reference law on a small declared medium and report it",
        description=(
            "Run the pulse law, the reference law of the canon, on a small "
            "medium of units, and report the emissions of every unit, its "
            "structural frequency and stage, the parts of the medium, the "
            "coherence that it holds on its relations and the word of every "
            "unit. The share of a step is a supplied number of the law: "
            "nothing derives its value. The full conductance is that of the "
            "set, at which one relation holds a unit as far as its gate lets "
            "it, unless --full declares another. The law runs in closed "
            "form unless --execution stages asks for the registered stages of "
            "the engine, which take about half a second for every event."
        ),
    )
    pulse.add_argument("--units", type=int, required=True, help="Number of units")
    pulse.add_argument(
        "--pairs",
        choices=TOPOLOGIES,
        default="complete",
        help="Which pairs of units can relate (default: complete)",
    )
    pulse.add_argument(
        "--full",
        type=finite_real_argument,
        help="Full conductance of a pair over the sink conductance "
        "(default: that of the set, 0.3133)",
    )
    pulse.add_argument(
        "--share",
        type=finite_real_argument,
        required=True,
        help="Part of the way that a relation moves at one write, in (0, 1] (supplied)",
    )
    pulse.add_argument(
        "--rise",
        type=finite_real_argument,
        help="Factor of one step of the exchange (default: the registered step of Expansion)",
    )
    pulse.add_argument(
        "--rates",
        type=_real_list,
        help="Rate of every unit, comma-separated (default: one for all)",
    )
    pulse.add_argument(
        "--stages",
        type=_real_list,
        help="Stage of every unit at the start, comma-separated shares of a cycle "
        "(default: spread evenly over one turn)",
    )
    pulse.add_argument(
        "--horizon",
        type=finite_real_argument,
        required=True,
        help="Length of the run in the structural clock of the rates, not seconds",
    )
    pulse.add_argument(
        "--execution",
        choices=EXECUTIONS,
        default="exact",
        help="Run the law in closed form or through the registered stages "
        "(default: exact)",
    )
    pulse.add_argument(
        "--step",
        type=finite_real_argument,
        default=0.02,
        help="With --execution stages, length of one advance of the flow "
        "(default: 0.02)",
    )
    pulse.add_argument("--output", type=Path, help="Save report JSON; default: stdout")
    pulse.set_defaults(func=cmd_pulse)
