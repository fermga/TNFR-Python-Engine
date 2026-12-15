"""Configured capacity rails at the write boundary of the operators.

Capacity is a nonnegative rate in the declared clock. The nodal equation
gives it no upper bound: scaling every capacity by one factor is a change of
clock. ``VF_MIN`` and ``VF_MAX`` are therefore a policy of the configured
clock, as the form bounds are a policy of the scalar chart, and not derived
structural constants.

This module owns that policy for every operator that writes capacity. From a
capacity inside the rails an operator proposes a capacity inside the rails: a
proposal beyond a rail is the rail. The admitted interval is then closed
under the registered operators, on the primitive path and on the atomic
stages alike, and it agrees with the clamp that the general runtime applies
after each step.

A capacity outside the rails lies outside the admitted interval. An operator
then keeps its arithmetic, and the validators report the state.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from .._exact_time import finite_represented_real
from ..config.defaults_core import CORE_DEFAULTS
from ..errors import TNFRValueError

__all__ = ["capacity_within_rails", "resolve_capacity_rails"]


def resolve_capacity_rails(graph_data: Mapping[str, Any]) -> tuple[float, float]:
    """Admit the configured capacity interval ``[VF_MIN, VF_MAX]``.

    A missing value takes the declared default. A present invalid value
    rejects and never falls back. The floor is finite and nonnegative. The
    ceiling is finite, or positive infinity to declare that there is none,
    and is not below the floor.
    """
    raw_lower = graph_data.get("VF_MIN", CORE_DEFAULTS["VF_MIN"])
    raw_upper = graph_data.get("VF_MAX", CORE_DEFAULTS["VF_MAX"])
    try:
        lower = finite_represented_real(raw_lower, "VF_MIN")[0]
        if type(raw_upper) is float and raw_upper == math.inf:
            upper = math.inf
        else:
            upper = finite_represented_real(raw_upper, "VF_MAX")[0]
    except (OverflowError, TypeError, ValueError) as exc:
        raise TNFRValueError(
            f"Invalid capacity rails: {exc}",
            context={"VF_MIN": repr(raw_lower), "VF_MAX": repr(raw_upper)},
        ) from exc
    if lower < 0.0 or upper < lower:
        raise TNFRValueError(
            "Capacity rails need 0 <= VF_MIN <= VF_MAX",
            context={"VF_MIN": lower, "VF_MAX": upper},
        )
    return lower, upper


def capacity_within_rails(
    before: float, proposed: float, rails: tuple[float, float] | None
) -> float:
    """Return the capacity that an operator commits from ``before``.

    ``rails`` is the admitted interval, or ``None`` for a caller that
    declares none. When ``before`` lies inside it, a proposal beyond a rail
    becomes that rail. When ``before`` lies outside it, the proposal is
    returned unchanged: the state is outside the admitted interval, and its
    report belongs to the validators.
    """
    if rails is None:
        return proposed
    lower, upper = rails
    if not lower <= before <= upper:
        return proposed
    if proposed > upper:
        return upper
    if proposed < lower:
        return lower
    return proposed
