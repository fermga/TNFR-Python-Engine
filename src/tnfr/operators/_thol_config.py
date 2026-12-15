"""Shared configured operator thresholds for execution and detached admission.

Self-organization policies, and the one resolution order of the acceleration
threshold that Dissonance, Mutation and Self-organization read.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..config.defaults_core import CORE_DEFAULTS
from ._argument_validation import finite_real


def resolve_thol_min_epi(graph_data: Mapping[str, Any]) -> float:
    """Admit the configured nonnegative minimum form for the strict THOL gate.

    A present invalid value rejects instead of falling back to the core default.
    This is an execution policy, not a threshold derived from the nodal law or
    a complete birth-admission certificate.
    """
    return finite_real(
        graph_data.get("THOL_MIN_EPI", CORE_DEFAULTS["THOL_MIN_EPI"]),
        operator="Self-organization",
        label="THOL_MIN_EPI",
        lower=0.0,
    )


def resolve_bifurcation_threshold(
    graph_data: Mapping[str, Any],
    operator_key: str,
    requested: Any = None,
    *,
    operator: str,
) -> float:
    """Resolve one operator's acceleration threshold in one declared order.

    The order is the explicit request, the shared override
    ``BIFURCATION_THRESHOLD_TAU``, the operator's own key and then that key's
    declared default. ``None`` means no explicit or shared override. A present
    value must itself be valid; an invalid one never falls through to the
    next source. The threshold is nonnegative, finite and non-Boolean.

    Every reader of an operator's threshold uses this order, so two readers
    cannot resolve different numbers on the same graph. Each of them compares
    the magnitude of the acceleration with the result; the sign stays with
    Self-organization's pressure action, which no threshold gates. This
    resolves configured policy, not a threshold derived from the nodal
    equation or a birth promise.
    """
    value = requested
    if value is None:
        value = graph_data.get("BIFURCATION_THRESHOLD_TAU")
    if value is None:
        value = graph_data.get(operator_key, CORE_DEFAULTS[operator_key])
    return finite_real(value, operator=operator, label="tau", lower=0.0)


def resolve_thol_bifurcation_threshold(
    graph_data: Mapping[str, Any],
    requested: Any = None,
    *,
    operator: str = "Self-organization",
) -> float:
    """Resolve explicit tau, generic alias, THOL alias, then the core default.

    ``None`` means no explicit/generic override. A present THOL-specific value
    must itself be valid; invalid values never silently fall through. The
    threshold is nonnegative, finite and non-boolean. This resolves configured
    policy, not a threshold derived from the nodal equation or a birth promise.
    """
    return resolve_bifurcation_threshold(
        graph_data, "THOL_BIFURCATION_THRESHOLD", requested, operator=operator
    )
