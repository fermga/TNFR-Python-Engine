"""Public adapters for distinct input, execution and observation checks.

Scalar adapters reuse ``input_validation``; grammar exports reuse the operator
owners. ``TNFRValidator`` orchestrates selected checks. ``ValidationConfig``
configures the unified input validator; ``StructuralValidationConfig`` and
``configure_validation`` describe the separate structural word policy.
Neither policy substitutes for a complete model's mathematical admission.

Forecast and measurement adapters retain their own preparation, clock and
evidence premises. Public usage and migration boundaries belong to
``docs/API_CONTRACTS.md``; the theory catalog identifies proof owners.
"""

from __future__ import annotations

from typing import Any

from ..operators import grammar as _grammar
from ..types import Glyph
from .base import SubjectT, ValidationOutcome, Validator  # noqa: F401

# Public views of the shared adjacency policy. Keep this import after grammar
# initialization because the glyph tables translate names through that module.
from .compatibility import (
    CANON_COMPAT,
    CANON_FALLBACK,
    GRADUATED_COMPATIBILITY,
    CompatibilityLevel,
    get_compatibility_level,
)
from .config import ValidationConfig as StructuralValidationConfig  # noqa: F401
from .config import configure_validation, validation_config  # noqa: F401
from .graph import GRAPH_VALIDATORS, run_validators  # noqa: F401

# Value-returning adapters share admission with the configured input pipeline.
from .input_validation import (
    validate_dnfr_value,
    validate_epi_value,
    validate_glyph,
    validate_glyph_factors,
    validate_node_id,
    validate_operator_parameters,
    validate_theta_value,
    validate_tnfr_graph,
    validate_vf_value,
)
from .invariants import (  # noqa: F401
    Invariant1_EPIOnlyThroughOperators,
    Invariant2_VfInHzStr,
    Invariant3_DNFRSemantics,
    Invariant4_OperatorClosure,
    Invariant5_ExplicitPhaseChecks,
    Invariant6_NodeBirthCollapse,
    Invariant7_OperationalFractality,
    Invariant8_ControlledDeterminism,
    Invariant9_StructuralMetrics,
    Invariant10_DomainNeutrality,
    InvariantSeverity,
    InvariantViolation,
    TNFRInvariant,
)
from .nodal_prediction import (  # noqa: F401
    FrozenNodalCalibration,
    NodalCalibrationError,
    NodalForecast,
    NodalForecastScore,
    NodalMeasurementRun,
    calibrate_nodal_prediction,
    forecast_nodal_response,
    score_nodal_forecast,
    write_nodal_forecast,
)
from .p2_transport import (  # noqa: F401
    P2IntervalCalibration,
    P2IntervalComparison,
    P2IntervalForecast,
    P2MeasurementBounds,
    calibrate_p2_transport,
    forecast_p2_transport,
    score_p2_transport,
    write_p2_transport_forecast,
)
from .rules import coerce_glyph, get_norm, glyph_fallback, normalized_dnfr  # noqa: F401
from .runtime import (  # noqa: F401
    GraphCanonicalValidator,
    apply_canonical_clamps,
    validate_canon,
)
from .sequence_validator import SequenceSemanticValidator  # noqa: F401
from .soft_filters import (  # noqa: F401
    acceleration_norm,
    check_repeats,
    maybe_force,
    soft_grammar_filters,
)

# Unified validation system exports
from .unified_validation_system import (  # noqa: F401
    TNFRSecurityError,
    TNFRUnifiedValidationSystem,
    ValidationConfig,
    ValidationError,
    ValidationResult,
    get_unified_validation_stats,
    get_unified_validation_system,
    validate_coherence,
    validate_phase_value,
    validate_string_input,
    validate_structural_frequency,
)
from .validator import TNFRValidationError, TNFRValidator  # noqa: F401
from .window import validate_window  # noqa: F401

_GRAMMAR_EXPORTS = tuple(getattr(_grammar, "__all__", ()))

globals().update({name: getattr(_grammar, name) for name in _GRAMMAR_EXPORTS})

_RUNTIME_EXPORTS = (
    "ValidationOutcome",
    "Validator",
    "GraphCanonicalValidator",
    "apply_canonical_clamps",
    "validate_canon",
    "GRAPH_VALIDATORS",
    "run_validators",
    "CANON_COMPAT",
    "CANON_FALLBACK",
    "validate_window",
    "coerce_glyph",
    "get_norm",
    "glyph_fallback",
    "normalized_dnfr",
    "acceleration_norm",
    "check_repeats",
    "maybe_force",
    "soft_grammar_filters",
    "NFRValidator",
    "ValidationError",
    "validate_epi_value",
    "validate_vf_value",
    "validate_theta_value",
    "validate_dnfr_value",
    "validate_node_id",
    "validate_glyph",
    "validate_tnfr_graph",
    "validate_glyph_factors",
    "validate_operator_parameters",
    "InvariantSeverity",
    "InvariantViolation",
    "TNFRInvariant",
    "Invariant1_EPIOnlyThroughOperators",
    "Invariant2_VfInHzStr",
    "Invariant3_DNFRSemantics",
    "Invariant4_OperatorClosure",
    "Invariant5_ExplicitPhaseChecks",
    "Invariant6_NodeBirthCollapse",
    "Invariant7_OperationalFractality",
    "Invariant8_ControlledDeterminism",
    "Invariant9_StructuralMetrics",
    "Invariant10_DomainNeutrality",
    "TNFRValidator",
    "TNFRValidationError",
    "SequenceSemanticValidator",
    "ValidationConfig",
    "StructuralValidationConfig",
    "validation_config",
    "configure_validation",
    "NodalMeasurementRun",
    "FrozenNodalCalibration",
    "NodalCalibrationError",
    "NodalForecast",
    "NodalForecastScore",
    "calibrate_nodal_prediction",
    "forecast_nodal_response",
    "score_nodal_forecast",
    "write_nodal_forecast",
    "P2MeasurementBounds",
    "P2IntervalCalibration",
    "P2IntervalForecast",
    "P2IntervalComparison",
    "calibrate_p2_transport",
    "forecast_p2_transport",
    "score_p2_transport",
    "write_p2_transport_forecast",
)

__all__ = _GRAMMAR_EXPORTS + _RUNTIME_EXPORTS

_ENFORCE_CANONICAL_GRAMMAR = _grammar.enforce_canonical_grammar


def enforce_canonical_grammar(
    G: Any,
    n: Any,
    cand: Any,
    ctx: Any | None = None,
    *,
    _decision_trace: list[Any] | None = None,
) -> Any:
    """Proxy to the canonical grammar enforcement helper preserving Glyph outputs."""

    trace_options = (
        {} if _decision_trace is None else {"_decision_trace": _decision_trace}
    )
    result = _ENFORCE_CANONICAL_GRAMMAR(G, n, cand, ctx, **trace_options)
    if isinstance(cand, Glyph) and not isinstance(result, Glyph):
        translated = _grammar.function_name_to_glyph(result)
        if translated is None and isinstance(result, str):
            try:
                translated = Glyph(result)
            except (TypeError, ValueError):
                translated = None
        if translated is not None:
            return translated
    return result


def __getattr__(name: str) -> Any:
    if name == "NFRValidator":
        from .spectral import NFRValidator as _NFRValidator

        return _NFRValidator
    raise AttributeError(name)
