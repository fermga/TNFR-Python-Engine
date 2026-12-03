"""Network operators.

Operator helpers interact with TNFR graphs adhering to
:class:`tnfr.types.GraphLike`, relying on ``nodes``/``neighbors`` views,
``number_of_nodes`` and the graph-level ``.graph`` metadata when applying
structural transformations.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from statistics import StatisticsError
from typing import TYPE_CHECKING, Any, Literal

from tnfr import glyph_history

from ..alias import get_attr, set_attr_str
from ..constants import DEFAULTS, get_param
from ..constants.aliases import (
    ALIAS_DNFR,
    ALIAS_EPI,
    ALIAS_EPI_KIND,
    ALIAS_SOURCE_GLYPH,
    ALIAS_THETA,
    ALIAS_VF,
)
from ..constants.canonical import (
    COHERENCE_RETENTION,
    COUPLING_FINE,
    COUPLING_GENTLE,
    COUPLING_MODERATE,
    DISSONANCE_AMPLIFICATION,
    EN_MIX_FACTOR,
    INV_PI,
    NUL_SCALE_FACTOR,
    SHA_VF_FACTOR,
)
from ..constants.canonical import UM_COMPAT_THRESHOLD as _UM_COMPAT_CANONICAL
from ..constants.canonical import VAL_SCALE_FACTOR
from ..errors import TNFRValueError
from ..rng import validate_graph_seed
from ..types import EPIValue, Glyph, NodeId, TNFRGraph
from ..utils import angle_diff, get_nodenx
from . import definitions as _definitions
from ._capacity_rails import resolve_capacity_rails
from ._epi_domain import require_real_scalar_epi, validate_affine_epi_graph_input
from ._mutation_stage_kernel import _finite_scalar as _mutation_scalar
from ._mutation_stage_kernel import propose_mutation_stage
from ._neighbor_epi_kernel import (
    dominant_neighbor_epi_kind,
    neighbor_epi_blend_value,
    neighbor_epi_unweighted_mean,
    reception_proposed_epi_kind,
)
from ._operator_growth_trigger import OperatorGrowthTriggerCertificate
from ._phase_gate import (
    U3PhaseGateError,
    U3PhaseNeighborSet,
    resolve_u3_phase_neighbors,
    select_u3_phase_neighbors,
)
from ._resonance_identity import (
    RA_RUNTIME_AMPLIFICATION_TRIGGER,
    normalize_resonance_epi_kind,
    resonance_capacity_proposal,
    resonance_event_metrics,
    resonance_identity_failures,
    resonance_neighbor_circular_mean,
    resonance_proposed_epi_kind,
    validate_resonance_runtime_factors,
)
from ._scale_operator_kernel import (
    compute_nul_edge_aware_scale as _compute_nul_edge_aware_scale,
)
from ._scale_operator_kernel import (
    compute_val_edge_aware_scale as _compute_val_edge_aware_scale,
)
from ._scale_operator_kernel import (
    edge_aware_intervention_event,
    nul_densification_event,
    propose_scale_operator,
)
from .emission_episode import EmissionEpisodeResult, execute_emission_episode
from .emission_observation import EmissionEpisodeObservation, observe_emission_episode
from .event_remesh_causal_runtime import (
    CausalEventRemeshCycleReceipt,
    EventRemeshCycleExecutionSpec,
    ExecutedEventRemeshCycleSequence,
    execute_event_remesh_cycle_sequence,
)
from .event_remesh_runtime import (
    EventRemeshCycleResult,
    RemeshHistoryTransitionObservation,
    WeightedEPIObservation,
    execute_event_remesh_cycle,
)
from .event_remesh_sequence import (
    EventRemeshCycleBoundaryObservation,
    ObservedEventRemeshCycleSequence,
    compose_event_remesh_cycle_observations,
)
from .event_runtime import (
    ExecutedGlyphStage,
    ExecutedNodalFlowInterval,
    ExecutedOperatorEvent,
    ExecutedPressureRefreshedFlowPartition,
    ObservedRepresentedEPIScheduleComposition,
    OperatorEventExecutionResult,
    PhysicalEulerModalObservation,
    PressureRefreshBoundaryObservation,
    RepresentedEPIScheduleOperation,
    execute_operator_event_schedule,
)
from .event_timing import (
    OperatorEventRuntimeClockDiagnostic,
    OperatorEventSchedule,
    PhysicalFlowPartition,
    ScheduledOperatorEvent,
    StructuralFlowInterval,
    build_operator_event_schedule,
    build_physical_flow_partition,
    diagnose_operator_event_runtime_clock,
)
from .factor_contracts import (
    GLYPH_FACTOR_SPECS,
    GLYPH_FACTORS_BY_GLYPH,
    GlyphFactorSpec,
    GlyphFactorValidationError,
    canonical_glyph_factor_defaults,
    resolve_operator_factors,
    resolve_runtime_operator_factors,
    runtime_active_glyph_factor_keys,
    validate_glyph_factor,
    validate_glyph_factors,
)
from .jitter import (
    _JITTER_PROGRESS_KEY,
    JitterCache,
    JitterCacheManager,
    get_jitter_manager,
    random_jitter,
    reset_jitter_manager,
)
from .native_emission_window import (
    NativeEmissionWindowDispatch,
    NativeEmissionWindowGrowth,
    NativeEmissionWindowSource,
    NativeResonanceReceptionDispatch,
    execute_native_emission_window,
    execute_native_emission_with_reception_crossing,
)
from .native_positive_window import (
    NativePositiveWindowDispatch,
    NativePositiveWindowGrowth,
    NativePositiveWindowSource,
    execute_native_positive_window,
)
from .nodal_remainder_runtime import (
    ExecutedNodalRemainderEvent,
    ExecutedNodalRemainderFlow,
    NodalRemainderEventExecution,
    NodalRemainderRuntimeBinding,
    execute_nodal_remainder_event_schedule,
)
from .operator_growth import (
    OperatorEPIContribution,
    OperatorEPIGrowthObservation,
    observe_operator_epi_growth,
)
from .operator_growth_mutation import (
    EligibleOperatorGrowthMutationDispatch,
    OperatorGrowthMutationCandidate,
    OperatorGrowthMutationDispatch,
    execute_eligible_operator_growth_mutation,
    execute_operator_growth_mutation,
)
from .registry import OPERATORS, get_operator_class
from .remesh import (
    DelayedRemeshNodeProposal,
    DelayedRemeshPlan,
    DelayedRemeshResult,
    DelayedRemeshStabilityEvidence,
    apply_network_remesh,
    apply_remesh_if_globally_stable,
    apply_topological_remesh,
    plan_network_remesh,
)
from .waiting_emission import (
    EmissionFloorVisitResult,
    ResonanceLocalOpportunityResult,
    ResonanceWaitingEmissionResult,
    execute_emission_to_floor_visit,
    execute_native_waiting_emission,
    execute_resonance_local_opportunity,
    execute_resonance_waiting_emission,
)

_remesh_doc = (
    "Trigger a remesh once the stability window is satisfied.\n\n"
    "Parameters\n----------\n"
    "stable_step_window : int | None\n"
    "    Number of consecutive stable steps required before remeshing.\n"
    "    Only the English keyword 'stable_step_window' is supported."
)
if apply_remesh_if_globally_stable.__doc__:
    apply_remesh_if_globally_stable.__doc__ += "\n\n" + _remesh_doc
else:
    apply_remesh_if_globally_stable.__doc__ = _remesh_doc

_DEFINITION_EXPORTS = {
    name: getattr(_definitions, name) for name in getattr(_definitions, "__all__", ())
}
globals().update(_DEFINITION_EXPORTS)

if TYPE_CHECKING:  # pragma: no cover - type checking only
    from ..node import NodeProtocol

GlyphFactors = dict[str, Any]
GlyphOperation = Callable[["NodeProtocol", GlyphFactors], None]

from .birth_access_coupling import (
    BirthAccessCouplingDispatch,
    BirthAssociationAccess,
    execute_birth_access_coupling,
    observe_birth_association_access,
)
from .derived_expansion import (
    DerivedExpansionDispatch,
    DerivedExpansionPolicy,
    execute_derived_expansion_stage,
)
from .dissonance_selection import (
    BatchArrivalDecision,
    CompetingEmissionDissonanceFloorResult,
    CompetingEmissionResonanceResult,
    DissonanceArrivalDecision,
    EmissionDissonanceFloorResult,
    PressureRequestedDissonance,
    ResonanceDissonanceDecision,
    execute_batch_arrival_decision,
    execute_competing_emission_to_dissonance_floor,
    execute_competing_emission_with_resonance,
    execute_dissonance_arrival_decision,
    execute_emission_to_dissonance_floor,
    execute_pressure_requested_dissonance,
    execute_resonance_with_dissonance_decision,
)
from .grammar import apply_glyph_with_grammar  # noqa: E402
from .grammar_evidence import (
    StructuralGrammarEvidence,
    assess_structural_grammar_evidence,
)
from .grammar_observations import GrammarObservation, observe_grammar
from .grammar_u6 import (
    StructuralPotentialConfinementObservation,
    observe_structural_potential_confinement,
)
from .hamiltonian import (  # noqa: E402
    InternalHamiltonian,
    build_H_coherence,
    build_H_coupling,
    build_H_frequency,
)
from .health_analyzer import SequenceHealthAnalyzer, SequenceHealthMetrics  # noqa: E402
from .pattern_detection import (  # noqa: E402
    PatternMatch,
    UnifiedPatternDetector,
    analyze_sequence,
    detect_pattern,
)
from .reception_return import (
    NativeReceptionReturnDispatch,
    execute_native_reception_return,
)
from .reception_selection import (
    EligibleReceptionDispatch,
    ReceptionCompatibilityDecision,
    ReceptionCompatibilityPolicy,
    execute_eligible_reception_stage,
    observe_reception_compatibility,
)
from .retained_emission import RetainedEmissionDispatch, execute_retained_emission_stage
from .retained_mutation import RetainedMutationDispatch, execute_retained_mutation_stage
from .retained_organization import (
    RetainedMemberState,
    RetainedOrganization,
    RetainedScaleDispatch,
    capture_retained_organization,
    execute_retained_scale_stage,
    retained_organization_matches_graph,
)
from .retained_reception import (
    RetainedInputPort,
    RetainedOutputPort,
    RetainedOutputReceptionDispatch,
    RetainedReceptionDispatch,
    execute_retained_output_reception_stage,
    execute_retained_reception_stage,
    retained_input_ports,
    retained_output_ports,
)
from .retained_synthesis import (
    RetainedPairState,
    RetainedSynthesisDispatch,
    capture_retained_pair,
    execute_retained_synthesis_stage,
)
from .self_organization_selection import (
    EligibleSelfOrganizationDispatch,
    SelfOrganizationCandidate,
    SelfOrganizationEligibility,
    execute_eligible_self_organization_stage,
    observe_self_organization_eligibility,
)
from .word_execution import (  # noqa: E402
    preflight_network_mutation_sequence,
    run_network_sequence,
)

__all__ = [
    "JitterCache",
    "JitterCacheManager",
    "get_jitter_manager",
    "reset_jitter_manager",
    "random_jitter",
    "get_neighbor_epi",
    "get_glyph_factors",
    "GLYPH_FACTOR_SPECS",
    "GLYPH_FACTORS_BY_GLYPH",
    "GlyphFactorSpec",
    "GlyphFactorValidationError",
    "canonical_glyph_factor_defaults",
    "resolve_operator_factors",
    "resolve_runtime_operator_factors",
    "runtime_active_glyph_factor_keys",
    "validate_glyph_factor",
    "validate_glyph_factors",
    "EventRemeshCycleResult",
    "RemeshHistoryTransitionObservation",
    "WeightedEPIObservation",
    "execute_event_remesh_cycle",
    "EventRemeshCycleBoundaryObservation",
    "ObservedEventRemeshCycleSequence",
    "compose_event_remesh_cycle_observations",
    "CausalEventRemeshCycleReceipt",
    "EventRemeshCycleExecutionSpec",
    "ExecutedEventRemeshCycleSequence",
    "execute_event_remesh_cycle_sequence",
    "ExecutedGlyphStage",
    "ExecutedNodalFlowInterval",
    "ExecutedOperatorEvent",
    "ExecutedPressureRefreshedFlowPartition",
    "ObservedRepresentedEPIScheduleComposition",
    "PhysicalEulerModalObservation",
    "PressureRefreshBoundaryObservation",
    "RepresentedEPIScheduleOperation",
    "OperatorEventExecutionResult",
    "execute_operator_event_schedule",
    "OperatorEPIContribution",
    "OperatorEPIGrowthObservation",
    "observe_operator_epi_growth",
    "NodalRemainderRuntimeBinding",
    "ExecutedNodalRemainderFlow",
    "ExecutedNodalRemainderEvent",
    "NodalRemainderEventExecution",
    "execute_nodal_remainder_event_schedule",
    "OperatorEventRuntimeClockDiagnostic",
    "OperatorEventSchedule",
    "PhysicalFlowPartition",
    "ScheduledOperatorEvent",
    "StructuralFlowInterval",
    "build_physical_flow_partition",
    "build_operator_event_schedule",
    "diagnose_operator_event_runtime_clock",
    "GLYPH_OPERATIONS",
    "apply_glyph_obj",
    "apply_glyph",
    "apply_glyph_with_grammar",
    "GrammarObservation",
    "observe_grammar",
    "StructuralGrammarEvidence",
    "assess_structural_grammar_evidence",
    "StructuralPotentialConfinementObservation",
    "observe_structural_potential_confinement",
    "apply_network_remesh",
    "plan_network_remesh",
    "DelayedRemeshNodeProposal",
    "DelayedRemeshPlan",
    "DelayedRemeshResult",
    "DelayedRemeshStabilityEvidence",
    "apply_topological_remesh",
    "apply_remesh_if_globally_stable",
    "OPERATORS",
    "get_operator_class",
    "SequenceHealthMetrics",
    "SequenceHealthAnalyzer",
    "InternalHamiltonian",
    "build_H_coherence",
    "build_H_frequency",
    "build_H_coupling",
    # Pattern detection (unified module)
    "PatternMatch",
    "UnifiedPatternDetector",
    "detect_pattern",
    "analyze_sequence",
    "preflight_network_mutation_sequence",
    "run_network_sequence",
    "EligibleSelfOrganizationDispatch",
    "SelfOrganizationCandidate",
    "SelfOrganizationEligibility",
    "execute_eligible_self_organization_stage",
    "EligibleReceptionDispatch",
    "ReceptionCompatibilityDecision",
    "ReceptionCompatibilityPolicy",
    "execute_eligible_reception_stage",
    "observe_reception_compatibility",
    "BatchArrivalDecision",
    "DissonanceArrivalDecision",
    "CompetingEmissionDissonanceFloorResult",
    "CompetingEmissionResonanceResult",
    "EmissionDissonanceFloorResult",
    "PressureRequestedDissonance",
    "ResonanceDissonanceDecision",
    "execute_batch_arrival_decision",
    "execute_competing_emission_to_dissonance_floor",
    "execute_competing_emission_with_resonance",
    "execute_dissonance_arrival_decision",
    "execute_emission_to_dissonance_floor",
    "execute_pressure_requested_dissonance",
    "execute_resonance_with_dissonance_decision",
    "DerivedExpansionDispatch",
    "DerivedExpansionPolicy",
    "execute_derived_expansion_stage",
    "RetainedMutationDispatch",
    "execute_retained_mutation_stage",
    "OperatorGrowthMutationDispatch",
    "EligibleOperatorGrowthMutationDispatch",
    "OperatorGrowthMutationCandidate",
    "execute_eligible_operator_growth_mutation",
    "OperatorGrowthTriggerCertificate",
    "execute_operator_growth_mutation",
    "NativePositiveWindowSource",
    "NativePositiveWindowGrowth",
    "NativePositiveWindowDispatch",
    "execute_native_positive_window",
    "EmissionEpisodeResult",
    "execute_emission_episode",
    "EmissionFloorVisitResult",
    "execute_emission_to_floor_visit",
    "execute_native_waiting_emission",
    "ResonanceLocalOpportunityResult",
    "execute_resonance_local_opportunity",
    "ResonanceWaitingEmissionResult",
    "execute_resonance_waiting_emission",
    "EmissionEpisodeObservation",
    "observe_emission_episode",
    "NativeEmissionWindowSource",
    "NativeEmissionWindowGrowth",
    "NativeEmissionWindowDispatch",
    "execute_native_emission_window",
    "NativeResonanceReceptionDispatch",
    "execute_native_emission_with_reception_crossing",
    "NativeReceptionReturnDispatch",
    "execute_native_reception_return",
    "RetainedMemberState",
    "RetainedOrganization",
    "RetainedScaleDispatch",
    "capture_retained_organization",
    "execute_retained_scale_stage",
    "retained_organization_matches_graph",
    "RetainedPairState",
    "RetainedSynthesisDispatch",
    "capture_retained_pair",
    "execute_retained_synthesis_stage",
    "RetainedInputPort",
    "RetainedReceptionDispatch",
    "retained_input_ports",
    "execute_retained_reception_stage",
    "RetainedOutputPort",
    "RetainedOutputReceptionDispatch",
    "retained_output_ports",
    "execute_retained_output_reception_stage",
    "RetainedEmissionDispatch",
    "execute_retained_emission_stage",
    "observe_self_organization_eligibility",
    "BirthAccessCouplingDispatch",
    "BirthAssociationAccess",
    "execute_birth_access_coupling",
    "observe_birth_association_access",
]

__all__.extend(_DEFINITION_EXPORTS.keys())


def get_glyph_factors(
    node: NodeProtocol, glyph: Glyph | str | None = None
) -> GlyphFactors:
    """Fetch glyph tuning factors for a node.

    The glyph factors expose per-operator coefficients that modulate how an
    operator reorganizes a node's Primary Information Structure (EPI),
    structural frequency (νf), internal reorganization differential (ΔNFR), and
    phase. Missing factors fall back to the canonical defaults stored at the
    graph level.

    Parameters
    ----------
    node : NodeProtocol
        TNFR node providing a ``graph`` mapping where glyph factors may be
        cached under ``"GLYPH_FACTORS"``.
    glyph : Glyph or str, optional
        When supplied, validate only the factors used by that operator and
        resolve its derived relations. This is the runtime path: an unrelated
        pending override cannot block the current operator.

    Returns
    -------
    GlyphFactors
        Detached mapping with graph overrides merged onto the canonical
        defaults. Known factors are validated against their operator contracts.

    Examples
    --------
    >>> class MockNode:
    ...     def __init__(self):
    ...         self.graph = {"GLYPH_FACTORS": {"AL_boost": 0.2}}
    >>> node = MockNode()
    >>> factors = get_glyph_factors(node)
    >>> factors["AL_boost"]
    0.2
    >>> round(factors["EN_mix"], 6)  # Canonical 1/(pi + 1) fallback
    0.241453
    """
    raw = node.graph.get("GLYPH_FACTORS")
    if glyph is not None:
        return resolve_runtime_operator_factors(raw, glyph, node.graph)
    factors = canonical_glyph_factor_defaults()
    validated = validate_glyph_factors(raw)
    factors.update(validated)
    # Keep the derived NUL relation coherent in the context-free public view as
    # well as during execution.  An explicit densification remains subject to
    # the registry's equality check above.
    if isinstance(raw, dict) and "NUL_scale" in raw:
        factors["NUL_densification_factor"] = 1.0 / factors["NUL_scale"]
    return validate_glyph_factors(factors)


def get_factor(gf: GlyphFactors, key: str, default: float) -> float:
    """Return one finite glyph factor without hiding an explicit bad value.

    Parameters
    ----------
    gf : GlyphFactors
        Mapping of glyph names to numeric factors.
    key : str
        Factor identifier to look up.
    default : float
        Value used when ``key`` is absent. This typically corresponds to the
        canonical operator tuning and protects structural invariants.

    Returns
    -------
    float
        The resolved factor converted to ``float``.

    Known canonical factors are checked by the shared contract registry. An
    absent key uses the supplied default; an explicit invalid value raises and
    can therefore never silently change the requested operation.

    Examples
    --------
    >>> get_factor({"AL_boost": 0.3}, "AL_boost", 0.05)
    0.3
    >>> get_factor({}, "IL_dnfr_factor", 0.7)
    0.7
    """
    value = gf.get(key, default)
    if key in GLYPH_FACTOR_SPECS:
        return validate_glyph_factor(key, value)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise GlyphFactorValidationError(
            f"{key} must be a finite real scalar, got {value!r}"
        )
    try:
        resolved = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise GlyphFactorValidationError(
            f"{key} must be representable as a finite real scalar, got {value!r}"
        ) from exc
    if not math.isfinite(resolved):
        raise GlyphFactorValidationError(f"{key} must be finite, got {value!r}")
    return resolved


def _finite_operator_scalar(value: Any, label: str) -> float:
    """Materialize a finite runtime state/proposal or reject before commit."""

    try:
        resolved = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise TNFRValueError(
            f"{label} must be representable as a finite scalar",
            context={"field": label, "value": repr(value)},
        ) from exc
    if not math.isfinite(resolved):
        raise TNFRValueError(
            f"{label} must remain finite",
            context={"field": label, "value": repr(value)},
        )
    return resolved


def _finite_real_epi(value: Any, label: str, *, operator: str) -> float:
    """Require the exact signed EPI chart used by an affine glyph."""

    return require_real_scalar_epi(value, operator=operator, label=label)


def _raw_runtime_value(
    node: NodeProtocol, aliases: tuple[str, ...], attribute: str
) -> Any:
    """Read the authoritative graph value before an adapter can coerce it."""
    if hasattr(node, "G") and hasattr(node, "n"):
        return get_attr(
            node.G.nodes[node.n], aliases, 0.0, strict=True, conv=lambda value: value
        )
    return getattr(node, attribute)


@contextmanager
def _rollback_jitter_progress_on_error(node: NodeProtocol) -> Iterator[None]:
    """Restore deterministic jitter progress when an operation is rejected."""

    storage = node._glyph_storage()
    had_progress = _JITTER_PROGRESS_KEY in storage
    progress_before = storage.get(_JITTER_PROGRESS_KEY)
    try:
        yield
    except BaseException:
        if had_progress:
            storage[_JITTER_PROGRESS_KEY] = progress_before
        else:
            storage.pop(_JITTER_PROGRESS_KEY, None)
        raise


# -------------------------
# Glyphs (local operators)
# -------------------------


def get_neighbor_epi(node: NodeProtocol) -> tuple[list[NodeProtocol], EPIValue]:
    """Collect neighbour nodes and their mean EPI.

    The neighbour EPI is used by reception-like glyphs (e.g., EN, RA) to
    harmonise the node's EPI with the surrounding field without mutating νf,
    ΔNFR, or phase. When a neighbour lacks a direct ``EPI`` attribute the
    function resolves it from NetworkX metadata using known aliases.

    Parameters
    ----------
    node : NodeProtocol
        Node whose neighbours participate in the averaging.

    Returns
    -------
    list of NodeProtocol
        Concrete neighbour objects that expose TNFR attributes.
    EPIValue
        Arithmetic mean of the neighbouring EPIs. Equals the node EPI when no
        valid neighbours are found, allowing glyphs to preserve the node state.

    Examples
    --------
    >>> class MockNode:
    ...     def __init__(self, epi, neighbors):
    ...         self.EPI = epi
    ...         self._neighbors = neighbors
    ...         self.graph = {}
    ...     def neighbors(self):
    ...         return self._neighbors
    >>> neigh_a = MockNode(1.0, [])
    >>> neigh_b = MockNode(2.0, [])
    >>> node = MockNode(0.5, [neigh_a, neigh_b])
    >>> neighbors, epi_bar = get_neighbor_epi(node)
    >>> len(neighbors), round(epi_bar, 2)
    (2, 1.5)
    """

    epi = node.EPI
    neigh = list(node.neighbors())
    if not neigh:
        return [], epi

    if hasattr(node, "G"):
        G = node.G
        values: list[float] = []
        has_valid_neighbor = False
        needs_conversion = False
        for v in neigh:
            if hasattr(v, "EPI"):
                values.append(
                    _finite_real_epi(v.EPI, "neighbor EPI state", operator="Reception")
                )
                has_valid_neighbor = True
            else:
                attr = get_attr(G.nodes[v], ALIAS_EPI, None)
                if attr is not None:
                    values.append(
                        _finite_real_epi(
                            attr, "neighbor EPI state", operator="Reception"
                        )
                    )
                    has_valid_neighbor = True
                else:
                    values.append(
                        _finite_real_epi(epi, "target EPI state", operator="Reception")
                    )
                needs_conversion = True
        if not has_valid_neighbor:
            return [], epi
        epi_bar = neighbor_epi_unweighted_mean(values)
        if needs_conversion:
            NodeNX = get_nodenx()
            if NodeNX is None:
                raise ImportError("NodeNX is unavailable")
            neigh = [
                v if hasattr(v, "EPI") else NodeNX.from_graph(node.G, v) for v in neigh
            ]
    else:
        try:
            epi_bar = neighbor_epi_unweighted_mean(
                _finite_real_epi(v.EPI, "neighbor EPI state", operator="Reception")
                for v in neigh
            )
        except StatisticsError:
            epi_bar = epi

    return neigh, epi_bar


def _determine_dominant(
    neigh: list[NodeProtocol], default_kind: str
) -> tuple[str, float]:
    """Resolve the dominant ``epi_kind`` across neighbours.

    The dominant kind guides glyphs that synchronise EPI, ensuring that
    reshaping a node's EPI also maintains a coherent semantic label for the
    structural phase space.

    Parameters
    ----------
    neigh : list of NodeProtocol
        Neighbouring nodes providing EPI magnitude and semantic kind.
    default_kind : str
        Fallback label when no neighbour exposes an ``epi_kind``.

    Returns
    -------
    tuple of (str, float)
        The dominant ``epi_kind`` together with the maximum absolute EPI. The
        amplitude assists downstream logic when choosing between the node's own
        label and the neighbour-driven kind.

    Examples
    --------
    >>> class Mock:
    ...     def __init__(self, epi, kind):
    ...         self.EPI = epi
    ...         self.epi_kind = kind
    >>> _determine_dominant([Mock(0.2, "seed"), Mock(-1.0, "pulse")], "seed")
    ('pulse', 1.0)
    """
    return dominant_neighbor_epi_kind(
        ((float(v.EPI), v.epi_kind) for v in neigh), default_kind
    )


def _mix_epi_with_neighbors(
    node: NodeProtocol, mix: float, default_glyph: Glyph | str
) -> tuple[float, str]:
    """Blend node EPI with the neighbour field and update its semantic label.

    The routine is shared by reception-like glyphs. It interpolates between the
    node EPI and the neighbour mean while selecting a dominant ``epi_kind``.
    ΔNFR, νf, and phase remain untouched; the function focuses on reconciling
    form.

    Parameters
    ----------
    node : NodeProtocol
        Node that exposes ``EPI`` and ``epi_kind`` attributes.
    mix : float
        Interpolation weight for the neighbour mean. ``mix = 0`` preserves the
        current EPI, while ``mix = 1`` adopts the average neighbour field.
    default_glyph : Glyph or str
        Glyph driving the mix. Its value informs the fallback ``epi_kind``.

    Returns
    -------
    tuple of (float, str)
        The neighbour mean EPI and the resolved ``epi_kind`` after mixing.

    Examples
    --------
    >>> class MockNode:
    ...     def __init__(self, epi, kind, neighbors):
    ...         self.EPI = epi
    ...         self.epi_kind = kind
    ...         self.graph = {}
    ...         self._neighbors = neighbors
    ...     def neighbors(self):
    ...         return self._neighbors
    >>> neigh = [MockNode(0.8, "wave", []), MockNode(1.2, "wave", [])]
    >>> node = MockNode(0.0, "seed", neigh)
    >>> _, kind = _mix_epi_with_neighbors(node, 0.5, Glyph.EN)
    >>> round(node.EPI, 2), kind
    (0.5, 'wave')
    """
    default_kind = (
        default_glyph.value if isinstance(default_glyph, Glyph) else str(default_glyph)
    )
    epi = _finite_real_epi(node.EPI, "target EPI state", operator="Reception")
    neigh, epi_bar = get_neighbor_epi(node)

    if not neigh:
        node.epi_kind = str(default_kind)
        return epi, default_kind

    epi_bar = _finite_operator_scalar(epi_bar, "EN neighbor EPI mean")
    for index, neighbor in enumerate(neigh):
        _finite_real_epi(
            neighbor.EPI,
            f"neighbor EPI state[{index}]",
            operator="Reception",
        )
    new_epi = _finite_operator_scalar(
        neighbor_epi_blend_value(epi, epi_bar, mix), "EN EPI proposal"
    )
    final = reception_proposed_epi_kind(
        node.epi_kind,
        ((float(neighbor.EPI), neighbor.epi_kind) for neighbor in neigh),
        unclipped_target_epi=new_epi,
        fallback_kind=default_kind,
    )

    # Validate both proposals before changing either form or identity.  Retain a
    # best-effort rollback for custom NodeProtocol setters that reject the kind
    # after accepting EPI; NodeNX's ordinary mapping setters cannot hit it.
    bounded_epi = _validated_epi_assignment_value(node, new_epi)
    epi_before = node.EPI
    kind_before = node.epi_kind
    node.EPI = bounded_epi
    try:
        node.epi_kind = final
    except BaseException:
        try:
            node.EPI = epi_before
            node.epi_kind = kind_before
        except BaseException:
            pass
        raise
    return epi_bar, final


def _op_AL(node: NodeProtocol, gf: GlyphFactors) -> None:  # AL — Emission
    """Amplify the node EPI via the Emission glyph.

    Emission injects additional coherence into the node by boosting its EPI
    without touching νf, ΔNFR, or phase. The boost amplitude is controlled by
    ``AL_boost``.

    Parameters
    ----------
    node : NodeProtocol
        Node whose EPI is increased.
    gf : GlyphFactors
        Factor mapping used to resolve ``AL_boost``.

    Examples
    --------
    >>> class MockNode:
    ...     def __init__(self, epi):
    ...         self.EPI = epi
    ...         self.graph = {}
    >>> node = MockNode(0.8)
    >>> _op_AL(node, {"AL_boost": 0.2})
    >>> node.EPI <= 1.0  # Bounded by structural_clip
    True
    """
    f = get_factor(gf, "AL_boost", COUPLING_GENTLE)
    from .al_sha_stage_proposals import emission_epi_proposal

    _, new_epi = emission_epi_proposal(
        getattr(node, "graph", {}), _raw_runtime_value(node, ALIAS_EPI, "EPI"), f
    )
    _set_epi_with_boundary_check(node, new_epi, apply_clip=False)


def _op_EN(node: NodeProtocol, gf: GlyphFactors) -> None:  # EN — Reception
    """Mix the node EPI with the neighbour field via Reception.

    Reception reorganizes the node's EPI towards the neighbourhood mean while
    choosing a coherent ``epi_kind``. νf, ΔNFR, and phase remain unchanged.

    Parameters
    ----------
    node : NodeProtocol
        Node whose EPI is being reconciled.
    gf : GlyphFactors
        Source of the ``EN_mix`` blending coefficient.

    Examples
    --------
    >>> class MockNode:
    ...     def __init__(self, epi, neighbors):
    ...         self.EPI = epi
    ...         self.epi_kind = "seed"
    ...         self.graph = {}
    ...         self._neighbors = neighbors
    ...     def neighbors(self):
    ...         return self._neighbors
    >>> neigh = [MockNode(1.0, []), MockNode(0.0, [])]
    >>> node = MockNode(0.4, neigh)
    >>> _op_EN(node, {"EN_mix": 0.5})
    >>> round(node.EPI, 2)
    0.45
    """
    mix = get_factor(gf, "EN_mix", EN_MIX_FACTOR)
    _mix_epi_with_neighbors(node, mix, Glyph.EN)


def _op_IL(node: NodeProtocol, gf: GlyphFactors) -> None:  # IL — Coherence
    """Dampen ΔNFR magnitudes through the Coherence glyph.

    Coherence contracts the internal reorganization differential (ΔNFR) while
    leaving EPI, νf, and phase untouched. The contraction does not reverse
    the sign of ΔNFR; it does not establish future structural stability.

    Parameters
    ----------
    node : NodeProtocol
        Node whose ΔNFR is being scaled.
    gf : GlyphFactors
        Provides ``IL_dnfr_factor`` controlling the contraction strength.

    Examples
    --------
    >>> class MockNode:
    ...     def __init__(self, dnfr):
    ...         self.dnfr = dnfr
    >>> node = MockNode(0.5)
    >>> _op_IL(node, {"IL_dnfr_factor": 0.2})
    >>> node.dnfr
    0.1
    """
    factor = get_factor(gf, "IL_dnfr_factor", COHERENCE_RETENTION)
    from .._exact_time import finite_represented_real
    from ._coherence_stage_kernel import propose_coherence_pressure

    raw_dnfr = _raw_runtime_value(node, ALIAS_DNFR, "dnfr")
    try:
        dnfr = finite_represented_real(raw_dnfr, "IL DeltaNFR state")[0]
    except (OverflowError, TypeError, ValueError) as exc:
        # Preserve the low-level handler's exception contract without the
        # permissive float conversion previously supplied by the adapter.
        raise TNFRValueError(
            f"IL DeltaNFR state must be a finite represented real: {exc}",
            context={"field": "IL DeltaNFR state", "value": repr(raw_dnfr)},
        ) from exc
    _before, proposal = propose_coherence_pressure(dnfr, factor)
    node.dnfr = proposal


def _op_OZ(node: NodeProtocol, gf: GlyphFactors) -> None:  # OZ — Dissonance
    """Excite ΔNFR through the Dissonance glyph.

    Dissonance amplifies ΔNFR or injects jitter, testing the node's stability.
    EPI, νf, and phase remain unaffected while ΔNFR grows to trigger potential
    bifurcations.

    Parameters
    ----------
    node : NodeProtocol
        Node whose ΔNFR is being stressed.
    gf : GlyphFactors
        Supplies ``OZ_dnfr_factor`` and optional noise parameters.

    Examples
    --------
    >>> class MockNode:
    ...     def __init__(self, dnfr):
    ...         self.dnfr = dnfr
    ...         self.graph = {}
    >>> node = MockNode(0.2)
    >>> _op_OZ(node, {"OZ_dnfr_factor": 2.0})
    >>> node.dnfr
    0.4
    """
    from ._argument_validation import finite_real
    from .factor_contracts import (
        _resolve_dissonance_noise_mode,
        _resolve_dissonance_noise_sigma,
    )

    noise_mode = _resolve_dissonance_noise_mode(node.graph)
    dnfr = finite_real(
        _raw_runtime_value(node, ALIAS_DNFR, "dnfr"),
        operator="Dissonance",
        label="DeltaNFR state",
    )
    if noise_mode:
        sigma = _resolve_dissonance_noise_sigma(node.graph)
        if sigma <= 0:
            return
        with _rollback_jitter_progress_on_error(node):
            jitter = _finite_operator_scalar(
                random_jitter(node, sigma), "OZ noise sample"
            )
            proposal = _finite_operator_scalar(dnfr + jitter, "OZ DeltaNFR proposal")
            node.dnfr = proposal
    else:
        factor = get_factor(gf, "OZ_dnfr_factor", DISSONANCE_AMPLIFICATION)
        proposal = factor * dnfr if abs(dnfr) > 1e-9 else 0.1
        node.dnfr = _finite_operator_scalar(proposal, "OZ DeltaNFR proposal")


def _raw_runtime_phase(node: NodeProtocol, subject: Any) -> Any:
    """Read a concrete graph phase without adapter coercion or fallback."""

    if hasattr(node, "G"):
        subject_id = getattr(subject, "n", subject)
        try:
            attributes = node.G.nodes[subject_id]
        except (KeyError, TypeError):
            pass
        else:
            return get_attr(
                attributes,
                ALIAS_THETA,
                None,
                strict=True,
                conv=lambda value: value,
            )
    return getattr(subject, "theta")


def _runtime_u3_neighbors(
    node: NodeProtocol, operator_code: str
) -> tuple[U3PhaseNeighborSet, tuple[NodeProtocol, ...]]:
    """Resolve one immutable U3 snapshot before an UM/RA state mutation."""

    operator_name = "Coupling" if operator_code == "UM" else "Resonance"
    try:
        raw_neighbors = tuple(node.neighbors())
        selection = resolve_u3_phase_neighbors(
            getattr(node, "graph", {}),
            _raw_runtime_phase(node, node),
            raw_neighbors,
            phase_getter=lambda neighbor: _raw_runtime_phase(node, neighbor),
            operator_code=operator_code,
        )
    except U3PhaseGateError as exc:
        raise TNFRValueError(
            f"{operator_name} phase gate rejected the operation: {exc}",
            context={
                "operator": operator_name,
                "failed_condition": exc.failed_condition,
            },
        ) from exc
    except (AttributeError, KeyError, OverflowError, TypeError, ValueError) as exc:
        raise TNFRValueError(
            f"{operator_name} phase gate could not read the runtime phase state",
            context={
                "operator": operator_name,
                "failed_condition": "phase_state",
            },
        ) from exc

    if not hasattr(node, "G"):
        return selection, tuple(selection.neighbors)

    NodeNX = get_nodenx()
    if NodeNX is None:
        raise ImportError("NodeNX is unavailable")
    runtime_neighbors = tuple(
        neighbor if hasattr(neighbor, "theta") else NodeNX.from_graph(node.G, neighbor)
        for neighbor in selection.neighbors
    )
    return selection, runtime_neighbors


def compute_consensus_phase(phases: list[float]) -> float:
    """Compute the finite circular mean through the shared UM kernel."""

    from ._coupling_stage_kernel import compute_consensus_phase as _kernel_mean

    return _kernel_mean(phases)


def _op_um_protocol_fallback(node: NodeProtocol, gf: GlyphFactors) -> None:
    """Preserve the phase-only behavior of graphless NodeProtocol objects."""

    from .factor_contracts import _resolve_coupling_flags

    flags = _resolve_coupling_flags(node.graph)
    theta_push = get_factor(gf, "UM_theta_push", EN_MIX_FACTOR)
    selection, neighbors = _runtime_u3_neighbors(node, "UM")
    bidirectional = flags.bidirectional
    inputs = (
        [selection.target_phase, *selection.phases]
        if bidirectional
        else list(selection.phases)
    )
    consensus = compute_consensus_phase(inputs)
    target_phase = _finite_operator_scalar(
        (
            selection.target_phase
            + theta_push * angle_diff(consensus, selection.target_phase)
        )
        % math.tau,
        "UM target phase proposal",
    )
    if bidirectional:
        neighbor_phases = tuple(
            _finite_operator_scalar(
                (phase + theta_push * angle_diff(consensus, phase)) % math.tau,
                "UM neighbor phase proposal",
            )
            for phase in selection.phases
        )
    else:
        neighbor_phases = ()

    node.theta = target_phase
    if bidirectional:
        for neighbor, phase in zip(neighbors, neighbor_phases, strict=True):
            neighbor.theta = phase


def _op_UM(node: NodeProtocol, gf: GlyphFactors) -> None:  # UM - Coupling
    """Synchronize U3-compatible phases and optionally form valid links.

    NetworkX-backed nodes use the same pure proposal and merge policy as the
    all-target stage. A direct call has one target, so its phase result matches
    the established single-target rule apart from canonical normalization and
    final U3 revalidation. Graphless protocol objects retain the historical
    phase-only behavior.
    """

    if not hasattr(node, "G"):
        _op_um_protocol_fallback(node, gf)
        return

    from ._coupling_stage_kernel import propose_coupling_stage
    from .factor_contracts import _resolve_coupling_flags
    from .network_stage import GraphTransactionSnapshot, _commit_coupling_structure

    transaction = GraphTransactionSnapshot(node.G)
    try:
        functional_links = _resolve_coupling_flags(node.graph).functional_links
        # Direct and staged public entry points both validate the graph seed
        # before dispatch, even when links are disabled. Keep that shared
        # argument contract here for standalone calls of this private helper.
        configured_seed = validate_graph_seed(node)
        resolved_seed: int | None = None
        node_offsets: dict[Any, int] = {}
        if functional_links:
            if configured_seed is None:
                import random

                resolved_seed = random.SystemRandom().getrandbits(64)
            else:
                resolved_seed = configured_seed
            node_offsets[node.n] = node.offset()

        stage = propose_coupling_stage(
            node.G,
            (node.n,),
            gf,
            resolved_seed=resolved_seed,
            node_offsets=node_offsets,
        )

        if resolved_seed is not None:
            if validate_graph_seed(node) != configured_seed:
                raise RuntimeError(
                    "stale UM random seed: configuration changed before commit"
                )
            if configured_seed is None:
                node.graph["RANDOM_SEED"] = resolved_seed
        _commit_coupling_structure(node.G, stage)
    except BaseException as failure:
        transaction.restore_after_failure(node.G, failure)
        raise


def _op_RA(node: NodeProtocol, gf: GlyphFactors) -> None:  # RA — Resonance
    """Propagate scalar EPI through U3-admissible resonance.

    Resonance (RA) blends the target EPI with its compatible neighborhood,
    proposes a phase step toward that subset, and may amplify structural
    frequency when a nonzero signal is present. Structural C(t) is an observed
    pressure/rate read-out: RA has no unconditional monotonic C(t) guarantee.

    **Canonical effects:**

    - **EPI propagation**: blends scalar EPI while preserving sign/kind identity
    - **νf amplification**: raises capacity when the propagation trigger is active
    - **Phase step**: moves the target toward the compatible circular mean
    - **C(t) telemetry**: optionally records the signed before/after difference
    - **Identity preservation**: maintains structural identity during propagation

    Parameters
    ----------
    node : NodeProtocol
        Node harmonising with its neighbourhood.
    gf : GlyphFactors
        Provides ``RA_epi_diff`` (mixing coefficient, default ``1/(2π)``),
        ``RA_vf_amplification`` (νf boost factor, default ``1/(8π)``), and
        ``RA_phase_coupling`` (phase alignment factor, default ``1/(4π)``).

    Notes
    -----
    **νf amplification**: When the compatible-neighbor scalar EPI mean satisfies
    the configured nonzero trigger, ``node.vf`` is multiplied by
    ``1 + RA_vf_amplification``. This changes reorganization capacity; it does
    not by itself establish a change in C(t).

    **Phase step**: RA moves the target toward the compatible-neighbor circular
    mean by ``RA_phase_coupling``. Phase alignment and structural C(t) remain
    separate diagnostics because phase is not a direct argument of the C kernel.

    **Network C(t) tracking (optional)**: With ``TRACK_NETWORK_COHERENCE``, RA
    records canonical C(t) before and after execution plus their signed
    difference. The difference may be negative, zero, or positive.

    **Identity Preservation (Canonical)**: EPI structure (kind and sign) are preserved
    during propagation to ensure structural identity is maintained as required
    by theory.

    Examples
    --------
    >>> class MockNode:
    ...     def __init__(self, epi, neighbors):
    ...         self.EPI = epi
    ...         self.epi_kind = "seed"
    ...         self.vf = 1.0
    ...         self.theta = 0.0
    ...         self.graph = {}
    ...         self._neighbors = neighbors
    ...     def neighbors(self):
    ...         return self._neighbors
    >>> neighbor = MockNode(1.0, [])
    >>> neighbor.theta = 0.1
    >>> node = MockNode(0.2, [neighbor])
    >>> _op_RA(node, {"RA_epi_diff": 0.25, "RA_vf_amplification": 0.05})
    >>> round(node.EPI, 2)
    0.4
    >>> node.vf  # Amplified due to neighbor coherence (canonical effect)
    1.05
    """
    # Resolve configuration before any state or telemetry mutation.
    try:
        diff = get_factor(gf, "RA_epi_diff", COUPLING_MODERATE)
        vf_boost = get_factor(gf, "RA_vf_amplification", COUPLING_FINE)
        phase_coupling = get_factor(
            gf, "RA_phase_coupling", COUPLING_GENTLE
        )  # Canonical phase strengthening
    except GlyphFactorValidationError as exc:
        raise TNFRValueError(
            f"Resonance factor gate rejected the proposed propagation: {exc}",
            context={"operator": "Resonance", "failed_condition": "factor_domain"},
        ) from exc
    invalid_factors = validate_resonance_runtime_factors(diff, vf_boost, phase_coupling)
    if invalid_factors:
        raise TNFRValueError(
            "Resonance factor gate rejected the proposed propagation: "
            + "; ".join(invalid_factors),
            context={
                "operator": "Resonance",
                "RA_epi_diff": diff,
                "RA_vf_amplification": vf_boost,
                "RA_phase_coupling": phase_coupling,
                "failed_conditions": tuple(invalid_factors),
            },
        )

    # Resolve the same hard U3 neighbor snapshot used by UM before reading any
    # propagation input that could otherwise bypass the phase filter.
    selection, compatible_neighbors = _runtime_u3_neighbors(node, "RA")
    theta_before = selection.target_phase
    neigh = list(compatible_neighbors)
    compatible_neighbor_phases = list(selection.phases)
    graph_attrs = getattr(node, "graph", {})

    # Capture the complete identity state and compute the clipped EPI proposal
    # before touching EPI, frequency, phase, history, or telemetry.  Resonance
    # may reorganize the scalar value, but its canonical contract forbids a
    # strict nonzero sign inversion and forbids replacing an established kind.
    raw_vf = _raw_runtime_value(node, ALIAS_VF, "vf")
    epi_before_scalar = require_real_scalar_epi(
        _raw_runtime_value(node, ALIAS_EPI, "EPI"),
        operator="Resonance",
        label="target EPI state",
    )
    epi_before = node.EPI
    raw_kind: Any = node.epi_kind
    if hasattr(node, "G") and hasattr(node, "n"):
        raw_kind = get_attr(
            node.G.nodes[node.n],
            ALIAS_EPI_KIND,
            "",
            strict=True,
            conv=lambda value: value,
        )
    kind_before = normalize_resonance_epi_kind(raw_kind)

    if neigh:
        neighbor_value_kinds_list: list[tuple[float, str]] = []
        for neighbor in neigh:
            scalar = require_real_scalar_epi(
                _raw_runtime_value(neighbor, ALIAS_EPI, "EPI"),
                operator="Resonance",
                label="neighbor EPI state",
            )
            raw_neighbor_kind: Any = neighbor.epi_kind
            if hasattr(neighbor, "G") and hasattr(neighbor, "n"):
                raw_neighbor_kind = get_attr(
                    neighbor.G.nodes[neighbor.n],
                    ALIAS_EPI_KIND,
                    "",
                    strict=True,
                    conv=lambda value: value,
                )
            neighbor_value_kinds_list.append(
                (scalar, normalize_resonance_epi_kind(raw_neighbor_kind))
            )
        neighbor_value_kinds = tuple(neighbor_value_kinds_list)
        epi_bar = neighbor_epi_unweighted_mean(
            value for value, _kind in neighbor_value_kinds
        )
        unclipped_epi = neighbor_epi_blend_value(epi_before_scalar, epi_bar, diff)
        from ..dynamics.structural_clip import structural_clip

        epi_min, epi_max, clip_mode, steepness = _operator_epi_clip_policy(graph_attrs)
        proposed_epi = float(
            structural_clip(
                unclipped_epi,
                lo=epi_min,
                hi=epi_max,
                mode=clip_mode,
                k=steepness,
                record_stats=False,
            )
        )
    else:
        epi_bar = epi_before_scalar
        proposed_epi = epi_before_scalar
        neighbor_value_kinds = ()

    proposed_theta = theta_before
    neighbor_phase_mean: float | None = None
    if compatible_neighbor_phases:
        neighbor_phase_mean, phase_mean_defined = resonance_neighbor_circular_mean(
            compatible_neighbor_phases
        )
        if phase_mean_defined and neighbor_phase_mean is not None:
            proposed_theta = (
                theta_before
                + phase_coupling * angle_diff(neighbor_phase_mean, theta_before)
            ) % (2.0 * math.pi)
            if not math.isfinite(proposed_theta):
                raise TNFRValueError(
                    "Resonance phase proposal must remain finite",
                    context={
                        "operator": "Resonance",
                        "failed_condition": "finite_phase_proposal",
                    },
                )

    proposed_kind = resonance_proposed_epi_kind(
        kind_before,
        neighbor_value_kinds,
        proposed_epi,
        fallback_kind=Glyph.RA.value,
    )
    identity_failures = resonance_identity_failures(
        epi_before_scalar, proposed_epi, kind_before, proposed_kind
    )
    if identity_failures:
        raise TNFRValueError(
            "Resonance identity gate rejected the proposed propagation: "
            + ", ".join(identity_failures),
            context={
                "operator": "Resonance",
                "epi_before": epi_before_scalar,
                "epi_proposed": proposed_epi,
                "epi_kind_before": kind_before,
                "epi_kind_proposed": proposed_kind,
                "failed_conditions": identity_failures,
            },
        )

    amplification_active = bool(
        neigh and abs(epi_bar) > RA_RUNTIME_AMPLIFICATION_TRIGGER
    )
    vf_before, proposed_vf = resonance_capacity_proposal(
        raw_vf,
        vf_boost,
        active=amplification_active,
        rails=resolve_capacity_rails(node.graph),
    )

    # Track network C(t) before RA if enabled (optional telemetry).  This starts
    # only after the hard identity gate, so rejected inputs leave no RA metadata.
    track_coherence = bool(node.graph.get("TRACK_NETWORK_COHERENCE", False))
    c_before = None
    if track_coherence and hasattr(node, "G"):
        from ..metrics.common import compute_coherence

        c_before = float(compute_coherence(node.G))
        node.graph.setdefault("_ra_c_tracking", [])

    # Commit the already validated proposal.  The setter remains the canonical
    # storage boundary, while clipping is not repeated after the gate.
    if neigh:
        _set_epi_with_boundary_check(node, proposed_epi, apply_clip=False)
    node.epi_kind = proposed_kind

    # Configured capacity amplification is conditional on the compatible-
    # neighbor EPI trigger; its coefficient is not derived by the nodal law.
    if amplification_active:
        node.vf = proposed_vf

    # CANONICAL EFFECT 2: align only with the U3-admissible propagation subset.
    if neigh:
        node.theta = proposed_theta

    # Collect propagation metrics if enabled (optional telemetry)
    collect_metrics = bool(node.graph.get("COLLECT_RA_METRICS", False))
    if collect_metrics:
        metrics = resonance_event_metrics(
            node=getattr(node, "n", None),
            compatible_neighbor_count=len(neigh),
            neighbor_epi_mean=epi_bar,
            neighbor_phase_mean=neighbor_phase_mean,
            epi_before=epi_before,
            epi_after=float(node.EPI),
            vf_before=vf_before,
            vf_after=node.vf,
            phase_before=theta_before,
            phase_after=getattr(node, "theta", None),
        )
        node.graph.setdefault("ra_metrics", []).append(metrics)

    # Record the signed network C(t) change if optional telemetry is enabled
    if track_coherence and c_before is not None and hasattr(node, "G"):
        from ..metrics.common import compute_coherence

        c_after = float(compute_coherence(node.G))
        node.graph["_ra_c_tracking"].append(
            {
                "node": getattr(node, "n", None),
                "c_before": c_before,
                "c_after": c_after,
                "c_delta": c_after - c_before,
            }
        )


def _op_SHA(node: NodeProtocol, gf: GlyphFactors) -> None:  # SHA — Silence
    """Reduce νf while preserving EPI, ΔNFR, and phase.

    Silence scales νf (structural frequency) while leaving EPI, ΔNFR, and
    phase unchanged at the event. Subsequent numerical evolution uses the
    attenuated capacity under the nodal equation ∂EPI/∂t = νf · ΔNFR(t).
    A single SHA event does not guarantee zero capacity or future stationarity:
    zero nodal flow requires νf · ΔNFR = 0 at the time of that flow.

    Parameters
    ----------
    node : NodeProtocol
        Node whose νf is being attenuated.
    gf : GlyphFactors
        Provides ``SHA_vf_factor`` to scale νf. The canonical default
        ``SHA_VF_FACTOR = 1 - 1/(4π)`` is represented as ``0.9204225284540524``.

    Examples
    --------
    >>> class MockNode:
    ...     def __init__(self, vf):
    ...         self.vf = vf
    >>> node = MockNode(1.0)
    >>> _op_SHA(node, {"SHA_vf_factor": 0.5})
    >>> node.vf
    0.5
    """
    factor = get_factor(gf, "SHA_vf_factor", SHA_VF_FACTOR)  # canonical ν_f↓ gain
    # SHA scales capacity; EPI, pressure and phase are unchanged at the event.
    # Later nodal flow still depends on the product of capacity and pressure.
    from .al_sha_stage_proposals import silence_capacity_proposal

    _, proposal = silence_capacity_proposal(
        _raw_runtime_value(node, ALIAS_VF, "vf"),
        factor,
        # A graphless protocol object takes the declared default rails.
        rails=resolve_capacity_rails(getattr(node, "graph", {})),
    )
    node.vf = proposal


factor_val = VAL_SCALE_FACTOR  # canonical Expansion ν_f↑ gain
factor_nul = NUL_SCALE_FACTOR  # canonical Contraction ν_f↓ gain
_SCALE_FACTORS = {Glyph.VAL: factor_val, Glyph.NUL: factor_nul}


def _operator_epi_clip_policy(
    graph_attrs: Mapping[str, Any],
) -> tuple[float, float, Literal["hard", "soft"], float]:
    """Resolve the existing operator assignment boundary without projecting.

    This adapter preserves the operator runtime's hard-mode fallback and its
    default soft steepness. The graph's ``CLIP_SOFT_K`` is not consumed here.
    The stricter configurable integrator clipping policy is a separate
    contract; detached operator observations must use this actual adapter.
    """
    from .._exact_time import finite_represented_real
    from ..config.defaults_core import CORE_DEFAULTS

    try:
        epi_min, _ = finite_represented_real(
            graph_attrs.get("EPI_MIN", DEFAULTS.get("EPI_MIN", -1.0)), "EPI_MIN"
        )
        epi_max, _ = finite_represented_real(
            graph_attrs.get("EPI_MAX", DEFAULTS.get("EPI_MAX", 1.0)), "EPI_MAX"
        )
    except (TypeError, ValueError, OverflowError) as exc:
        raise TNFRValueError(f"Invalid operator EPI boundary policy: {exc}") from exc
    if epi_min > epi_max:
        raise TNFRValueError(
            "EPI_MIN must be less than or equal to EPI_MAX",
            context={"EPI_MIN": epi_min, "EPI_MAX": epi_max},
        )

    mode = str(graph_attrs.get("CLIP_MODE", "hard"))
    return (
        epi_min,
        epi_max,
        "soft" if mode == "soft" else "hard",
        CORE_DEFAULTS["CLIP_SOFT_K"],
    )


def _validated_epi_assignment_value(
    node: object, new_epi: float, *, apply_clip: bool = True
) -> float:
    """Return a finite, structurally bounded EPI proposal without committing it."""

    from ..dynamics.structural_clip import structural_clip

    new_epi_float = _finite_operator_scalar(new_epi, "EPI proposal")
    if not apply_clip:
        return new_epi_float

    epi_min, epi_max, mode, steepness = _operator_epi_clip_policy(
        getattr(node, "graph", {})
    )
    clipped_epi = structural_clip(
        new_epi_float,
        lo=epi_min,
        hi=epi_max,
        mode=mode,
        k=steepness,
        record_stats=False,
    )
    return _finite_operator_scalar(clipped_epi, "clipped EPI proposal")


def _set_epi_with_boundary_check(
    node: NodeProtocol, new_epi: float, *, apply_clip: bool = True
) -> None:
    """Assign finite signed EPI using the configured clipping policy.

    This helper applies the graph's declared EPI_MIN/EPI_MAX bounds when
    clipping is requested. Those bounds are a numerical policy, not the
    foundational domain of signed real EPI.

    Parameters
    ----------
    node : NodeProtocol
        Node whose EPI is being updated
    new_epi : float
        New EPI value to assign
    apply_clip : bool, default True
        If True, applies structural_clip to enforce boundaries.
        If False, assigns value directly (use only when boundaries
        are known to be satisfied, e.g., from edge-aware pre-computation).

    Notes
    -----
    EPI_MIN, EPI_MAX and CLIP_MODE define the selected assignment policy.
    Applying that policy does not by itself establish coherence or stability.

    Examples
    --------
    >>> class MockNode:
    ...     def __init__(self, epi):
    ...         self.EPI = epi
    ...         self.graph = {"EPI_MAX": 1.0, "EPI_MIN": -1.0}
    >>> node = MockNode(0.5)
    >>> _set_epi_with_boundary_check(node, 1.2)  # Will be clipped to 1.0
    >>> float(node.EPI)
    1.0
    """
    proposal = _validated_epi_assignment_value(node, new_epi, apply_clip=apply_clip)
    node.EPI = proposal


def _make_scale_op(glyph: Glyph) -> GlyphOperation:
    def _op(node: NodeProtocol, gf: GlyphFactors) -> None:
        from ._argument_validation import strict_bool

        key = "VAL_scale" if glyph is Glyph.VAL else "NUL_scale"
        default = _SCALE_FACTORS[glyph]
        factor = get_factor(gf, key, default)
        edge_aware_enabled = strict_bool(
            node.graph.get("EDGE_AWARE_ENABLED", DEFAULTS["EDGE_AWARE_ENABLED"]),
            operator=glyph.value,
            label="EDGE_AWARE_ENABLED",
        )
        proposal = propose_scale_operator(
            glyph=glyph,
            factor=factor,
            vf_before=_raw_runtime_value(node, ALIAS_VF, "vf"),
            dnfr_before=(
                _raw_runtime_value(node, ALIAS_DNFR, "dnfr")
                if glyph is Glyph.NUL
                else None
            ),
            configured_densification_factor=(
                gf.get("NUL_densification_factor")
                if glyph is Glyph.NUL and "NUL_densification_factor" in gf
                else None
            ),
            edge_aware_enabled=edge_aware_enabled,
            epi_before=node.EPI if edge_aware_enabled else None,
            epi_min=node.graph.get("EPI_MIN", DEFAULTS.get("EPI_MIN", -1.0)),
            epi_max=node.graph.get("EPI_MAX", DEFAULTS.get("EPI_MAX", 1.0)),
            epsilon=node.graph.get(
                "EDGE_AWARE_EPSILON", DEFAULTS["EDGE_AWARE_EPSILON"]
            ),
            clip_mode=node.graph.get("CLIP_MODE", "hard"),
            clip_soft_k=node.graph.get("CLIP_SOFT_K", DEFAULTS["CLIP_SOFT_K"]),
            capacity_rails=resolve_capacity_rails(node.graph),
        )

        from ._argument_validation import require_list_sink

        if glyph is Glyph.NUL:
            require_list_sink(node.graph, "nul_densification_log", operator="NUL")
        if proposal.edge_aware_adapted:
            require_list_sink(
                node.graph, "edge_aware_interventions", operator=glyph.value
            )

        # Validate consumed telemetry sinks as well as the numeric proposal
        # before the first structural write. Custom setters remain external.
        node.vf = proposal.vf_after
        if glyph is Glyph.NUL:
            assert proposal.dnfr_before is not None
            assert proposal.dnfr_after is not None
            assert proposal.densification_factor is not None
            node.dnfr = proposal.dnfr_after
            node.graph.setdefault("nul_densification_log", []).append(
                nul_densification_event(proposal, getattr(node, "n", None))
            )
        if proposal.write_epi:
            assert proposal.epi_after is not None
            _set_epi_with_boundary_check(node, proposal.epi_after, apply_clip=False)
            if proposal.edge_aware_adapted:
                assert proposal.epi_before is not None
                assert proposal.effective_epi_scale is not None
                node.graph.setdefault("edge_aware_interventions", []).append(
                    edge_aware_intervention_event(proposal, getattr(node, "n", None))
                )

    _op.__doc__ = """{} glyph proposes a target-local capacity scale.

        VAL increases νf and scales signed EPI away from zero; NUL decreases νf,
        scales EPI toward zero, and densifies |ΔNFR|. EPI is changed only when
        EDGE_AWARE_ENABLED is true. Boundary projection then keeps it within the
        configured structural interval.

        When EDGE_AWARE_ENABLED is True (default), the effective scale is computed as:
        - VAL: scale_eff = min(VAL_scale, sign-specific bound / |EPI_current|)
        - NUL: scale_eff = NUL_scale

        This implements TNFR principle: "resonance to the edge" without breaking
        the structural envelope. Telemetry records adaptation events.

        Parameters
        ----------
        node : NodeProtocol
            Node whose νf and EPI are updated.
        gf : GlyphFactors
            Provides the respective scale factor (``VAL_scale`` or
            ``NUL_scale``).

        Examples
        --------
        >>> class MockNode:
        ...     def __init__(self, vf, epi):
        ...         self.vf = vf
        ...         self.EPI = epi
        ...         self.graph = {{"EDGE_AWARE_ENABLED": True, "EPI_MAX": 1.0}}
        >>> node = MockNode(1.0, 0.96)
        >>> op = _make_scale_op(Glyph.VAL)
        >>> op(node, {{"VAL_scale": 1.05}})
        >>> node.vf  # νf scaled normally
        1.05
        >>> node.EPI <= 1.0  # EPI kept within bounds
        True
        """.format(glyph.name)
    return _op


def _op_THOL(node: NodeProtocol, gf: GlyphFactors) -> None:  # THOL — Self-organization
    """Apply the signed acceleration pressure channel without creating children.

    The glyph keeps EPI, νf, and phase fixed while reorganizing ΔNFR by the
    signed second derivative of EPI. Positive and negative acceleration therefore
    move structural pressure in their respective directions.
    Graph-backed nodes reconstruct acceleration from the shared active-history
    reader. Graphless protocol nodes retain their supplied ``d2EPI`` value.

    Parameters
    ----------
    node : NodeProtocol
        Node contributing ``d2EPI`` to ΔNFR.
    gf : GlyphFactors
        Source of the ``THOL_accel`` multiplier.

    Examples
    --------
    >>> class MockNode:
    ...     def __init__(self, dnfr, curvature):
    ...         self.dnfr = dnfr
    ...         self.d2EPI = curvature
    >>> node = MockNode(0.1, 0.5)
    >>> _op_THOL(node, {"THOL_accel": 0.2})
    >>> node.dnfr
    0.2
    """
    from ._thol_pressure import (
        commit_graph_thol_pressure,
        prepare_graph_thol_pressure,
        propose_thol_pressure,
    )

    a = get_factor(gf, "THOL_accel", COUPLING_GENTLE)
    NodeNX = get_nodenx()
    if NodeNX is not None and isinstance(node, NodeNX):
        proposal = prepare_graph_thol_pressure(node.G, node.n, a)
        commit_graph_thol_pressure(node, proposal)
    else:
        from .preconditions import OperatorPreconditionError

        # Graphless protocol objects retain their finite scalar coercions.
        dnfr = _finite_operator_scalar(node.dnfr, "THOL DeltaNFR state")
        d2_epi = _finite_operator_scalar(
            getattr(node, "d2EPI", 0.0), "THOL d2EPI state"
        )
        try:
            proposal = propose_thol_pressure(dnfr, d2_epi, a)
        except OperatorPreconditionError as exc:
            raise TNFRValueError(exc.reason) from exc
        node.dnfr = proposal.dnfr_after


def _op_ZHIR(node: NodeProtocol, gf: GlyphFactors) -> None:  # ZHIR — Mutation
    """Apply canonical phase transformation θ → θ' based on structural dynamics.

    ZHIR (Mutation) acts on the phase channel. Its signed branch reads the
    current stored ΔNFR only for rotation direction. Admission separately
    requires active capacity, a live positive EPI-history secant above ξ,
    and grammar context including prior IL and a recent destabilizer (U4b).
    Current νf*ΔNFR is a predicted rate, not that observed history. Native
    selection adds its own diagnostic policy before admission. The shift
    magnitude is a configured constant, not a function of |ΔNFR| or a law
    uniquely derived from the nodal equation.

    **Canonical Behavior**:
    - Direction: Based on ΔNFR sign (positive → forward phase, negative → backward)
      with represented zero following its sign bit through ``copysign``.
    - Magnitude: Calibrated constant theta_shift_factor · (π/4); independent of |ΔNFR|
    - Regime detection: Identifies quadrant crossings (π/2 boundaries)
    - RNG-free: Same validated state and configuration produce the same result

    The primitive preserves EPI and epi_kind while changing phase. This local
    contract does not establish maintenance or formation of a coherent pattern.

    Parameters
    ----------
    node : NodeProtocol
        Node whose phase is transformed based on its structural state.
    gf : GlyphFactors
        Supplies ``ZHIR_theta_shift_factor`` (default: 1/π) controlling
        transformation magnitude. Can override with explicit
        ``ZHIR_theta_shift`` for fixed rotation.

    Examples
    --------
    >>> import math
    >>> class MockNode:
    ...     def __init__(self, theta, dnfr):
    ...         self.theta = theta
    ...         self.dnfr = dnfr
    ...         self.graph = {}
    >>> # Positive ΔNFR → forward phase shift
    >>> node = MockNode(0.0, 0.5)
    >>> _op_ZHIR(node, {"ZHIR_theta_shift_factor": 0.3})
    >>> 0.2 < node.theta < 0.3  # ~π/4 * 0.3 ≈ 0.24
    True
    >>> # Negative ΔNFR → backward phase shift
    >>> node2 = MockNode(math.pi, -0.5)
    >>> _op_ZHIR(node2, {"ZHIR_theta_shift_factor": 0.3})
    >>> 2.9 < node2.theta < 3.0  # π - 0.24 ≈ 2.90
    True
    >>> # Fixed shift overrides dynamic behavior
    >>> node3 = MockNode(0.0, 0.5)
    >>> _op_ZHIR(node3, {"ZHIR_theta_shift": math.pi / 2})
    >>> round(node3.theta, 2)
    1.57
    """
    # Resolve only the active branch before building the pure phase proposal.
    raw_phase = _raw_runtime_value(node, ALIAS_THETA, "theta")
    if "ZHIR_theta_shift" in gf:
        proposal = propose_mutation_stage(
            raw_phase,
            fixed_shift=get_factor(gf, "ZHIR_theta_shift", math.pi / 2),
        )
    else:
        proposal = propose_mutation_stage(
            raw_phase,
            _raw_runtime_value(node, ALIAS_DNFR, "dnfr"),
            theta_shift_factor=get_factor(gf, "ZHIR_theta_shift_factor", INV_PI),
        )

    node.theta = proposal.theta_after
    storage = node._glyph_storage()
    for key, value in proposal.telemetry_items:
        storage[key] = value


def _op_NAV(node: NodeProtocol, gf: GlyphFactors) -> None:  # NAV — Transition
    """Rebalance ΔNFR towards νf while permitting jitter.

    Transition pulls ΔNFR towards a νf-aligned target, optionally adding jitter
    to explore nearby states. EPI and phase remain untouched; νf may be used as
    a reference but is not directly changed.

    Parameters
    ----------
    node : NodeProtocol
        Node whose ΔNFR is redirected.
    gf : GlyphFactors
        Supplies ``NAV_eta`` and ``NAV_jitter`` tuning parameters.

    Examples
    --------
    >>> class MockNode:
    ...     def __init__(self, dnfr, vf):
    ...         self.dnfr = dnfr
    ...         self.vf = vf
    ...         self.graph = {"NAV_RANDOM": False}
    >>> node = MockNode(-0.6, 0.4)
    >>> _op_NAV(node, {"NAV_eta": 0.5, "NAV_jitter": 0.0})
    >>> round(node.dnfr, 2)
    -0.5
    """
    from ._argument_validation import finite_real
    from .factor_contracts import _resolve_transition_flags
    from .preconditions import OperatorPreconditionError

    strict, random_mode = _resolve_transition_flags(node.graph)
    try:
        dnfr = finite_real(
            _raw_runtime_value(node, ALIAS_DNFR, "dnfr"),
            operator="Transition",
            label="DeltaNFR state",
        )
        vf = finite_real(
            _raw_runtime_value(node, ALIAS_VF, "vf"),
            operator="Transition",
            label="nu_f state",
            lower=0.0,
        )
    except OperatorPreconditionError as exc:
        # The raw handler exposes value errors. Request boundaries that own
        # precondition policy keep their own error before reaching this code.
        raise TNFRValueError(str(exc), context={"operator": "NAV"}) from exc
    if strict:
        base = vf
    else:
        eta = get_factor(gf, "NAV_eta", 0.5)
        sign = 1.0 if dnfr >= 0 else -1.0
        target = sign * vf
        base = _finite_operator_scalar(
            (1.0 - eta) * dnfr + eta * target,
            "NAV deterministic proposal",
        )
    base = _finite_operator_scalar(base, "NAV deterministic proposal")
    j = get_factor(gf, "NAV_jitter", COUPLING_FINE)
    if random_mode:
        with _rollback_jitter_progress_on_error(node):
            jitter = _finite_operator_scalar(
                random_jitter(node, j), "NAV jitter sample"
            )
            proposal = _finite_operator_scalar(base + jitter, "NAV DeltaNFR proposal")
            if proposal == dnfr:
                raise TNFRValueError(
                    "NAV must change DeltaNFR",
                    context={"DeltaNFR_before": dnfr, "DeltaNFR_after": proposal},
                )
            node.dnfr = proposal
    else:
        jitter = j * (1 if base >= 0 else -1)
        proposal = _finite_operator_scalar(base + jitter, "NAV DeltaNFR proposal")
        if proposal == dnfr:
            raise TNFRValueError(
                "NAV must change DeltaNFR",
                context={"DeltaNFR_before": dnfr, "DeltaNFR_after": proposal},
            )
        node.dnfr = proposal


def _op_REMESH(
    node: NodeProtocol, gf: GlyphFactors | None = None
) -> None:  # REMESH — advisory
    """Record an advisory requesting network-scale remeshing.

    REMESH does not change node-level EPI, νf, ΔNFR, or phase. Instead it
    annotates the glyph history so orchestrators can trigger global remesh
    procedures once the stability conditions are met.

    Parameters
    ----------
    node : NodeProtocol
        Node whose history records the advisory.
    gf : GlyphFactors, optional
        Unused but accepted for API symmetry.

    Examples
    --------
    >>> class MockNode:
    ...     def __init__(self):
    ...         self.graph = {}
    >>> node = MockNode()
    >>> _op_REMESH(node)
    >>> "_remesh_warn_step" in node.graph
    True
    """
    from ._recursivity_stage_kernel import (
        commit_recursivity_advisory,
        propose_recursivity_advisory,
    )

    proposal = propose_recursivity_advisory(node)
    commit_recursivity_advisory(node, proposal)
    return


# -------------------------
# Dispatcher
# -------------------------

GLYPH_OPERATIONS: dict[Glyph, GlyphOperation] = {
    Glyph.AL: _op_AL,
    Glyph.EN: _op_EN,
    Glyph.IL: _op_IL,
    Glyph.OZ: _op_OZ,
    Glyph.UM: _op_UM,
    Glyph.RA: _op_RA,
    Glyph.SHA: _op_SHA,
    Glyph.VAL: _make_scale_op(Glyph.VAL),
    Glyph.NUL: _make_scale_op(Glyph.NUL),
    Glyph.THOL: _op_THOL,
    Glyph.ZHIR: _op_ZHIR,
    Glyph.NAV: _op_NAV,
    Glyph.REMESH: _op_REMESH,
}
_NATIVE_SOURCE_GLYPH_BINDINGS = tuple(GLYPH_OPERATIONS.items())


def _resolve_glyph_operation(glyph: Glyph | str) -> tuple[Glyph, GlyphOperation]:
    """Resolve executable/display names or a glyph before touching state."""
    from .grammar_types import function_name_to_glyph, glyph_function_name

    g = function_name_to_glyph(glyph_function_name(glyph))
    if g is None:
        raise TNFRValueError(f"unknown glyph: {glyph}", context={"glyph": glyph})
    op = GLYPH_OPERATIONS.get(g)
    if op is None:
        raise TNFRValueError(
            f"glyph has no registered operator: {g}", context={"glyph": g}
        )
    return g, op


def _validated_execution_window(subject: Any, window: object) -> int:
    """Validate the trace bound before an operator can change the node."""
    from ..validation.window import validate_window

    if window is None:
        window = get_param(subject, "GLYPH_HYSTERESIS_WINDOW")
    return validate_window(window)


def _validate_u3_graph_application(G: TNFRGraph, node: NodeId, glyph: Glyph) -> None:
    """Reject an inadmissible concrete UM/RA request before NodeNX caching."""
    if glyph not in (Glyph.UM, Glyph.RA):
        return
    from .grammar_types import glyph_function_name
    from .preconditions import OperatorPreconditionError, validate_phase_gate_u3

    operator = glyph_function_name(glyph)
    try:
        validate_phase_gate_u3(G, node, operator)
    except OperatorPreconditionError as exc:
        raise TNFRValueError(
            str(exc),
            context={
                "operator": operator,
                "failed_condition": "u3_phase_compatibility",
            },
        ) from exc


def _apply_glyph_obj_impl(
    node: NodeProtocol,
    glyph: Glyph | str,
    *,
    window: int | None = None,
    _admitted_window: int | None = None,
    _prepared_operator_state: Any = None,
) -> None:
    """Apply a canonical name or glyph to a :class:`NodeProtocol` object.

    Argument and history validation precede the structural operation. This
    low-level primitive does not make arbitrary operator failures transactional.
    """
    from .grammar_debt import require_grammar_state

    g, op = _resolve_glyph_operation(glyph)
    window = (
        _admitted_window
        if _admitted_window is not None
        else _validated_execution_window(node, window)
    )
    validate_graph_seed(node)
    require_grammar_state(node._glyph_storage())
    # Resolve the current operator's complete factor domain before any channel,
    # history, metric, or cache can be changed.
    gf = get_glyph_factors(node, g)
    if g is Glyph.ZHIR:
        from ._mutation_gate import validate_mutation_runtime_gate

        validate_mutation_runtime_gate(node._glyph_storage(), node.graph)
    if _prepared_operator_state is None and g is Glyph.EN:
        NodeNX = get_nodenx()
        if NodeNX is not None and isinstance(node, NodeNX):
            from ._reception_kernel import capture_reception_read_snapshot

            _prepared_operator_state = capture_reception_read_snapshot(
                node.G,
                node.n,
                track_sources=False,
            )
    if _prepared_operator_state is None:
        op(node, gf)
    elif g is Glyph.THOL:
        from ._thol_pressure import TholPressureProposal, commit_graph_thol_pressure

        if type(_prepared_operator_state) is not TholPressureProposal:
            raise TypeError("prepared THOL pressure state has an invalid type")
        commit_graph_thol_pressure(node, _prepared_operator_state)
    else:
        from ._reception_kernel import (
            ReceptionReadSnapshot,
            apply_reception_read_snapshot,
        )

        if (
            g is not Glyph.EN
            or type(_prepared_operator_state) is not ReceptionReadSnapshot
        ):
            raise TypeError("prepared operator state is valid only for Reception")
        apply_reception_read_snapshot(
            node,
            get_factor(gf, "EN_mix", EN_MIX_FACTOR),
            _prepared_operator_state,
        )
    storage = node._glyph_storage()
    glyph_history.push_glyph(storage, g.value, window)
    # Structural identity and operator provenance are independent channels.
    # The ordered history is authoritative; source_glyph is the serialized
    # single-value fallback and must never overwrite epi_kind.
    set_attr_str(storage, ALIAS_SOURCE_GLYPH, g.value)
    if _prepared_operator_state is not None and g is Glyph.EN:
        sources = _prepared_operator_state.reception_sources
        if sources is not None:
            storage["_reception_sources"] = list(sources)


def apply_glyph_obj(
    node: NodeProtocol,
    glyph: Glyph | str,
    *,
    window: int | None = None,
) -> None:
    """Apply a canonical glyph directly to a protocol node."""

    _apply_glyph_obj_impl(node, glyph, window=window)


def _apply_glyph_impl(
    G: TNFRGraph,
    n: NodeId,
    glyph: Glyph | str,
    *,
    window: int | None = None,
    _prepared_operator_state: Any = None,
) -> None:
    """Adapter to operate on ``networkx`` graphs."""
    from ..validation.input_validation import (
        ValidationError,
        validate_node_id,
        validate_tnfr_graph,
    )

    # Validate graph and node parameters
    try:
        validate_tnfr_graph(G)
        validate_node_id(n)
    except ValidationError as e:
        raise TNFRValueError(
            f"Invalid parameters for apply_glyph: {e}", context={"error": str(e)}
        ) from e

    # Reject invalid requests before constructing/caching a NodeNX wrapper.
    glyph, _ = _resolve_glyph_operation(glyph)
    window = _validated_execution_window(G, window)
    validate_graph_seed(G)
    from .grammar_debt import require_grammar_state

    require_grammar_state(G.nodes[n])
    # Validate the operator's numerical contract before NodeNX construction,
    # because the adapter is cached in graph metadata.
    factors = resolve_runtime_operator_factors(
        G.graph.get("GLYPH_FACTORS"), glyph, G.graph
    )
    _validate_u3_graph_application(G, n, glyph)
    source_nodes = None
    if glyph is Glyph.EN and _prepared_operator_state is not None:
        from ._reception_kernel import ReceptionReadSnapshot

        if type(_prepared_operator_state) is not ReceptionReadSnapshot:
            raise TypeError("Reception requires a canonical pre-state snapshot")
        source_nodes = _prepared_operator_state.source_nodes
    validate_affine_epi_graph_input(G, n, glyph, source_nodes=source_nodes)
    if glyph in (Glyph.IL, Glyph.OZ, Glyph.NAV):
        from ._argument_validation import finite_node_real

        finite_node_real(
            G.nodes[n],
            ALIAS_DNFR,
            0.0,
            operator={
                Glyph.IL: "Coherence",
                Glyph.OZ: "Dissonance",
                Glyph.NAV: "Transition",
            }[glyph],
            label="DeltaNFR state",
        )
    if glyph is Glyph.NAV:
        from ._argument_validation import finite_node_real

        finite_node_real(
            G.nodes[n],
            ALIAS_VF,
            0.0,
            operator="Transition",
            label="nu_f state",
            lower=0.0,
        )
    if glyph is Glyph.EN and _prepared_operator_state is None:
        from ._reception_kernel import capture_reception_read_snapshot

        _prepared_operator_state = capture_reception_read_snapshot(
            G,
            n,
            track_sources=False,
        )
    elif glyph is Glyph.THOL:
        from ._thol_pressure import prepare_graph_thol_pressure

        if _prepared_operator_state is not None:
            raise TypeError("THOL pressure must be prepared from the current graph")
        # Validate history and arithmetic before adapter caching or channel writes.
        _prepared_operator_state = prepare_graph_thol_pressure(
            G, n, factors["THOL_accel"]
        )
    elif _prepared_operator_state is not None and glyph is not Glyph.EN:
        raise TypeError("prepared operator state is valid only for Reception")
    if _prepared_operator_state is not None and glyph is Glyph.EN:
        from ._reception_kernel import reception_read_snapshot_matches_graph

        if not reception_read_snapshot_matches_graph(
            G,
            _prepared_operator_state,
        ):
            raise RuntimeError("prepared Reception state is stale")
    if glyph is Glyph.ZHIR:
        from ._mutation_gate import validate_mutation_runtime_gate

        # Validate before NodeNX construction so a rejected mutation leaves no
        # adapter cache or other graph metadata behind.
        validate_mutation_runtime_gate(G.nodes[n], G.graph)
        _mutation_scalar(
            get_attr(
                G.nodes[n], ALIAS_THETA, 0.0, strict=True, conv=lambda value: value
            ),
            "ZHIR phase state",
        )
    NodeNX = get_nodenx()
    if NodeNX is None:
        raise ImportError("NodeNX is unavailable")
    node = NodeNX(G, n)
    _apply_glyph_obj_impl(
        node,
        glyph,
        _admitted_window=window,
        _prepared_operator_state=_prepared_operator_state,
    )


def apply_glyph(
    G: TNFRGraph,
    n: NodeId,
    glyph: Glyph | str,
    *,
    window: int | None = None,
) -> None:
    """Adapter to operate on ``networkx`` graphs."""

    _apply_glyph_impl(G, n, glyph, window=window)


_NATIVE_SOURCE_DISPATCH_BINDINGS = tuple(
    (name, globals()[name])
    for name in (
        "apply_glyph",
        "_apply_glyph_impl",
        "_apply_glyph_obj_impl",
        "_resolve_glyph_operation",
    )
)


def _apply_prepared_reception_glyph(
    G: TNFRGraph,
    n: NodeId,
    glyph: Glyph | str,
    *,
    window: int | None,
    prepared_state: Any,
) -> None:
    """Apply one internally prepared EN read through the normal dispatcher."""

    from ._reception_kernel import ReceptionReadSnapshot

    if type(prepared_state) is not ReceptionReadSnapshot:
        raise TypeError("prepared Reception state has an invalid type")
    if (
        not prepared_state._proof_fields_are_intact()
        or prepared_state._read_graph_owner is not G
        or object.__getattribute__(prepared_state, "_graph_identity") != id(G)
    ):
        raise ValueError("prepared Reception state belongs to another graph")
    _apply_glyph_impl(
        G,
        n,
        glyph,
        window=window,
        _prepared_operator_state=prepared_state,
    )
