"""Public network construction, declared evolution and scoped TNFR observations.

``Network`` wraps supplied state. Its native relational methods assess organized
objects and evolve their joint form/phase law; operator studies execute requested
words under separate live-state and grammar contracts. Reports retain their
model, observation and numerical scope.

The executable introduction is ``examples/01_foundations/01_hello_world.py``.
``docs/CLI_AND_SDK.md`` routes construction, execution and observation workflows;
``docs/API_CONTRACTS.md`` owns admission and mutation boundaries.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..dynamics.relational import (
        RelationalConsensusTangent,
        RelationalExchangeField,
        RelationalExchangeModel,
        RelationalExchangeStep,
        RelationalUniformTangent,
    )
    from ..metrics.observations import StructuralObservation
    from ..physics.form_geometry import RegionalFormObservation
    from ..physics.relational_capture import (
        RelationalCaptureCertificate,
        RelationalConsensusCaptureCertificate,
        RelationalConsensusFormationObstruction,
        RelationalCycleCaptureCertificate,
        RelationalDetachmentObservation,
        RelationalLocalCaptureCertificate,
        RelationalSectorCaptureCertificate,
        RelationalSectorGeometry,
    )
    from ..physics.relational_observations import (
        RelationalAttachmentObservation,
        RelationalPatternObservation,
        RelationalRelocationObservation,
        RelationalResetObservation,
    )
    from ..physics.relational_sine_scale import SinePairEmissionAssessment
    from ..physics.relational_transit import RelationalTransitCertificate
    from ..physics.source_relative_form import SourceRelativeFormObservation


import networkx as nx

from .._exact_time import RealInput, finite_represented_real
from ..constants import DEFAULTS
from ..constants.aliases import ALIAS_DEPI, ALIAS_DNFR, ALIAS_EPI, ALIAS_THETA, ALIAS_VF
from ..constants.canonical import HIGH_COHERENCE_THRESHOLD as COHERENCE_STRONG
from ..constants.canonical import ZHIR_THRESHOLD_XI_CANONICAL
from ..errors import TNFRValueError
from ..mathematics._neighbor_differences import mean_neighbor_difference
from ..mathematics.unified_numerical import np
from ..metrics._history import stored_sequence, stored_value
from ..metrics.coherence import compute_coherence
from ..metrics.common import (
    finite_mean,
    finite_mean_absolute,
    is_structural_equilibrium,
    structural_coherence,
    validate_structural_coherence,
)
from ..metrics.sense_index import compute_Si
from ..operators.nodal_equation import (
    StructuralAccelerationObservation,
    observe_structural_acceleration,
)
from ..physics.mutation_trigger import (
    MutationTriggerCertificate,
    MutationTriggerInputError,
    certify_mutation_trigger,
)

# TNFR core imports
from ..structural import create_nfr
from ..types import BEPIProtocol, require_finite_real_scalar_epi
from ..utils.io import _reject_duplicate_json_keys
from ._state import copy_graph_state, observed_mean_phase, stored_phase
from ._topology import grid_edges, nonnegative_integer, numpy_seed
from ._topology import probability as validate_probability
from ._topology import ring_edges, small_world_edges

# Canonical telemetry marks (AGENTS.md §7) -- heuristic cuts, not fitted:
#   C(t) > COHERENCE_STRONG (π/(π+1) ~0.7585, selected telemetry cut)
#   Si   > SENSE_INDEX_EXCELLENT (~0.8)               -> excellent sense index
SENSE_INDEX_EXCELLENT = 0.8

# Canonical graph-node equilibrium tolerance (EPS_DNFR_STABLE ~ 1e-3): the same
# cut the engine's stability tracker uses (metrics/coherence). The per-node
# micro-NFR equilibrium (nodal_state) and the region macro-NFR equilibrium
# (Network.nfr) share this single canonical tolerance.
_EPS_DNFR_STABLE_DEFAULT = finite_represented_real(
    DEFAULTS["EPS_DNFR_STABLE"], "EPS_DNFR_STABLE"
)[0]


def _raw_alias_value(data: dict[str, Any], aliases: tuple[str, ...]) -> Any:
    """Read the first present alias without coercing certificate inputs."""

    for key in aliases:
        if key in data:
            return data[key]
    return None


def _certificate_epi_value(value: Any) -> Any:
    """Scalarize canonical BEPI form while preserving invalid scalar inputs."""

    serialized_bepi = isinstance(value, Mapping) and {
        "continuous",
        "discrete",
        "grid",
    }.issubset(value)
    if isinstance(value, BEPIProtocol) or serialized_bepi:
        return require_finite_real_scalar_epi(value)
    return value


def _certify_sdk_mutation_trigger(
    *,
    node: Any | None,
    current_epi: Any,
    nu_f: Any,
    delta_nfr: Any,
    xi: Any,
    epi_time_history: Any = None,
    epi_history: Any = None,
    legacy_epi_history: Any = None,
) -> MutationTriggerCertificate:
    """Build the pure trigger certificate and translate input errors for the SDK."""

    try:
        return certify_mutation_trigger(
            current_epi=_certificate_epi_value(current_epi),
            nu_f=nu_f,
            delta_nfr=delta_nfr,
            xi=xi,
            epi_time_history=epi_time_history,
            epi_history=epi_history,
            legacy_epi_history=legacy_epi_history,
        )
    except MutationTriggerInputError as exc:
        context: dict[str, Any] = {
            "field": exc.field,
            "value": repr(exc.value),
            "reason": exc.reason,
        }
        if node is not None:
            context["node"] = node
        raise TNFRValueError(
            "Invalid nodal Mutation-trigger input.",
            context=context,
            suggestion=(
                "Provide finite real EPI, nu_f, DeltaNFR channels and a "
                "finite nonnegative Mutation threshold."
            ),
        ) from exc


from ..operators.word_execution import (  # noqa: F401
    preflight_network_mutation_sequence as _preflight_sdk_mutation_sequence,
)
from ..operators.word_execution import run_network_sequence as _run_network_sequence

# Private aliases are retained for downstream SDK compatibility; new code should
# import the neutral public functions from tnfr.operators.


def _first_interpolated_crossing(
    samples: list[float], threshold: float
) -> float | None:
    """Estimate the first upward threshold crossing between sampled steps.

    Returning a fractional step prevents two distinct crossings within the
    same sampling interval from being reported as simultaneous. No crossing
    is inferred beyond the observed trajectory.
    """

    if not samples:
        return None
    if samples[0] >= threshold:
        return 0.0
    for index in range(1, len(samples)):
        previous = samples[index - 1]
        current = samples[index]
        if previous < threshold <= current:
            fraction = (threshold - previous) / (current - previous)
            return float(index - 1) + fraction
    return None


try:
    # Availability probe for the self-optimization engine (capability flag
    # only; auto_optimize uses the grammar-aware stabilizer path directly).
    import tnfr.dynamics.self_optimizing_engine  # noqa: F401

    _HAS_OPTIMIZATION = True
except ImportError:
    _HAS_OPTIMIZATION = False

# Structural Field Tetrad (CANONICAL)
try:
    from ..physics.fields import (
        compute_complex_geometric_field_arrays,
        compute_dnfr_flux,
        compute_emergent_fields,
        compute_phase_current,
        compute_phase_curvature,
        compute_phase_gradient,
        compute_structural_potential,
        compute_tensor_invariants,
        compute_unified_telemetry,
        estimate_coherence_length,
    )

    _HAS_FIELDS = True
except ImportError:
    _HAS_FIELDS = False

# Finite structural-balance diagnostics (historically Noether-like)
try:
    from ..physics.conservation import (
        ConservationTracker,
        compute_energy_functional,
        compute_lyapunov_derivative,
        compute_noether_charge,
    )

    _HAS_CONSERVATION = True
except ImportError:
    _HAS_CONSERVATION = False

# Auxiliary ambient symplectic model initialized from extracted graph fields
try:
    from ..physics.symplectic_substrate import (
        background_potential,
        extract_phase_space_point,
        substrate_hamiltonian,
        verify_canonical_structure,
    )

    _HAS_SUBSTRATE = True
except ImportError:
    _HAS_SUBSTRATE = False

# Structural Integrity Monitor
try:
    from ..physics.integrity import MonitorMode, StructuralIntegrityMonitor

    _HAS_INTEGRITY = True
except ImportError:
    _HAS_INTEGRITY = False

# Grammar-aware dynamics
try:
    from ..operators.grammar_dynamics import filter_candidates

    _HAS_GRAMMAR_DYNAMICS = True
except ImportError:
    _HAS_GRAMMAR_DYNAMICS = False


# Deprecated external factorization bridge (no archived-source discovery)
try:
    from ..factorization import factorize as legacy_factorize

    _HAS_FACTORIZATION = True
except Exception:
    _HAS_FACTORIZATION = False


# Static arithmetic primality bridge (optional dependency path)
try:
    from ..primality import analyze as canonical_primality_analyze

    _HAS_PRIMALITY = True
except Exception:
    _HAS_PRIMALITY = False


def _available_readout_scalar(value: Any, name: str) -> float | None:
    """Normalize diagnostic evidence without converting absence to zero."""
    try:
        return finite_represented_real(value, name)[0]
    except (TypeError, ValueError):
        return None


def _diagnostic_verdict(value: Any, name: str) -> bool | None:
    """Preserve unavailable verdicts without applying Python truthiness."""
    if value is None:
        return None
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a boolean or None")
    return bool(value)


@dataclass
class TetradSnapshot:
    """Structural Field Tetrad snapshot — four canonical fields.

    Captures the complete four-field diagnostic read-out
    (Phi_s, |grad_phi|, K_phi, xi_C) at a single point in time. These lossy
    summaries do not reconstruct the complete TNFR graph state.

    Attributes
    ----------
    phi_s : dict[Any, float]
        Structural potential per node.
    grad_phi : dict[Any, float]
        Phase gradient per node.
    k_phi : dict[Any, float]
        Phase curvature per node.
    xi_c : float
        Coherence length (global scalar).
    j_phi : dict[Any, float]
        Phase current per node.
    j_dnfr : dict[Any, float]
        DNFR flux per node.
    """

    phi_s: dict[Any, float] = field(default_factory=dict)
    grad_phi: dict[Any, float] = field(default_factory=dict)
    k_phi: dict[Any, float] = field(default_factory=dict)
    xi_c: float = float("nan")
    j_phi: dict[Any, float] = field(default_factory=dict)
    j_dnfr: dict[Any, float] = field(default_factory=dict)

    def summary(self) -> str:
        """Summarize each available field on its own supplied node support."""
        n = len(set(self.phi_s) | set(self.grad_phi) | set(self.k_phi))
        if n == 0:
            return "Tetrad: empty"

        def field_mean(
            data: Mapping[Hashable, float], *, magnitude: bool = False
        ) -> str:
            if not data:
                return "UNAVAILABLE"
            try:
                reducer = finite_mean_absolute if magnitude else finite_mean
                value = reducer(data.values(), name="tetrad field")
            except (TypeError, ValueError):
                return "UNAVAILABLE"
            return f"{value:.4f}"

        xi = _available_readout_scalar(self.xi_c, "xi_C")
        xi_text = f"{xi:.4f}" if xi is not None and xi > 0.0 else "UNAVAILABLE"
        return (
            f"Phi_s={field_mean(self.phi_s)}, |grad_phi|={field_mean(self.grad_phi)}, "
            f"|K_phi|={field_mean(self.k_phi, magnitude=True)}, xi_C={xi_text} (N={n})"
        )

    def is_safe(self) -> dict[str, bool]:
        """Check the declared diagnostic cuts and finite positive length.

        Returns dict with keys: phi_s_safe, grad_phi_safe, k_phi_safe,
        xi_c_safe, and overall. Unavailable correlation length fails this
        advisory check. Overall safety also requires nonempty matching local
        field support; these booleans do not authorize operator execution.
        """
        from ..constants.canonical import (
            GRAD_PHI_CANONICAL_THRESHOLD,
            K_PHI_CANONICAL_THRESHOLD,
            PHI_S_VON_KOCH_THRESHOLD,
        )

        def field_within(
            data: Mapping[Hashable, float],
            threshold: float,
            *,
            nonnegative: bool = False,
        ) -> bool:
            if not data:
                return False
            values = [
                _available_readout_scalar(value, "tetrad field")
                for value in data.values()
            ]
            return all(
                value is not None
                and (not nonnegative or value >= 0.0)
                and abs(value) < threshold
                for value in values
            )

        phi_s_safe = field_within(self.phi_s, PHI_S_VON_KOCH_THRESHOLD)
        grad_safe = field_within(
            self.grad_phi, GRAD_PHI_CANONICAL_THRESHOLD, nonnegative=True
        )
        k_safe = field_within(self.k_phi, K_PHI_CANONICAL_THRESHOLD)
        xi = _available_readout_scalar(self.xi_c, "xi_C")
        xi_safe = xi is not None and xi > 0.0
        matching_support = bool(self.phi_s) and set(self.phi_s) == set(
            self.grad_phi
        ) == set(self.k_phi)
        return {
            "phi_s_safe": phi_s_safe,
            "grad_phi_safe": grad_safe,
            "k_phi_safe": k_safe,
            "xi_c_safe": xi_safe,
            "overall": matching_support
            and phi_s_safe
            and grad_safe
            and k_safe
            and xi_safe,
        }


@dataclass
class ConservationReport:
    """Finite-trajectory structural conservation diagnostics.

    Captures the historically named tetrad charge candidate, energy candidate,
    observed finite-step energy change, and balance-quality telemetry.
    """

    noether_charge: float = 0.0
    energy: float = 0.0
    lyapunov_stable: bool = True
    lyapunov_derivative: float = 0.0
    conservation_quality: float = 0.0
    sample_available: bool = False

    @property
    def structural_charge(self) -> float:
        """Accurately named view of the historical ``noether_charge`` field."""
        return self.noether_charge

    @property
    def candidate_energy(self) -> float:
        """Structural energy evaluated as a Lyapunov candidate."""
        return self.energy

    @property
    def candidate_energy_nonincreasing(self) -> bool | None:
        """Finite-step energy result, or ``None`` before an interval exists."""
        rate = self.candidate_energy_derivative
        return None if rate is None else rate <= 0.0

    @property
    def candidate_energy_within_numerical_tolerance(self) -> bool | None:
        """Historical Lyapunov classification, including its tolerance."""
        if self.candidate_energy_derivative is None or not isinstance(
            self.lyapunov_stable, (bool, np.bool_)
        ):
            return None
        return bool(self.lyapunov_stable)

    @property
    def candidate_energy_derivative(self) -> float | None:
        """Sampled candidate-energy derivative, unavailable on first capture."""
        if self.sample_available is not True:
            return None
        return _available_readout_scalar(
            self.lyapunov_derivative, "candidate energy rate"
        )

    @property
    def balance_quality(self) -> float | None:
        """Finite-step balance quality, unavailable on first capture."""
        if self.sample_available is not True:
            return None
        quality = _available_readout_scalar(
            self.conservation_quality, "balance quality"
        )
        return quality if quality is not None and 0.0 <= quality <= 1.0 else None

    def summary(self) -> str:
        """One-line scoped balance and candidate-energy summary."""
        charge = _available_readout_scalar(self.noether_charge, "structural charge")
        energy = _available_readout_scalar(self.energy, "candidate energy")
        charge_text = f"{charge:.4f}" if charge is not None else "UNAVAILABLE"
        energy_text = (
            f"{energy:.4f}" if energy is not None and energy >= 0.0 else "UNAVAILABLE"
        )
        prefix = f"Q_candidate={charge_text}, E_candidate={energy_text}"
        if self.sample_available is not True:
            return prefix + ", interval=UNSAMPLED"
        exact_trend = self.candidate_energy_nonincreasing
        if exact_trend is None:
            trend = "UNDEFINED"
        else:
            trend = "NON-INCREASING" if exact_trend else "INCREASING"
        rate, quality = self.candidate_energy_derivative, self.balance_quality
        rate_text = f"{rate:.4f}" if rate is not None else "UNAVAILABLE"
        quality_text = f"{quality:.3f}" if quality is not None else "UNAVAILABLE"
        return (
            prefix
            + f", candidate dE/dt={rate_text} ({trend}), balance_quality={quality_text}"
        )


def _empty_balance_alert_report(diagnostic_scope: str) -> dict[str, Any]:
    """Build one consistent unsampled balance-alert result."""
    return {
        "sample_available": False,
        "alerts_detected": False,
        "alert_count": 0,
        "alert_types": [],
        "nodes_alerted": [],
        "severity": 0.0,
        # Backward-compatible grammar-shaped keys remain deliberately empty.
        "violations_detected": False,
        "violation_count": 0,
        "violation_types": [],
        "nodes_violating": [],
        "diagnostic_scope": diagnostic_scope,
        "grammar_validation_applicable": False,
        "grammar_validated": False,
        "grammar_rules_assessed": (),
    }


@dataclass
class SymplecticReport:
    """Diagnostics for the auxiliary ambient symplectic substrate model.

    Extracted graph fields initialize a point in the ambient phase space
    ``R^(4N)``. The report evaluates that model's harmonic Hamiltonian,
    held-fixed configuration background, Liouville divergence, and canonical
    symplectic structure. It does not derive this model from the nodal flow.
    """

    phase_space_dimension: int = 0
    hamiltonian: float = 0.0
    background_potential: float = 0.0
    liouville_divergence: float = 0.0
    is_valid_manifold: bool = False

    def summary(self) -> str:
        """One-line symplectic substrate summary."""
        valid_str = "VALID" if self.is_valid_manifold else "INVALID"
        return (
            f"dim={self.phase_space_dimension}, "
            f"H_sub={self.hamiltonian:.4f}, "
            f"U={self.background_potential:.4f}, "
            f"div(X_H)={self.liouville_divergence:.2e} ({valid_str})"
        )


@dataclass
class FactorizationReport:
    """SDK report from the optional arithmetic factorization lab.

    Bridges `tnfr.factorization.factorize()` with SDK-level telemetry and
    an optional, explicitly heuristic comparison to a caller-supplied network.
    Candidate and compatibility ``tnfr_certified_factors`` fields retain the
    lab's configured acceptance policy; independently check proper divisibility.
    """

    n: int
    modulus: int
    candidate_factors: list[int] = field(default_factory=list)
    tnfr_certified_factors: list[int] = field(default_factory=list)
    coherence_score: float = 0.0
    arithmetic_delta_nfr: float = 0.0
    arithmetic_epi: float = 0.0
    arithmetic_nu_f: float = 0.0
    certificate_path: str | None = None
    partition_manifest_path: str | None = None
    operator_strategy_plan: dict[str, Any] | None = None
    spectral: dict[str, Any] = field(default_factory=dict)
    telemetry: dict[str, Any] = field(default_factory=dict)
    network_synergy: dict[str, Any] | None = None  # legacy field name

    def summary(self) -> str:
        certified = len(self.tnfr_certified_factors)
        return (
            f"n={self.n}, candidates={len(self.candidate_factors)}, "
            f"certified={certified}, coherence={self.coherence_score:.3f}"
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to plain dict for JSON/reporting pipelines."""
        return {
            "n": int(self.n),
            "modulus": int(self.modulus),
            "candidate_factors": list(self.candidate_factors),
            "tnfr_certified_factors": list(self.tnfr_certified_factors),
            "coherence_score": float(self.coherence_score),
            "arithmetic_delta_nfr": float(self.arithmetic_delta_nfr),
            "arithmetic_epi": float(self.arithmetic_epi),
            "arithmetic_nu_f": float(self.arithmetic_nu_f),
            "certificate_path": self.certificate_path,
            "partition_manifest_path": self.partition_manifest_path,
            "operator_strategy_plan": self.operator_strategy_plan,
            "spectral": self.spectral,
            "telemetry": self.telemetry,
            "network_synergy": self.network_synergy,
        }


@dataclass
class PrimalityReport:
    """SDK report for the optional arithmetic-pressure primality predicate.

    Bridges `tnfr.primality.analyze()` with SDK-level telemetry and
    an optional, explicitly heuristic comparison to a caller-supplied network.
    """

    n: int
    is_prime: bool
    delta_nfr: float
    tolerance: float
    components: dict[str, Any] = field(default_factory=dict)
    triad: dict[str, Any] = field(default_factory=dict)
    network_synergy: dict[str, Any] | None = None  # legacy field name

    def summary(self) -> str:
        status = "prime" if self.is_prime else "not-prime"
        return f"n={self.n}, status={status}, delta_nfr={self.delta_nfr:.6g}"

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to plain dict for JSON/reporting pipelines."""
        return {
            "n": int(self.n),
            "is_prime": bool(self.is_prime),
            "delta_nfr": float(self.delta_nfr),
            "tolerance": float(self.tolerance),
            "components": self.components,
            "triad": self.triad,
            "network_synergy": self.network_synergy,
        }


@dataclass
class NodalStateReport:
    """Node-level nodal dynamics snapshot based on ∂EPI/∂t = νf·ΔNFR.

    ``expected_depi_dt`` is the nodal-equation prediction.  The retained
    ``near_bifurcation`` name is a legacy alias of ``predicted_crossed``; it is
    not an observed Mutation gate.  ``mutation_threshold_satisfied`` mirrors
    only the observed strict threshold gate and does not assess U4b grammar or
    operator execution readiness. ``acceleration_observation`` separately
    identifies three-sample acceleration evidence. The legacy ``d2epi_dt2``
    remains zero when that evidence is unavailable; use
    ``observed_d2epi_dt2`` to distinguish absence from a measured zero.
    Logical report values retain ``None`` as unavailable; malformed truthy
    values are rejected when reporting. Directly supplied local coherence is
    a finite represented read-out in [0, 1], not a signed magnitude.
    """

    node: Any
    epi: float
    nu_f: float
    delta_nfr: float
    coherence: float
    phase: float
    expected_depi_dt: float
    d2epi_dt2: float
    degree: int
    equilibrium: bool | None
    active: bool | None
    near_bifurcation: bool | None
    observed_depi_dt: float | None = None
    predicted_crossed: bool | None = None
    observed_crossed: bool | None = None
    evidence_available: bool | None = False
    evidence_valid: bool | None = False
    source: str | None = None
    time_basis: str | None = None
    physical_time_resolved: bool | None = False
    current_endpoint_matches_state: bool | None = None
    reason: str | None = None
    rate_gap: float | None = None
    mutation_threshold_satisfied: bool | None = False
    acceleration_observation: StructuralAccelerationObservation | None = None

    @property
    def acceleration_available(self) -> bool:
        """Whether three-sample acceleration evidence is available."""
        return (
            self.acceleration_observation is not None
            and self.acceleration_observation.available
        )

    @property
    def observed_d2epi_dt2(self) -> float | None:
        """Observed acceleration, separate from the legacy numeric fallback."""
        return (
            self.acceleration_observation.value
            if self.acceleration_observation is not None
            and self.acceleration_observation.available
            else None
        )

    def __post_init__(self) -> None:
        """Keep the legacy prediction alias coherent for direct construction."""

        prediction = (
            self.near_bifurcation
            if self.predicted_crossed is None
            else self.predicted_crossed
        )
        self.predicted_crossed = _diagnostic_verdict(prediction, "predicted_crossed")
        self.near_bifurcation = self.predicted_crossed

    def _coherence_value(self) -> float:
        """Admit the supplied local read-out, without replacing it by a magnitude."""
        return validate_structural_coherence(self.coherence, name="local coherence")

    def _verdicts(self) -> dict[str, bool | None]:
        """Read mutable report metadata strictly at each reporting boundary."""
        names = (
            "equilibrium",
            "active",
            "near_bifurcation",
            "predicted_crossed",
            "observed_crossed",
            "evidence_available",
            "evidence_valid",
            "physical_time_resolved",
            "current_endpoint_matches_state",
            "mutation_threshold_satisfied",
        )
        verdicts = {
            name: _diagnostic_verdict(getattr(self, name), name) for name in names
        }
        if verdicts["near_bifurcation"] is not verdicts["predicted_crossed"]:
            raise ValueError("near_bifurcation and predicted_crossed must agree")
        return verdicts

    def summary(self) -> str:
        verdicts = self._verdicts()
        state = (
            "activity unavailable"
            if verdicts["active"] is None
            else "active" if verdicts["active"] else "inactive"
        )
        eq = (
            "equilibrium unavailable"
            if verdicts["equilibrium"] is None
            else "equilibrium" if verdicts["equilibrium"] else "driven"
        )
        acceleration = (
            f"{self.observed_d2epi_dt2:.4g}"
            if self.acceleration_available
            else "unavailable"
        )
        return (
            f"node={self.node}, {state}, {eq}, "
            f"∂EPI/∂t={self.expected_depi_dt:.4g}, ∂²EPI/∂t²={acceleration}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "node": self.node,
            "epi": float(self.epi),
            "nu_f": float(self.nu_f),
            "delta_nfr": float(self.delta_nfr),
            "coherence": self._coherence_value(),
            "phase": float(self.phase),
            "expected_depi_dt": float(self.expected_depi_dt),
            "d2epi_dt2": float(self.d2epi_dt2),
            "acceleration_available": self.acceleration_available,
            "observed_d2epi_dt2": self.observed_d2epi_dt2,
            "acceleration_observation": (
                self.acceleration_observation.to_dict()
                if self.acceleration_observation is not None
                else None
            ),
            "degree": int(self.degree),
            **self._verdicts(),
            "observed_depi_dt": (
                None if self.observed_depi_dt is None else float(self.observed_depi_dt)
            ),
            "source": self.source,
            "time_basis": self.time_basis,
            "reason": self.reason,
            "rate_gap": None if self.rate_gap is None else float(self.rate_gap),
        }


@dataclass
class NodalDynamicsReport:
    """Global nodal-equation prediction report for study and diagnostics.

    Its total coherence aggregates pressure and predicted EPI-rate magnitudes
    before applying the nonlinear constitutive kernel. ``mean_local_coherence``
    remains available as a distinct descriptive statistic. Verdict counts
    separate true and unavailable observations. String-key export rejects
    colliding node labels rather than silently dropping a node.
    """

    nodes: dict[Any, NodalStateReport] = field(default_factory=dict)
    equilibrium_tolerance: float = _EPS_DNFR_STABLE_DEFAULT
    bifurcation_threshold: float = ZHIR_THRESHOLD_XI_CANONICAL

    def _channel_means(self) -> tuple[float, float]:
        """Return mean pressure and predicted-rate magnitudes for this scan."""

        values = self.nodes.values()
        mean_pressure = finite_mean_absolute(
            (state.delta_nfr for state in values), name="scan dnfr"
        )
        mean_rate = finite_mean_absolute(
            (state.expected_depi_dt for state in self.nodes.values()),
            name="scan predicted depi",
        )
        return mean_pressure, mean_rate

    def total_coherence(self) -> float:
        """Return canonical C over this scan's predicted nodal channels."""

        if not self.nodes:
            return 0.0
        mean_pressure, mean_rate = self._channel_means()
        return float(structural_coherence(mean_pressure, mean_rate))

    def mean_local_coherence(self) -> float:
        """Return the distinct mean of already-reduced local coherences."""

        if not self.nodes:
            return 0.0
        return finite_mean(
            (state._coherence_value() for state in self.nodes.values()),
            name="scan local coherence",
        )

    def _verdict_counts(self) -> dict[str, int]:
        """Count true and unavailable metadata separately, without caching."""
        verdicts = [state._verdicts() for state in self.nodes.values()]
        counts = {}
        for label, key in (
            ("active", "active"),
            ("equilibrium", "equilibrium"),
            ("bifurcation", "predicted_crossed"),
        ):
            counts[f"{label}_count"] = sum(v[key] is True for v in verdicts)
            counts[f"{label}_unavailable_count"] = sum(v[key] is None for v in verdicts)
        return counts

    def summary(self) -> str:
        n = len(self.nodes)
        if n == 0:
            return "Nodal dynamics: empty"
        counts = self._verdict_counts()
        active = counts["active_count"]
        equilibrium = counts["equilibrium_count"]
        bifurcation = counts["bifurcation_count"]
        unavailable = ", ".join(
            f"{key}={count}"
            for key, count in counts.items()
            if key.endswith("_unavailable_count") and count
        )
        _, mean_abs_rate = self._channel_means()
        coherence = self.total_coherence()
        return (
            f"NodalDynamics(N={n}, active={active}, equilibrium={equilibrium}, "
            f"bifurcation={bifurcation}, C={coherence:.3f}, "
            f"mean|∂EPI/∂t|={mean_abs_rate:.4g}"
            f"{', ' + unavailable if unavailable else ''})"
        )

    def top_pressure_nodes(self, k: int = 5) -> list[NodalStateReport]:
        """Nodes with largest |∂EPI/∂t| (highest nodal drive)."""
        ranked = sorted(
            self.nodes.values(), key=lambda s: abs(s.expected_depi_dt), reverse=True
        )
        return ranked[: max(int(k), 0)]

    def near_equilibrium_nodes(self) -> list[NodalStateReport]:
        """Nodes whose pressure and predicted rate meet the fixed-point cut."""
        return [
            state
            for state in self.nodes.values()
            if state._verdicts()["equilibrium"] is True
        ]

    def to_dict(self) -> dict[str, Any]:
        """Export detached rows; reject node labels that collide as string keys."""
        labels = [str(node) for node in self.nodes]
        if len(set(labels)) != len(labels):
            raise ValueError("distinct node labels collide as string report keys")
        values = list(self.nodes.values())
        n = len(values)
        mean_abs_pressure, mean_abs_rate = self._channel_means()
        max_abs_rate = max(
            (abs(state.expected_depi_dt) for state in values), default=0.0
        )
        return {
            "equilibrium_tolerance": float(self.equilibrium_tolerance),
            "bifurcation_threshold": float(self.bifurcation_threshold),
            "nodes": {label: report.to_dict() for label, report in zip(labels, values)},
            "aggregate": {
                "count": n,
                **self._verdict_counts(),
                "coherence": self.total_coherence(),
                "mean_local_coherence": self.mean_local_coherence(),
                "mean_abs_dnfr": float(mean_abs_pressure),
                "mean_abs_depi_dt": float(mean_abs_rate),
                "max_abs_depi_dt": float(max_abs_rate),
                "depi_dt_source": "nodal_equation_prediction",
            },
        }


def _build_factorization_report(
    raw_result: Any,
    network: "Network | None" = None,
) -> FactorizationReport:
    """Adapt an external legacy lab result without certifying its arithmetic."""
    candidate_factors = list(getattr(raw_result, "candidate_factors", []) or [])
    certified = list(getattr(raw_result, "tnfr_certified_factors", []) or [])
    coherence_score = float(getattr(raw_result, "coherence_score", 0.0) or 0.0)
    delta_nfr = float(getattr(raw_result, "arithmetic_delta_nfr", 0.0) or 0.0)
    arithmetic_epi = float(getattr(raw_result, "arithmetic_epi", 0.0) or 0.0)
    arithmetic_nu_f = float(getattr(raw_result, "arithmetic_nu_f", 0.0) or 0.0)
    n = int(getattr(raw_result, "n", 0) or 0)
    modulus = int(getattr(raw_result, "modulus", 0) or 0)

    telemetry = {
        "phi_s": float(getattr(raw_result, "phi_s", 0.0) or 0.0),
        "phase_gradient": float(getattr(raw_result, "phase_gradient", 0.0) or 0.0),
        "phase_curvature": float(getattr(raw_result, "phase_curvature", 0.0) or 0.0),
        "coherence_length": float(getattr(raw_result, "coherence_length", 0.0) or 0.0),
        "coherence_score": coherence_score,
        "delta_nfr": delta_nfr,
        "epi": arithmetic_epi,
        "nu_f": arithmetic_nu_f,
    }

    spectral = {
        "laplacian_gap": float(getattr(raw_result, "laplacian_gap", 0.0) or 0.0),
        "fft_backend": getattr(raw_result, "fft_backend", None),
        "node_count": int(getattr(raw_result, "node_count", 0) or 0),
        "edge_count": int(getattr(raw_result, "edge_count", 0) or 0),
        "notes": getattr(raw_result, "notes", ""),
    }

    network_synergy: dict[str, Any] | None = None
    if network is not None:
        net_coherence = float(network.coherence())
        net_si = float(network.sense_index())
        coherence_alignment = max(0.0, 1.0 - abs(net_coherence - coherence_score))
        nodal_drive = abs(arithmetic_nu_f * delta_nfr)
        drive_score = nodal_drive / (1.0 + nodal_drive)
        # Exploratory equal-weight comparison. No canonical map relates the
        # caller-supplied graph to this arithmetic factorization instance.
        alignment_score = (coherence_alignment + drive_score) / 2.0
        size_divisible_candidates = [
            int(f)
            for f in candidate_factors
            if f > 1 and len(network.G.nodes()) % int(f) == 0
        ]
        network_synergy = {
            "status": "heuristic_alignment",
            "scope": (
                "independent network supplied by caller; no canonical "
                "cross-domain map"
            ),
            "weights": {"coherence_alignment": 0.5, "drive_score": 0.5},
            "network_nodes": len(network.G.nodes()),
            "network_coherence": net_coherence,
            "network_sense_index": net_si,
            "coherence_alignment": coherence_alignment,
            "nodal_drive": nodal_drive,
            "drive_score": drive_score,
            "alignment_score": alignment_score,
            "size_divisible_candidates": sorted(set(size_divisible_candidates)),
            # Backward-compatible names; neither value certifies resonance.
            "synergy_index": alignment_score,
            "topology_resonance_factors": sorted(set(size_divisible_candidates)),
            "legacy_name_warning": (
                "synergy_index/topology_resonance_factors are historical names"
            ),
        }

    return FactorizationReport(
        n=n,
        modulus=modulus,
        candidate_factors=candidate_factors,
        tnfr_certified_factors=certified,
        coherence_score=coherence_score,
        arithmetic_delta_nfr=delta_nfr,
        arithmetic_epi=arithmetic_epi,
        arithmetic_nu_f=arithmetic_nu_f,
        certificate_path=getattr(raw_result, "certificate_path", None),
        partition_manifest_path=getattr(raw_result, "partition_manifest_path", None),
        operator_strategy_plan=getattr(raw_result, "operator_strategy_plan", None),
        spectral=spectral,
        telemetry=telemetry,
        network_synergy=network_synergy,
    )


def _build_primality_report(
    n: int,
    raw_result: dict[str, Any],
    *,
    tolerance: float,
    network: "Network | None" = None,
) -> PrimalityReport:
    """Convert canonical primality output into SDK-native report."""
    is_prime = bool(raw_result.get("is_prime", False))
    delta_nfr = float(raw_result.get("delta_nfr", float("inf")))
    components = dict(raw_result.get("components", {}) or {})
    triad = dict(raw_result.get("triad", {}) or {})

    network_synergy: dict[str, Any] | None = None
    if network is not None:
        net_coherence = float(network.coherence())
        net_si = float(network.sense_index())
        local_coherence = float(triad.get("local_coherence", 0.0) or 0.0)
        coherence_alignment = max(0.0, 1.0 - abs(net_coherence - local_coherence))
        pressure_ratio = abs(delta_nfr) / max(float(tolerance), 1e-15)
        pressure_score = 1.0 / (1.0 + pressure_ratio)
        # Exploratory equal-weight comparison. It deliberately excludes the
        # old label-conditioned ``prime_resonance`` term, which injected the
        # primality answer into its own score.
        alignment_score = (coherence_alignment + pressure_score) / 2.0
        network_synergy = {
            "status": "heuristic_alignment",
            "scope": (
                "independent network supplied by caller; no canonical "
                "cross-domain map"
            ),
            "weights": {"coherence_alignment": 0.5, "pressure_score": 0.5},
            "network_nodes": len(network.G.nodes()),
            "network_coherence": net_coherence,
            "network_sense_index": net_si,
            "local_coherence": local_coherence,
            "coherence_alignment": coherence_alignment,
            "pressure_ratio": pressure_ratio,
            "pressure_score": pressure_score,
            "alignment_score": alignment_score,
            "synergy_index": alignment_score,
            "legacy_name_warning": "synergy_index is a historical field name",
        }

    return PrimalityReport(
        n=int(n),
        is_prime=is_prime,
        delta_nfr=delta_nfr,
        tolerance=float(tolerance),
        components=components,
        triad=triad,
        network_synergy=network_synergy,
    )


@dataclass
class Results:
    """TNFR Results with full structural field support.

    Contains essential metrics plus optional structural field tetrad,
    conservation diagnostics, and unified telemetry for research-grade
    analysis.
    """

    coherence: float
    sense_index: float
    nodes: int
    edges: int
    density: float
    avg_phase: float | None
    tetrad: TetradSnapshot | None = None
    conservation: ConservationReport | None = None
    unified_fields: dict[str, Any] | None = None

    def summary(self) -> str:
        """One-line summary of results."""
        coherence = (
            float(self.coherence) if hasattr(self.coherence, "item") else self.coherence
        )
        sense_index = (
            float(self.sense_index)
            if hasattr(self.sense_index, "item")
            else self.sense_index
        )
        density = float(self.density) if hasattr(self.density, "item") else self.density

        return (
            f"C={coherence:.3f}, Si={sense_index:.3f}, "
            f"N={self.nodes}, E={self.edges}, rho={density:.3f}"
        )

    def full_summary(self) -> str:
        """Multi-line summary including tetrad and conservation."""
        lines = [self.summary()]
        if self.tetrad is not None:
            lines.append(f"  Tetrad: {self.tetrad.summary()}")
            safety = self.tetrad.is_safe()
            if not safety["overall"]:
                unsafe = [k for k, v in safety.items() if k != "overall" and not v]
                lines.append(f"  WARNING: Unsafe fields: {', '.join(unsafe)}")
        if self.conservation is not None:
            lines.append(f"  Balance diagnostics: {self.conservation.summary()}")
        return "\n".join(lines)

    def is_coherent(self) -> bool:
        """Quick coherence check (C(t) > strong mark ~0.75; AGENTS.md §7)."""
        return self.coherence > COHERENCE_STRONG

    def is_stable(self) -> bool:
        """Quick stability check (Si > excellent mark ~0.8; AGENTS.md §7)."""
        return self.sense_index > SENSE_INDEX_EXCELLENT

    def to_dict(self) -> dict[str, Any]:
        """Serialize results, rejecting node labels with colliding string forms."""

        def field_values(values: dict[Any, float]) -> dict[str, float]:
            pairs = [(str(key), float(value)) for key, value in values.items()]
            _reject_duplicate_json_keys(pairs)
            return dict(pairs)

        d: dict[str, Any] = {
            "coherence": float(self.coherence),
            "sense_index": float(self.sense_index),
            "nodes": self.nodes,
            "edges": self.edges,
            "density": float(self.density),
            "avg_phase": None if self.avg_phase is None else float(self.avg_phase),
        }
        if self.tetrad is not None:
            d["tetrad"] = {
                "phi_s": field_values(self.tetrad.phi_s),
                "grad_phi": field_values(self.tetrad.grad_phi),
                "k_phi": field_values(self.tetrad.k_phi),
                "xi_c": (
                    float(self.tetrad.xi_c) if np.isfinite(self.tetrad.xi_c) else None
                ),
            }
        if self.conservation is not None:
            d["conservation"] = {
                "structural_charge": float(self.conservation.structural_charge),
                "candidate_energy": float(self.conservation.candidate_energy),
                "candidate_energy_nonincreasing": (
                    self.conservation.candidate_energy_nonincreasing
                ),
                "candidate_energy_within_numerical_tolerance": (
                    self.conservation.candidate_energy_within_numerical_tolerance
                ),
                "candidate_energy_derivative": (
                    self.conservation.candidate_energy_derivative
                ),
                "balance_quality": self.conservation.balance_quality,
                "sample_available": self.conservation.sample_available,
                # Backward-compatible historical keys.
                "noether_charge": float(self.conservation.noether_charge),
                "energy": float(self.conservation.energy),
                "lyapunov_stable": self.conservation.lyapunov_stable,
            }
        return d


class Network:
    """Core TNFR Network — Essential Operations + Advanced Telemetry.

    Simplified interface to TNFR networks with structural field tetrad,
    finite structural-balance diagnostics, grammar-aware dynamics, and
    operator-contract monitoring.
    """

    def __init__(self, graph: nx.Graph, name: str = "network", seed: int | None = None):
        """Initialize with a NetworkX graph.

        Parameters
        ----------
        graph : nx.Graph
            Graph whose nodes carry the canonical TNFR triad (EPI, νf, θ).
        name : str
            Network label.
        seed : int, optional
            Seed governing the stochastic topology builders (``random``,
            ``small_world``, ``scale_free``). Runtime operators resolve their
            separate graph ``RANDOM_SEED`` setting. Use ``run_study`` to supply
            the same declared seed to topology and runtime owners.
        """
        self.G = graph
        self.name = name
        from ..rng import validate_seed

        self._seed = validate_seed(seed)
        self._tracker: Any = None  # ConservationTracker (lazy)
        self._monitor: Any = None  # StructuralIntegrityMonitor (lazy)

    # === TOPOLOGY BUILDERS ===

    def ring(self) -> Network:
        """Connect nodes in a ring (each node to its two neighbours)."""
        nodes = list(self.G.nodes())
        self.G.add_edges_from(ring_edges(nodes))
        return self

    def complete(self) -> Network:
        """Connect every node to every other node (complete graph)."""
        nodes = list(self.G.nodes())
        for i, u in enumerate(nodes):
            for v in nodes[i + 1 :]:
                self.G.add_edge(u, v)
        return self

    def random(self, probability: float = 0.3, seed: int | None = None) -> Network:
        """Add random edges with given probability (Erdos-Renyi).

        Reproducible when *seed* (or the network seed set at ``create``) is
        supplied, so identical seeds reproduce identical topologies
        (canonical invariant #6).
        """
        probability = validate_probability(probability)
        s = numpy_seed(seed if seed is not None else self._seed)
        rng = np.random.RandomState(s)
        nodes = list(self.G.nodes())
        for i, u in enumerate(nodes):
            for v in nodes[i + 1 :]:
                if rng.random_sample() < probability:
                    self.G.add_edge(u, v)
        return self

    def star(self, center: Any = None) -> Network:
        """Connect every node to a single central hub (star topology)."""
        nodes = list(self.G.nodes())
        if center is None:
            if not nodes:
                return self
            center = nodes[0]
        if center not in self.G:
            raise TNFRValueError("star center must be an existing node")

        for node in nodes:
            if node != center:
                self.G.add_edge(center, node)
        return self

    def small_world(
        self, k: int = 4, p: float = 0.3, seed: int | None = None
    ) -> Network:
        """Create Watts-Strogatz small-world topology.

        Parameters
        ----------
        k : int
            Each node is connected to *k* nearest neighbours in ring.
        p : float
            Probability of rewiring each edge.
        seed : int, optional
            Random seed for reproducibility.
        """
        nodes = list(self.G)
        from ..rng import validate_seed

        seed = validate_seed(seed if seed is not None else self._seed)
        self.G.add_edges_from(
            small_world_edges(
                nodes,
                k,
                p,
                seed,
            )
        )
        return self

    def scale_free(self, m: int = 2, seed: int | None = None) -> Network:
        """Create Barabasi-Albert scale-free topology.

        Parameters
        ----------
        m : int
            Number of edges to attach from a new node to existing nodes.
        seed : int, optional
            Random seed for reproducibility.
        """
        nodes = list(self.G)
        from ..rng import validate_seed

        seed = validate_seed(seed if seed is not None else self._seed)
        m = nonnegative_integer(m, "m")
        ba = nx.barabasi_albert_graph(
            len(nodes),
            m,
            seed=seed,
        )
        self.G.add_edges_from((nodes[u], nodes[v]) for u, v in ba.edges())
        return self

    def grid(self, rows: int | None = None, cols: int | None = None) -> Network:
        """Create 2-D grid (lattice) topology.

        Insertion order fills a near-square rectangle when dimensions are
        omitted; the final row may be incomplete. An explicit dimension infers
        the other. Two explicit dimensions must accommodate every node. Like
        the other topology builders, this adds edges to existing support.
        """
        self.G.add_edges_from(grid_edges(list(self.G), rows, cols))
        return self

    def path(self) -> Network:
        """Connect nodes in a linear path (no closing edge)."""
        nodes = list(self.G.nodes())
        for i in range(len(nodes) - 1):
            self.G.add_edge(nodes[i], nodes[i + 1])
        return self

    # === EVOLUTION ===

    def evolve(
        self,
        steps: int = 5,
        sequence: str = "basic_activation",
        record: bool = False,
    ) -> Network:
        """Evolve the network by applying a canonical operator sequence.

        The named *sequence* is resolved to canonical structural operators.
        Execution is operator-major: each operator reaches the declared target
        set before the next operator begins. The shared runner retains its
        invocation-time node set across stages and cycles. All thirteen
        canonical operators derive every target
        proposal from one immutable stage snapshot and commit atomically
        (two-phase Jacobi). Coherence binds pressure contraction and phase
        locking to that snapshot; Dissonance reduces local and propagated
        pressure there; SelfOrganization validates and merges child support
        and hierarchy; Transition binds per-node
        RNG progress, transactional seed resolution and one shared latency
        instant. Recursivity deduplicates its snapshot-bound advisory; delayed
        EPI mixing requires the separate network operation. A blocked word
        step rejects; the runner does not substitute a different operator.

        Every registered SDK word is resolved from NAMED_SEQUENCES and applied
        through the shared runner. In words that open with Emission, AL sources
        EPI through its operator contract rather than an ad hoc assignment.
        See tnfr.operators.run_network_sequence for the executable scheduling
        contract.

        Parameters
        ----------
        steps : int
            Number of times the sequence is applied to the whole network.
        sequence : str
            Name of a registered complete word in
            tnfr.sdk.fluent.NAMED_SEQUENCES, the executable source of truth.
            The default is "basic_activation" =
            [Emission, Reception, Coherence, Expansion, Resonance, Silence].
        record : bool
            When True, sample the canonical metrics step after each cycle so
            ``kuramoto_R``, ``C_steps``, ``phase_sync`` and ``Si_mean`` are
            recorded in graph history, readable via :meth:`history`. Samples
            count complete operator-word cycles; recording these diagnostics
            preserves the invocation's targets and whole-request preflight.
            Failed partial words add no sample; a diagnostic failure does not
            undo the completed word. Recording does not establish periodic
            motion. Default False (no recording overhead).

        Returns
        -------
        Network
            self (for chaining).

        Raises
        ------
        ValueError
            If *steps* is not a non-negative integer. Boolean and real-valued
            counts are rejected rather than coerced.
        TNFRValueError
            If *sequence* is not a known canonical sequence; an invalid
            sequence is rejected (by name lookup or grammar validation)
            rather than silently ignored.
        """
        from .fluent import NAMED_SEQUENCES

        step_count = nonnegative_integer(steps, "steps")

        operator_names = NAMED_SEQUENCES.get(sequence)
        if operator_names is None:
            available = ", ".join(sorted(NAMED_SEQUENCES))
            raise TNFRValueError(
                f"Unknown sequence '{sequence}'.",
                context={
                    "requested": sequence,
                    "available": list(NAMED_SEQUENCES),
                },
                suggestion=f"Choose from: {available}",
            )
        # Network evolution from the shared SDK primitive.  The sub-threshold
        # birth phase (neighbour EPI below the centralized operational source
        # threshold) makes Reception correctly find no sources; that transient
        # warning is silenced on the high-level SDK surface.
        on_step = None
        if record:
            # Sample diagnostic history after each complete operator-word cycle.
            from ..metrics.core import _metrics_step

            completed_stages = 0
            word_length = len(operator_names)

            def record_completed_word(_operator_name: str) -> None:
                nonlocal completed_stages
                completed_stages += 1
                if completed_stages % word_length == 0:
                    _metrics_step(self.G)

            on_step = record_completed_word

        # Recording retains the same invocation-time targets and whole-request
        # preflight as unrecorded execution, including when support changes.
        _run_network_sequence(
            self.G,
            operator_names,
            cycles=step_count,
            suppress_birth_warnings=True,
            on_step=on_step,
        )
        return self

    def auto_optimize(self) -> Network:
        """Auto-optimize: drive the network toward coherence.

        Self-optimization selects grammar-valid low-risk candidates. Coherence
        (IL) is the canonical U2 stabilizer; Reception, Resonance, and
        Coupling remain form/phase operations whose realized telemetry is
        measured rather than assumed to establish convergence.

        This delegates to grammar-aware evolution with a stabilizer-leaning
        candidate set. It does not claim a general gradient-descent or
        asymptotic-convergence theorem for arbitrary pressure laws.

        Returns
        -------
        Network
            self (for chaining).
        """
        return self.evolve_grammar_aware(
            steps=3,
            candidates=["coherence", "reception", "resonance", "coupling"],
        )

    def trajectory(
        self, cycles: int = 3, sequence: str = "basic_activation"
    ) -> list[dict[str, Any]]:
        """Record canonical metrics after EACH operator (fine-grained dynamics).

        Applies *sequence* with the shared operator-major stage schedule for
        *cycles* repetitions and records C(t) and Si after every stage.
        All thirteen canonical operators use atomic two-phase Jacobi stages.
        Recursivity deduplicates its advisory without executing delayed EPI
        mixing. A blocked word step rejects without operator substitution.
        The trace exposes the implemented intra-sequence transient through
        the shared executor callback.

        Parameters
        ----------
        cycles : int
            Number of times the sequence is repeated.
        sequence : str
            Canonical sequence name (see
            :data:`tnfr.sdk.fluent.NAMED_SEQUENCES`).

        Returns
        -------
        list[dict]
            One snapshot per applied operator with keys ``step``,
            ``operator`` (name), ``coherence`` (C(t)) and ``sense_index``
            (Si).

        Raises
        ------
        ValueError
            If *cycles* is not a non-negative integer. Boolean and real-valued
            counts are rejected rather than coerced.
        TNFRValueError
            If *sequence* is not a registered complete word.

        Examples
        --------
        >>> hist = TNFR.create(12, seed=1).random(0.3).trajectory(2)
        >>> [(h["operator"], round(h["coherence"], 3)) for h in hist]  # doctest: +SKIP
        """
        from .fluent import NAMED_SEQUENCES

        cycle_count = nonnegative_integer(cycles, "cycles")

        operator_names = NAMED_SEQUENCES.get(sequence)
        if operator_names is None:
            available = ", ".join(sorted(NAMED_SEQUENCES))
            raise TNFRValueError(
                f"Unknown sequence '{sequence}'.",
                context={
                    "requested": sequence,
                    "available": list(NAMED_SEQUENCES),
                },
                suggestion=f"Choose from: {available}",
            )
        history: list[dict[str, Any]] = []

        def _record(operator_name: str) -> None:
            history.append(
                {
                    "step": len(history) + 1,
                    "operator": operator_name,
                    "coherence": self.coherence(),
                    "sense_index": self.sense_index(),
                }
            )

        _run_network_sequence(
            self.G,
            operator_names,
            cycles=cycle_count,
            suppress_birth_warnings=True,
            on_step=_record,
        )
        return history

    def history(self) -> dict[str, list[float | None]]:
        """Read stored coherence and phase-alignment diagnostic series.

        After :meth:`evolve` with ``record=True`` the engine's metrics step
        records one sample after each complete operator-word cycle. This
        reader returns the available ``kuramoto_R``, ``C_steps``,
        ``phase_sync`` and ``Si_mean`` series; missing series are empty.
        Explicit missing samples remain ``None``. Present samples use shared
        finite represented-real admission before conversion. Stored sequences
        retain their order; one-shot iterators and unordered inputs reject.
        These observations do not establish a pulse, a period, autonomous
        resonance formation or a conversion from cycle count to model time.

        Returns
        -------
        dict[str, list[float | None]]
            ``kuramoto_R``, ``C_steps``, ``phase_sync``, ``Si_mean``.
        """
        hist = self.G.graph.get("history", {})
        if not isinstance(hist, Mapping):
            raise TypeError("history must be a mapping")
        keys = ("kuramoto_R", "C_steps", "phase_sync", "Si_mean")
        return {
            key: [
                stored_value(value, f"{key}[{index}]")
                for index, value in enumerate(stored_sequence(hist.get(key, ()), key))
            ]
            for key in keys
        }

    # === METRICS ===

    def coherence(self) -> float:
        """Current network coherence C(t) in [0,1]."""
        result = compute_coherence(self.G)
        try:
            return float(np.asarray(result).flat[0])
        except (IndexError, TypeError):
            return float(result)

    def sense_index(self) -> float:
        """Mean current nodal Si, evaluated without changing the live graph.

        The metric owner may populate runtime caches even with ``inplace=False``;
        a detached graph keeps both those writes and node telemetry private.
        Empty networks report zero, matching the aggregate metric convention.
        """
        result = compute_Si(copy_graph_state(self.G), inplace=False)
        values = (
            list(result.values())
            if isinstance(result, Mapping)
            else list(np.asarray(result).reshape(-1))
        )
        return finite_mean_absolute(values, name="network Si") if values else 0.0

    def density(self) -> float:
        """NetworkX edge density; loops and parallel edges can exceed one."""
        return float(nx.density(self.G))

    def avg_phase(self) -> float | None:
        """Circular mean in [0, 2π), or None for an undefined direction.

        Empty and numerically vanishing resultants have no mean direction.
        The shared circular-mean owner defines the degeneracy tolerance.
        """
        return observed_mean_phase(self.G)

    # === NODAL DYNAMICS ===

    def nodal_state(
        self,
        node: Any,
        *,
        equilibrium_tolerance: float = _EPS_DNFR_STABLE_DEFAULT,
        bifurcation_threshold: float | None = None,
    ) -> NodalStateReport:
        """Return node-level state from the canonical nodal equation.

        Computes local triad state and derived dynamics without modifying the
        graph:

        - ``expected_depi_dt = nu_f * DeltaNFR`` is the instantaneous model
          prediction;
        - ``observed_depi_dt`` is a tri-state two-sample observation;
        - ``acceleration_observation`` identifies the source and availability
          of the independent three-sample finite difference;
        - ``d2epi_dt2`` retains its legacy zero fallback when unavailable.

        Mutation threshold evidence remains separate from U4b grammar and
        operator execution readiness.
        """
        if node not in self.G:
            raise TNFRValueError(
                f"Node '{node}' not found in network.",
                context={"node": node, "nodes": list(self.G.nodes())[:10]},
                suggestion="Use an existing node id from network.G.nodes().",
            )

        nd = self.G.nodes[node]
        epi_raw = _raw_alias_value(nd, ALIAS_EPI)
        nu_f_raw = _raw_alias_value(nd, ALIAS_VF)
        delta_nfr_raw = _raw_alias_value(nd, ALIAS_DNFR)
        phase = stored_phase(nd)

        xi_raw = (
            bifurcation_threshold
            if bifurcation_threshold is not None
            else self.G.graph.get("ZHIR_THRESHOLD_XI", ZHIR_THRESHOLD_XI_CANONICAL)
        )
        trigger = _certify_sdk_mutation_trigger(
            node=node,
            current_epi=epi_raw,
            nu_f=nu_f_raw,
            delta_nfr=delta_nfr_raw,
            xi=xi_raw,
            epi_time_history=nd.get("epi_time_history"),
            epi_history=nd.get("epi_history"),
            legacy_epi_history=nd.get("_epi_history"),
        )
        epi = trigger.current_epi
        nu_f = trigger.nu_f
        delta_nfr = trigger.delta_nfr
        acceleration = observe_structural_acceleration(self.G, node)
        d2epi_dt2 = (
            acceleration.value
            if acceleration.available and acceleration.value is not None
            else 0.0
        )

        return NodalStateReport(
            node=node,
            epi=epi,
            nu_f=nu_f,
            delta_nfr=delta_nfr,
            coherence=structural_coherence(delta_nfr, trigger.predicted_depi_dt),
            phase=phase,
            expected_depi_dt=trigger.predicted_depi_dt,
            d2epi_dt2=d2epi_dt2,
            degree=int(self.G.degree(node)),
            equilibrium=is_structural_equilibrium(
                delta_nfr,
                trigger.predicted_depi_dt,
                eps_dnfr=equilibrium_tolerance,
                eps_depi=equilibrium_tolerance,
            ),
            active=trigger.capacity_active,
            near_bifurcation=trigger.predicted_crossed,
            observed_depi_dt=trigger.observed_depi_dt,
            predicted_crossed=trigger.predicted_crossed,
            observed_crossed=trigger.observed_crossed,
            evidence_available=trigger.evidence_available,
            evidence_valid=trigger.evidence_valid,
            source=trigger.source,
            time_basis=trigger.time_basis,
            physical_time_resolved=trigger.physical_time_resolved,
            current_endpoint_matches_state=trigger.current_endpoint_matches_state,
            reason=trigger.reason,
            rate_gap=trigger.rate_gap,
            mutation_threshold_satisfied=trigger.threshold_gate_satisfied,
            acceleration_observation=acceleration,
        )

    def nodal_scan(
        self,
        nodes: list[Any] | None = None,
        *,
        equilibrium_tolerance: float = _EPS_DNFR_STABLE_DEFAULT,
        bifurcation_threshold: float | None = None,
    ) -> NodalDynamicsReport:
        """Scan nodal dynamics over a subset (or all) nodes.

        Useful for research diagnostics, bifurcation watch, and pressure maps.
        """
        is_structural_equilibrium(
            0.0,
            eps_dnfr=equilibrium_tolerance,
            eps_depi=equilibrium_tolerance,
        )
        xi_raw = (
            bifurcation_threshold
            if bifurcation_threshold is not None
            else self.G.graph.get("ZHIR_THRESHOLD_XI", ZHIR_THRESHOLD_XI_CANONICAL)
        )
        # Validate the shared threshold even for an empty scan.  The zero
        # channels are only a carrier for the certificate's scalar-domain
        # validation and do not create observational evidence.
        xi = _certify_sdk_mutation_trigger(
            node=None,
            current_epi=0.0,
            nu_f=0.0,
            delta_nfr=0.0,
            xi=xi_raw,
        ).xi

        target_nodes = list(self.G.nodes()) if nodes is None else list(nodes)
        report_nodes: dict[Any, NodalStateReport] = {}
        for node in target_nodes:
            if node not in self.G:
                continue
            report_nodes[node] = self.nodal_state(
                node,
                equilibrium_tolerance=equilibrium_tolerance,
                bifurcation_threshold=xi,
            )

        return NodalDynamicsReport(
            nodes=report_nodes,
            equilibrium_tolerance=float(equilibrium_tolerance),
            bifurcation_threshold=xi,
        )

    def nodal_profile(
        self,
        node: Any,
        *,
        equilibrium_tolerance: float = _EPS_DNFR_STABLE_DEFAULT,
        bifurcation_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Convenience dict profile for notebooks/reporting pipelines."""
        return self.nodal_state(
            node,
            equilibrium_tolerance=equilibrium_tolerance,
            bifurcation_threshold=bifurcation_threshold,
        ).to_dict()

    def results(self) -> Results:
        """Get comprehensive results including tetrad and balance diagnostics."""
        tetrad = self.tetrad() if _HAS_FIELDS else None
        cons = self.conservation() if _HAS_CONSERVATION else None
        unified = self.telemetry() if _HAS_FIELDS else None
        return Results(
            coherence=self.coherence(),
            sense_index=self.sense_index(),
            nodes=len(self.G.nodes()),
            edges=len(self.G.edges()),
            density=self.density(),
            avg_phase=self.avg_phase(),
            tetrad=tetrad,
            conservation=cons,
            unified_fields=unified,
        )

    def summary(self) -> str:
        """Quick network summary."""
        return self.results().summary()

    # === STRUCTURAL FIELD TETRAD ===

    def tetrad(self) -> TetradSnapshot:
        """Compute the Structural Field Tetrad (Phi_s, |grad_phi|, K_phi, xi_C).

        Returns a TetradSnapshot with per-node canonical fields plus
        extended transport fields (J_phi, J_DNFR).  Use .is_safe() to
        check canonical thresholds.

        Returns
        -------
        TetradSnapshot
            Phi_s, |grad_phi|, K_phi per node; xi_C scalar; J_phi, J_DNFR per node.
        """
        if not _HAS_FIELDS:
            return TetradSnapshot()
        phi_s = compute_structural_potential(self.G)
        grad_phi = compute_phase_gradient(self.G)
        k_phi = compute_phase_curvature(self.G)
        xi_c = estimate_coherence_length(self.G)
        j_phi = compute_phase_current(self.G)
        j_dnfr = compute_dnfr_flux(self.G)
        return TetradSnapshot(
            phi_s=phi_s,
            grad_phi=grad_phi,
            k_phi=k_phi,
            xi_c=xi_c,
            j_phi=j_phi,
            j_dnfr=j_dnfr,
        )

    def tetrad_observation(self) -> StructuralObservation:
        """Return the tetrad in the optional cross-domain provenance envelope."""
        from ..metrics.observations import observe_graph_tetrad

        return observe_graph_tetrad(self.tetrad())

    def fields(self) -> dict[str, dict[Hashable, float] | float]:
        """Compute all canonical + extended fields as flat per-node dicts.

        Returns
        -------
        dict[str, dict]
            Keys: 'phi_s', 'grad_phi', 'k_phi', 'j_phi', 'j_dnfr';
            each maps node -> float.  Plus 'xi_c' -> float.
        """
        snap = self.tetrad()
        return {
            "phi_s": snap.phi_s,
            "grad_phi": snap.grad_phi,
            "k_phi": snap.k_phi,
            "xi_c": snap.xi_c,
            "j_phi": snap.j_phi,
            "j_dnfr": snap.j_dnfr,
        }

    # === STRUCTURAL-BALANCE DIAGNOSTICS ===

    def _sample_structural_balance(
        self, dt: float = 1.0, *, _require_energy: bool = False
    ) -> Any:
        """Record one read-only snapshot and return the latest interval.

        ``ConservationTracker`` stores timestamp/snapshot pairs. Centralizing
        sampling here keeps :meth:`conservation` and :meth:`balance_alerts`
        consistent and prevents diagnostic methods from modifying graph state.
        """
        from ..physics.conservation import _positive_interval

        try:
            dt = _positive_interval(dt)
        except (TypeError, ValueError) as exc:
            raise TNFRValueError(str(exc)) from exc
        if self._tracker is None:
            self._tracker = ConservationTracker(self.G)
        if self._tracker._snapshots:
            sample_time = float(self._tracker._snapshots[-1][0]) + dt
        else:
            sample_time = 0.0
        self._tracker.record(t=sample_time, _require_energy=_require_energy)
        return self._tracker.latest_balance

    def conservation(self, dt: float = 1.0) -> ConservationReport:
        """Compute finite-trajectory conservation diagnostics.

        Computes a Noether-like tetrad charge, a non-negative energy candidate,
        and an observed finite-step balance between the two most recent
        diagnostic snapshots. ``dt`` is the declared time between consecutive
        samples from :meth:`conservation` or :meth:`balance_alerts`. Both
        diagnostics use the interval represented by the retained timestamps;
        an increment too small to advance the timestamp is rejected. The first
        call establishes a baseline and
        reports ``sample_available=False``. Grammar labels alone do not imply
        a zero residual or a monotone candidate-energy trajectory.

        Returns
        -------
        ConservationReport
            Accurate properties ``structural_charge``, ``candidate_energy``,
            ``candidate_energy_nonincreasing`` and ``balance_quality`` plus
            their backward-compatible historical fields.
        """
        if not _HAS_CONSERVATION:
            return ConservationReport()
        from ..physics.conservation import _energy_from_snapshot

        # Candidate-energy change and balance require two snapshots.
        lyap_stable = True
        lyap_deriv = 0.0
        quality = 1.0
        balance = self._sample_structural_balance(dt=dt, _require_energy=True)
        _, current = self._tracker._snapshots[-1]
        Q = self._tracker._series.total_charge[-1]
        E = _energy_from_snapshot(current)
        sample_available = balance is not None
        if balance is not None:
            quality = balance.conservation_quality
            t_before, previous = self._tracker._snapshots[-2]
            t_after, current = self._tracker._snapshots[-1]
            # Balance and energy use the same represented timestamp interval.
            lyap = compute_lyapunov_derivative(previous, current, dt=t_after - t_before)
            lyap_stable = lyap.is_stable
            lyap_deriv = lyap.energy_derivative
        return ConservationReport(
            noether_charge=Q,
            energy=E,
            lyapunov_stable=lyap_stable,
            lyapunov_derivative=lyap_deriv,
            conservation_quality=quality,
            sample_available=sample_available,
        )

    def symplectic_substrate(self) -> SymplecticReport:
        """Evaluate the auxiliary ambient symplectic substrate model.

        The extracted fields initialize two canonical pairs per graph node,
        ``(K_phi, J_phi)`` and ``(Phi_s, J_dnfr)``, in ``P = R^(4N)``. The
        model's exact harmonic flow is symplectic. This readout neither derives
        that ambient flow from the nodal equation nor certifies any engine
        operator as a symplectomorphism.

        Returns
        -------
        SymplecticReport
            phase_space_dimension, hamiltonian H_sub, background_potential U
            (with H_sub + U equal to the evaluated auxiliary energy),
            liouville_divergence, and is_valid_manifold for the ambient model.
        """
        if not _HAS_SUBSTRATE:
            return SymplecticReport()
        cert = verify_canonical_structure(self.G)
        pt = extract_phase_space_point(self.G)
        return SymplecticReport(
            phase_space_dimension=cert.dimension,
            hamiltonian=substrate_hamiltonian(pt),
            background_potential=background_potential(pt),
            liouville_divergence=cert.liouville_divergence,
            is_valid_manifold=cert.is_valid_symplectic_manifold,
        )

    # === UNIFIED TELEMETRY ===

    def telemetry(self) -> dict[str, Any]:
        """Compute the unified diagnostic telemetry mapping.

        Aggregates the complete four-field diagnostic read-out, complex
        geometric field Psi, emergent fields (chirality, symmetry-breaking,
        coherence coupling), and tensor invariants (energy density,
        topological charge). These diagnostics do not reconstruct the complete
        TNFR graph state or its evolution.

        Returns
        -------
        dict[str, Any]
            Unified diagnostic fields and invariant read-outs. Raises
            ``ImportError`` if the field observation owner is unavailable.
        """
        if not _HAS_FIELDS:
            raise ImportError("Structural field observations are unavailable")
        return compute_unified_telemetry(self.G)

    def tensor_invariants(self) -> dict[str, Any]:
        """Read quadratic and bilinear snapshot coordinates.

        Returns
        -------
        dict[str, Any]
            energy_density, topological_charge, conservation_density,
            ``conservation_quality=None`` with explicit unavailable temporal
            balance scope, ``nodes`` (array order), and ``num_nodes``.
        """
        if not _HAS_FIELDS:
            raise ImportError("Structural field observations are unavailable")
        return compute_tensor_invariants(self.G)

    def emergent_fields(self) -> dict[str, Any]:
        """Compute emergent composite fields.

        Returns
        -------
        dict[str, Any]
            chirality, symmetry_breaking, coherence_coupling, nodes (array
            order), num_nodes.
        """
        if not _HAS_FIELDS:
            raise ImportError("Structural field observations are unavailable")
        return compute_emergent_fields(self.G)

    # === Structural winding and phase read-outs ===

    def winding(self, order: list[Any] | None = None) -> dict[str, Any]:
        """Measure the phase-winding sector of a declared closed node order.

        The integer ``W`` is the wrapped phase circulation on that loop. The
        read-out distinguishes neutral, unit-winding and higher-winding sectors
        and reports the sign as orientation. It does not identify physical
        particle species, show that the engine created the winding, or equate
        this invariant with an arithmetic or chemical zero-pressure state.

        Parameters
        ----------
        order : list, optional
            Node order defining the closed loop along which the winding is
            measured. When omitted, a traversal is derived only if the entire
            graph is one simple cycle; otherwise an explicit order is required.

        Returns
        -------
        dict
            Preferred fields include ``winding``, ``raw_winding``,
            ``orientation_sign``, ``winding_class``, ``is_integral``,
            ``cycle_nodes`` and explicitly scoped whole-graph snapshot
            telemetry. Historical particle/charge/chirality names remain as
            compatibility aliases.
        """
        from ..physics.emergent_particles import classify_winding_sector

        return classify_winding_sector(self.G, order=order).as_dict()

    def particle(self, order: list[Any] | None = None) -> dict[str, Any]:
        """Compatibility alias for :meth:`winding`.

        The legacy method name does not assert that a winding sector is a
        physical particle species.
        """
        return self.winding(order=order)

    def phase(self) -> dict[str, Any]:
        """Return the network's operational structural-phase label.

        Signed global structural-field imbalances select the compatibility
        labels ``non_life``, ``critical`` and ``life``.  Here ``critical``
        means order imbalance without chirality imbalance; it does not certify
        proximity to a phase transition.  The underlying standardized spatial
        imbalance is a deterministic classifier input, not a significance
        test for correlated graph nodes. Most informative after :meth:`evolve`.

        Returns
        -------
        dict
            The operational ``phase`` label (``"non_life"`` / ``"critical"`` /
            ``"life"``),
            ``is_life`` (bool), the order parameter ``order_parameter`` (<S>),
            ``chirality_mean`` (<chi>), ``coherence_length`` (xi_C) and
            ``has_homochirality`` (bool). The xi read-out preserves
            ``coherence_length_available`` and estimator provenance; an
            unavailable value remains NaN. ``order_zscore``,
            ``chirality_zscore`` and ``node_count`` expose the supplied
            classifier inputs without treating them as a significance test.
        """
        from ..physics.phase_transition import Phase, capture_phase_snapshot

        snap = capture_phase_snapshot(self.G)
        provenance = (
            asdict(snap.coherence_length_provenance)
            if snap.coherence_length_provenance is not None
            else None
        )
        if provenance is not None:
            provenance.pop("value", None)
        return {
            "phase": snap.phase.value,
            "is_life": snap.phase is Phase.LIFE,
            "order_parameter": float(snap.order_parameter),
            "chirality_mean": float(snap.chirality_mean),
            "coherence_length": float(snap.coherence_length),
            "coherence_length_available": snap.coherence_length_available,
            "coherence_length_provenance": provenance,
            "order_zscore": float(snap.order_zscore),
            "chirality_zscore": float(snap.chirality_zscore),
            "node_count": int(snap.node_count),
            "has_homochirality": bool(snap.has_homochirality),
        }

    def gauge(self) -> dict[str, Any]:
        """Return legacy auxiliary U(1) field-coordinate diagnostics.

        The complex diagnostic field Psi = K_phi + i*J_phi admits a local U(1)
        coordinate rotation. Its derived connection A=d(arg Psi) is pure gauge,
        so cycle values are floating-point closure residuals rather than
        physical curvature. The historical interaction-regime labels are
        heuristic compatibility fields computed from arg(Psi), residuals and
        structural potential; they are not operator or force classifications.

        Returns
        -------
        dict
            ``per_node``, ``regime_distribution``, ``dominant_regime``,
            accurately named pure-gauge residual aliases, and historical
            ``mean_gauge_curvature`` / ``gauge_flatness`` compatibility keys.
        """
        from ..physics.gauge import classify_network_regimes

        return classify_network_regimes(self.G)

    def spectrum(self) -> dict[str, Any]:
        """Structural relaxation spectrum of the diffusion operator.

        For symmetric adjacency, nodal decay rates are eigenvalues of
        diag(nu_f)*L_rw; only a common frequency gives nu_f*lambda_k.
        Geometry supplies the separate topology-only proxy
        `1/sqrt(lambda_2)`; fitted xi_C remains state-dependent.
        Multiple stationary modes give a zero gap and an infinite proxy.
        Asymmetric adjacency has no symmetric geometry basis; its damping
        rates can be read directly with physics.relaxation_spectrum.

        Returns
        -------
        dict
            ``diffusivity`` (mean nu_f), ``relaxation_rates``
            (actual nodal decay rates ascending), ``spectral_gap`` (second
            nodal decay rate), ``structural_rank`` (distinct geometry modes) and
            ``coherence_length`` (the topology-only `1/sqrt(lambda_2)`
            proxy, independent of the nu_f clock scale).
        """
        from ..physics.structural_diffusion import (
            relaxation_spectrum,
            structural_diffusivity,
            structural_eigenmodes,
            structural_frequency_rank,
        )

        rates = [float(r) for r in relaxation_spectrum(self.G)]
        gap = rates[1] if len(rates) > 1 and rates[1] > 1e-12 else 0.0
        eigenvalues, _ = structural_eigenmodes(self.G)
        geometry_gap = (
            float(eigenvalues[1])
            if len(eigenvalues) > 1 and eigenvalues[1] > 1e-12
            else 0.0
        )
        xi_c = (
            1.0 / float(np.sqrt(geometry_gap)) if geometry_gap > 1e-12 else float("inf")
        )
        return {
            "diffusivity": float(structural_diffusivity(self.G)),
            "relaxation_rates": rates,
            "spectral_gap": gap,
            "structural_rank": int(structural_frequency_rank(self.G)),
            "coherence_length": xi_c,
        }

    def nfr(self) -> dict[str, Any]:
        """Observe stored nodal state and geometry without establishing an NFR.

        The configured pressure/rate tolerance predicate, unit-source
        potential-profile classifier and static coherence-length estimator
        provide separate read-outs. A geometry label does not prove graph
        symmetry; xi_C does not measure fractality or a maintained region.
        Formation, full-state identity and persistence need trajectory evidence.

        Uniform attraction is proved only for the restricted fixed, connected
        pure-EPI diffusion model. Missing nodal telemetry is reported as
        unavailable rather than interpreted as zero. Most informative after
        :meth:`evolve`. EPI means require finite uniform-real scalar embeddings;
        richer BEPI fields are rejected rather than reduced to magnitudes.

        Returns
        -------
        dict
            ``topology``, ``centers``, ``concentration`` (geometry);
            ``coherence`` (aggregate-then-reduce C(t)),
            ``mean_local_coherence`` (a distinct descriptive mean),
            ``mean_abs_dnfr``, ``mean_abs_depi_dt``,
            ``zero_pressure_fraction`` and ``equilibrium_fraction``
            (resonance, when available);
            ``depi_dt_source`` identifies whether the rate was recorded or
            evaluated from the nodal equation; ``depi_dt_status`` distinguishes
            absent/invalid channels from an unrepresentable nodal product;
            ``coherence_length`` (the shared static fit or tagged spectral
            fallback), ``coherence_length_available`` and
            ``coherence_length_provenance``; ``triad`` (mean
            EPI, nu_f and the Kuramoto phase synchrony); ``n_nodes``.

        With all rate aliases absent, the fallback is the unforced nodal product,
        not a measured derivative or the extended row including Gamma. Recorded
        rate aliases are not checked against the current pressure or clock;
        partial or invalid recorded rates remain unavailable rather than being
        replaced. No pressure is refreshed and no controller is executed.
        The fallback delegates to the canonical rounded nodal product. A
        nonzero product lost to underflow is unavailable for this observation;
        this does not change the engine's represented multiplication contract.
        """
        from ..dynamics.canonical import compute_canonical_nodal_derivative
        from ..errors import NetworkConfigError
        from ..physics.fields import (
            classify_nodal_topology,
            estimate_coherence_length_with_provenance,
        )

        topo = classify_nodal_topology(self.G)
        nodes = list(self.G.nodes())
        n = len(nodes)

        def complete_values(aliases: tuple[str, ...]) -> list[float] | None:
            values: list[float] = []
            for node in nodes:
                raw = _raw_alias_value(self.G.nodes[node], aliases)
                if (
                    raw is None
                    or isinstance(raw, bool)
                    or (np is not None and isinstance(raw, np.bool_))
                ):
                    return None
                try:
                    value = (
                        require_finite_real_scalar_epi(raw, "nfr EPI")
                        if aliases == ALIAS_EPI
                        else finite_represented_real(raw, "nfr stored channel")[0]
                    )
                except (TypeError, ValueError, OverflowError):
                    if aliases == ALIAS_EPI:
                        raise
                    return None
                if not math.isfinite(value):
                    return None
                if aliases == ALIAS_VF and value < 0.0:
                    return None
                values.append(value)
            return values

        dnfr = complete_values(ALIAS_DNFR) if n else None
        recorded_depi = complete_values(ALIAS_DEPI) if n else None
        any_recorded_rate = any(
            any(alias in self.G.nodes[node] for alias in ALIAS_DEPI) for node in nodes
        )
        epis = complete_values(ALIAS_EPI) if n else None
        frequencies = complete_values(ALIAS_VF) if n else None
        thetas = complete_values(ALIAS_THETA) if n else None

        pressure_available = dnfr is not None
        rate_status = "unavailable"
        if recorded_depi is not None and dnfr is not None:
            depi = recorded_depi
            depi_dt_source = "recorded"
            rate_status = "available"
        elif not any_recorded_rate and dnfr is not None and frequencies is not None:
            # Only the unforced nodal product; Gamma is a separate declared law.
            try:
                depi = [
                    compute_canonical_nodal_derivative(vf, pressure).derivative
                    for vf, pressure in zip(frequencies, dnfr)
                ]
            except (TypeError, ValueError, OverflowError, NetworkConfigError):
                depi = None
                rate_status = "nodal_product_unrepresentable"
            if depi is not None and any(
                rate == 0.0 and vf != 0.0 and pressure != 0.0
                for vf, pressure, rate in zip(frequencies, dnfr, depi)
            ):
                # Runtime multiplication may round to zero. An observation
                # must not present a lost nonzero product as available zero.
                depi = None
                rate_status = "nodal_product_underflow"
            if depi is not None:
                depi_dt_source = "nodal_equation"
                rate_status = "available"
            else:
                depi_dt_source = None
        else:
            depi = None
            depi_dt_source = None
            rate_status = (
                "empty_support"
                if not n
                else (
                    "pressure_unavailable"
                    if dnfr is None
                    else (
                        "recorded_rate_unavailable"
                        if any_recorded_rate
                        else "capacity_unavailable"
                    )
                )
            )
        dynamic_available = dnfr is not None and depi is not None
        triad_available = (
            epis is not None and frequencies is not None and thetas is not None
        )
        zero_pressure_fraction = (
            sum(1 for value in dnfr if is_structural_equilibrium(value)) / n
            if dnfr is not None and n
            else None
        )
        equilibrium_fraction = (
            sum(
                1
                for pressure, rate in zip(dnfr, depi)
                if is_structural_equilibrium(pressure, rate)
            )
            / n
            if dnfr is not None and depi is not None and n
            else None
        )
        mean_abs_dnfr = (
            finite_mean_absolute(dnfr, name="nfr dnfr")
            if dnfr is not None and n
            else None
        )
        if dnfr is not None and depi is not None and n:
            mean_abs_depi = finite_mean_absolute(depi, name="nfr depi")
            coherence = structural_coherence(mean_abs_dnfr, mean_abs_depi)
            mean_local_coherence = finite_mean_absolute(
                (
                    structural_coherence(pressure, rate)
                    for pressure, rate in zip(dnfr, depi)
                ),
                name="nfr local coherence",
            )
        else:
            mean_abs_depi = None
            coherence = None
            mean_local_coherence = None
        epi_mean = (
            mean_neighbor_difference(0.0, epis) if epis is not None and n else None
        )
        vf_mean = (
            finite_mean_absolute(frequencies, name="nfr capacity")
            if frequencies is not None and n
            else None
        )
        phase_sync = (
            float(abs(np.mean(np.exp(1j * np.asarray(thetas)))))
            if thetas is not None and n and np is not None
            else None
        )
        try:
            # Reuse the tetrad owner; isolate its internal caches from live state.
            estimate = estimate_coherence_length_with_provenance(
                copy_graph_state(self.G)
            )
            xi_c = float(estimate.value)
            xi_provenance = asdict(estimate)
            xi_provenance.pop("value")
        except Exception as error:
            xi_c = float("nan")
            xi_provenance = {
                "method": "unavailable",
                "error": {"type": type(error).__name__, "message": str(error)},
            }
        return {
            "topology": topo["topology"],
            "topology_available": topo["available"],
            "topology_status": topo["status"],
            "centers": topo["centers"],
            "concentration": topo["concentration"],
            "coherence": coherence,
            "mean_local_coherence": mean_local_coherence,
            "mean_abs_dnfr": mean_abs_dnfr,
            "mean_abs_depi_dt": mean_abs_depi,
            "zero_pressure_fraction": zero_pressure_fraction,
            "equilibrium_fraction": equilibrium_fraction,
            "pressure_telemetry_available": pressure_available,
            "dynamic_telemetry_available": dynamic_available,
            "depi_dt_source": depi_dt_source,
            "depi_dt_status": rate_status,
            "triad_available": triad_available,
            "coherence_length": xi_c,
            "coherence_length_available": math.isfinite(xi_c) and xi_c > 0.0,
            "coherence_length_provenance": xi_provenance,
            "triad": {
                "epi_mean": epi_mean,
                "vf_mean": vf_mean,
                "phase_sync": phase_sync,
            },
            "n_nodes": n,
            "scope": (
                "Stored pressure/rate tolerance observations, configured geometric "
                "profile and static fit or spectral fallback. Neither an autonomous "
                "NFR, a fractal dimension, full-state equilibrium nor persistence "
                "is established. Missing rates use only the unforced nodal product."
            ),
        }

    def nfr_observation(self) -> StructuralObservation:
        """Return the graph NFR readout with explicit observation provenance."""
        from ..metrics.observations import StructuralObservation

        return StructuralObservation(
            domain="graph",
            pressure_realization="graph_coupled_delta_nfr",
            aggregation="global_network_nfr",
            derivative_kind="read_only_snapshot",
            equilibrium_tolerance=_EPS_DNFR_STABLE_DEFAULT,
            scope="graph NFR observation",
            value=self.nfr(),
            _identity_labels=tuple(self.G),
        )

    def regional_form(
        self, regions: Iterable[Iterable[Hashable]]
    ) -> RegionalFormObservation:
        """Observe form in supplied ordered triples without evolving the graph.

        Returns an immutable ``RegionalFormObservation`` with exact scaled
        Cartesian/Gram coordinates, stored unforced nodal-rate pushforwards and
        separately tagged numerical polar estimates. Regions must be disjoint
        and cover this graph. No primitive phase, pressure or partition is
        inferred, and instantaneous rates do not certify reduced closure.
        """
        from ..physics.form_geometry import observe_regional_form

        return observe_regional_form(self.G, regions)

    def source_relative_form(
        self,
        regions: Iterable[Iterable[Hashable]],
        *,
        held_source_rate: Iterable[RealInput],
    ) -> SourceRelativeFormObservation:
        """Observe complete source-relative contrasts with a declared held source.

        Supply the independent form-rate source in graph node order, not a
        pressure or a measured derivative. The shared immutable report reuses
        ``regional_form`` admission and retains the full cross-region matrix.
        Its rates hold that source fixed and do not imply a closed evolution.
        """
        from ..physics.source_relative_form import observe_source_relative_form

        return observe_source_relative_form(
            self.G, regions, held_source_rate=held_source_rate
        )

    def relational_exchange(
        self, model: RelationalExchangeModel
    ) -> RelationalExchangeField:
        """Evaluate the explicitly selected relational model without mutation.

        The shared owner refreshes its native two-channel pressure on a
        detached preparation. Its immutable report retains the chosen storage,
        held capacities, selected phase domain and numerical balance defects.
        ``field.work`` separates exact represented nodal dissipation, signed
        exchange and actual form/phase work; it does not select evolution.
        The default domain is acute; explicit ``positive_resultant`` admission
        retains certified rational real-part bounds for a sufficient regular
        chamber. Explicit ``regular`` admission instead certifies separation
        from the excluded nonpositive-real ray, including resolved left-half-plane
        resultants. Neither certificate bounds the computed rate error.
        This is a conditional phase law, not the default operator controller.
        """
        from ..dynamics.relational import evaluate_relational_exchange

        return evaluate_relational_exchange(self.G, model=model)

    def relational_uniform_tangent(
        self, model: RelationalExchangeModel
    ) -> RelationalUniformTangent:
        """Observe the declared law's derivative at uniform represented form.

        The report retains the native field and represented offset residuals.
        Uniform form does not certify equilibrium, oscillation or recovery.
        No time step, support event or live graph mutation is executed.
        """
        from ..dynamics.relational import evaluate_relational_uniform_tangent

        return evaluate_relational_uniform_tangent(self.G, model=model)

    def relational_consensus_tangent(
        self, model: RelationalExchangeModel
    ) -> RelationalConsensusTangent:
        """Observe the native Jacobian at phase consensus with arbitrary form.

        Exact captured phase equality admits the shared derivative; the
        retained source may be moving. This local derivative is not a global
        linear replacement of the nonlinear law or a formation certificate.
        """
        from ..dynamics.relational import evaluate_relational_consensus_tangent

        return evaluate_relational_consensus_tangent(self.G, model=model)

    def relational_pattern(
        self,
        model: RelationalExchangeModel,
        *,
        reference_phase: Mapping[Hashable, RealInput],
        regions: Iterable[Iterable[Hashable]],
        cycles: Iterable[Iterable[Hashable]] = (),
    ) -> RelationalPatternObservation:
        """Observe supplied regions and phase lifts under the selected joint law.

        Retains complete centered coordinates, separate form/phase norms and
        common offsets, plus shared winding and regional transport read-outs.
        Pressure is refreshed on a detached preparation. References and regions
        are supplied, not discovered; a snapshot is no recovery certificate.
        The model's selected acute, positive-resultant or regular admission applies.
        Transport can be unavailable while geometric observations remain valid.
        ``region.work`` sums captured nodal contributions; ``region.boundary``
        pairs the actual weighted form and phase rates through a shared cut.
        Divided rates require positive capacity in that region; they are not
        a conserved regional phase total or a closed regional evolution law.
        ``region.phase_response`` separates the unweighted rate into its
        mean-mobility cut, mobility/form covariance and rounding residual.
        It also admits zero capacity and retains an exact squared bound.
        """
        from ..physics.relational_observations import observe_relational_pattern

        return observe_relational_pattern(
            self.G,
            model=model,
            reference_phase=reference_phase,
            regions=regions,
            cycles=cycles,
        )

    def relational_attachment(
        self,
        other: Network,
        model: RelationalExchangeModel,
        *,
        bridge: Iterable[Hashable],
    ) -> RelationalAttachmentObservation:
        """Compare two admitted networks with one supplied hypothetical bridge.

        The shared observer requires disjoint components and independently
        admits the component and joined fields in the model's selected domain.
        ``bridge`` orders this network's port before ``other``'s port. Complete
        component fields, the joined field and exact represented changes are
        retained. Neither network is modified; the report does not execute an
        attachment event or certify recovery or autonomous interaction.
        Its ``assess_supply(work)`` method compares declared event work with
        represented storage; a passing budget does not select an event.
        """
        if not isinstance(other, Network):
            raise TypeError("other must be a Network")
        from ..physics.relational_observations import observe_relational_attachment

        return observe_relational_attachment(
            self.G, other.G, model=model, bridge=bridge
        )

    def relational_relocation(
        self,
        model: RelationalExchangeModel,
        *,
        remove_bridge: Iterable[Hashable],
        add_bridge: Iterable[Hashable],
    ) -> RelationalRelocationObservation:
        """Observe a supplied bridge relocation without modifying this network.

        Removing the ordered old bridge must separate two nontrivial connected
        components; the missing new bridge must cross them in the same order.
        The shared observer retains both freshly admitted full fields, cuts,
        unique port cards and exact represented storage/rate changes. Its
        declared-work assessment neither executes nor selects the event and
        does not certify subsequent pattern recovery.
        """
        from ..physics.relational_observations import observe_relational_relocation

        return observe_relational_relocation(
            self.G, model=model, remove_bridge=remove_bridge, add_bridge=add_bridge
        )

    def relational_reset(
        self, after: Network, *, storage_scale: RealInput
    ) -> RelationalResetObservation:
        """Compare joint state/support storage with a supplied endpoint network.

        The shared observer retains weighted form and bare-support phase
        storage, separating state changes on the old support from support
        changes at the new state. Disconnected support and nonunit or zero
        conductances are allowed; the node order must match. Neither network
        is modified or evolved. The represented budget and declared-work
        assessment do not authenticate a named event, select its occurrence
        or certify admission to the conditional relational evolution law.
        """
        if not isinstance(after, Network):
            raise TypeError("after must be a Network")
        from ..physics.relational_observations import observe_relational_reset

        return observe_relational_reset(self.G, after.G, storage_scale=storage_scale)

    def relational_sine_pair_emission(
        self,
        reference_model: RelationalExchangeModel,
        *,
        pairs: Iterable[Iterable[Hashable]],
        pair_index: int,
        boost: RealInput,
        phase_turns: Iterable[int] | None = None,
    ) -> SinePairEmissionAssessment:
        """Assess structural AL outcomes on an exact unordered sine pair.

        The shared owner captures the conservative normalized-sine comparison
        once and uses actual AL scalar admission and clipping. It compares
        either single-member target with the common action on both members.
        This detached assessment neither executes Emission nor certifies its
        grammar, lifecycle, occurrence or admission to the native Arg runtime.
        The boost is explicit; configured default gains are not inferred.
        """
        from ..physics.relational_sine_scale import assess_sine_pair_emission

        return assess_sine_pair_emission(
            self.G,
            reference_model=reference_model,
            pairs=pairs,
            pair_index=pair_index,
            boost=boost,
            phase_turns=phase_turns,
        )

    def relational_capture(
        self, model: RelationalExchangeModel, *, cycles: Iterable[Iterable[Hashable]]
    ) -> RelationalCaptureCertificate:
        """Check the sufficient exact reflected two-ring capture theorem.

        The shared observer retains fresh native fields, exact symmetry
        defects and rigorous storage/phase-domain bounds without mutation.
        Admission concerns the conditional ideal ODE from this represented
        state. It does not establish winding-zero entry or future numerical
        execution; nearly symmetric states are never projected or repaired.
        """
        from ..physics.relational_capture import certify_relational_capture

        return certify_relational_capture(self.G, model=model, cycles=cycles)

    def relational_consensus_capture(
        self, model: RelationalExchangeModel, *, cycles: Iterable[Iterable[Hashable]]
    ) -> RelationalConsensusCaptureCertificate:
        """Bound ideal relaxation from a reflected phase-consensus preparation.

        The shared owner checks the fixed native law, support and form budget,
        then certifies entry into the protected consensus basin by structural
        time one. This detached analytic report retains its initial capture;
        it neither integrates a trajectory nor fabricates an endpoint state.
        Unavailable admission does not establish formation or instability.
        """
        from ..physics.relational_capture import certify_relational_consensus_capture

        return certify_relational_consensus_capture(self.G, model=model, cycles=cycles)

    def relational_consensus_formation_obstruction(
        self, model: RelationalExchangeModel, *, cycles: Iterable[Iterable[Hashable]]
    ) -> RelationalConsensusFormationObstruction:
        """Exclude aligned unit winding from bounded full-form phase consensus.

        The shared owner retains arbitrary form on the declared two-ring
        support and checks its fixed law and preparation budget. The analytic
        phase-storage bound holds during regular continuous existence; it
        certifies neither global continuation nor convergence to consensus.
        This observer does not evolve or project the source state.
        """
        from ..physics.relational_capture import (
            certify_relational_consensus_formation_obstruction,
        )

        return certify_relational_consensus_formation_obstruction(
            self.G, model=model, cycles=cycles
        )

    def relational_transit_capture(
        self,
        *,
        model: RelationalExchangeModel,
        cycles: Iterable[Iterable[Hashable]],
        horizon: RealInput,
        time_step: RealInput,
        order: int = 12,
        requested_sector: int | None = 1,
    ) -> RelationalTransitCertificate:
        """Enclose a conditional continuous transit into a protected basin.

        The shared owner validates its reflected two-ring model premises and
        retains rational trajectory bounds for the requested structural time
        horizon. This read-only calculation leaves the stored network intact.
        An unresolved enclosure does not establish failure of the ideal law;
        successful admission does not certify future numerical execution.
        Set requested_sector=None to classify any of the three protected basins;
        the default retains positive-twist admission only.
        """
        from ..physics.relational_transit import certify_relational_transit_capture

        return certify_relational_transit_capture(
            self.G,
            model=model,
            cycles=cycles,
            horizon=horizon,
            time_step=time_step,
            order=order,
            requested_sector=requested_sector,
        )

    def relational_local_capture(
        self,
        model: RelationalExchangeModel,
        *,
        cycles: Iterable[Iterable[Hashable]],
        target_sector: int = 1,
    ) -> RelationalLocalCaptureCertificate:
        """Check a full-state local basin without projecting approximate symmetry.

        This certificate requires two supplied five-node rings with bridges
        at matching positions zero and one, unit capacities and storage scale,
        and positive form/phase coefficients. The target sector is -1, 0 or +1.
        Exact represented form and real phase lifts are compared with the
        supplied ideal target using rigorous pi/cosine bounds. The report
        certifies sufficient ideal-law recovery from this snapshot only;
        earlier integration error and future binary64 execution are separate.
        """
        from ..physics.relational_capture import certify_relational_local_capture

        return certify_relational_local_capture(
            self.G, model=model, cycles=cycles, target_sector=target_sector
        )

    def relational_cycle_capture(
        self,
        model: RelationalExchangeModel,
        *,
        cycle: Iterable[Hashable],
        target_sector: int = 1,
    ) -> RelationalCycleCaptureCertificate:
        """Check the sufficient acute winding basin on one supplied unit C5.

        Exact phase lifts and cosine bounds test the single-ring energy
        barrier. Positive held capacities and the reference evolution law
        are admitted separately. This read-only snapshot certificate does
        not establish how the ring formed or certify a numerical trajectory.
        """
        from ..physics.relational_capture import certify_relational_cycle_capture

        return certify_relational_cycle_capture(
            self.G, model=model, cycle=cycle, target_sector=target_sector
        )

    def relational_detachment(
        self,
        model: RelationalExchangeModel,
        *,
        cycles: Iterable[Iterable[Hashable]],
        target_sector: int = 1,
    ) -> RelationalDetachmentObservation:
        """Assess removal of the two matching bridges without executing it.

        The supplied two-ring support is observed before the hypothetical
        removal; each resulting C5 is admitted and checked separately. The
        report keeps the shared event-storage ledger, changed native rates
        and independent capture evidence. It does not select a removal time,
        evolve the disconnected union or modify the network.
        """
        from ..physics.relational_capture import observe_relational_detachment

        return observe_relational_detachment(
            self.G, model=model, cycles=cycles, target_sector=target_sector
        )

    def relational_sector_geometry(
        self,
        *,
        storage_scale: RealInput,
        cycles: Iterable[Iterable[Hashable]],
        target_sector: int = 1,
    ) -> RelationalSectorGeometry:
        """Observe the two-ring acute sector and storage barrier without a law.

        Only supplied unit support, signed form, circular phase and the positive
        storage scale are consumed. Exact gap, cycle-period and energy evidence
        describes a geometric sublevel; admission does not certify any evolution,
        capacity law, forcing, convergence or creation of the pattern. The shared
        reader leaves the graph intact and does not evaluate reference rates.
        """
        from ..physics.relational_capture import observe_relational_sector_geometry

        return observe_relational_sector_geometry(
            self.G,
            storage_scale=storage_scale,
            cycles=cycles,
            target_sector=target_sector,
        )

    def relational_sector_capture(
        self,
        model: RelationalExchangeModel,
        *,
        cycles: Iterable[Iterable[Hashable]],
        target_sector: int = 1,
    ) -> RelationalSectorCaptureCertificate:
        """Check a full acute-sector energy barrier around an aligned twist.

        Exact pi-affine edge gaps and cycle periods establish the sector;
        rigorous energy bounds establish the sufficient capture sublevel.
        Strictly positive held capacities may differ by node, and any positive
        storage scale multiplies the phase barrier. Unit-capacity/storage flags
        describe the supplied model; they are not admission gates here.
        No symmetry or local-distance gate is imposed. The detached report
        concerns ideal continuation from this snapshot, not an earlier
        numerical trajectory or a revised frozen prediction.
        """
        from ..physics.relational_capture import certify_relational_sector_capture

        return certify_relational_sector_capture(
            self.G, model=model, cycles=cycles, target_sector=target_sector
        )

    def step_relational(
        self,
        model: RelationalExchangeModel,
        *,
        dt: float,
        t: float | None = None,
    ) -> RelationalExchangeStep:
        """Commit one admitted joint Euler step and return its detached evidence.

        Uses the shared relational owner, with explicit structural duration,
        held capacity/support and no clipping or operator selection. A failed
        proposal does not advance the graph. The model selects the default
        acute lift or a certified positive-resultant chamber. Its full straight
        represented proposal is checked; this is not an exact ODE certificate.
        Success records actual endpoint pressure, defects and optional rational
        chamber margins. Continuous storage loss does not certify a finite
        step's nonincrease or a physical clock.
        """
        from ..dynamics.relational import step_relational_exchange

        return step_relational_exchange(self.G, model=model, dt=dt, t=t)

    def rhythm(self) -> dict[str, Any]:
        """Read the spectrum of the separately specified graph-wave model.

        The auxiliary equation ``q'' = -L q`` assigns angular frequencies
        ``omega_k = sqrt(lambda_k)`` in its own time convention. This snapshot
        computes spectral values without observing a vibration or deriving
        that wave equation from the first-order nodal law. Spectral
        multiplicity does not by itself establish fractal structure, and
        zero pressure does not identify a beat event.

        Returns
        -------
        dict
            ``resonant_spectrum`` (leading omega_k), ``fundamental``,
            ``dominant_beat`` (smallest retained positive frequency gap),
            ``spectral_multiplicity`` (rounded eigenvalue multiplicity),
            ``vibration_energy`` (legacy name for half the spectral trace,
            not measured wave-state energy), ``n_modes``.
        """
        from ..physics.structural_diffusion import compute_emergent_pulse

        return compute_emergent_pulse(self.G)

    def resonance(self) -> dict[str, Any]:
        """Read stored structural capacities and local/global phase alignment.

        Capacity ``nu_f`` multiplies pressure in the nodal equation; it is
        not an observed oscillation frequency or a derived phase speed.
        Local synchrony and global Kuramoto order ``R`` summarize the current
        phases. They neither establish an oscillator at each node nor
        identify engine evolution with the auxiliary wave in :meth:`rhythm`.

        Returns
        -------
        dict
            ``mean_frequency``, ``frequency_spread`` (capacity statistics),
            ``phase_coherence`` (collective Kuramoto R),
            ``mean_local_resonance`` (mean local phase synchrony),
            ``resonance_gate`` (canonical default Delta phi_max),
            ``n_pulsing`` (legacy name for the number of positive capacities,
            not observed oscillators), ``n_nodes``.
        """
        from ..physics.structural_diffusion import compute_nodal_pulse

        return compute_nodal_pulse(self.G)

    def pulse_trajectory(
        self, steps: int = 8, sequence: str = "basic_activation"
    ) -> dict[str, Any]:
        """Sample synchronization along a supplied operator sequence on a copy.

        Record ``max(1, steps)`` samples, calling :meth:`evolve` once between
        consecutive samples. The caller's nodal state is not advanced;
        spectral cache bookkeeping may refresh. Samples report Kuramoto order,
        coherence and mean local phase synchrony, indexed by sequence calls.
        They do not by themselves establish periodic motion, autonomous
        emergence or long-time behavior.

        ``collective_pulse`` describes the original graph only. Its spectrum
        remains unchanged only if the relevant weighted graph operator does;
        this method does not verify that condition during the supplied word.
        ``local_leads_global`` compares selected local-0.9 and global-0.5
        thresholds using linear interpolation between samples. It is a finite
        diagnostic, not a universal local-before-global synchronization law.

        Returns
        -------
        dict
            ``phase_coherence`` (R(t)), ``coherence`` (C(t)),
            ``local_resonance`` (mean per-NFR local resonance per step);
            ``synchronizing`` (bool, R rises overall), ``delta_R`` (net change),
            ``asymptotic_R`` (legacy name for the last finite sample),
            ``local_leads_global`` (local-0.9 is reached and either precedes
            the interpolated R-0.5 crossing or R-0.5 is never observed);
            ``collective_pulse`` (original graph's auxiliary fundamental and
            frequency gap), ``steps``.
        """
        from ..gamma import kuramoto_R_psi
        from ..physics.structural_diffusion import (
            compute_emergent_pulse,
            compute_nodal_pulse,
        )

        probe = Network(copy_graph_state(self.G), name=f"{self.name}:pulse")
        r_t: list[float] = []
        c_t: list[float] = []
        local_t: list[float] = []
        for step in range(max(1, steps)):
            if step:
                probe.evolve(1, sequence=sequence)
            r = float(kuramoto_R_psi(probe.G)[0])
            c = float(probe.coherence())
            local = float(compute_nodal_pulse(probe.G)["mean_local_resonance"])
            r_t.append(r)
            c_t.append(c)
            local_t.append(local)
        # Report the original graph spectrum, without claiming it describes
        # every graph reached by the supplied operator sequence.
        pulse = compute_emergent_pulse(self.G)
        delta_r = r_t[-1] - r_t[0]
        t_local = _first_interpolated_crossing(local_t, 0.9)
        t_global = _first_interpolated_crossing(r_t, 0.5)
        local_leads = t_local is not None and (t_global is None or t_local < t_global)
        return {
            "phase_coherence": r_t,
            "coherence": c_t,
            "local_resonance": local_t,
            "synchronizing": delta_r > 0.0,
            "delta_R": delta_r,
            "asymptotic_R": r_t[-1],
            "local_leads_global": local_leads,
            "collective_pulse": {
                "fundamental": pulse["fundamental"],
                "dominant_beat": pulse["dominant_beat"],
            },
            "steps": len(r_t),
        }

    # === COMPLEX FIELD & EXTENDED ACCESS ===

    def complex_field(self) -> dict[str, Any]:
        """Compute the unified complex geometric field Psi = K_phi + i*J_phi.

        Returns
        -------
        dict[str, Any]
            psi_real (K_phi), psi_imag (J_phi), magnitude, phase arrays
            aligned with the returned nodes tuple.
        """
        if not _HAS_FIELDS:
            raise ImportError("Structural field observations are unavailable")
        arrays = compute_complex_geometric_field_arrays(self.G)
        return arrays

    def j_phi(self) -> dict:
        """Phase current J_phi per node (transport companion to K_phi)."""
        if not _HAS_FIELDS:
            raise ImportError("Structural field observations are unavailable")
        return compute_phase_current(self.G)

    def j_dnfr(self) -> dict:
        """DELTA_NFR flux J_DELTA_NFR per node."""
        if not _HAS_FIELDS:
            raise ImportError("Structural field observations are unavailable")
        return compute_dnfr_flux(self.G)

    def structural_charge(self) -> float:
        """Tetrad charge candidate ``sum_i(Phi_s(i) + K_phi(i))``.

        Its conservation must be tested on a declared trajectory; U1--U6
        validity alone does not make it an exact Noether charge.
        """
        if not _HAS_CONSERVATION:
            raise ImportError("Structural balance observations are unavailable")
        return compute_noether_charge(self.G)

    def noether_charge(self) -> float:
        """Backward-compatible alias for :meth:`structural_charge`."""
        return self.structural_charge()

    def candidate_energy(self) -> float:
        """Non-negative structural energy evaluated as a Lyapunov candidate."""
        if not _HAS_CONSERVATION:
            raise ImportError("Structural balance observations are unavailable")
        return compute_energy_functional(self.G)

    def energy(self) -> float:
        """Backward-compatible alias for :meth:`candidate_energy`."""
        return self.candidate_energy()

    def balance_alerts(self, dt: float = 1.0) -> dict[str, Any]:
        """Sample read-only finite-balance alerts between consecutive calls.

        The first call records a baseline and returns ``sample_available=False``.
        Later calls compare the current graph with the preceding diagnostic
        snapshot using the declared ``dt``. This method never evolves or
        mutates the graph.
        Residual alerts do not validate or classify U1--U6.

        Returns
        -------
        A balance-alert mapping with explicit grammar-inapplicability metadata.
        Legacy ``violations_*`` keys remain false/empty for compatibility.
        """
        if not _HAS_CONSERVATION:
            return _empty_balance_alert_report("conservation_module_unavailable")
        from ..physics.conservation import detect_grammar_violations_from_conservation

        balance = self._sample_structural_balance(dt=dt)
        if balance is None:
            return _empty_balance_alert_report("baseline_only")
        result = detect_grammar_violations_from_conservation(balance)
        result["sample_available"] = True
        return result

    def grammar_violations(self, dt: float = 1.0) -> dict[str, Any]:
        """Backward-compatible alias for :meth:`balance_alerts`.

        The legacy name is retained for callers, but the returned mapping
        always states that grammar was not assessed. Use canonical grammar
        validators on actual operator history for U1--U6 decisions.
        """
        return self.balance_alerts(dt=dt)

    # === GRAMMAR-AWARE DYNAMICS ===

    def evolve_grammar_aware(
        self,
        steps: int = 5,
        candidates: list[str] | None = None,
    ) -> Network:
        """Apply the first candidate admitted by incremental grammar checks.

        Candidate order is a supplied selection policy, not a derived law or
        a guarantee of coherence growth. Live operator preconditions remain
        separate and execution errors propagate. Nodes with no admitted
        candidate abstain. This sequential direct-glyph path does not provide
        the whole-stage rollback contract of :meth:`evolve`; earlier successful
        operations remain applied when a later operation fails.

        Parameters
        ----------
        steps : int
            Nonnegative number of passes over the network's nodes.
        candidates : list[str] | None
            Operator NAMES to consider (the canonical public identifiers,
            AGENTS.md §5). Defaults to the stabilizer-leaning set
            ['coherence', 'reception', 'resonance', 'dissonance', 'coupling'].
            Legacy glyph codes ('IL', 'EN', ...) are still accepted.

        Returns
        -------
        Network
            self (for chaining).
        """
        step_count = nonnegative_integer(steps, "steps")
        if not _HAS_GRAMMAR_DYNAMICS:
            raise ImportError("Grammar-aware dynamics are unavailable")
        if candidates is None:
            candidates = [
                "coherence",
                "reception",
                "resonance",
                "dissonance",
                "coupling",
            ]
        # Resolve the complete candidate list before any state can change,
        # through the same registered-glyph owner as direct execution.
        from ..operators import _resolve_glyph_operation, apply_glyph

        if isinstance(candidates, (str, bytes)):
            raise TNFRValueError("candidates must be a sequence of operator names")
        glyphs = [_resolve_glyph_operation(c)[0] for c in candidates]
        for _step in range(step_count):
            # A direct glyph can add children; admit those on the next pass.
            for node in tuple(self.G):
                valid = filter_candidates(self.G, node, glyphs)
                if not valid:
                    continue
                apply_glyph(self.G, node, valid[0])
        return self

    # === OPERATOR-CONTRACT AND BALANCE-ALERT MONITORING ===

    def integrity_check(self, operator_name: str = "coherence") -> dict[str, Any]:
        """Return recorded monitor evidence for one operator name.

        Calling this method attaches a monitor if needed. Evidence is produced
        only by later operator applications, where real before/after states are
        available. The method never fabricates a postcondition result from the
        current state alone.

        Parameters
        ----------
        operator_name : str
            Canonical operator name or glyph used to filter recorded reports.

        Returns
        -------
        dict[str, Any]
            Recorded postcondition results, finite balance alerts and sampled
            candidate-energy changes. ``grammar_validated`` is false because
            monitor telemetry does not replace history/state-aware validators.
            Returns an empty dict if the integrity module is unavailable.
        """
        if not _HAS_INTEGRITY:
            return {}
        if self._monitor is None:
            self._monitor = StructuralIntegrityMonitor.get(self.G)
        if self._monitor is None:
            self._monitor = StructuralIntegrityMonitor(mode=MonitorMode.OBSERVE)
            self._monitor.attach(self.G)
        from ..operators.grammar_types import glyph_function_name

        target_name = glyph_function_name(operator_name)
        reports: list[dict[str, Any]] = []
        matching = [
            report
            for report in self._monitor.summary.reports
            if glyph_function_name(report.operator) == target_name
        ]
        for report in matching[-10:]:
            reports.append(
                {
                    "node": report.node,
                    "within_monitor_policy": report.within_monitor_policy,
                    "balance_quality": report.balance_quality,
                    "balance_alerts": list(report.balance_alerts),
                    "candidate_energy_derivative": (report.candidate_energy_derivative),
                    "candidate_energy_nonincreasing": (
                        report.candidate_energy_nonincreasing
                    ),
                    "candidate_energy_within_numerical_tolerance": (
                        report.candidate_energy_within_numerical_tolerance
                    ),
                    "structural_charge_drift": report.structural_charge_drift,
                    "postcondition_evaluated": report.postcondition_evaluated,
                    "postcondition_ok": report.postcondition_ok,
                    "diagnostic_follow_up": report.diagnostic_follow_up,
                    # Backward-compatible result key.
                    "passed": report.is_healthy,
                    "details": str(report),
                }
            )
        passed_count = sum(1 for r in reports if r.get("passed", False))
        return {
            "operator": operator_name,
            "operator_name": target_name,
            "evidence_available": bool(reports),
            "nodes_checked": len(reports),
            "passed": passed_count,
            "failed": len(reports) - passed_count,
            "pass_rate": passed_count / max(len(reports), 1),
            "grammar_validated": False,
            "reports": reports,
        }

    def audit_operators(self) -> dict[str, Any]:
        """Proactively MEASURE all 13 operator-contract fidelities.

        Unlike :meth:`integrity_check` (which inspects the current network
        state), this applies each of the 13 canonical operators in its
        correct canonical context and measures whether its postcondition
        contract (AGENTS.md §Operators) is satisfied — the measured-not-
        asserted operator-fidelity audit.

        Returns
        -------
        dict[str, Any]
            ``all_satisfied`` (bool), ``n_satisfied``/``n_operators`` (int),
            ``operators`` (per-operator list of glyph/contract/context/
            satisfied/detail), and ``summary`` (str).  Empty dict if the
            integrity module is unavailable.
        """
        if not _HAS_INTEGRITY:
            return {}
        from ..physics.integrity import audit_operator_contracts

        audit = audit_operator_contracts()
        return {
            "all_satisfied": audit.all_satisfied,
            "n_operators": audit.n_operators,
            "n_satisfied": audit.n_satisfied,
            "operators": [
                {
                    "glyph": r.glyph,
                    "operator": r.operator,
                    "contract": r.contract,
                    "context": r.context,
                    "satisfied": r.satisfied,
                    "detail": r.detail,
                }
                for r in audit.results
            ],
            "summary": audit.summary(),
        }

    # === ANALYSIS ===

    def info(self) -> dict[str, Any]:
        """Detailed network information including feature availability."""
        return {
            "name": self.name,
            "nodes": len(self.G.nodes()),
            "edges": len(self.G.edges()),
            "density": self.density(),
            "coherence": self.coherence(),
            "sense_index": self.sense_index(),
            "avg_phase": self.avg_phase(),
            "is_connected": nx.is_connected(self.G),
            "has_tnfr_props": all("EPI" in self.G.nodes[n] for n in self.G.nodes()),
            "features": {
                "fields": _HAS_FIELDS,
                "conservation": _HAS_CONSERVATION,
                "integrity": _HAS_INTEGRITY,
                "grammar_dynamics": _HAS_GRAMMAR_DYNAMICS,
                "optimization": _HAS_OPTIMIZATION,
            },
        }

    # === FACTORIZATION BRIDGE ===

    def factorize(
        self,
        n: int,
        *,
        modulus: int | None = None,
        trace_certificates: bool = False,
        certificate_dir: str | None = None,
    ) -> FactorizationReport:
        """Adapt an external legacy lab result with heuristic graph alignment.

        The arithmetic input and this network are supplied independently.
        Comparing their diagnostics does not derive a shared dynamics.
        The archived repository laboratory is not loaded by this method.
        """
        return TNFR.factorize(
            n,
            modulus=modulus,
            trace_certificates=trace_certificates,
            certificate_dir=certificate_dir,
            network=self,
        )

    def primality(
        self,
        n: int,
        *,
        tolerance: float = 1e-10,
    ) -> PrimalityReport:
        """Read arithmetic primality with optional heuristic graph alignment."""
        return TNFR.primality(n, tolerance=tolerance, network=self)

    def is_prime(
        self,
        n: int,
        *,
        tolerance: float = 1e-10,
    ) -> bool:
        """Convenience boolean primality check fused with SDK bridge."""
        return self.primality(n, tolerance=tolerance).is_prime


class TNFR:
    """Static factory for instant TNFR networks.

    Main entry point for the simplified TNFR SDK.
    All methods are static for maximum convenience.

    **PHILOSOPHY**: Start creating networks immediately with zero boilerplate.
    """

    @staticmethod
    def create(
        num_nodes: int, name: str = "network", seed: int | None = None
    ) -> Network:
        """Create nodes with the supplied baseline EPI=0, nu_f=1, theta=0.

        Each node is initialized through :func:`create_nfr`. This zero-form
        preparation is an existing nodal substrate, not an absence of state.
        A later sequence can change form through its admitted operators; AL
        supplies its configured activation map when that operator executes.
        Zero cycles make no such change, and this construction does not prove
        spontaneous substrate creation or autonomous pattern formation.

        Parameters
        ----------
        num_nodes : int
            Number of nodes to anchor.
        name : str
            Optional network label.
        seed : int, optional
            Seed propagated to ``random``/``small_world``/``scale_free`` for
            topology construction. Runtime operator randomness uses the separate
            graph ``RANDOM_SEED`` setting; ``run_study`` supplies both seeds.

        Returns
        -------
        Network
            Prepared zero-form nodes, ready for topology and declared evolution.

        Examples
        --------
        >>> net = TNFR.create(10, seed=7).ring().evolve(5)
        """
        num_nodes = nonnegative_integer(num_nodes, "num_nodes")
        from ..rng import validate_seed

        seed = validate_seed(seed)
        G: nx.Graph[int] = nx.Graph()
        for i in range(num_nodes):
            create_nfr(i, graph=G, epi=0.0, vf=1.0, theta=0.0)
        return Network(G, name, seed=seed)

    @staticmethod
    def operators(name: str | None = None) -> Any:
        """Return the canonical contract catalog of the 13 structural operators.

        Reads straight from the contract source of truth
        (:mod:`tnfr.operators.operator_contracts`). Each entry exposes the
        operator's public name, internal glyph, nodal-equation channel
        (EPI/nu_f/theta/dNFR), scale (NODE/NETWORK), grammar role(s),
        canonical purpose and postcondition, and TNFR.pdf anchor -- the
        canonical structure for understanding the operator algebra. Complete
        canonical roles and compositional grammar bases are metadata, not
        verified hypotheses or permission to execute an operator.

        Parameters
        ----------
        name : str, optional
            An operator name (``"emission"``) or glyph (``"AL"``). If given,
            return only that operator's contract; otherwise all 13
            (channel-ordered).

        Returns
        -------
        dict | list[dict]
            One contract dict or the list of all 13.

        Examples
        --------
        >>> TNFR.operators("emission")["channel"]  # doctest: +SKIP
        'EPI'
        """
        from ..operators.grammar_canon import operator_role_metadata
        from ..operators.operator_contracts import contract_for, iter_contracts

        def _to_dict(c: Any) -> dict[str, Any]:
            return {
                "token": c.name,
                "name": c.english_name,
                "glyph": c.glyph,
                "channel": c.primary_channel.value,
                "scale": c.scale.value,
                **operator_role_metadata(c.name),
                "purpose": c.purpose,
                "postcondition": c.postcondition,
                "pdf_reference": c.pdf_reference,
            }

        if name is not None:
            return _to_dict(contract_for(name))
        return [_to_dict(c) for c in iter_contracts()]

    @staticmethod
    def explain_sequence(
        operators: list[str], *, context: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Validate an operator sequence and explain its canonical grammar.

        A teaching/diagnostic aid: reports each operator's grammar role and
        whether the word satisfies the implemented sequence policies. No live
        graph, operator endpoint or trajectory is assessed: U3 state admission,
        U6 telemetry and dynamical conclusions remain unassessed. Accepts
        operator names or glyph codes.

        Parameters
        ----------
        operators : list[str]
            Operator names (``["emission", "coherence", "silence"]``) or
            glyph codes (``["AL", "IL", "SHA"]``).
        context : Mapping[str, Any], optional
            Shared word-validation context, including ``compatibility_profile``
            (``"core"`` by default, or explicitly ``"legacy"``) and declared
            prior initialization. This does not supply live state evidence.

        Returns
        -------
        dict
            ``valid`` (bool), ``operators`` (ordered English display names), ``roles``
            (per-operator), U1 flags ``starts_with_generator`` /
            ``ends_with_closure``, U2 flags ``has_destabilizer`` /
            ``has_stabilizer``, and a human-readable ``message``. ``notation``
            preserves order using simple glyph codes and arrows. The actual
            ``compatibility_profile`` comes from validation metadata, or is
            ``None`` when context admission fails. Manuscript syntax remains
            unassessed; notation does not change word admission.
        """
        from ..operators.grammar_canon import (
            GRAMMAR_RULES,
            grammar_basis,
            operator_role_metadata,
        )
        from ..operators.grammar_types import (
            CLOSURES,
            DESTABILIZERS,
            GENERATORS,
            STABILIZERS,
        )
        from ..operators.operator_contracts import contract_for
        from ..validation import validate_sequence

        contracts = [contract_for(op) for op in operators]
        names = [c.name for c in contracts]
        roles = [
            {"name": c.english_name, "glyph": c.glyph, **operator_role_metadata(c.name)}
            for c in contracts
        ]
        compatibility_profile = None
        try:
            outcome = validate_sequence(names, context=context)
            compatibility_profile = outcome.metadata.get("compatibility_profile")
            valid = bool(getattr(outcome, "passed", bool(outcome)))
            summary = getattr(outcome, "summary", {}) or {}
            default_msg = "valid sequence" if valid else "invalid sequence"
            message = summary.get("message", default_msg)
        except Exception as exc:  # validation raised -> invalid
            valid = False
            message = str(exc)
        return {
            "valid": valid,
            "notation": " → ".join(c.glyph for c in contracts),
            "compatibility_profile": compatibility_profile,
            "manuscript_syntax_assessed": False,
            "validation_scope": "word_policy",
            "state_checks_assessed": False,
            "trajectory_checks_assessed": False,
            "execution_admission_assessed": False,
            "missing_evidence": [
                "live_operator_preconditions",
                "operator_endpoint_receipts",
                "aligned_potential_reference",
                "trajectory_hypotheses",
                "full_tetrad_trajectory",
                "full_state_closure",
            ],
            "grammar_basis": {
                item.rule_id: [basis.as_dict() for basis in grammar_basis(item.rule_id)]
                for item in GRAMMAR_RULES
            },
            "operators": [c.english_name for c in contracts],
            "roles": roles,
            "starts_with_generator": bool(names) and names[0] in GENERATORS,
            "ends_with_closure": bool(names) and names[-1] in CLOSURES,
            "has_destabilizer": any(n in DESTABILIZERS for n in names),
            "has_stabilizer": any(n in STABILIZERS for n in names),
            "message": message,
        }

    @staticmethod
    def template(template_name: str) -> Network:
        """Create network from pre-configured template.

        Available templates:
        - 'small': 5 nodes, ring topology
        - 'medium': 15 nodes, small-world topology
        - 'large': 50 nodes, random topology
        - 'molecule': 8 nodes, molecular-like structure
        - 'star': 10 nodes, star topology
        - 'complete': 6 nodes, complete graph

        Args:
            template_name: Template to use

        Returns:
            Pre-configured network ready to use

        Example:
            >>> mol = TNFR.template('molecule')
        """
        templates = {
            "small": lambda: TNFR.create(5).ring(),
            "medium": lambda: TNFR.create(15).ring().random(0.1),  # Small-world-like
            "large": lambda: TNFR.create(50).random(0.08),
            "molecule": lambda: TNFR.create(8).ring().random(0.2),
            "star": lambda: TNFR.create(10).star(),
            "complete": lambda: TNFR.create(6).complete(),
        }

        if template_name not in templates:
            available = ", ".join(templates.keys())
            raise TNFRValueError(
                f"Unknown template '{template_name}'.",
                context={
                    "requested": template_name,
                    "available": list(templates.keys()),
                },
                suggestion=f"Choose from: {available}",
            )

        return templates[template_name]()

    @staticmethod
    def compare(*networks: Network) -> dict[str, Any]:
        """Compare multiple networks including tetrad and conservation.

        Args:
            *networks: Networks to compare

        Returns:
            Comparison results with rankings and structural field comparison.

        Example:
            >>> comparison = TNFR.compare(net1, net2, net3)
            >>> print(comparison['ranking'])
        """
        if not networks:
            return {}

        results = []
        for i, net in enumerate(networks):
            result = net.results()
            entry: dict[str, Any] = {
                "name": net.name,
                "index": i,
                "coherence": result.coherence,
                "sense_index": result.sense_index,
                "nodes": result.nodes,
                "edges": result.edges,
                "density": result.density,
            }
            if result.conservation is not None:
                entry["structural_charge"] = result.conservation.structural_charge
                entry["candidate_energy"] = result.conservation.candidate_energy
                entry["candidate_energy_nonincreasing"] = (
                    result.conservation.candidate_energy_nonincreasing
                )
                entry["candidate_energy_within_numerical_tolerance"] = (
                    result.conservation.candidate_energy_within_numerical_tolerance
                )
                # Backward-compatible historical keys.
                entry["noether_charge"] = result.conservation.noether_charge
                entry["energy"] = result.conservation.energy
                entry["lyapunov_stable"] = result.conservation.lyapunov_stable
            results.append(entry)

        # Rank by coherence
        ranking = sorted(results, key=lambda x: x["coherence"], reverse=True)

        return {
            "results": results,
            "ranking": ranking,
            "best": ranking[0] if ranking else None,
            "worst": ranking[-1] if ranking else None,
            "count": len(networks),
        }

    @staticmethod
    def analyze(network: Network) -> dict[str, Any]:
        """One-shot comprehensive structural analysis.

        Computes coherence, sense index, full tetrad, conservation diagnostics,
        tensor invariants, emergent fields, and integrity check in a single call.

        Args:
            network: Network to analyze.

        Returns:
            Complete analysis dictionary with all available metrics.

        Example:
            >>> analysis = TNFR.analyze(net)
            >>> print(analysis['coherence'], analysis['tetrad'].summary())
        """
        result: dict[str, Any] = {
            "coherence": network.coherence(),
            "sense_index": network.sense_index(),
            "nodes": len(network.G.nodes()),
            "edges": len(network.G.edges()),
            "density": network.density(),
            "avg_phase": network.avg_phase(),
            "nodal_dynamics": network.nodal_scan(),
        }
        try:
            result["nfr"] = network.nfr()
        except Exception:
            pass
        if _HAS_FIELDS:
            result["tetrad"] = network.tetrad()
            result["tensor_invariants"] = network.tensor_invariants()
            result["emergent_fields"] = network.emergent_fields()
        if _HAS_CONSERVATION:
            result["conservation"] = network.conservation()
        if _HAS_SUBSTRATE:
            result["symplectic_substrate"] = network.symplectic_substrate()
        if _HAS_INTEGRITY:
            result["integrity"] = network.integrity_check()
        result["features"] = {
            "fields": _HAS_FIELDS,
            "conservation": _HAS_CONSERVATION,
            "symplectic_substrate": _HAS_SUBSTRATE,
            "integrity": _HAS_INTEGRITY,
            "grammar_dynamics": _HAS_GRAMMAR_DYNAMICS,
            "optimization": _HAS_OPTIMIZATION,
        }
        return result

    @staticmethod
    def factorize(
        n: int,
        *,
        modulus: int | None = None,
        trace_certificates: bool = False,
        certificate_dir: str | None = None,
        network: Network | None = None,
    ) -> FactorizationReport:
        """Adapt an externally supplied legacy lab's arithmetic report.

        The in-repository laboratory is archived and is not loaded by this
        method. The deprecated compatibility bridge requires a separately
        supplied package; it does not provide a maintained factorization service.

        The lab combines supplied Jacobi-residue graphs, spectral candidate
        heuristics, arithmetic telemetry and classical refinements/fallbacks.
        Computing that telemetry already factors ``n``; the selected modulus
        may differ from ``n``. This route is distinct from the independent
        quadratic-residue/CRT diagnostics in TNFR_NUMBER_THEORY.md §9.5.

        Independently check ``1 < d < n`` and ``n % d == 0`` for every claimed
        proper factor. The compatibility ``tnfr_certified_factors`` field is
        configured structural acceptance, not an arithmetic factor proof.
        Reported operator plans are not executed words. This application
        establishes neither autonomous factor formation nor a factoring speedup.

        Parameters
        ----------
        n : int
            Integer to factor (>1).
        modulus : int | None
            Optional Paley modulus override.
        trace_certificates : bool
            Whether to emit operator/partition certificate artifacts.
        certificate_dir : str | None
            Optional output directory for certificate artifacts.
        network : Network | None
            If provided, computes an explicitly heuristic alignment between
            the factorization telemetry and this independently supplied graph.
        """
        if not _HAS_FACTORIZATION:
            raise TNFRValueError(
                "Factorization bridge is unavailable.",
                context={"feature": "sdk.factorize", "available": False},
                suggestion=(
                    "Use the core arithmetic/spectral instruments in "
                    "theory/TNFR_NUMBER_THEORY.md. The deprecated external "
                    "factorization bridge does not load the archived repository lab."
                ),
            )

        kwargs: dict[str, Any] = {
            "modulus": modulus,
            "trace_certificates": trace_certificates,
        }
        if certificate_dir is not None:
            from pathlib import Path

            kwargs["certificate_dir"] = Path(certificate_dir)

        raw_result = legacy_factorize(n, **kwargs)
        return _build_factorization_report(raw_result, network=network)

    @staticmethod
    def primality(
        n: int,
        *,
        tolerance: float = 1e-10,
        network: Network | None = None,
    ) -> PrimalityReport:
        """Read the optional arithmetic predicate with heuristic graph alignment.

        Positive arithmetic-pressure coefficients have the exact prime zero
        set, but this numerical decision uses the supplied tolerance and
        already computed divisor/factor statistics. It does not evolve this
        network or derive primality from autonomous nodal dynamics.
        TNFR_NUMBER_THEORY.md §9.5 describes separate residue-graph diagnostics;
        :meth:`factorize` is a deprecated bridge to an external arithmetic-assisted lab.
        """
        if not _HAS_PRIMALITY:
            raise TNFRValueError(
                "Primality bridge is unavailable.",
                context={"feature": "sdk.primality", "available": False},
                suggestion=(
                    "Ensure the canonical primality module is present "
                    "(tnfr.primality + applications/primality-test in this repository)."
                ),
            )
        raw = canonical_primality_analyze(n, tolerance=tolerance)
        return _build_primality_report(n, raw, tolerance=tolerance, network=network)

    @staticmethod
    def is_prime(
        n: int,
        *,
        tolerance: float = 1e-10,
    ) -> bool:
        """Return the optional arithmetic bridge's configured primality decision."""
        return TNFR.primality(n, tolerance=tolerance).is_prime

    @staticmethod
    def primes(max_number: int = 100) -> dict[str, Any]:
        """Read prime candidates from the core arithmetic-pressure construction.

        This builds ``ArithmeticTNFRNetwork`` and reads its numerical
        zero-pressure criterion. The exact positive-weight zero set is the
        primes, but divisor/factor statistics are construction inputs; no
        autonomous evolution generates the arithmetic labels.

        Unlike :meth:`primality`, this route uses the core arithmetic network,
        not the optional standalone package. The separate residue-graph
        diagnostics in TNFR_NUMBER_THEORY.md §9.5 retain their own inputs and
        hypotheses; they are not the arithmetic-assisted :meth:`factorize`
        implementation.

        Parameters
        ----------
        max_number : int
            Largest integer to include in the arithmetic network.

        Returns
        -------
        dict
            ``max_number``, ``primes`` (sorted list) and ``count``.

        Examples
        --------
        >>> TNFR.primes(30)["primes"]  # doctest: +SKIP
        [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
        """
        from ..mathematics.number_theory import ArithmeticTNFRNetwork

        net = ArithmeticTNFRNetwork(max_number)
        candidates = net.detect_prime_candidates()
        primes = sorted(int(n) for n, _delta in candidates)
        return {
            "max_number": net.max_number,
            "primes": primes,
            "count": len(primes),
        }

    @staticmethod
    def guide() -> str:
        """Print and return the maintained SDK task and documentation map."""
        lines = [
            "TNFR SDK — Task Guide",
            "=" * 45,
            "Create support: TNFR.create(n).ring() / .path() / .random(p)",
            "Execute registered words: network.evolve(steps, sequence=name)",
            "Discover contracts: TNFR.operators() and list_sequences()",
            "Read stored state: diagnose_network(network)",
            "Run a declared study: run_study(StudySpec(...))",
            "Save a recipe/report: export_to_json(value, path)",
            "",
            "Cycles count operator words, not physical time.",
            "Diagnostics retain unavailable fields and estimator provenance.",
            "Reports are observations, not runnable checkpoints or stability proofs.",
            "",
            "Usage and reports: docs/CLI_AND_SDK.md",
            "Execution contracts: docs/API_CONTRACTS.md",
            "Field definitions: docs/STRUCTURAL_FIELDS_TETRAD.md",
            "Current examples: examples/README.md",
            "Foundations: examples/01_foundations/01_hello_world.py",
            "Operators: examples/01_foundations/04_operator_sequences.py",
            "Telemetry: examples/01_foundations/10_simplified_sdk_showcase.py",
            "Research scope and next steps: theory/README.md",
        ]
        text = "\n".join(lines)
        print(text)
        return text


# === CONVENIENT ALIASES ===

# Short aliases for power users
T = TNFR  # Even shorter: T.create(10).ring()
Net = Network  # type alias

# Export main API
__all__ = [
    "TNFR",
    "Network",
    "Results",
    "TetradSnapshot",
    "ConservationReport",
    "SymplecticReport",
    "FactorizationReport",
    "PrimalityReport",
    "NodalStateReport",
    "NodalDynamicsReport",
    "T",
    "Net",
]
