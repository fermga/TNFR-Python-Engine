"""Fluent API for simplified TNFR network creation and simulation.

This module implements the core :class:`TNFRNetwork` class that provides
a user-friendly, chainable interface for working with TNFR networks. The
API delegates execution and observations to shared engine owners; configured
operator contracts and diagnostic scope remain active.

Examples
--------
Create and simulate a simple TNFR network:

>>> network = TNFRNetwork("my_experiment")
>>> network.add_nodes(10).connect_nodes(0.3, "random")
>>> network.apply_sequence("basic_activation", repeat=5)
>>> results = network.measure()
>>> print(results.summary())

Chain operations for rapid prototyping:

>>> results = (TNFRNetwork("quick_test")
...            .add_nodes(20)
...            .connect_nodes(0.4, "ring")
...            .apply_sequence("network_sync", repeat=10)
...            .measure())
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import networkx as nx

from .._coherence_validation import validate_structural_coherence
from ..alias import get_attr
from ..config import get_config
from ..config.parsing import parse_bool
from ..constants.aliases import ALIAS_DNFR, ALIAS_EPI, ALIAS_VF
from ..constants.canonical import FRAGMENTATION_THRESHOLD as COHERENCE_FRAGMENTATION
from ..constants.canonical import HIGH_COHERENCE_THRESHOLD as COHERENCE_STRONG
from ..constants.canonical import PI as _PI
from ..constants.canonical import ZHIR_THRESHOLD_XI_CANONICAL
from ..errors import TNFRValueError
from ..mathematics.unified_numerical import NUMPY_AVAILABLE as _HAS_NUMPY
from ..mathematics.unified_numerical import np
from ..metrics.coherence import compute_coherence
from ..metrics.common import finite_mean
from ..metrics.sense_index import compute_Si
from ..rng import validate_graph_seed, validate_seed
from ..structural import create_nfr, run_sequence
from ._state import copy_graph_state, observed_mean_phase
from ._topology import (
    nonnegative_integer,
    numpy_seed,
    probability,
    ring_edges,
    small_world_edges,
)

# ---------------------------------------------------------------------------
# Canonical coherence marks for adaptive sequence selection.
#
# These are the selected C(t) telemetry policy cuts from AGENTS.md §7, reused
# from the canonical constants as a single source of truth (not fitted):
#   - COHERENCE_STRONG        = π/(π+1)  ≈ 0.7585
#   - COHERENCE_FRAGMENTATION = 1/(π+1)  ≈ 0.2415
# Adaptive selection maps the lower band to healing, the intermediate band
# to stabilization, and the upper band to exploration. The cuts select a
# workflow; they do not prove a dynamical regime or future improvement.
# ---------------------------------------------------------------------------

# Minimum compute-engine speed-up worth reporting (display-only; NOT a TNFR
# coherence threshold).
_MIN_REPORTABLE_SPEEDUP = 1.1

# High-level workflows may request Mutation while accepting a controlled
# exploration when the hard observed-rate gate cannot be certified.  The log
# is graph state so measured snapshots retain the exact decision provenance.
_MUTATION_WORKFLOW_LOG_KEY = "mutation_workflows"
_MUTATION_ABSTENTION_REASONS = frozenset(
    {
        "missing_history",
        "insufficient_history",
        "stale_physical_endpoint",
        "threshold_not_crossed",
    }
)

# Auto-optimization imports (NEW - Nov 28, 2025)
try:
    from ..dynamics.self_optimizing_engine import (
        OptimizationObjective,
        TNFRSelfOptimizingEngine,
    )
    from ..physics.fields import (
        analyze_optimization_potential,
        auto_optimize_field_computation,
        recommend_field_optimization_strategy,
    )

    _AUTO_OPTIMIZATION_AVAILABLE = True
except ImportError:
    auto_optimize_field_computation = None
    analyze_optimization_potential = None
    recommend_field_optimization_strategy = None
    TNFRSelfOptimizingEngine = None
    OptimizationObjective = None
    _AUTO_OPTIMIZATION_AVAILABLE = False

__all__ = ["TNFRNetwork", "NetworkConfig", "NetworkResults"]

# Named complete words for high-level workflows.
# Each word passes complete-word grammar validation. Live preconditions, including
# U3 phase compatibility and ZHIR evidence, remain active; U6 remains telemetry.
# No fixed C(t), Si, or health score is implied; measure the realized trajectory.
NAMED_SEQUENCES = {
    # Basic activation with a guarded expansion stage.
    "basic_activation": [
        "emission",  # AL: Initiate coherent structure
        "reception",  # EN: Stabilize incoming energy
        "coherence",  # IL: Primary stabilization (required)
        "expansion",  # VAL: Controlled growth
        "resonance",  # RA: Amplify coherent structure
        "silence",  # SHA: Sustainable pause state
    ],
    # Stabilization with expansion and recursive closure.
    "stabilization": [
        "emission",  # AL: Initiate structure
        "reception",  # EN: Gather information
        "coherence",  # IL: Stabilize
        "expansion",  # VAL: Controlled growth
        "resonance",  # RA: Amplify through network
        "recursivity",  # REMESH: Record the recursive advisory
    ],
    # Creative mutation - explicit word with a hard observed-rate gate.
    # Automatic experiments route through apply_evidence_gated_mutation so a
    # missing or stale observation becomes a reported exploration abstention.
    "creative_mutation": [
        "emission",  # AL: Initiate exploration
        "coherence",  # IL: Establish stable base
        "dissonance",  # OZ: Introduce creative tension
        "mutation",  # ZHIR: Phase transformation (after OZ)
        "coherence",  # IL: Stabilize new state
        "resonance",  # RA: Amplify new patterns
        "silence",  # SHA: Integration pause
    ],
    # Network synchronization with a Transition closure.
    "network_sync": [
        "emission",  # AL: Initiate network activity
        "reception",  # EN: Gather network state
        "coherence",  # IL: Stabilize local structure
        "coupling",  # UM: Establish phase synchronization
        "resonance",  # RA: Propagate through network
        "transition",  # NAV: Close with a controlled regime shift
    ],
    # Exploration - corrected for physics compliance
    # Pattern: stable exploration with controlled discovery
    "exploration": [
        "emission",  # AL: Begin exploration
        "reception",  # EN: Sense environment
        "coherence",  # IL: Stabilize base
        "dissonance",  # OZ: Introduce exploration tension
        "resonance",  # RA: Amplify discoveries
        "transition",  # NAV: Navigate to new state
    ],
    # Recursive consolidation with guarded expansion.
    "consolidation": [
        "recursivity",  # REMESH: Record the recursive advisory
        "reception",  # EN: Gather current state
        "coherence",  # IL: Consolidate structure
        "expansion",  # VAL: Controlled growth
        "resonance",  # RA: Amplify consolidated state
        "coherence",  # IL: Re-stabilize after expansion
        "silence",  # SHA: Sustained stable state
    ],
    # === ADVANCED OPERATOR SEQUENCES ===
    # Healing pattern - for network recovery and coherence restoration
    "healing": [
        "emission",  # AL: Restart from clean state
        "reception",  # EN: Gather current network state
        "coherence",  # IL: Primary stabilization
        "coupling",  # UM: Restore connections
        "resonance",  # RA: Harmonize network
        "coherence",  # IL: Final stabilization
        "silence",  # SHA: Sustained healing state
    ],
    # Amplification - for boosting network activity and propagation
    "amplification": [
        "emission",  # AL: Initiate high-energy state
        "coupling",  # UM: Establish strong links
        "resonance",  # RA: Primary amplification
        "coherence",  # IL: Stabilize amplified state
        "expansion",  # VAL: Controlled growth
        "resonance",  # RA: Secondary amplification
        "transition",  # NAV: Navigate to sustained state
    ],
    # Deep transformation - for major structural changes
    "deep_transformation": [
        "emission",  # AL: Fresh start
        "coherence",  # IL: Stable foundation
        "expansion",  # VAL: Increase complexity
        "coherence",  # IL: Stabilize expansion
        "dissonance",  # OZ: Transformation trigger
        "mutation",  # ZHIR: Major phase change
        "coherence",  # IL: Integrate transformation
        "resonance",  # RA: Propagate new patterns
        "silence",  # SHA: Consolidate changes
    ],
    # Network harmonization - for multi-node synchronization
    "harmonization": [
        "recursivity",  # REMESH: Record the recursive advisory
        "reception",  # EN: Sense all nodes
        "coherence",  # IL: Local stabilization
        "coupling",  # UM: Phase synchronization
        "resonance",  # RA: Network-wide harmonics
        "coherence",  # IL: Lock in harmony
        "transition",  # NAV: Maintain sync state
    ],
    # Progressive learning - for adaptive behavior development
    "progressive_learning": [
        "emission",  # AL: New learning episode
        "reception",  # EN: Gather information
        "coherence",  # IL: Initial understanding
        "expansion",  # VAL: Broaden perspective
        "coupling",  # UM: Connect concepts
        "resonance",  # RA: Reinforce learning
        "recursivity",  # REMESH: Record the recursive advisory
    ],
    # Recovery pattern - for system restoration after disruption
    "recovery": [
        "emission",  # AL: Restart core functions (U1a generator)
        "reception",  # EN: Assess current state
        "coherence",  # IL: Restore stability
        "coupling",  # UM: Rebuild connections
        "resonance",  # RA: Stabilize recovery
        "transition",  # NAV: Return to normal operation
    ],
    # Innovation catalyst - for breakthrough discovery patterns
    "innovation": [
        "transition",  # NAV: Shift to exploration mode
        "reception",  # EN: Gather diverse inputs
        "coherence",  # IL: Stable processing base
        "dissonance",  # OZ: Creative tension
        "mutation",  # ZHIR: Breakthrough transformation
        "coherence",  # IL: Stabilize new insights (required after ZHIR)
        "resonance",  # RA: Amplify stabilized innovation
        "recursivity",  # REMESH: Record the recursive advisory
    ],
    # Optimization cycle - for continuous improvement
    "optimization": [
        "recursivity",  # REMESH: Record the recursive advisory
        "reception",  # EN: Gather performance data
        "coherence",  # IL: Stabilize baseline
        "expansion",  # VAL: Explore improvements
        "contraction",  # NUL: Focus on best options
        "coherence",  # IL: Optimize selection
        "transition",  # NAV: Implement improvements
    ],
    # Fractal growth - for self-similar expansion across scales
    "fractal_growth": [
        "emission",  # AL: Seed pattern
        "coherence",  # IL: Stabilize core
        "expansion",  # VAL: First scale growth
        "coherence",  # IL: Stabilize expansion (required after VAL)
        "recursivity",  # REMESH: Record the recursive advisory
        "coupling",  # UM: Connect scales
        "resonance",  # RA: Harmonize across levels
        "silence",  # SHA: Sustained fractal state
    ],
}


def _mutation_observation_reports(graph: nx.Graph) -> list[dict[str, Any]]:
    """Read per-node Mutation certificates without altering graph state."""

    # The SDK bridge owns canonical EPI scalarization and error translation;
    # importing lazily avoids a module cycle with the Simple SDK facade.
    from .simple import _certify_sdk_mutation_trigger

    reports: list[dict[str, Any]] = []
    xi = graph.graph.get("ZHIR_THRESHOLD_XI", ZHIR_THRESHOLD_XI_CANONICAL)
    for node, node_data in graph.nodes(data=True):
        certificate = _certify_sdk_mutation_trigger(
            node=node,
            current_epi=get_attr(node_data, ALIAS_EPI, None),
            nu_f=get_attr(node_data, ALIAS_VF, None),
            delta_nfr=get_attr(node_data, ALIAS_DNFR, 0.0),
            xi=xi,
            epi_time_history=node_data.get("epi_time_history"),
            epi_history=node_data.get("epi_history"),
            legacy_epi_history=node_data.get("_epi_history"),
        )
        reason = certificate.reason
        if reason is None and not certificate.capacity_active:
            reason = "inactive_structural_frequency"
        reports.append(
            {
                "node": node,
                "gate_satisfied": (
                    certificate.threshold_gate_satisfied and certificate.capacity_active
                ),
                "capacity_active": certificate.capacity_active,
                "evidence_available": certificate.evidence_available,
                "evidence_valid": certificate.evidence_valid,
                "observed_depi_dt": certificate.observed_depi_dt,
                "threshold": certificate.xi,
                "source": certificate.source,
                "time_basis": certificate.time_basis,
                "physical_time_resolved": certificate.physical_time_resolved,
                "reason": reason,
            }
        )
    return reports


def _permitted_mutation_abstention(
    failure: TNFRValueError,
    observations: list[dict[str, Any]],
) -> str | None:
    """Return a physical abstention reason, leaving malformed data as errors."""

    malformed = [
        report
        for report in observations
        if not report["evidence_valid"]
        and report["reason"] not in _MUTATION_ABSTENTION_REASONS
    ]
    if malformed:
        return None

    preflight_reason = str(failure.context.get("reason", ""))
    if preflight_reason == "physical_mutation_evidence_would_be_stale":
        return preflight_reason
    if "requires active structural frequency" in preflight_reason:
        return "inactive_structural_frequency"

    blocked = [report for report in observations if not report["gate_satisfied"]]
    if not blocked:
        return None
    if all(
        report["reason"] in _MUTATION_ABSTENTION_REASONS
        or report["reason"] == "inactive_structural_frequency"
        for report in blocked
    ):
        return str(blocked[0]["reason"])
    return None


def _checked_node_range(values, name, validator):
    """Materialize the two consumed endpoints through their scalar owner."""
    from ..validation.input_validation import ValidationError

    if len(values) != 2:
        raise ValueError(f"{name} must contain two finite endpoints")
    try:
        low, high = (validator(value) for value in values)
    except ValidationError as exc:
        raise ValueError(f"Invalid {name}: {exc}") from exc
    if low > high:
        raise ValueError(f"{name} lower endpoint must not exceed upper endpoint")
    return low, high


@dataclass
class NetworkConfig:
    """Configuration for TNFR network creation.

    Parameters
    ----------
    random_seed : int, optional
        Seed for the local node and topology preparation stream.
    validate_invariants : bool, default=True
        Whether to validate TNFR invariants after operator application.
    auto_stabilization : bool, default=True
        Admitted legacy option. Operator words and grammar own stabilization.
    default_vf_range : tuple[float, float], default=(0.1, 1.0)
        Default range for structural frequency (νf) generation in Hz_str.
    default_epi_range : tuple[float, float], default=(0.1, 0.9)
        Default range for EPI (Primary Information Structure) generation.
    execution_seed : int or None, optional
        Native runtime seed. Defaults to the configured RANDOM_SEED (normally
        zero). Explicit None requests entropy when the runtime needs a seed.
    """

    random_seed: int | None = None
    validate_invariants: bool = True
    auto_stabilization: bool = True
    default_vf_range: tuple[float, float] = (0.1, 1.0)
    default_epi_range: tuple[float, float] = (0.1, 0.9)

    execution_seed: int | None = field(
        default_factory=lambda: get_config().get_param_with_fallback({}, "RANDOM_SEED")
    )

    def __post_init__(self) -> None:
        from ..validation.input_validation import validate_epi_value, validate_vf_value

        self.random_seed = numpy_seed(self.random_seed)
        self.execution_seed = validate_seed(self.execution_seed)
        self.validate_invariants = parse_bool(self.validate_invariants)
        self.auto_stabilization = parse_bool(self.auto_stabilization)
        self.default_vf_range = _checked_node_range(
            self.default_vf_range, "default_vf_range", validate_vf_value
        )
        self.default_epi_range = _checked_node_range(
            self.default_epi_range, "default_epi_range", validate_epi_value
        )


@dataclass
class NetworkResults:
    """Results from TNFR network simulation.

    Attributes
    ----------
    coherence : float
        Global coherence C(t) of the network.
    sense_indices : dict[str, float]
        Configured sense-index diagnostic Si for each node.
    delta_nfr : dict[str, float]
        Stored reorganization pressure ΔNFR for each node.
    graph : TNFRGraph
        Detached graph used to compute this observation.
    avg_vf : float, optional
        Average structural frequency across all nodes.
    avg_phase : float, optional
        Circular mean phase angle across all nodes, in [0, 2π).
        None when the resultant is indistinguishable from zero at precision.
    mutation_workflows : list[dict[str, Any]], optional
        Evidence-gated high-level Mutation decisions. Each record states
        whether ZHIR ran or the workflow abstained into controlled exploration.
    unified_fields_error : dict[str, str], optional
        Exception type and message when the optional unified suite failed.
        Core metric failures propagate instead of creating a partial result.
    """

    coherence: float
    sense_indices: dict[str, float]
    delta_nfr: dict[str, float]
    graph: Any  # TNFRGraph
    avg_vf: float | None = None
    avg_phase: float | None = None
    unified_fields: dict[str, Any] | None = (
        None  # Nov 28, 2025 - unified field telemetry
    )
    mutation_workflows: list[dict[str, Any]] | None = None
    unified_fields_error: dict[str, str] | None = None

    @property
    def unified_fields_available(self) -> bool:
        """Whether the optional suite completed; individual fields retain scope."""
        return bool(self.unified_fields) and self.unified_fields_error is None

    def summary(self) -> str:
        """Generate human-readable summary of network results.

        Returns
        -------
        str
            Formatted summary string with key metrics.
        """
        si_values = list(self.sense_indices.values())
        dnfr_values = list(self.delta_nfr.values())

        avg_si = finite_mean(si_values, name="Si")
        avg_dnfr = finite_mean(dnfr_values, name="DeltaNFR")

        # Unified fields summary (if available)
        unified_summary = ""
        if self.unified_fields_error is not None:
            error = self.unified_fields_error
            unified_summary = (
                "\n  • Unified Field Telemetry: unavailable "
                f"({error['type']}: {error['message']})"
            )
        elif self.unified_fields_available:
            cf = self.unified_fields.get("complex_field", {})
            correlation = cf.get("correlation")
            correlation_text = (
                "unavailable" if correlation is None else f"{correlation:.3f}"
            )
            ti = self.unified_fields.get("tensor_invariants", {})
            conservation = ti.get("conservation_quality")
            conservation_text = (
                "unavailable (single snapshot)"
                if conservation is None
                and ti.get("conservation_scope")
                == "single_snapshot_no_temporal_balance"
                else "unavailable" if conservation is None else f"{conservation:.3f}"
            )
            unified_summary = f"""
  • K_φ ↔ J_φ Correlation: {correlation_text}
  • Conservation Quality: {conservation_text}"""

        def measured_average(value: float | None, unit: str) -> str:
            return (
                "not measured or undefined"
                if value is None
                else f"{value:.3f} {unit} (computed)"
            )

        mutation_summary = ""
        if self.mutation_workflows:
            applied = sum(
                decision.get("status") == "mutation_applied"
                for decision in self.mutation_workflows
            )
            abstained = sum(
                decision.get("status") == "mutation_abstained"
                for decision in self.mutation_workflows
            )
            mutation_summary = (
                f"\n  • Mutation Workflows: {applied} applied, "
                f"{abstained} abstained"
            )

        return f"""
TNFR Network Results:
  • Coherence C(t): {self.coherence:.3f}
  • Nodes: {len(self.sense_indices)}
  • Avg Sense Index Si: {avg_si:.3f}
  • Avg ΔNFR: {avg_dnfr:.3f}
  • Avg νf: {measured_average(self.avg_vf, 'Hz_str')}
  • Avg Phase: {measured_average(self.avg_phase, 'rad')}{mutation_summary}{unified_summary}
""".strip()

    def to_dict(self) -> dict[str, Any]:
        """Export detached scalar metrics and optional-suite availability.

        Raw unified arrays and graph state remain on this result; this metric
        projection is not their JSON serialization or a resumable checkpoint.

        Returns
        -------
        dict[str, Any]
            Dictionary containing all metrics and summary statistics.
        """
        si_values = list(self.sense_indices.values())
        dnfr_values = list(self.delta_nfr.values())

        return {
            "coherence": self.coherence,
            "sense_indices": dict(self.sense_indices),
            "delta_nfr": dict(self.delta_nfr),
            "mutation_workflows": deepcopy(self.mutation_workflows or []),
            "unified_fields_available": self.unified_fields_available,
            "unified_fields_error": deepcopy(self.unified_fields_error),
            "summary_stats": {
                "node_count": len(self.sense_indices),
                "avg_si": finite_mean(si_values, name="Si"),
                "avg_delta_nfr": finite_mean(dnfr_values, name="DeltaNFR"),
                "avg_vf": self.avg_vf,
                "avg_phase": self.avg_phase,
            },
        }


class TNFRNetwork:
    """Fluent API for creating and simulating TNFR networks.

    This class provides a simplified, chainable interface for working with
    TNFR networks. All methods return ``self`` to enable method chaining.
    The API automatically handles node creation, operator validation, and
    metric computation while preserving TNFR structural invariants.

    Parameters
    ----------
    name : str, default="tnfr_network"
        Name identifier for the network.
    config : NetworkConfig, optional
        Configuration settings. If None, uses default configuration.

    Examples
    --------
    Create a network with fluent interface:

    >>> network = TNFRNetwork("experiment_1")
    >>> network.add_nodes(15).connect_nodes(0.25, "random")
    >>> network.apply_sequence("basic_activation", repeat=3)
    >>> results = network.measure()

    One-line network creation and simulation:

    >>> results = (TNFRNetwork("test")
    ...            .add_nodes(10)
    ...            .connect_nodes(0.3)
    ...            .apply_sequence("network_sync", repeat=5)
    ...            .measure())
    """

    def __init__(self, name: str = "tnfr_network", config: NetworkConfig | None = None):
        """Initialize TNFR network with given name and configuration."""
        self.name = name
        if config is not None and not isinstance(config, NetworkConfig):
            raise TypeError("config must be a NetworkConfig")
        # Consume original declared fields before any subclass copy hook can
        # coerce them or return aliased storage. Only this recipe is consumed;
        # subclass extras are not part of engine configuration.
        self._config = (
            NetworkConfig(
                random_seed=config.random_seed,
                execution_seed=config.execution_seed,
                validate_invariants=config.validate_invariants,
                auto_stabilization=config.auto_stabilization,
                default_vf_range=config.default_vf_range,
                default_epi_range=config.default_epi_range,
            )
            if config is not None
            else NetworkConfig()
        )
        self._graph: nx.Graph | None = None
        self._results: NetworkResults | None = None
        self._node_counter = 0

        # Every network owns its RNG, including unseeded and NumPy-free runs.
        if _HAS_NUMPY:
            self._rng = np.random.RandomState(self._config.random_seed)
        else:
            import random

            self._rng = random.Random(self._config.random_seed)

    def add_nodes(
        self,
        count: int,
        vf_range: tuple[float, float] | None = None,
        epi_range: tuple[float, float] | None = None,
        phase_range: tuple[float, float] = (0.0, 2.0 * _PI),  # (0, 2π)
        random_seed: int | None = None,
    ) -> TNFRNetwork:
        """Add nodes with random TNFR properties within valid ranges.

        Creates ``count`` new nodes with structural properties (EPI, νf, phase)
        randomly sampled within specified ranges. All values respect TNFR
        invariants and canonical units (νf in Hz_str, phase in radians).

        Parameters
        ----------
        count : int
            Number of nodes to create.
        vf_range : tuple[float, float], optional
            Range for structural frequency νf in Hz_str. If None, uses
            config default. Values should be positive.
        epi_range : tuple[float, float], optional
            Range for Primary Information Structure (EPI). If None, uses
            config default. Typical range is (0.1, 0.9) to avoid extremes.
        phase_range : tuple[float, float], default=(0, 2π)
            Range for phase in radians. Default covers full circle.
        random_seed : int, optional
            Override seed for this operation only. If None, uses network seed.

        Returns
        -------
        TNFRNetwork
            Self for method chaining.

        Examples
        --------
        Add nodes with default properties:

        >>> network = TNFRNetwork().add_nodes(5)

        Add nodes with custom frequency range:

        >>> network = TNFRNetwork().add_nodes(10, vf_range=(0.5, 2.0))
        """
        from ..validation.input_validation import validate_epi_value, validate_vf_value

        count = nonnegative_integer(count, "count")
        if vf_range is None:
            vf_range = self._config.default_vf_range
        if epi_range is None:
            epi_range = self._config.default_epi_range

        vf_range = _checked_node_range(vf_range, "vf_range", validate_vf_value)
        epi_range = _checked_node_range(epi_range, "epi_range", validate_epi_value)
        # Phase endpoints are finite real values; create_nfr performs wrapping.
        phase_range = _checked_node_range(
            phase_range, "phase_range", validate_epi_value
        )
        rng = self._rng
        if random_seed is not None:
            random_seed = numpy_seed(random_seed)
            if _HAS_NUMPY:
                rng = np.random.RandomState(random_seed)
            else:
                import random

                rng = random.Random(random_seed)
        if self._graph is None:
            self._graph = nx.Graph(
                RANDOM_SEED=self._config.execution_seed,
                preparation_seed=self._config.random_seed,
            )
        effective_seed = (
            self._config.random_seed if random_seed is None else random_seed
        )
        previous_count = len(self._graph)
        batch = None
        for _ in range(count):
            node_id = f"node_{self._node_counter}"
            while node_id in self._graph:
                self._node_counter += 1
                node_id = f"node_{self._node_counter}"
            vf = rng.uniform(*vf_range)
            phase = rng.uniform(*phase_range)
            epi = rng.uniform(*epi_range)
            self._graph, _ = create_nfr(
                node_id,
                graph=self._graph,
                vf=vf,
                theta=phase,
                epi=epi,
            )
            self._node_counter += 1
            if batch is None:
                preparations = self._graph.graph.setdefault("node_preparations", [])
                # A cloned or pre-existing graph may carry only a legacy seed, or none.
                if not preparations and previous_count:
                    preparations.append(
                        {
                            "count": previous_count,
                            "seed": self._graph.graph.get("preparation_seed"),
                            "stream": "unrecorded",
                        }
                    )
                # A single seed describes the nodal draws only when they agree.
                if not preparations:
                    self._graph.graph["preparation_seed"] = effective_seed
                elif self._graph.graph.get("preparation_seed") != effective_seed:
                    self._graph.graph["preparation_seed"] = None
                batch = {
                    "count": 0,
                    "seed": effective_seed,
                    "stream": "network" if random_seed is None else "call",
                }
                preparations.append(batch)
            batch["count"] += 1

        return self

    def connect_nodes(
        self,
        connection_probability: float = 0.3,
        connection_pattern: str = "random",
    ) -> TNFRNetwork:
        """Connect nodes according to specified topology pattern.

        Adds graph support using common patterns while retaining existing
        nodes and edges. This scaffolds topology; later Coupling/Resonance
        operators perform their live U3 phase checks.

        Parameters
        ----------
        connection_probability : float, default=0.3
            For random pattern: probability of edge between any two nodes.
            For small_world: rewiring probability (Watts-Strogatz model).
        connection_pattern : str, default="random"
            Topology pattern to use. Options:
            - "random": Erdős-Rényi random graph
            - "ring": Each node connects to next in circle
            - "small_world": Watts-Strogatz small-world network

        Returns
        -------
        TNFRNetwork
            Self for method chaining.

        Raises
        ------
        ValueError
            If graph has no nodes or invalid pattern specified.

        Examples
        --------
        Create random network:

        >>> network = TNFRNetwork().add_nodes(10).connect_nodes(0.3, "random")

        Create ring lattice:

        >>> network = TNFRNetwork().add_nodes(15).connect_nodes(connection_pattern="ring")

        Create small-world network:

        >>> network = TNFRNetwork().add_nodes(20).connect_nodes(0.1, "small_world")
        """
        if self._graph is None or self._graph.number_of_nodes() == 0:
            raise ValueError("No nodes in graph. Call add_nodes() first.")

        if connection_pattern not in {"random", "ring", "small_world"}:
            available = ", ".join(["random", "ring", "small_world"])
            raise ValueError(
                f"Unknown connection pattern '{connection_pattern}'. "
                f"Available: {available}"
            )
        connection_probability = probability(connection_probability)
        nodes = list(self._graph)
        if connection_pattern == "random":
            edges = [
                (u, v)
                for index, u in enumerate(nodes)
                for v in nodes[index + 1 :]
                if self._rng.random() < connection_probability
            ]
        elif connection_pattern == "ring":
            edges = ring_edges(nodes)
        else:
            k = min(len(nodes), max(4, int(len(nodes) * 0.1)))
            edges = small_world_edges(nodes, k, connection_probability, self._rng)
        self._graph.add_edges_from(edges)

        return self

    def apply_sequence(
        self,
        sequence: str | list[str],
        repeat: int = 1,
        context: dict[str, Any] | None = None,
    ) -> TNFRNetwork:
        """Apply structural operator sequence to evolve the network.

        Executes a validated sequence of TNFR operators that reorganize
        network structure according to the nodal equation ∂EPI/∂t = νf·ΔNFR(t).
        Sequences can be predefined names or custom operator lists. The
        sequence is applied to all nodes in the network.

        Parameters
        ----------
        sequence : str or list[str]
            Either a predefined sequence name or list of operator names.
            Predefined sequences:
            - "basic_activation": [emission, reception, coherence, expansion, resonance, silence]
            - "stabilization": [emission, reception, coherence, expansion, resonance, recursivity]
            - "creative_mutation": [emission, coherence, dissonance, mutation, coherence, resonance, silence]
              (explicit ZHIR request; requires usable observed-rate evidence)
            - "network_sync": [emission, reception, coherence, coupling, resonance, transition]
            - "exploration": [emission, reception, coherence, dissonance, resonance, transition]
            - "consolidation": [recursivity, reception, coherence, expansion, resonance, coherence, silence]
        repeat : int, default=1
            Number of times to apply the sequence.
        context : dict, optional
            Additional context for sequence validation (e.g. 'initial_epi_nonzero').

        Returns
        -------
        TNFRNetwork
            Self for method chaining.

        Raises
        ------
        ValueError
            If graph has no nodes or sequence name is invalid.

        Examples
        --------
        Apply predefined sequence:

        >>> network = (TNFRNetwork()
        ...            .add_nodes(10)
        ...            .connect_nodes(0.3)
        ...            .apply_sequence("basic_activation", repeat=5))

        Apply custom operator sequence:

        >>> network.apply_sequence(["emission", "reception", "coherence", "resonance", "silence"])
        """
        if self._graph is None or self._graph.number_of_nodes() == 0:
            raise ValueError("No nodes in graph. Call add_nodes() first.")

        # Expand named sequences
        if isinstance(sequence, str):
            if sequence not in NAMED_SEQUENCES:
                available = ", ".join(sorted(NAMED_SEQUENCES.keys()))
                raise ValueError(
                    f"Unknown sequence '{sequence}'. Available: {available}"
                )
            operator_list = NAMED_SEQUENCES[sequence]
        else:
            operator_list = sequence

        # The neutral executor uses atomic two-phase Jacobi stages for all
        # thirteen canonical operators. REMESH commits only its deduplicated
        # advisory; delayed EPI mixing requires the separate network operation.
        # Grammar replacements retain Gauss-Seidel graph-order reads inside
        # complete stage rollback boundaries.
        from ..operators.word_execution import run_network_sequence

        run_network_sequence(
            self._graph,
            operator_list,
            cycles=repeat,
            validate=self._config.validate_invariants,
            context=context,
        )

        return self

    def apply_evidence_gated_mutation(
        self,
        *,
        repeat: int = 1,
        mutation_sequence: str = "creative_mutation",
        abstention_sequence: str = "exploration",
        context: dict[str, Any] | None = None,
    ) -> TNFRNetwork:
        """Run Mutation only when the current observed-rate gate is executable.

        This high-level experiment protocol never creates EPI history. It
        preflights the requested ZHIR word against every node. When evidence
        is missing, stale, below threshold, or attached to inactive capacity,
        the protocol executes a complete controlled-exploration word instead
        and records the abstention. Malformed evidence and configuration still
        raise; direct :meth:`apply_sequence` calls remain strict.

        A timestamped observation can also be valid at the current state yet
        become stale if the requested word writes EPI before ZHIR. That case
        abstains rather than reusing the old secant after the hybrid jump.

        Parameters
        ----------
        repeat : int, default=1
            Non-negative number of complete workflow cycles.
        mutation_sequence : str, default="creative_mutation"
            Named sequence containing ZHIR.
        abstention_sequence : str, default="exploration"
            Complete named sequence without ZHIR, used when the gate cannot be
            certified.
        context : dict, optional
            Sequence-validation context forwarded to the executed word.

        Returns
        -------
        TNFRNetwork
            Self for method chaining. Decisions are available from measured
            ``NetworkResults.mutation_workflows`` and graph metadata.
        """

        if self._graph is None or self._graph.number_of_nodes() == 0:
            raise ValueError("No nodes in graph. Call add_nodes() first.")
        repeat = nonnegative_integer(repeat, "repeat")
        for label, sequence_name in (
            ("mutation_sequence", mutation_sequence),
            ("abstention_sequence", abstention_sequence),
        ):
            if sequence_name not in NAMED_SEQUENCES:
                available = ", ".join(sorted(NAMED_SEQUENCES))
                raise ValueError(
                    f"Unknown {label} '{sequence_name}'. Available: {available}"
                )
        if "mutation" not in NAMED_SEQUENCES[mutation_sequence]:
            raise ValueError("mutation_sequence must contain the Mutation operator")
        if "mutation" in NAMED_SEQUENCES[abstention_sequence]:
            raise ValueError("abstention_sequence must not contain Mutation")

        prior_log = self._graph.graph.get(_MUTATION_WORKFLOW_LOG_KEY, [])
        if not isinstance(prior_log, list):
            raise ValueError(
                f"{_MUTATION_WORKFLOW_LOG_KEY} must be a list when present"
            )
        if repeat == 0:
            return self

        observations = _mutation_observation_reports(self._graph)
        malformed = [
            report
            for report in observations
            if not report["evidence_valid"]
            and report["reason"] not in _MUTATION_ABSTENTION_REASONS
        ]
        if malformed:
            raise TNFRValueError(
                "Invalid evidence-gated Mutation workflow input.",
                context={"invalid_observations": malformed},
                suggestion=(
                    "Provide finite replayable samples with increasing physical "
                    "timestamps, or remove the malformed history."
                ),
            )
        from ..operators.word_execution import preflight_network_mutation_sequence

        try:
            preflight_network_mutation_sequence(
                self._graph,
                NAMED_SEQUENCES[mutation_sequence],
                cycles=repeat,
            )
        except TNFRValueError as failure:
            reason = _permitted_mutation_abstention(failure, observations)
            if reason is None:
                raise
            self.apply_sequence(
                abstention_sequence,
                repeat=repeat,
                context=context,
            )
            decision = {
                "status": "mutation_abstained",
                "requested_sequence": mutation_sequence,
                "executed_sequence": abstention_sequence,
                "cycles": repeat,
                "reason": reason,
                "observations": observations,
            }
        else:
            self.apply_sequence(
                mutation_sequence,
                repeat=repeat,
                context=context,
            )
            decision = {
                "status": "mutation_applied",
                "requested_sequence": mutation_sequence,
                "executed_sequence": mutation_sequence,
                "cycles": repeat,
                "reason": None,
                "observations": observations,
            }

        self._graph.graph[_MUTATION_WORKFLOW_LOG_KEY] = [*prior_log, decision]
        return self

    def apply_adaptive_sequence(
        self,
        base_sequence: str = "basic_activation",
        target_coherence: float = COHERENCE_STRONG,
    ) -> "TNFRNetwork":
        """Apply adaptive sequence selection based on network state.

        Selects a canonical sequence from the current coherence C(t), keyed
        on the canonical C(t) telemetry marks (AGENTS.md §7):

        - ``C < COHERENCE_FRAGMENTATION`` (~0.2415): select ``"healing"``.
        - ``COHERENCE_FRAGMENTATION <= C < target_coherence``: select
          ``"stabilization"``.
        - ``C >= target_coherence`` (default ``COHERENCE_STRONG`` ≈0.7585):
          select ``"optimization"`` (>5 nodes) or ``"innovation"``.

        Parameters
        ----------
        base_sequence : str, default="basic_activation"
            Fallback word. An empty network raises the usual sequence error.
        target_coherence : float, default=COHERENCE_STRONG
            Upper coherence mark separating consolidation from exploration;
            defaults to the canonical strong-coherence mark.

        Returns
        -------
        TNFRNetwork
            Self for method chaining.
        """
        target_coherence = validate_structural_coherence(
            target_coherence, name="target_coherence"
        )
        if self._graph is None or not self._graph:
            return self.apply_sequence(base_sequence)

        current_coherence = compute_coherence(self._graph)

        if current_coherence < COHERENCE_FRAGMENTATION:
            selected_sequence = "healing"
        elif current_coherence < target_coherence:
            selected_sequence = "stabilization"
        else:
            selected_sequence = (
                "optimization" if len(self._graph.nodes) > 5 else "innovation"
            )

        if selected_sequence == "innovation":
            return self.apply_evidence_gated_mutation(
                mutation_sequence=selected_sequence
            )
        return self.apply_sequence(selected_sequence)

    def apply_multiple_sequences(
        self, sequences: list[tuple[str, dict[str, Any] | None, int]]
    ) -> "TNFRNetwork":
        """Apply multiple sequences in order.

        Parameters
        ----------
        sequences : list[tuple[str, dict[str, Any] | None, int]]
            list of (sequence_name, context, repeat) tuples.

        Returns
        -------
        TNFRNetwork
            Self for method chaining.
        """
        for seq_name, context, repeat in sequences:
            self.apply_sequence(seq_name, context=context, repeat=repeat)
        return self

    def apply_sequence_chain(self, chain_pattern: str = "standard") -> "TNFRNetwork":
        """Apply predefined chains of sequences for complex behaviors.

        Parameters
        ----------
        chain_pattern : str, default="standard"
            type of sequence chain: "standard", "learning", "innovation", "recovery"

        Returns
        -------
        TNFRNetwork
            Self for method chaining.
        """
        chains = {
            "standard": [
                ("basic_activation", None, 1),
                ("harmonization", None, 1),
                ("optimization", None, 1),
            ],
            "learning": [
                ("basic_activation", None, 1),
                ("progressive_learning", None, 2),
                ("consolidation", None, 1),
            ],
            "innovation": [
                ("stabilization", None, 1),
                ("innovation", None, 1),
                ("amplification", None, 1),
                ("consolidation", None, 1),
            ],
            "recovery": [
                ("recovery", None, 1),
                ("healing", None, 2),
                ("harmonization", None, 1),
            ],
            "transformation": [
                ("stabilization", None, 1),
                ("deep_transformation", None, 1),
                ("healing", None, 1),
                ("consolidation", None, 1),
            ],
        }

        if chain_pattern not in chains:
            available = ", ".join(chains.keys())
            raise ValueError(
                f"Unknown chain pattern '{chain_pattern}'. Available: {available}"
            )

        for sequence_name, context, repeat in chains[chain_pattern]:
            if sequence_name in {"innovation", "deep_transformation"}:
                self.apply_evidence_gated_mutation(
                    mutation_sequence=sequence_name,
                    repeat=repeat,
                    context=context,
                )
            else:
                self.apply_sequence(
                    sequence_name,
                    context=context,
                    repeat=repeat,
                )
        return self

    def measure(self) -> NetworkResults:
        """Calculate TNFR metrics and return structured results.

        Computes coherence C(t), sense indices Si, and ΔNFR values for
        all nodes, plus aggregate statistics. The returned result contains a
        detached graph-data snapshot; subsequent evolution does not rewrite it.
        All observations run on that copy, rebuilding runtime caches without
        changing the live graph. Core metric errors propagate; a failed optional
        unified-field suite retains its error separately from measured values.
        Registered callback specs, functions and
        exact external resources accepted by the transaction boundary retain
        identity; callable objects stored as ordinary data follow Python
        deepcopy semantics and may be detached. Aliases crossing external
        resources and explicit graph-container back-references are outside the
        snapshot-independence contract.

        Returns
        -------
        NetworkResults
            Structured container with all computed metrics.

        Raises
        ------
        ValueError
            If no network has been created.

        Examples
        --------
        Measure and display results:

        >>> results = network.measure()
        >>> print(results.summary())

        Access specific metrics:

        >>> coherence = results.coherence
        >>> si_values = results.sense_indices
        """
        if self._graph is None or self._graph.number_of_nodes() == 0:
            raise ValueError("No network created. Use add_nodes() first.")

        observed_graph = copy_graph_state(self._graph)

        # Compute coherence C(t)
        coherence = compute_coherence(observed_graph)

        # Compute sense indices Si for all nodes
        si_dict = compute_Si(observed_graph, inplace=False)

        # Extract ΔNFR values
        delta_nfr_dict = {}
        for node_id in observed_graph.nodes():
            delta_nfr_dict[node_id] = get_attr(
                observed_graph.nodes[node_id], ALIAS_DNFR, 0.0
            )

        # Compute aggregate statistics
        avg_vf = finite_mean(
            (
                get_attr(data, ALIAS_VF, 0.0, strict=True, conv=lambda value: value)
                for _, data in observed_graph.nodes(data=True)
            ),
            name="nu_f",
        )
        avg_phase = observed_mean_phase(observed_graph)

        # Unified field telemetry (Nov 28, 2025 - comprehensive audit integration)
        unified_telemetry = None
        unified_error = None
        try:
            from ..physics.fields import compute_unified_telemetry

            unified_telemetry = compute_unified_telemetry(observed_graph)
        except Exception as error:
            unified_error = {"type": type(error).__name__, "message": str(error)}

        # Create and cache results
        self._results = NetworkResults(
            coherence=coherence,
            sense_indices=si_dict,
            delta_nfr=delta_nfr_dict,
            graph=observed_graph,
            avg_vf=avg_vf,
            avg_phase=avg_phase,
            unified_fields=unified_telemetry,  # New field for unified telemetry
            unified_fields_error=unified_error,
            mutation_workflows=deepcopy(
                observed_graph.graph.get(_MUTATION_WORKFLOW_LOG_KEY, [])
            ),
        )

        return self._results

    def apply_canonical_sequence(
        self,
        sequence_name: str,
        node: int | None = None,
        collect_metrics: bool = True,
    ) -> TNFRNetwork:
        """Execute an ordered recipe from ``list_canonical_sequences()``.

        The shared recipe registry owns its word and metadata. Recipe names
        and domain tags are labels, not evidence of therapeutic, cognitive or
        physical effects. Word admission does not guarantee live preconditions,
        synchronization, a bifurcation or future stability.

        Parameters
        ----------
        sequence_name : str
            Key returned by ``list_canonical_sequences()``.
        node : int, optional
            Target node; defaults to the most recently added node.
        collect_metrics : bool, default=True
            Request operator diagnostics during execution.

        Returns
        -------
        TNFRNetwork
            Self for method chaining.

        Raises
        ------
        ValueError
            If the recipe or target is unknown, or the graph is empty.

        Notes
        -----
        Execution uses the shared operator registry and ``run_sequence``.
        Ordered operators retain their grammar, history and live-state checks.
        No application-domain outcome follows from a successful invocation.
        """
        if self._graph is None or self._graph.number_of_nodes() == 0:
            raise ValueError("No nodes in graph. Call add_nodes() first.")

        # Import canonical sequences registry
        from ..operators.canonical_patterns import CANONICAL_SEQUENCES

        if sequence_name not in CANONICAL_SEQUENCES:
            available = ", ".join(sorted(CANONICAL_SEQUENCES.keys()))
            raise ValueError(
                f"Unknown canonical sequence '{sequence_name}'. "
                f"Available: {available}"
            )

        sequence = CANONICAL_SEQUENCES[sequence_name]

        # Determine target node
        if node is None:
            # Use last added node
            nodes_list = list(self._graph.nodes())
            target_node = nodes_list[-1] if nodes_list else 0
        else:
            target_node = node
            if target_node not in self._graph.nodes():
                raise ValueError(f"Node {target_node} not found in network")

        # Configure metrics collection
        self._graph.graph["COLLECT_OPERATOR_METRICS"] = collect_metrics

        # Map glyphs to operator instances via the canonical single sources:
        # grammar_types.GLYPH_TO_FUNCTION (glyph -> function name) and
        # registry.OPERATORS (function name -> operator class).
        from ..operators.grammar_types import GLYPH_TO_FUNCTION
        from ..operators.registry import OPERATORS, _ensure_loaded

        _ensure_loaded()
        operators = [OPERATORS[GLYPH_TO_FUNCTION[g]]() for g in sequence.glyphs]
        run_sequence(self._graph, target_node, operators)

        return self

    def list_canonical_sequences(
        self,
        domain: str | None = None,
        with_oz: bool = False,
    ) -> dict[str, Any]:
        """Return registered operator recipes with optional metadata filters.

        Parameters
        ----------
        domain : str, optional
            Exact domain tag. These retained labels, including ``biomedical``
            and ``cognitive``, are not validated application claims.
        with_oz : bool, default=False
            Restrict to words containing Dissonance (OZ).

        Returns
        -------
        dict
            Names mapped to ``CanonicalSequence`` records. Each record contains
            the ordered glyphs, pattern label, description, use cases, domain
            and references. Read this registry instead of copying a recipe list.

        See Also
        --------
        apply_canonical_sequence : Execute a selected recipe with live checks.
        """
        from ..operators.canonical_patterns import CANONICAL_SEQUENCES
        from ..types import Glyph

        sequences = CANONICAL_SEQUENCES.copy()

        # Filter by domain if specified
        if domain is not None:
            sequences = {
                name: seq for name, seq in sequences.items() if seq.domain == domain
            }

        # Filter by OZ presence if requested
        if with_oz:
            sequences = {
                name: seq for name, seq in sequences.items() if Glyph.OZ in seq.glyphs
            }

        return sequences

    def visualize(self, **kwargs: Any) -> TNFRNetwork:
        """Visualize the network with TNFR metrics.

        Creates a visual representation of the network showing node states
        and connections. Requires matplotlib to be installed.

        Parameters
        ----------
        **kwargs
            Additional arguments passed to visualization function.

        Returns
        -------
        TNFRNetwork
            Self for method chaining.

        Raises
        ------
        ImportError
            If matplotlib is not installed.
        ValueError
            If no network has been created.

        Notes
        -----
        This is a placeholder for future visualization functionality.
        Current implementation will raise NotImplementedError.
        """
        if self._graph is None or self._graph.number_of_nodes() == 0:
            raise ValueError("No network created. Use add_nodes() first.")

        # Compute metrics if not done yet
        if self._results is None:
            self.measure()

        # Visualization will be implemented in future PR
        raise NotImplementedError(
            "Visualization functionality will be added in a future update. "
            "Use NetworkX's drawing functions directly on network._graph for now."
        )

    def save(self, filepath: str | Path) -> TNFRNetwork:
        """Save current metadata and measurements through the shared JSON writer.

        This is the same report as ``export_to_json(self, filepath)``. It is
        not a graph checkpoint or an independently resumable execution state.
        Measurements are refreshed from the current graph before export.

        Parameters
        ----------
        filepath : str or Path
            Path where network data should be saved.

        Returns
        -------
        TNFRNetwork
            Self for method chaining.

        Raises
        ------
        ValueError
            If no network has been created.

        Notes
        -----
        Serialization is validated before atomic file replacement; a failed
        measurement or export leaves an existing destination intact.
        """
        if self._graph is None or self._graph.number_of_nodes() == 0:
            raise ValueError("No network created. Use add_nodes() first.")

        from .utils import export_to_json

        export_to_json(self, filepath)
        return self

    @property
    def graph(self) -> nx.Graph:
        """Access the underlying NetworkX graph.

        Returns
        -------
        nx.Graph
            The NetworkX graph with TNFR node attributes.

        Raises
        ------
        ValueError
            If no network has been created yet.
        """
        if self._graph is None:
            raise ValueError("No network created. Use add_nodes() first.")
        return self._graph

    def get_node_count(self) -> int:
        """Get the number of nodes in the network.

        Returns
        -------
        int
            Number of nodes.

        Raises
        ------
        ValueError
            If no network has been created.
        """
        if self._graph is None:
            raise ValueError("No network created. Use add_nodes() first.")
        return self._graph.number_of_nodes()

    def get_edge_count(self) -> int:
        """Get the number of edges in the network.

        Returns
        -------
        int
            Number of edges.

        Raises
        ------
        ValueError
            If no network has been created.
        """
        if self._graph is None:
            raise ValueError("No network created. Use add_nodes() first.")
        return self._graph.number_of_edges()

    def get_average_degree(self) -> float:
        """Get the average degree of nodes in the network.

        Returns
        -------
        float
            Average node degree.

        Raises
        ------
        ValueError
            If no network has been created.
        """
        if self._graph is None:
            raise ValueError("No network created. Use add_nodes() first.")
        if self._graph.number_of_nodes() == 0:
            return 0.0
        return 2.0 * self._graph.number_of_edges() / self._graph.number_of_nodes()

    def get_density(self) -> float:
        """Get the density of the network.

        Network density is the ratio of actual edges to possible edges.

        Returns
        -------
        float
            NetworkX density; loops and parallel edges can exceed one.

        Raises
        ------
        ValueError
            If no network has been created.
        """
        if self._graph is None:
            raise ValueError("No network created. Use add_nodes() first.")
        return float(nx.density(self._graph))

    def clone(self) -> TNFRNetwork:
        """Copy graph data and continue the current RNG in an independent network.

        Returns
        -------
        TNFRNetwork
            A new network preserving graph kind, node/key identity and nested
            data, with independent configuration and RNG state. Runtime caches
            are rebuilt. Registered callback specs, functions and exact external
            resources accepted by the transaction boundary retain identity;
            callable objects stored as ordinary data follow Python deepcopy
            semantics and may be detached. Aliases crossing external resources
            and explicit graph-container back-references are outside the
            copy-independence contract.

        Raises
        ------
        ValueError
            If no network has been created.
        """
        if self._graph is None:
            raise ValueError("No network created. Use add_nodes() first.")

        new_network = TNFRNetwork(f"{self.name}_copy", config=self._config)
        new_network._graph = copy_graph_state(self._graph)
        new_network._rng = deepcopy(self._rng)
        new_network._node_counter = self._node_counter
        return new_network

    def reset(self) -> TNFRNetwork:
        """Reset the network to empty state.

        Returns
        -------
        TNFRNetwork
            Self for method chaining.
        """
        self._graph = None
        self._results = None
        self._node_counter = 0
        return self

    # -------------------------------------------------------------------------
    # Auto-optimization methods (NEW - Nov 28, 2025)
    # -------------------------------------------------------------------------

    def analyze_optimization_potential(self) -> dict[str, Any]:
        """
        Analyze mathematical optimization potential for the current network.

        Uses unified field analysis and mathematical structure inspection
        to identify optimization opportunities automatically.

        Returns
        -------
        dict[str, Any]
            Analysis results including:
            - field_analysis: Unified field characteristics
            - optimization_recommendations: Specific strategies
            - predicted_improvements: Compatibility keys, ``None`` until measured

        Raises
        ------
        ValueError
            If no network has been created.

        Examples
        --------
        Analyze optimization opportunities:

        >>> analysis = network.analyze_optimization_potential()
        >>> print(f"Recommendations: {analysis['optimization_recommendations']}")
        >>> print(f"Evidence: {analysis['performance_evidence']}")
        """
        if self._graph is None or self._graph.number_of_nodes() == 0:
            raise ValueError("No network created. Use add_nodes() first.")

        if not _AUTO_OPTIMIZATION_AVAILABLE:
            return {
                "optimization_available": False,
                "error": "Auto-optimization engine not available",
                "field_analysis": {},
                "optimization_recommendations": [],
                "predicted_improvements": {},
                "performance_evidence": "not_measured",
            }

        try:
            analysis = analyze_optimization_potential(self._graph)
            return {"optimization_available": True, **analysis}
        except Exception as e:
            return {
                "optimization_available": False,
                "error": str(e),
                "field_analysis": {},
                "optimization_recommendations": [],
                "predicted_improvements": {},
                "performance_evidence": "not_measured",
            }

    def auto_optimize(self, operation_type: str = "network_simulation") -> TNFRNetwork:
        """
        Run the advisory field-optimization analysis for the current network.

        This method uses the self-optimizing engine to analyze the current
        network state and record an advisory optimization strategy.

        Parameters
        ----------
        operation_type : str, default="network_simulation"
            type of operation to optimize for.

        Returns
        -------
        TNFRNetwork
            Self for method chaining.

        Raises
        ------
        ValueError
            If no network has been created.

        Examples
        --------
        Apply automatic optimization:

        >>> network.auto_optimize("network_simulation")
        >>> results = network.measure()
        """
        if self._graph is None or self._graph.number_of_nodes() == 0:
            raise ValueError("No network created. Use add_nodes() first.")

        if not _AUTO_OPTIMIZATION_AVAILABLE:
            print("Warning: Auto-optimization engine not available, skipping.")
            return self

        try:
            optimization_result = auto_optimize_field_computation(
                self._graph, operation_type=operation_type
            )

            # Store optimization information for future reference
            if not hasattr(self, "_optimization_history"):
                self._optimization_history = []

            self._optimization_history.append(
                {
                    "timestamp": __import__("time").time(),
                    "operation_type": operation_type,
                    "result": optimization_result,
                }
            )

            if optimization_result.get("optimization_applied", False):
                print(
                    f"Optimization applied: {optimization_result.get('strategy_used', 'unknown')}"
                )
                improvement = optimization_result.get("performance_improvement", 1.0)
                if improvement > _MIN_REPORTABLE_SPEEDUP:
                    print(f"   Expected speedup: {improvement:.2f}x")
            else:
                print("No optimization applied (using standard computation)")

        except Exception as e:
            print(f"Warning: Auto-optimization failed: {e}")

        return self

    def learn_from_performance(
        self, performance_data: dict[str, Any] | None = None
    ) -> TNFRNetwork:
        """
        Learn optimization strategies from performance data.

        Records performance experience and updates optimization policies
        for future automatic optimization decisions.

        Parameters
        ----------
        performance_data : dict[str, Any], optional
            Performance metrics to learn from. If None, uses internal timing.

        Returns
        -------
        TNFRNetwork
            Self for method chaining.

        Examples
        --------
        Record performance learning:

        >>> network.learn_from_performance({"execution_time": 1.23, "accuracy": 0.99})
        """
        if self._graph is None or self._graph.number_of_nodes() == 0:
            raise ValueError("No network created. Use add_nodes() first.")

        if not _AUTO_OPTIMIZATION_AVAILABLE:
            return self

        try:
            # Create self-optimizing engine
            engine = TNFRSelfOptimizingEngine(
                optimization_objective=OptimizationObjective.BALANCE_ALL
            )

            # Prepare experience data
            experience_data = {
                "graph_properties": {
                    "nodes": self._graph.number_of_nodes(),
                    "edges": self._graph.number_of_edges(),
                    "density": (
                        2
                        * self._graph.number_of_edges()
                        / max(
                            1,
                            self._graph.number_of_nodes()
                            * (self._graph.number_of_nodes() - 1),
                        )
                    ),
                },
                "operation_type": "sdk_operation",
                "performance_metrics": performance_data or {},
                "timestamp": __import__("time").time(),
                "success": True,
            }

            # This would normally create and record an OptimizationExperience
            # For now, just store the learning data
            if not hasattr(self, "_learning_history"):
                self._learning_history = []

            self._learning_history.append(experience_data)

        except Exception as e:
            print(f"Warning: Performance learning failed: {e}")

        return self

    def get_optimization_recommendations(
        self, operation_type: str = "measurement"
    ) -> dict[str, Any]:
        """
        Get optimization strategy recommendations for specific operation.

        Parameters
        ----------
        operation_type : str, default="measurement"
            type of operation to get recommendations for.

        Returns
        -------
        dict[str, Any]
            Optimization recommendations and strategy analysis.

        Raises
        ------
        ValueError
            If no network has been created.
        """
        if self._graph is None or self._graph.number_of_nodes() == 0:
            raise ValueError("No network created. Use add_nodes() first.")

        if not _AUTO_OPTIMIZATION_AVAILABLE:
            return {
                "recommendations_available": False,
                "error": "Auto-optimization engine not available",
            }

        try:
            recommendations = recommend_field_optimization_strategy(
                self._graph, operation_type
            )
            return {"recommendations_available": True, **recommendations}
        except Exception as e:
            return {"recommendations_available": False, "error": str(e)}

    def export_to_dict(self) -> dict:
        """Export metadata and current measurements to dictionary format.

        This report is not a full graph-state snapshot. Measurements are
        refreshed because the public graph can change after an earlier read.

        Returns
        -------
        dict
            Dictionary with network metadata and structure.

        Raises
        ------
        ValueError
            If no network has been created.
        """
        if self._graph is None:
            raise ValueError("No network created. Use add_nodes() first.")

        self.measure()

        return {
            "name": self.name,
            "metadata": {
                "nodes": self.get_node_count(),
                "edges": self.get_edge_count(),
                "density": self.get_density(),
                "average_degree": self.get_average_degree(),
            },
            "metrics": self._results.to_dict() if self._results else None,
            "config": {
                "random_seed": self._config.random_seed,
                "preparation_seed": self.graph.graph.get("preparation_seed"),
                "node_preparations": deepcopy(
                    self.graph.graph.get("node_preparations", [])
                ),
                "execution_seed": validate_graph_seed(self.graph),
                "validate_invariants": self._config.validate_invariants,
                "vf_range": self._config.default_vf_range,
                "epi_range": self._config.default_epi_range,
            },
        }
