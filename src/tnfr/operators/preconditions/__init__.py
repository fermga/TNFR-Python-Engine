"""Precondition validators for TNFR structural operators.

Each operator has specific requirements that must be met before execution
to maintain TNFR structural invariants. This package provides validators
for each of the 13 canonical operators.

The preconditions package has been restructured to support both legacy
imports (from ..preconditions import validate_*) and new modular imports
(from ..preconditions.emission import validate_emission_strict).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...types import NodeId, TNFRGraph

from ...constants.aliases import ALIAS_DNFR, ALIAS_EPI, ALIAS_THETA, ALIAS_VF
from ...constants.canonical import VAL_MIN_EPI

__all__ = [
    "OperatorPreconditionError",
    "validate_phase_gate_u3",
    "validate_emission",
    "validate_reception",
    "validate_coherence",
    "validate_dissonance",
    "validate_coupling",
    "validate_resonance",
    "validate_silence",
    "validate_expansion",
    "validate_contraction",
    "validate_self_organization",
    "validate_mutation",
    "validate_transition",
    "validate_recursivity",
    "diagnose_coherence_readiness",
    "diagnose_resonance_readiness",
    "diagnose_mutation_readiness",
]


class OperatorPreconditionError(Exception):
    """Raised when an operator's preconditions are not met."""

    def __init__(self, operator: str, reason: str) -> None:
        """Initialize precondition error.

        Parameters
        ----------
        operator : str
            Name of the operator that failed validation
        reason : str
            Description of why the precondition failed
        """
        self.operator = operator
        self.reason = reason
        super().__init__(f"{operator}: {reason}")


from ..metrics_core import get_node_attr as _get_node_attr


def validate_emission(G: "TNFRGraph", node: "NodeId") -> None:
    """AL - Emission requires node in latent or low activation state.

    Parameters
    ----------
    G : TNFRGraph
        Graph containing the node
    node : NodeId
        Node to validate

    Raises
    ------
    OperatorPreconditionError
        If signed scalar EPI or the configured ceiling is invalid, or EPI
        reaches that ceiling
    """
    from ...alias import get_attr
    from ...types import require_finite_real_scalar_epi
    from .._argument_validation import finite_real

    try:
        epi = require_finite_real_scalar_epi(
            get_attr(
                G.nodes[node], ALIAS_EPI, 0.0, strict=True, conv=lambda value: value
            ),
            "AL stored EPI",
        )
    except (OverflowError, TypeError, ValueError) as exc:
        raise OperatorPreconditionError("Emission", str(exc)) from exc
    # Emission is meant to activate latent nodes, not boost already active ones
    # This is a soft threshold - configurable via graph metadata
    max_epi = finite_real(
        G.graph.get("AL_MAX_EPI_FOR_EMISSION", 0.8),
        operator="Emission",
        label="AL_MAX_EPI_FOR_EMISSION",
    )
    if epi >= max_epi:
        raise OperatorPreconditionError(
            "Emission", f"Node already active (EPI={epi:.3f} >= {max_epi:.3f})"
        )


def validate_reception(G: "TNFRGraph", node: "NodeId") -> None:
    """Validate the canonical stored-state admission bounds for EN.

    This compatibility entry point delegates to
    :func:`validate_reception_strict`. Isolation and an empty compatible-source
    set are valid Reception states; the operator execution path emits the one
    canonical source advisory after its temporal snapshot is available.

    Parameters
    ----------
    G : TNFRGraph
        Graph containing the node
    node : NodeId
        Node to validate

    Raises
    ------
    ValueError
        If stored EPI or signed pressure reaches its configured upper bound.
    """
    from .reception import validate_reception_strict

    validate_reception_strict(G, node)


def validate_coherence(G: "TNFRGraph", node: "NodeId") -> None:
    """Validate target state under the configured Coherence activity policy.

    Delegates to the shared signed_threshold/event_domain reader. This
    target-only check does not authorize grammar, a phase proposal or an event.

    Parameters
    ----------
    G : TNFRGraph
        Graph containing the node
    node : NodeId
        Node to validate

    Raises
    ------
    ValueError
        If the selected signed-threshold policy rejects admitted state.
    OperatorPreconditionError
        If consumed primitives or policy configuration are invalid.

    Warnings
    --------
    UserWarning
        For configured stored-pressure or isolation advisories.

    Notes
    -----
    For backward compatibility, this function maintains the same signature
    as the legacy validate_coherence but now provides enhanced validation.

    See Also
    --------
    tnfr.operators.preconditions.coherence.validate_coherence_strict : Full implementation
    """
    from .coherence import validate_coherence_strict

    validate_coherence_strict(G, node)


def diagnose_coherence_readiness(G: "TNFRGraph", node: "NodeId") -> dict:
    """Diagnose node readiness for IL (Coherence) operator.

    Reports normalized target state and the selected activity policy.
    Neighbor phases, proposal arithmetic, grammar and occurrence remain separate.

    Parameters
    ----------
    G : TNFRGraph
        Graph containing the node
    node : NodeId
        Node to diagnose

    Returns
    -------
    dict
        Diagnostic report with readiness status, check results, values, and recommendations

    See Also
    --------
    tnfr.operators.preconditions.coherence.diagnose_coherence_readiness : Full implementation
    """
    from .coherence import diagnose_coherence_readiness as _diagnose

    return _diagnose(G, node)


def validate_dissonance(G: "TNFRGraph", node: "NodeId") -> None:
    """OZ - Dissonance requires comprehensive structural preconditions.

    This function delegates to the strict validation implementation in
    dissonance.py module, which provides canonical precondition checks:

    1. Minimum coherence base (EPI >= threshold)
    2. ΔNFR not critically high (avoid overload)
    3. Sufficient νf for reorganization response
    4. No overload pattern (sobrecarga disonante)
    5. Network connectivity (warning)

    Also records an advisory readiness flag when |∂²EPI/∂t²| > τ, the same
    magnitude comparison that Mutation and Self-organization apply to their
    thresholds. The flag suggests alternative paths (ZHIR, NUL, IL, THOL); it
    admits none of them.

    Parameters
    ----------
    G : TNFRGraph
        Graph containing the node
    node : NodeId
        Node to validate

    Raises
    ------
    OperatorPreconditionError
        If critical preconditions are not met (EPI, ΔNFR, νf, overload)

    Notes
    -----
    For backward compatibility, this function maintains the same signature
    as the legacy validate_dissonance but now provides enhanced validation.

    When the acceleration magnitude exceeds the threshold, sets
    node['_bifurcation_ready'] = True and logs the event for telemetry;
    otherwise it clears the flag. The threshold resolves in the shared order of
    ``resolve_bifurcation_threshold`` with the key ``OZ_BIFURCATION_THRESHOLD``.

    See Also
    --------
    tnfr.operators.preconditions.dissonance.validate_dissonance_strict : Full implementation
    """
    import logging

    logger = logging.getLogger(__name__)

    # First, apply strict canonical preconditions
    # This validates EPI, ΔNFR, νf, overload, and connectivity
    from .dissonance import validate_dissonance_strict

    try:
        validate_dissonance_strict(G, node)
    except ValueError as e:
        # Convert ValueError to OperatorPreconditionError for backward compatibility
        raise OperatorPreconditionError(
            "Dissonance", str(e).replace("OZ precondition failed: ", "")
        )

    # Check bifurcation readiness using existing THOL infrastructure
    # Reuse _compute_epi_acceleration from SelfOrganization
    from ..definitions import SelfOrganization

    thol_instance = SelfOrganization()
    d2_epi = thol_instance._compute_epi_acceleration(G, node)

    # Get bifurcation threshold: the same order as the Dissonance metrics.
    from .._thol_config import resolve_bifurcation_threshold

    tau = resolve_bifurcation_threshold(
        G.graph, "OZ_BIFURCATION_THRESHOLD", operator="Dissonance"
    )

    # Store d²EPI for telemetry (using existing ALIAS_D2EPI)
    from ...alias import set_attr
    from ...constants.aliases import ALIAS_D2EPI

    set_attr(G.nodes[node], ALIAS_D2EPI, d2_epi)

    # The magnitude is compared, as in Mutation, Self-organization and the
    # cascade diagnostic: a strong deceleration crosses the threshold too.
    if abs(d2_epi) > tau:
        # Mark node as bifurcation-ready
        G.nodes[node]["_bifurcation_ready"] = True
        logger.info(
            f"Node {node}: bifurcation threshold exceeded "
            f"(|∂²EPI/∂t²|={abs(d2_epi):.3f} > τ={tau}). "
            f"Alternative structural paths suggested."
        )
    else:
        # Clear flag if previously set
        G.nodes[node]["_bifurcation_ready"] = False


def validate_phase_gate_u3(
    G: "TNFRGraph",
    node: "NodeId",
    operator: str,
    *,
    potential_partner: "NodeId | None" = None,
    potential_scope: str = "isolated",
) -> None:
    """U3 hard invariant: UM/RA require phase-compatible participants.

    Canonical Invariant #2 / grammar U3: Coupling and Resonance are admissible
    only under the resonance condition ``|wrap(φ_i − φ_j)| ≤ Δφ_max`` with the
    canonical gate ``DELTA_PHI_MAX = π/2``.  This check runs unconditionally
    before any state mutation and **raises** (it is not a warning and cannot be
    disabled via ``VALIDATE_OPERATOR_PRECONDITIONS``).

    An ordinary runtime target must have at least one neighbour within the effective
    gate; otherwise the operator would be a no-op or couple/propagate into
    destructive phase opposition. ``UM_MAX_PHASE_DIFF`` may tighten the UM
    gate but cannot widen the hard graph limit.
    UM additionally admits a supplied isolated ``potential_partner`` through
    its shared domain reader, alongside any compatible outgoing neighbors.
    The supplied partner must itself pass U3. RA consumes realized support.
    The explicit ``disjoint_components`` scope instead admits nontrivial
    disconnected components and checks all relations incident to phase writers.
    """
    from ...alias import get_attr
    from .._coupling_potential import _resolve_potential_scope
    from .._phase_gate import U3PhaseGateError, resolve_u3_phase_neighbors

    potential_scope = _resolve_potential_scope(potential_scope, potential_partner)
    operator_code = "UM" if str(operator).casefold() in {"um", "coupling"} else "RA"

    if potential_partner is not None:
        if operator_code != "UM":
            raise OperatorPreconditionError(
                operator, "potential partners are admitted only by Coupling"
            )
        from .._coupling_potential import resolve_potential_coupling

        try:
            resolve_potential_coupling(
                G, node, potential_partner, potential_scope=potential_scope
            )
        except (TypeError, ValueError) as exc:
            raise OperatorPreconditionError(
                operator, f"U3 potential pair: {exc}"
            ) from exc
        return

    def phase(candidate: "NodeId") -> object:
        return get_attr(
            G.nodes[candidate],
            ALIAS_THETA,
            None,
            strict=True,
            conv=lambda value: value,
        )

    try:
        resolve_u3_phase_neighbors(
            G.graph,
            phase(node),
            G.neighbors(node),
            phase_getter=phase,
            operator_code=operator_code,
        )
    except U3PhaseGateError as exc:
        raise OperatorPreconditionError(operator, f"U3 phase gate: {exc}") from exc


def _coupling_activity_policy(
    graph_attributes: Mapping[str, object],
) -> tuple[float, float]:
    """Admit the selected UM activity minima without applying any event.

    This reader owns the existing defaults, not the public switch that selects
    their validation. Both minima are finite nonnegative real magnitudes;
    equality and a supplied zero minimum remain admitted.
    """
    from .._argument_validation import finite_real

    min_epi, min_vf = (
        finite_real(
            graph_attributes.get(key, default),
            operator="Coupling",
            label=key,
            lower=0.0,
        )
        for key, default in (("UM_MIN_EPI", 0.05), ("UM_MIN_VF", 0.01))
    )
    return min_epi, min_vf


def validate_coupling(
    G: "TNFRGraph",
    node: "NodeId",
    *,
    potential_partner: "NodeId | None" = None,
    potential_scope: str = "isolated",
) -> None:
    """Apply the selected activity policy and mandatory U3 phase gate.

    Activity thresholds are configured admission, not criteria establishing
    NFR existence or formation. This validator checks:

    1. **Graph connectivity**: At least one other node exists for coupling
    2. **EPI magnitude**: Absolute signed form reaches the selected minimum
    3. **Structural frequency**: Nonnegative capacity reaches its selected minimum
    4. **Phase compatibility** (MANDATORY): Existing participants and the explicit UM partner

    Configuration Parameters
    ------------------------
    UM_MIN_EPI : float, default 0.05
        Minimum EPI magnitude required for coupling
    UM_MIN_VF : float, default 0.01
        Minimum structural frequency required for coupling
    UM_STRICT_PHASE_CHECK : bool
        Retained as legacy configuration only. It cannot disable the hard U3
        runtime invariant.
    UM_MAX_PHASE_DIFF : float, default π/2
        Maximum phase difference for compatible coupling (radians)

    Parameters
    ----------
    G : TNFRGraph
        Graph containing the node
    node : NodeId
        Node to validate
    potential_partner : NodeId, optional
        Explicit isolated partner for UM creation. Target and partner meet
        the activity policy; the target may already have other neighbors.
        Supplied access does not imply an existing edge.

    Raises
    ------
    OperatorPreconditionError
        If node state is unsuitable for coupling:
        - Graph has no other nodes
        - EPI below threshold
        - Structural frequency below threshold
        - No phase-compatible neighbors

    Notes
    -----
    Phase compatibility is mandatory and cannot be disabled by legacy flags.
    The selected numerical policy and both consumed coordinates are admitted
    before threshold comparisons. Invalid authoritative aliases cannot fall
    through to another alias or become a diagnostic magnitude projection.

    Examples
    --------
    >>> from tnfr.structural import create_nfr
    >>> from tnfr.operators.preconditions import validate_coupling
    >>>
    >>> # Active node with an actual phase-compatible neighbor
    >>> import networkx as nx
    >>> G = nx.path_graph(2)
    >>> nx.set_node_attributes(G, 0.15, "EPI")
    >>> nx.set_node_attributes(G, 0.50, "nu_f")
    >>> nx.set_node_attributes(G, 0.0, "theta")
    >>> validate_coupling(G, 0)

    An isolated node without an explicit potential partner fails even with
    adequate EPI/capacity. A word-level UM token alone supplies no partner.

    See Also
    --------
    Coupling : UM operator that uses this validation
    AGENTS.md : Invariant #2 (phase check mandatory)
    UNIFIED_GRAMMAR_RULES.md : U3 derivation

    [Legacy: Previously referenced EMERGENT_GRAMMAR_ANALYSIS.md RC3]
    """
    from .._coupling_potential import _resolve_potential_scope

    potential_scope = _resolve_potential_scope(potential_scope, potential_partner)
    # Basic graph check - at least one other node required
    if G.number_of_nodes() <= 1:
        raise OperatorPreconditionError(
            "Coupling", "Graph has no other nodes to couple with"
        )

    _validate_coupling_activity(G, node)
    if potential_partner is not None:
        # Admit identifiers and pair domain before reading the partner state.
        validate_phase_gate_u3(
            G,
            node,
            "Coupling",
            potential_partner=potential_partner,
            potential_scope=potential_scope,
        )
        _validate_coupling_activity(G, potential_partner)
    else:
        validate_phase_gate_u3(G, node, "Coupling")


def _validate_coupling_activity(G: "TNFRGraph", node: "NodeId") -> None:
    """Apply existing signed-form/capacity minima to one consumed participant."""

    from ...alias import get_attr
    from ...types import require_finite_real_scalar_epi
    from .._argument_validation import finite_node_real

    min_epi, min_vf = _coupling_activity_policy(G.graph)
    try:
        epi = require_finite_real_scalar_epi(
            get_attr(
                G.nodes[node], ALIAS_EPI, 0.0, strict=True, conv=lambda value: value
            ),
            "UM stored EPI",
        )
    except (OverflowError, TypeError, ValueError) as exc:
        raise OperatorPreconditionError("Coupling", str(exc)) from exc
    vf = finite_node_real(
        G.nodes[node],
        ALIAS_VF,
        0.0,
        operator="Coupling",
        label="UM stored nu_f",
        lower=0.0,
    )

    # Inclusive magnitude policy; no form-origin or activity convention changes.
    if abs(epi) < min_epi:
        raise OperatorPreconditionError(
            "Coupling",
            f"Node EPI too low for coupling (|EPI|={abs(epi):.3f} < {min_epi:.3f})",
        )

    # Node must have structural frequency capacity
    if vf < min_vf:
        raise OperatorPreconditionError(
            "Coupling", f"Structural frequency too low (νf={vf:.3f} < {min_vf:.3f})"
        )


def validate_resonance(G: "TNFRGraph", node: "NodeId") -> None:
    """RA - Resonance requires comprehensive canonical preconditions.

    This function delegates to the strict validation implementation in
    resonance.py module, which provides canonical precondition checks:

    1. Coherent source EPI (minimum structural form)
    2. Network connectivity (edges for propagation)
    3. Phase compatibility with neighbors (synchronization)
    4. Controlled dissonance (stable resonance state)
    5. Sufficient νf (propagation capacity)

    Parameters
    ----------
    G : TNFRGraph
        Graph containing the node
    node : NodeId
        Node to validate

    Raises
    ------
    ValueError
        If critical preconditions are not met (EPI, connectivity, νf, ΔNFR)

    Warnings
    --------
    UserWarning
        For suboptimal conditions (phase misalignment, isolated node)

    Notes
    -----
    For backward compatibility, this function maintains the same signature
    as the legacy validate_resonance but now provides enhanced validation.

    Typical canonical sequences that satisfy RA preconditions:
    - UM → RA: Coupling followed by propagation
    - AL → RA: Emission followed by propagation
    - IL → RA: Coherence stabilized then propagated

    See Also
    --------
    tnfr.operators.preconditions.resonance.validate_resonance_strict : Full implementation
    """
    from .resonance import validate_resonance_strict

    validate_resonance_strict(G, node)


def diagnose_resonance_readiness(G: "TNFRGraph", node: "NodeId") -> dict:
    """Diagnose node readiness for RA (Resonance) operator.

    Provides comprehensive diagnostic report with readiness status and
    actionable recommendations for RA operator application.

    Parameters
    ----------
    G : TNFRGraph
        Graph containing the node
    node : NodeId
        Node to diagnose

    Returns
    -------
    dict
        Diagnostic report with readiness status, check results, values, and recommendations

    See Also
    --------
    tnfr.operators.preconditions.resonance.diagnose_resonance_readiness : Full implementation
    """
    from .resonance import diagnose_resonance_readiness as _diagnose

    return _diagnose(G, node)


def validate_silence(G: "TNFRGraph", node: "NodeId") -> None:
    """Admit nonnegative capacity at or above the configured SHA floor.

    Equality is allowed, including zero capacity when the floor is zero.
    This optional policy does not promise a strictly positive reduction.

    Parameters
    ----------
    G : TNFRGraph
        Graph containing the node
    node : NodeId
        Node to validate

    Raises
    ------
    OperatorPreconditionError
        If capacity or the configured floor is invalid, capacity is negative,
        or capacity is below the floor
    """
    from .._argument_validation import finite_node_real, finite_real

    vf = finite_node_real(
        G.nodes[node], ALIAS_VF, 0.0, operator="Silence", label="nu_f", lower=0.0
    )
    min_vf = finite_real(
        G.graph.get("SHA_MIN_VF", 0.01), operator="Silence", label="SHA_MIN_VF"
    )
    if vf < min_vf:
        raise OperatorPreconditionError(
            "Silence",
            f"Structural frequency already minimal (νf={vf:.3f} < {min_vf:.3f})",
        )


def validate_expansion(G: "TNFRGraph", node: "NodeId") -> None:
    """Validate the optional VAL state and network-size policies.

    These configured thresholds supplement scalar admission and grammar.
    They are supplied policies, not consequences of the nodal identity or
    certificates of growth, identity preservation or subsequent stability.

    Parameters
    ----------
    G : TNFRGraph
        Graph containing the node
    node : NodeId
        Node to validate

    Raises
    ------
    OperatorPreconditionError
        If any precondition fails:
        - Structural frequency at maximum
        - Stored ΔNFR below its configured minimum
        - Signed EPI below its configured minimum
        - (Optional) Network at capacity

    Configuration Parameters
    ------------------------
    VAL_MAX_VF : float, default 10.0
        Maximum structural frequency threshold
    VAL_MIN_DNFR : float, default 1e-6
        Inclusive lower bound on stored signed pressure
    VAL_MIN_EPI : float, default 1/(2π) ≈ 0.159
        Inclusive lower bound on signed scalar EPI
    VAL_CHECK_NETWORK_CAPACITY : bool, default False
        Enable network capacity validation
    VAL_MAX_NETWORK_SIZE : int, default 1000
        Maximum network size if capacity checking enabled

    Examples
    --------
    >>> from tnfr.structural import create_nfr
    >>> from tnfr.operators.preconditions import validate_expansion
    >>>
    >>> # Valid node for expansion
    >>> G, node = create_nfr("expanding", epi=0.5, vf=2.0)
    >>> G.nodes[node]['delta_nfr'] = 0.1  # Positive ΔNFR
    >>> validate_expansion(G, node)  # Passes
    >>>
    >>> # Invalid: negative ΔNFR
    >>> G.nodes[node]['delta_nfr'] = -0.1
    >>> validate_expansion(G, node)  # Raises OperatorPreconditionError

    See Also
    --------
    Expansion : VAL operator implementation
    validate_contraction : Separate NUL admission policies
    """
    from ...alias import get_attr
    from .._argument_validation import (
        finite_node_real,
        finite_real,
        nonnegative_integer,
        strict_bool,
    )
    from .._epi_domain import require_real_scalar_epi

    operator = "Expansion"
    max_vf = finite_real(
        G.graph.get("VAL_MAX_VF", 10.0), operator=operator, label="VAL_MAX_VF"
    )
    min_dnfr = finite_real(
        G.graph.get("VAL_MIN_DNFR", 1e-6), operator=operator, label="VAL_MIN_DNFR"
    )
    min_epi = finite_real(
        G.graph.get("VAL_MIN_EPI", VAL_MIN_EPI),
        operator=operator,
        label="VAL_MIN_EPI",
    )
    check_capacity = strict_bool(
        G.graph.get("VAL_CHECK_NETWORK_CAPACITY", False),
        operator=operator,
        label="VAL_CHECK_NETWORK_CAPACITY",
    )
    max_network_size = (
        nonnegative_integer(
            G.graph.get("VAL_MAX_NETWORK_SIZE", 1000),
            operator=operator,
            label="VAL_MAX_NETWORK_SIZE",
        )
        if check_capacity
        else None
    )
    vf = finite_node_real(
        G.nodes[node], ALIAS_VF, 0.0, operator=operator, label="nu_f", lower=0.0
    )
    dnfr = finite_node_real(
        G.nodes[node], ALIAS_DNFR, 0.0, operator=operator, label="DeltaNFR"
    )
    epi = require_real_scalar_epi(
        get_attr(G.nodes[node], ALIAS_EPI, 0.0, strict=True, conv=lambda value: value),
        operator=operator,
        label="target EPI state",
    )
    if vf >= max_vf:
        raise OperatorPreconditionError(
            "Expansion",
            f"Structural frequency at maximum (νf={vf:.3f} >= {max_vf:.3f}). "
            f"Node at reorganization capacity limit.",
        )

    if dnfr < min_dnfr:
        raise OperatorPreconditionError(
            "Expansion",
            f"Stored ΔNFR is below the configured VAL minimum "
            f"(ΔNFR={dnfr:.3f} < {min_dnfr:.3f}).",
        )

    if epi < min_epi:
        raise OperatorPreconditionError(
            "Expansion",
            f"EPI is below the configured VAL minimum "
            f"(EPI={epi:.3f} < {min_epi:.3f}).",
        )

    if check_capacity:
        assert max_network_size is not None
        current_size = G.number_of_nodes()
        if current_size >= max_network_size:
            raise OperatorPreconditionError(
                "Expansion",
                f"Network at capacity (n={current_size} >= {max_network_size}). "
                f"Cannot support further expansion. set VAL_CHECK_NETWORK_CAPACITY=False to disable.",
            )


def validate_contraction(G: "TNFRGraph", node: "NodeId") -> None:
    """Validate the optional NUL capacity, signed-form and density policies.

    The density proxy is ``abs(stored_pressure) / max(EPI, 1e-9)``. Its
    threshold is a supplied policy, not a derived collapse or safety bound.
    Passing these checks neither makes NUL an inverse of VAL nor proves
    storage reduction, identity preservation or future stability.

    Parameters
    ----------
    G : TNFRGraph
        Graph containing the node
    node : NodeId
        Node to validate

    Raises
    ------
    OperatorPreconditionError
        If any precondition fails:
        - Structural frequency at minimum
        - Signed EPI below its configured minimum
        - Density proxy above its configured maximum

    Configuration Parameters
    ------------------------
    NUL_MIN_VF : float, default 0.1
        Minimum structural frequency threshold
    NUL_MIN_EPI : float, default 0.1
        Inclusive lower bound on signed scalar EPI
    NUL_MAX_DENSITY : float, default 10.0
        Maximum density threshold (ρ = |ΔNFR| / max(EPI, ε))

    Examples
    --------
    >>> from tnfr.structural import create_nfr
    >>> from tnfr.operators.preconditions import validate_contraction
    >>>
    >>> # Valid node for contraction
    >>> G, node = create_nfr("contracting", epi=0.5, vf=1.0)
    >>> G.nodes[node]['delta_nfr'] = 0.2
    >>> validate_contraction(G, node)  # Passes
    >>>
    >>> # Invalid: EPI too low
    >>> G, node = create_nfr("too_small", epi=0.05, vf=1.0)
    >>> validate_contraction(G, node)  # Raises OperatorPreconditionError
    >>>
    >>> # Invalid: density too high
    >>> G, node = create_nfr("over_compressed", epi=0.1, vf=1.0)
    >>> G.nodes[node]['delta_nfr'] = 2.0  # High ΔNFR
    >>> validate_contraction(G, node)  # Raises OperatorPreconditionError

    See Also
    --------
    Contraction : NUL operator implementation
    validate_expansion : Separate VAL admission policies
    """
    from ...alias import get_attr
    from .._argument_validation import finite_node_real, finite_real
    from .._epi_domain import require_real_scalar_epi

    operator = "Contraction"
    min_vf = finite_real(
        G.graph.get("NUL_MIN_VF", 0.1), operator=operator, label="NUL_MIN_VF"
    )
    min_epi = finite_real(
        G.graph.get("NUL_MIN_EPI", 0.1), operator=operator, label="NUL_MIN_EPI"
    )
    max_density = finite_real(
        G.graph.get("NUL_MAX_DENSITY", 10.0),
        operator=operator,
        label="NUL_MAX_DENSITY",
    )
    vf = finite_node_real(
        G.nodes[node], ALIAS_VF, 0.0, operator=operator, label="nu_f", lower=0.0
    )
    dnfr = finite_node_real(
        G.nodes[node], ALIAS_DNFR, 0.0, operator=operator, label="DeltaNFR"
    )
    epi = require_real_scalar_epi(
        get_attr(G.nodes[node], ALIAS_EPI, 0.0, strict=True, conv=lambda value: value),
        operator=operator,
        label="target EPI state",
    )
    if vf <= min_vf:
        raise OperatorPreconditionError(
            "Contraction",
            f"Structural frequency at minimum (νf={vf:.3f} <= {min_vf:.3f})",
        )

    if epi < min_epi:
        raise OperatorPreconditionError(
            "Contraction",
            f"EPI is below the configured NUL minimum "
            f"(EPI={epi:.3f} < {min_epi:.3f}).",
        )

    epsilon = 1e-9
    density = finite_real(
        abs(dnfr) / max(epi, epsilon),
        operator=operator,
        label="NUL density proxy",
    )
    if density > max_density:
        raise OperatorPreconditionError(
            "Contraction",
            f"NUL density proxy exceeds its configured maximum "
            f"(ρ={density:.3f} > {max_density:.3f}).",
        )


def validate_self_organization(G: "TNFRGraph", node: "NodeId") -> None:
    """Check the shared optional THOL prerequisites without execution writes.

    This compatibility validator no longer records mutation context or a
    predicted no-birth flag. Such telemetry belongs to a successful public
    operator commit. Passing this gate does not establish grammar admission,
    acceleration threshold crossing, or complete hierarchy-birth readiness.
    """
    from .self_organization import validate_self_organization_strict

    validate_self_organization_strict(G, node)


def validate_mutation(G: "TNFRGraph", node: "NodeId") -> None:
    """Validate the canonical ZHIR gate and optional U4b preconditions.

    The implementation is centralized in ``preconditions.mutation``.  The
    signed, strict ``dEPI/dt > xi`` trigger is always enforced; configurable
    U4b checks supplement the grammar layer when explicitly enabled.
    """
    from .mutation import validate_mutation_strict

    validate_mutation_strict(G, node)


def _transition_precondition_parameters(
    G: "TNFRGraph",
) -> tuple[float, float, float, bool]:
    """Admit the same NAV policy at direct, public and staged boundaries."""
    from .._argument_validation import finite_real, strict_bool

    thresholds = tuple(
        finite_real(
            G.graph.get(key, default), operator="Transition", label=key, lower=0.0
        )
        for key, default in (
            ("NAV_MIN_VF", 0.01),
            ("NAV_MAX_DNFR", 1.0),
            ("NAV_MIN_EPI_FROM_LATENCY", 0.05),
        )
    )
    strict = strict_bool(
        G.graph.get("NAV_STRICT_SEQUENCE_CHECK", False),
        operator="Transition",
        label="NAV_STRICT_SEQUENCE_CHECK",
    )
    return thresholds[0], thresholds[1], thresholds[2], strict


def validate_transition(G: "TNFRGraph", node: "NodeId") -> None:
    """Validate NAV's configured state and optional sequence policy.

    The historical transition role appears in TNFR.pdf §2.2.1, pp. 121-124.
    These numerical thresholds and warnings are implementation policies, not
    a derivation of stable transition from that source or the nodal identity:

    1. **Minimum νf**: Structural frequency must exceed threshold
    2. **Controlled ΔNFR**: |ΔNFR| must be below maximum for stable transition
    3. **Regime validation**: Warns if transitioning from deep latency (EPI < 0.05)
    4. **Sequence compatibility** (optional): Warns if NAV applied after incompatible operators

    Configuration Parameters
    ------------------------
    NAV_MIN_VF : float, default 0.01
        Minimum structural frequency for transition
    NAV_MAX_DNFR : float, default 1.0
        Maximum |ΔNFR| for stable transition
    NAV_STRICT_SEQUENCE_CHECK : bool, default False
        Enable strict sequence compatibility checking
    NAV_MIN_EPI_FROM_LATENCY : float, default 0.05
        Minimum EPI for smooth transition from latency

    Parameters
    ----------
    G : TNFRGraph
        Graph containing the node
    node : NodeId
        Node to validate

    Raises
    ------
    OperatorPreconditionError
        If node lacks necessary dynamics for transition:
        - νf below minimum threshold
        - |ΔNFR| exceeds maximum threshold (unstable state)

    Warnings
    --------
    UserWarning
        For suboptimal but valid conditions:
        - Transitioning from deep latency (EPI < 0.05)
        - NAV applied after incompatible operator (when strict checking enabled)

    Notes
    -----
    The checks bound stored pressure and capacity under the supplied policy.
    Passing them does not prove stability of the event or its continuation.
    Latency and predecessor warnings are advisory, not a replacement for live
    grammar. Invalid consumed values are rejected before any warning or write.

    Examples
    --------
    >>> from tnfr.structural import create_nfr
    >>> from tnfr.operators.preconditions import validate_transition
    >>>
    >>> # Valid transition - controlled state
    >>> G, node = create_nfr("test", epi=0.5, vf=0.6)
    >>> G.nodes[node]['delta_nfr'] = 0.3  # Controlled ΔNFR
    >>> validate_transition(G, node)  # Passes
    >>>
    >>> # Invalid - ΔNFR too high
    >>> G.nodes[node]['delta_nfr'] = 1.5
    >>> validate_transition(G, node)  # Raises OperatorPreconditionError

    See Also
    --------
    Transition : NAV operator implementation
    validate_coherence : IL preconditions for ΔNFR reduction
    TNFR.pdf : §2.2.1, pp. 121-124, historical transition role
    """
    import warnings

    from ...alias import get_attr
    from ...types import require_finite_real_scalar_epi
    from .._argument_validation import finite_node_real, strict_bool
    from ..grammar_debt import require_replayable_history

    min_vf, max_dnfr, min_epi_from_latency, strict_sequence = (
        _transition_precondition_parameters(G)
    )
    data = G.nodes[node]
    vf = finite_node_real(
        data, ALIAS_VF, 0.0, operator="Transition", label="nu_f", lower=0.0
    )
    dnfr = finite_node_real(
        data, ALIAS_DNFR, 0.0, operator="Transition", label="DeltaNFR"
    )
    # Preserve the public NAV scalar-form error type for every entry point.
    epi = require_finite_real_scalar_epi(
        get_attr(data, ALIAS_EPI, 0.0, strict=True, conv=lambda value: value),
        "NAV stored EPI",
    )
    latent = strict_bool(
        data.get("latent", False), operator="Transition", label="latent"
    )
    history = data.get("glyph_history", []) if strict_sequence else ()
    if strict_sequence:
        if history is None:
            raise OperatorPreconditionError(
                "Transition", "glyph_history must not be None"
            )
        try:
            require_replayable_history(history)
        except (TypeError, ValueError) as exc:
            raise OperatorPreconditionError("Transition", str(exc)) from exc

    # All consumed state and policy have been admitted before semantic checks.
    if vf < min_vf:
        raise OperatorPreconditionError(
            "Transition",
            f"Structural frequency too low (νf={vf:.3f} < {min_vf:.3f})",
        )

    # Pressure is signed; the configured policy bounds its magnitude.
    if abs(dnfr) > max_dnfr:
        raise OperatorPreconditionError(
            "Transition",
            f"ΔNFR too high for stable transition (|ΔNFR|={abs(dnfr):.3f} > {max_dnfr}). "
            f"Apply IL (Coherence) first to reduce reorganization pressure.",
        )

    if latent and epi < min_epi_from_latency:
        # Warning: transitioning from deep latency
        warnings.warn(
            f"Node {node} in deep latency (EPI={epi:.3f} < {min_epi_from_latency:.3f}). "
            f"Consider AL (Emission) before NAV for smoother activation.",
            UserWarning,
            stacklevel=2,
        )

    # This predecessor warning is a supplied policy, separate from grammar.
    if strict_sequence:
        if history:
            from ..grammar import glyph_function_name

            last_op = glyph_function_name(history[-1]) if history else None

            # Configured advisory predecessors; no optimality theorem is implied.
            valid_predecessors = {
                "emission",  # AL → NAV (activation-transition)
                "coherence",  # IL → NAV (stable-transition)
                "silence",  # SHA → NAV (latency-transition)
                "self_organization",  # THOL → NAV (bifurcation-transition)
            }

            if last_op and last_op not in valid_predecessors:
                warnings.warn(
                    f"NAV applied after {last_op}. "
                    f"More coherent after: {', '.join(sorted(valid_predecessors))}",
                    UserWarning,
                    stacklevel=2,
                )


def validate_recursivity(G: "TNFRGraph", node: "NodeId") -> None:
    """Require enough support to record a meaningful REMESH advisory.

    Parameters
    ----------
    G : TNFRGraph
        Graph containing the node
    node : NodeId
        Node to validate

    Raises
    ------
    OperatorPreconditionError
        If the configured minimum is not a nonnegative integer or the network
        is too small for a REMESH advisory
    """
    from .._argument_validation import nonnegative_integer

    # The advisory represents a network-scale request.
    min_nodes = nonnegative_integer(
        G.graph.get("REMESH_MIN_NODES", 2),
        operator="Recursivity",
        label="REMESH_MIN_NODES",
    )
    if G.number_of_nodes() < min_nodes:
        raise OperatorPreconditionError(
            "Recursivity",
            f"Network too small for remesh (n={G.number_of_nodes()} < {min_nodes})",
        )


# Import diagnostic functions from modular implementations
from .mutation import diagnose_mutation_readiness  # noqa: E402
