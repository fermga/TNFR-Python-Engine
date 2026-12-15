"""TNFR Canonical Operator-Contract Specification — the single source of truth.

This module records the **contracts** of the 13 registered structural
operators: named event effects on node state and their declared postconditions.
Continuous intervals obey ``∂EPI/∂t = νf · ΔNFR`` separately. An event's finite
state change is not a continuous rate or a derivation of its occurrence.

It is the contract-layer companion of :mod:`grammar_canon` (which owns the U1-U6
*grammatical role* layer). Together they classify each operator; live admission,
secondary writes and atomic-stage scope remain execution-path contracts:

    grammar_canon      → U1-U6 roles    (generator / stabilizer / destabilizer …)
    operator_contracts → state effects  (which nodal channel, which direction)

Executable evidence and historical references
----------------------------------------------
The executable ground truth of an operator contract is **the direct effect the
glyph has on the node state** — the deterministic mutation applied by the
``_op_*`` handlers in :mod:`tnfr.operators`. That mutation must remain
compatible with the declared hybrid execution; the nodal equation alone does
not determine all four state-channel updates. ``pdf_reference`` retains the
historical source. ``nodal_expression`` describes the current event and its
scope, rather than repeating a source formula as an unproved rate theorem.
Here a prime in an event expression denotes the post-event value, not a time
derivative. Auxiliary writes can differ between direct glyphs, public classes
and atomic stages; this metadata does not replace those path contracts.

The unifying structure (synergies)
-----------------------------------
The 13 operators distribute across the **four nodal-equation state channels**
(the structural triad EPI/νf/θ plus the pressure ΔNFR). This partition exposes:

  * the **dual-lever** (example 37): the νf channel = capacity lever,
    the ΔNFR channel = pressure lever;
  * the **tetrad read-out relation** (example 39): at fixed topology Φ_s is a
    linear aggregation of ΔNFR, while θ determines |∇φ| and K_φ. ξ_C is a
    nonlinear, state- and topology-dependent correlation estimate and has no
    one-to-one primary operator channel.

Channel partition (primary channel per operator)
------------------------------------------------
    EPI      (the form)                  : Emission, Reception, Resonance,
                                            Recursivity
    νf       (frequency / mobility)       : Silence, Expansion, Contraction
    θ        (phase → |∇φ|, K_φ)          : Coupling, Mutation
    ΔNFR     (pressure → Φ_s)             : Coherence, Dissonance,
                                            Self-organization, Transition

Scale partition (U5 operational fractality)
-------------------------------------------
A second, orthogonal axis is the invocation/target **scale**. Recursivity is
registered at NETWORK scale; the other twelve use NODE targets. This does not
count all mutated nodes or monopolize operational fractality: THOL creates
nested forms, and bidirectional UM can modify neighboring state.

    NODE     : the twelve operators with a node target; their contracts may
               include neighbor effects or child creation.
    NETWORK  : Recursivity (REMESH) — the multi-scale echo. Its node-level call
               is advisory; its canonical effect is the network-scale temporal
               EPI recurrence ``EPI_new = (1-α)²·EPI(t) + α(1-α)·EPI(t-τ_l) +
               α·EPI(t-τ_g)`` (``apply_network_remesh``) plus topological
               base-from-fiber regeneration (``apply_topological_remesh``). Its
               fixed-parameter history surrogate has a conditional Cesàro
               fixed-point projection (N15,
               theory/REMESH_INFINITY_DERIVATION.md); this is not the literal
               runtime τ_g→∞ limit of ``apply_network_remesh``. REMESH is an EPI
               operator (it echoes the form across time/scale), distinguished
               from Emission/Reception/Resonance only by its NETWORK scale —
               a U5 implementation, not the whole U5 requirement.

Public naming
-------------
The lowercase English token is the canonical public executable identifier
(``emission``, ``reception``, ``coherence``, …). ``english_name`` stores the
title-case public class name (Emission, Reception, SelfOrganization, …), while
``glyph`` stores the internal symbolic code (AL, EN, IL, …). Contract lookup
accepts all three layers without conflating their roles. ``display_name`` is
the reader-facing name that documents and tables use; it differs from the
class name only where that name joins two words (Self-organization).

Self-consistency
----------------
:func:`verify_contract_consistency` asserts that the materialised contracts agree
with the canonical glyph↔name mapping in :mod:`grammar_types` and that the
primary-channel partition matches the dual-lever / nodal-channel structure.
The agreement is pinned by ``tests/operators/test_operator_contracts.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from ..config.operator_names import (
    COHERENCE,
    CONTRACTION,
    COUPLING,
    DISSONANCE,
    EMISSION,
    EXPANSION,
    MUTATION,
    RECEPTION,
    RECURSIVITY,
    RESONANCE,
    SELF_ORGANIZATION,
    SILENCE,
    TRANSITION,
)
from .grammar_types import FUNCTION_TO_GLYPH

__all__ = [
    "StateChannel",
    "OperatorScale",
    "EffectDirection",
    "ContractContext",
    "OperatorContract",
    "ContractIdentifiabilityCertificate",
    "OPERATOR_CONTRACTS",
    "contract_for",
    "iter_contracts",
    "operators_in_channel",
    "operators_at_scale",
    "english_name",
    "contract_identifiability_certificate",
    "verify_contract_consistency",
]


class StateChannel(Enum):
    """A state variable of the nodal equation ``∂EPI/∂t = νf · ΔNFR``.

    The structural triad (EPI form, νf frequency, θ phase) plus the structural
    pressure ΔNFR. Every canonical operator's primary effect lands on exactly
    one of these four channels.
    """

    EPI = "EPI"  # the form itself
    NU_F = "nu_f"  # structural frequency / mobility (capacity lever)
    THETA = "theta"  # phase → |∇φ| (1st order), K_φ (2nd order)
    DELTA_NFR = "delta_nfr"  # structural pressure → Φ_s (0th order)


class OperatorScale(Enum):
    """Invocation/target scale, orthogonal to the primary state channel.

    REMESH alone is registered at NETWORK scale. NODE does not limit writes
    to one node: UM can change neighbors and THOL can create children.
    """

    NODE = "node"  # invocation has a node target; auxiliary writes may extend it
    NETWORK = "network"  # multi-scale echo (REMESH): temporal + topological


class EffectDirection(Enum):
    """Nominal classification of the primary effect, not a mode-free bound.

    The admitted mode and branch-specific postcondition govern each event.
    For example, OZ's INCREASE label describes amplification; finite jitter
    can decrease pressure magnitude. These labels do not replace endpoint
    checks or assert a direction for the subsequent continuous evolution.
    """

    INCREASE = "increase"  # ordered event effect; not a continuous rate
    DECREASE = "decrease"  # ordered event effect; not a continuous rate
    PRESERVE = "preserve"  # channel held at the event
    REORGANIZE = "reorganize"  # channel reshaped toward a target (mix/sync)
    TRANSFORM = "transform"  # channel transformed under separate admission


class ContractContext(Enum):
    """Declared observation scope of a registered postcondition.

    Actual event writes and the selected read-out determine the check. A
    stored-pressure postcondition need not survive constitutive refresh;
    the context label is not a physical or dynamical theorem.
    """

    NETWORK = "network"  # graph fixture; each observable has its own event boundary
    NODE = "node"  # node-local channel (e.g. local OZ pressure)
    IDENTITY = "identity"  # structural identity (EPI sign/kind preserved)
    PHASE = "phase"  # phase channel (θ transformed)
    STATE = "state"  # any state variable changed (regime shift)
    ADVISORY = "advisory"  # node request; delayed network execution has its own probe


# Diagnostic relation between each channel and the structural-field tetrad.
# ξ_C is deliberately absent from any one-to-one assignment: it depends on the
# complete pressure field, topology and the estimator branch.
_CHANNEL_TETRAD = {
    StateChannel.EPI: "no unique tetrad component; effects require state recomputation",
    StateChannel.NU_F: "no direct tetrad component; νf sets evolution rate",
    StateChannel.THETA: "|∇φ| (1st), K_φ (2nd) — phase gradient/curvature",
    StateChannel.DELTA_NFR: "Φ_s — linear source aggregation at fixed topology",
}

# Reader-facing names that differ from the public class name.
_DISPLAY_NAMES = {"SelfOrganization": "Self-organization"}

# Dual-lever arm each channel corresponds to (synergy with example 37).
_CHANNEL_LEVER = {
    StateChannel.EPI: "form",
    StateChannel.NU_F: "capacity (νf lever)",
    StateChannel.THETA: "phase",
    StateChannel.DELTA_NFR: "pressure (ΔNFR lever)",
}


@dataclass(frozen=True, slots=True)
class OperatorContract:
    """Canonical contract of one structural operator.

    Attributes
    ----------
    name : str
        Canonical lowercase public executable identifier (e.g. ``"emission"``).
    english_name : str
        Title-case public class name (e.g. ``"Emission"``); ``display_name``
        gives the reader-facing form.
    glyph : str
        Internal symbolic glyph code (e.g. ``"AL"``).
    purpose : str
        One-line canonical purpose of the operator.
    primary_channel : StateChannel
        The nodal-equation state channel the operator primarily acts on.
    primary_direction : EffectDirection
        Nominal primary-effect classification; the admitted mode and explicit
        postcondition determine the actual branch's guarantee.
    scale : OperatorScale
        The scale at which the operator acts (NODE for twelve operators,
        NETWORK for the U5 fractality operator REMESH).
    postcondition : str
        The verifiable postcondition (the invariant form of the direct effect).
    context : ContractContext
        Where the contract canonically manifests.
    nodal_expression : str
        Current event effect with its scope; not a continuous-time theorem
        or a verbatim historical quotation. A prime means post-event state.
    pdf_reference : str
        The TNFR.pdf section anchoring the operator.
    """

    name: str
    english_name: str
    glyph: str
    purpose: str
    primary_channel: StateChannel
    primary_direction: EffectDirection
    scale: OperatorScale
    postcondition: str
    context: ContractContext
    nodal_expression: str
    pdf_reference: str

    @property
    def tetrad_field(self) -> str:
        """Describe the channel's scoped relation to tetrad diagnostics.

        This compatibility property is descriptive. It does not assert that
        the tetrad reconstructs an operator or the complete graph state.
        """
        return _CHANNEL_TETRAD[self.primary_channel]

    @property
    def lever(self) -> str:
        """The dual-lever arm (example 37) of the primary channel."""
        return _CHANNEL_LEVER[self.primary_channel]

    @property
    def display_name(self) -> str:
        """Reader-facing operator name for documents, tables and messages.

        ``english_name`` is the public class name and stays the identifier
        that certificates and lookups compare. The two differ only where the
        class name joins two words.
        """
        return _DISPLAY_NAMES.get(self.english_name, self.english_name)


@dataclass(frozen=True, slots=True)
class ContractIdentifiabilityCertificate:
    """Equivalence classes induced by observable contract features.

    This is a structural identifiability result for the declared feature set,
    not an empirical classifier of engine trajectories.
    """

    features: tuple[str, ...]
    signature_groups: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]
    uniquely_identifiable: tuple[str, ...]
    ambiguous_groups: tuple[tuple[str, ...], ...]
    all_operators_identifiable: bool
    claim_status: str


# ════════════════════════════════════════════════════════════════════════════
# THE CANONICAL CONTRACTS — single source of truth (13 operators)
# Ground truth for executable effects: the direct ``_op_*`` state mutation,
# checked for compatibility with the nodal equation and anchored to TNFR.pdf
# §2.2.1 formal expressions. The handler is an operator realization, not the
# complete nodal dynamics. Contracts are ordered by their primary channel.
# ════════════════════════════════════════════════════════════════════════════

OPERATOR_CONTRACTS: dict[str, OperatorContract] = {
    # ── EPI channel (the form): Emission, Reception, Resonance ──────────────
    EMISSION: OperatorContract(
        name=EMISSION,
        english_name="Emission",
        glyph="AL",
        purpose="Activates an EPI from a latent state (founding emission).",
        primary_channel=StateChannel.EPI,
        primary_direction=EffectDirection.INCREASE,
        scale=OperatorScale.NODE,
        postcondition="EPI not decreased; νf, phase and ΔNFR unchanged",
        context=ContractContext.NETWORK,
        nodal_expression=(
            "AL: EPI' = clip(EPI + boost); νf, ΔNFR and phase unchanged; "
            "no positive continuous-rate assertion"
        ),
        pdf_reference="TNFR.pdf §2.2.1 (1) A'L — Emisión fundacional",
    ),
    RECEPTION: OperatorContract(
        name=RECEPTION,
        english_name="Reception",
        glyph="EN",
        purpose="Blends local EPI with the current neighbour EPI field.",
        primary_channel=StateChannel.EPI,
        primary_direction=EffectDirection.REORGANIZE,
        scale=OperatorScale.NODE,
        postcondition=(
            "Immediate operator-local C(t) unchanged; ΔNFR and dEPI unchanged"
        ),
        context=ContractContext.NETWORK,
        nodal_expression=(
            "EN: EPI' = clip((1-mix)·EPI + mix·neighbor_mean); "
            "stored ΔNFR and dEPI unchanged"
        ),
        pdf_reference="TNFR.pdf §2.2.1 (2) E'N — Recepción estructural",
    ),
    RESONANCE: OperatorContract(
        name=RESONANCE,
        english_name="Resonance",
        glyph="RA",
        purpose="Blends compatible neighbours' EPI into the target while preserving its identity.",
        primary_channel=StateChannel.EPI,
        primary_direction=EffectDirection.REORGANIZE,
        scale=OperatorScale.NODE,
        postcondition="EPI structural identity (sign/kind) preserved",
        context=ContractContext.IDENTITY,
        nodal_expression=(
            "RA: U3-compatible EPI blend preserving sign/kind; "
            "direct-path νf amplification and phase writes are conditional"
        ),
        pdf_reference="TNFR.pdf §2.2.1 R'A — Resonancia",
    ),
    # ── νf channel (frequency/mobility, capacity arm): SHA, VAL, NUL ────────
    SILENCE: OperatorContract(
        name=SILENCE,
        english_name="Silence",
        glyph="SHA",
        purpose="Attenuates νf while preserving EPI at the event (structural latency).",
        primary_channel=StateChannel.NU_F,
        primary_direction=EffectDirection.DECREASE,
        scale=OperatorScale.NODE,
        postcondition="νf not increased; EPI, ΔNFR and phase unchanged during SHA",
        context=ContractContext.NETWORK,
        nodal_expression=(
            "SHA: νf'=α νf, EPI'=EPI; later unforced ∂EPI/∂t=0 " "requires νf·ΔNFR=0"
        ),
        pdf_reference="TNFR.pdf §2.2.1 SH'A — Silencio",
    ),
    EXPANSION: OperatorContract(
        name=EXPANSION,
        english_name="Expansion",
        glyph="VAL",
        purpose="Scales reorganization capacity (νf) without a state-dimension claim.",
        primary_channel=StateChannel.NU_F,
        primary_direction=EffectDirection.INCREASE,
        scale=OperatorScale.NODE,
        postcondition="νf not decreased (capacity added)",
        context=ContractContext.NETWORK,
        nodal_expression="VAL: νf' ≥ νf; no state-dimension increase follows",
        pdf_reference="TNFR.pdf §2.2.1 VA'L — Expansión",
    ),
    CONTRACTION: OperatorContract(
        name=CONTRACTION,
        english_name="Contraction",
        glyph="NUL",
        purpose="Reduces capacity and scales pressure magnitude under its configured map.",
        primary_channel=StateChannel.NU_F,
        primary_direction=EffectDirection.DECREASE,
        scale=OperatorScale.NODE,
        postcondition="νf not increased (capacity removed)",
        context=ContractContext.NETWORK,
        nodal_expression="NUL: νf' ≤ νf; ΔNFR' = densification_factor·ΔNFR",
        pdf_reference="TNFR.pdf §2.2.1 NU'L — Contracción",
    ),
    # ── θ channel (phase → |∇φ|, K_φ): Coupling, Mutation ───────────────────
    COUPLING: OperatorContract(
        name=COUPLING,
        english_name="Coupling",
        glyph="UM",
        purpose="Couples compatible phases with optional stored-pressure relief.",
        primary_channel=StateChannel.THETA,
        primary_direction=EffectDirection.REORGANIZE,
        scale=OperatorScale.NODE,
        postcondition="EPI preserved; stored |ΔNFR| not increased at the event",
        context=ContractContext.NETWORK,
        nodal_expression="UM ⇒ φᵢ(t) → φⱼ(t) (phase synchronization)",
        pdf_reference="TNFR.pdf §2.2.1 U'M — Acoplamiento",
    ),
    MUTATION: OperatorContract(
        name=MUTATION,
        english_name="Mutation",
        glyph="ZHIR",
        purpose="Transforms the phase regime θ → θ' at a structural threshold.",
        primary_channel=StateChannel.THETA,
        primary_direction=EffectDirection.TRANSFORM,
        scale=OperatorScale.NODE,
        postcondition="θ transformed (θ → θ')",
        context=ContractContext.PHASE,
        nodal_expression="ZHIR ⇒ θ → θ' when ΔEPI/Δt > ξ",
        pdf_reference="TNFR.pdf §2.2.1 Z'HIR — Mutación",
    ),
    # ── ΔNFR channel (pressure → Φ_s, count arm): IL, OZ, THOL, NAV ─────────
    COHERENCE: OperatorContract(
        name=COHERENCE,
        english_name="Coherence",
        glyph="IL",
        purpose="Stabilizes form by reducing |ΔNFR| (negative feedback).",
        primary_channel=StateChannel.DELTA_NFR,
        primary_direction=EffectDirection.DECREASE,
        scale=OperatorScale.NODE,
        postcondition="|ΔNFR| not increased and C(t) not decreased",
        context=ContractContext.NETWORK,
        nodal_expression=(
            "IL: ΔNFR' = factor·ΔNFR, 0 ≤ factor < 1; "
            "no future-flow convergence assertion"
        ),
        pdf_reference="TNFR.pdf §2.2.1 (3) I'L — Coherencia estructural",
    ),
    DISSONANCE: OperatorContract(
        name=DISSONANCE,
        english_name="Dissonance",
        glyph="OZ",
        purpose="Amplifies local |ΔNFR| or applies configured finite jitter.",
        primary_channel=StateChannel.DELTA_NFR,
        primary_direction=EffectDirection.INCREASE,
        scale=OperatorScale.NODE,
        postcondition=(
            "local |ΔNFR| not decreased in amplification mode; "
            "finite pressure in jitter mode"
        ),
        context=ContractContext.NODE,
        nodal_expression=(
            "OZ: local |ΔNFR| not decreased in amplification mode; "
            "no continuous acceleration or bifurcation assertion"
        ),
        pdf_reference="TNFR.pdf §2.2.1 O'Z — Disonancia",
    ),
    SELF_ORGANIZATION: OperatorContract(
        name=SELF_ORGANIZATION,
        english_name="SelfOrganization",
        glyph="THOL",
        purpose="Reorganizes parent pressure from EPI history and can create nested sub-EPIs.",
        primary_channel=StateChannel.DELTA_NFR,
        primary_direction=EffectDirection.REORGANIZE,
        scale=OperatorScale.NODE,
        postcondition=(
            "parent EPI, nu_f and phase fixed; DeltaNFR follows signed "
            "acceleration; nested child creation preserves parent identity"
        ),
        context=ContractContext.NETWORK,
        nodal_expression=(
            "THOL: ΔNFR' = ΔNFR + κ·a_history; "
            "child creation is a separate configured public-operator path"
        ),
        pdf_reference="TNFR.pdf §2.2.1 T'HOL — Autoorganización",
    ),
    TRANSITION: OperatorContract(
        name=TRANSITION,
        english_name="Transition",
        glyph="NAV",
        purpose="Controlled regime shift, retargeting ΔNFR toward a νf-aligned state.",
        primary_channel=StateChannel.DELTA_NFR,
        primary_direction=EffectDirection.REORGANIZE,
        scale=OperatorScale.NODE,
        postcondition="state changed (νf, θ, or ΔNFR)",
        context=ContractContext.STATE,
        nodal_expression="NAV ⇒ ΔNFR → νf-aligned (regime transition)",
        pdf_reference="TNFR.pdf §2.2.1 NA'V — Transición",
    ),
    # ── EPI channel at NETWORK scale (U5 fractality): Recursivity ──────────────
    RECURSIVITY: OperatorContract(
        name=RECURSIVITY,
        english_name="Recursivity",
        glyph="REMESH",
        purpose="Echoes the form (EPI) across time and scale (operational "
        "fractality, U5).",
        primary_channel=StateChannel.EPI,
        primary_direction=EffectDirection.REORGANIZE,
        scale=OperatorScale.NETWORK,
        postcondition="node-level advisory; network effect = EPI mixed toward "
        "temporal/multi-scale history",
        context=ContractContext.ADVISORY,
        nodal_expression=(
            "REMESH network map: EPI_raw = (1-α)²·EPI(t) "
            "+ α(1-α)·EPI(t-τ_l) + α·EPI(t-τ_g); EPI'=clip(EPI_raw)"
        ),
        pdf_reference="TNFR.pdf §2.2.1 RE'MESH — Recursividad",
    ),
}


# ════════════════════════════════════════════════════════════════════════════
# Contract accessors and display labels
# ════════════════════════════════════════════════════════════════════════════


def contract_for(identifier: str) -> OperatorContract:
    """Return the contract for an executable name, display name, or glyph.

    Resolution order: lowercase public executable identifier → title-case
    display/class name → internal glyph code.
    Raises :class:`KeyError` if not found.
    """
    c = OPERATOR_CONTRACTS.get(identifier)
    if c is not None:
        return c
    for contract in OPERATOR_CONTRACTS.values():
        if identifier in (contract.english_name, contract.glyph):
            return contract
    raise KeyError(identifier)


def iter_contracts() -> tuple[OperatorContract, ...]:
    """Iterate the 13 canonical contracts (channel-ordered)."""
    return tuple(OPERATOR_CONTRACTS.values())


def operators_in_channel(channel: StateChannel) -> tuple[str, ...]:
    """Title-case display names for operators in ``channel``."""
    return tuple(
        c.english_name
        for c in OPERATOR_CONTRACTS.values()
        if c.primary_channel is channel
    )


def operators_at_scale(scale: OperatorScale) -> tuple[str, ...]:
    """Title-case display names for operators at ``scale`` (the U5 axis)."""
    return tuple(
        c.english_name for c in OPERATOR_CONTRACTS.values() if c.scale is scale
    )


def english_name(identifier: str) -> str:
    """Return the title-case public display/class name for an identifier."""
    return contract_for(identifier).english_name


def contract_identifiability_certificate(
    features: tuple[str, ...] = (
        "primary_channel",
        "primary_direction",
        "scale",
        "context",
    ),
) -> ContractIdentifiabilityCertificate:
    """Partition operators by a declared instantaneous contract signature.

    Supported features are four declared catalog classifications, not measured
    endpoint directions or mode-dependent behavioral signatures. Two
    operators in one returned group cannot be distinguished from these features
    alone.  Text descriptions, glyphs and names are excluded because including
    an identifier would make the inverse problem tautological.
    """
    allowed = {"primary_channel", "primary_direction", "scale", "context"}
    if not features or len(set(features)) != len(features):
        raise ValueError("features must be a nonempty tuple without duplicates")
    unknown = set(features) - allowed
    if unknown:
        raise ValueError(f"unsupported contract features: {sorted(unknown)}")

    grouped: dict[tuple[str, ...], list[str]] = {}
    for contract in iter_contracts():
        signature = tuple(getattr(contract, feature).value for feature in features)
        grouped.setdefault(signature, []).append(contract.english_name)
    groups = tuple(
        (signature, tuple(names)) for signature, names in sorted(grouped.items())
    )
    unique = tuple(names[0] for _, names in groups if len(names) == 1)
    ambiguous = tuple(names for _, names in groups if len(names) > 1)
    return ContractIdentifiabilityCertificate(
        features=tuple(features),
        signature_groups=groups,
        uniquely_identifiable=unique,
        ambiguous_groups=ambiguous,
        all_operators_identifiable=not ambiguous,
        claim_status=(
            "EXACT for declared contract features; trajectory and word "
            "identification require temporal telemetry"
        ),
    )


# ════════════════════════════════════════════════════════════════════════════
# Self-consistency
# ════════════════════════════════════════════════════════════════════════════


def verify_contract_consistency() -> None:
    """Assert the contracts agree with the canonical glyph↔name mapping and the
    nodal-channel / dual-lever partition. Raises ``AssertionError`` on drift.
    """
    # 1. All 13 canonical operators are covered exactly once.
    names = set(OPERATOR_CONTRACTS)
    expected = set(FUNCTION_TO_GLYPH)
    assert names == expected, (
        f"contract coverage drift: missing {expected - names}, "
        f"extra {names - expected}"
    )
    # 2. glyph code matches the canonical grammar_types mapping.
    for name, contract in OPERATOR_CONTRACTS.items():
        canonical_glyph = FUNCTION_TO_GLYPH[name].value
        assert (
            contract.glyph == canonical_glyph
        ), f"{name}: glyph drift {contract.glyph} != {canonical_glyph}"
    # 3. The primary-channel partition is exactly the canonical four-channel
    #    grouping. νf and ΔNFR form the dual lever; the tetrad remains a lossy
    #    diagnostic read-out rather than an operator-identification basis.
    by_channel = {ch: set(operators_in_channel(ch)) for ch in StateChannel}
    assert by_channel[StateChannel.EPI] == {
        "Emission",
        "Reception",
        "Resonance",
        "Recursivity",
    }
    assert by_channel[StateChannel.NU_F] == {"Silence", "Expansion", "Contraction"}
    assert by_channel[StateChannel.THETA] == {"Coupling", "Mutation"}
    assert by_channel[StateChannel.DELTA_NFR] == {
        "Coherence",
        "Dissonance",
        "SelfOrganization",
        "Transition",
    }
    # 4. The scale partition (U5 fractality): exactly one NETWORK-scale operator
    #    (REMESH), and NETWORK scale ⟺ advisory node-level context.
    assert set(operators_at_scale(OperatorScale.NETWORK)) == {"Recursivity"}
    assert len(operators_at_scale(OperatorScale.NODE)) == 12
    for contract in OPERATOR_CONTRACTS.values():
        is_network = contract.scale is OperatorScale.NETWORK
        assert is_network == (
            contract.context is ContractContext.ADVISORY
        ), f"{contract.name}: network-scale ⟺ advisory mismatch"
