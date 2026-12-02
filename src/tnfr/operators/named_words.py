"""The one registry of named operator words.

Every reader of a named word uses this table: ``tnfr.sdk.list_sequences``, the
study runner, the CLI, the fluent SDK (``tnfr.sdk.fluent.NAMED_SEQUENCES`` is
this same object) and the recipe metadata of ``canonical_patterns``. A word is
a list of the lowercase executable operator tokens.

A name is a label. It does not establish a therapeutic, cognitive, creative or
physical effect, a synchronization, a bifurcation or future stability. Each
word passes complete-word grammar validation; live preconditions, including
U3 phase compatibility and the Mutation growth gate, remain active, and U6
remains telemetry. No fixed C(t), Si or health score is implied.
"""

from __future__ import annotations

from collections.abc import Sequence

__all__ = ["NAMED_WORDS", "MUTATION_EVIDENCE", "live_prerequisites"]

NAMED_WORDS: dict[str, list[str]] = {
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
    # === WORDS OF THE FLUENT RECIPES ===
    # ``canonical_patterns`` keeps their descriptive metadata and reads the
    # words from here.
    "bifurcated_base": [
        "emission",
        "reception",
        "coherence",
        "dissonance",
        "mutation",
        "coherence",
        "silence",
    ],
    "bifurcated_collapse": [
        "emission",
        "dissonance",
        "contraction",
        "coherence",
        "silence",
    ],
    "therapeutic_protocol": [
        "emission",
        "reception",
        "coherence",
        "dissonance",
        "self_organization",
        "coherence",
        "silence",
    ],
    "theory_system": [
        "emission",
        "transition",
        "coupling",
        "resonance",
        "coherence",
        "silence",
    ],
    "full_deployment": [
        "emission",
        "coupling",
        "resonance",
        "coherence",
        "dissonance",
        "mutation",
        "coherence",
        "silence",
    ],
    "mod_stabilizer": ["emission", "coherence", "silence"],
    "contained_crisis": [
        "emission",
        "reception",
        "coherence",
        "dissonance",
        "silence",
    ],
    "minimal_compression": [
        "emission",
        "reception",
        "coherence",
        "contraction",
        "silence",
    ],
    "phase_lock": [
        "emission",
        "reception",
        "coherence",
        "dissonance",
        "mutation",
        "silence",
    ],
    "resonance_peak_hold": [
        "emission",
        "reception",
        "coherence",
        "resonance",
        "silence",
    ],
}

#: What a word that contains Mutation needs from the state it runs on.
MUTATION_EVIDENCE = (
    "Mutation needs observed EPI growth at its step: active capacity and a "
    "two-sample EPI history that ends at the live state with a signed secant "
    "strictly above ZHIR_THRESHOLD_XI. A freshly built network has no such "
    "history, so the word is refused in preflight, before any operator runs, "
    "until that evidence exists."
)


def live_prerequisites(word: Sequence[str]) -> tuple[str, ...]:
    """Return the state a word needs beyond grammar, derived from its tokens.

    Only requirements that hold for every state are listed: evidence that a
    freshly built network cannot have. State-dependent admission, such as U3
    phase compatibility for Coupling and Resonance, is checked live and is not
    a property of the word.
    """

    return (MUTATION_EVIDENCE,) if "mutation" in word else ()
