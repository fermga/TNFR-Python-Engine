#!/usr/bin/env python3
"""
TNFR Operational Engine-Tuning Constants
========================================

Operational knobs for the engine subsystems (optimization orchestrator, caches,
FFT engines, pattern discovery, self-optimization, integration estimates,
operator pattern scoring). These carry **no nodal-physics meaning** and must NOT
be cited as first-principles TNFR results.

This module is the home for every value that is purely an engine-tuning
parameter (cache sizes, speedup estimates, confidence thresholds, scoring
weights, performance/memory baselines). ``tnfr.constants.canonical`` centralizes
both exact mathematical quantities and configured dynamical/diagnostic defaults.
Its phase-wrap bound is exact, its spectral reference has stated hypotheses,
and its coherence bands, operator gains and capacity ceilings remain policies.

Separation rationale (audit 2026): keeping these knobs out of ``canonical.py``
separates performance tuning from model configuration. A few values here equal π
incidentally (decorative "importance" weights); π is imported from canonical
for those, but that does NOT make them structural — they remain free tunables.

Author: TNFR Research Team
Date: 2026-06 (operational-knob relocation out of canonical.py)
"""

from __future__ import annotations

from .canonical import PI

# ============================================================================
# RECEPTION SOURCE DETECTION (operators/network_analysis/source_detection.py)
# ============================================================================
# Selected midpoint of the positive unit EPI interval.  This is an operational
# classification threshold for EN source discovery, not a structural constant
# derived from the nodal equation or an exponential activation law.
ACTIVE_EMISSION_THRESHOLD = 0.5

# ============================================================================
# PATTERN WEIGHTS (operators/patterns.py — domain scoring multipliers)
# ============================================================================
PATTERN_BASE_WEIGHT_CANONICAL = 1.0  # 1.0 (unit base weight)
PATTERN_THERAPEUTIC_WEIGHT_CANONICAL = 2.8  # operational tuning (not TNFR physics)
PATTERN_EDUCATIONAL_WEIGHT_CANONICAL = 0.74  # operational tuning (not TNFR physics)
PATTERN_ORGANIZATIONAL_WEIGHT_CANONICAL = 0.16  # operational tuning (not TNFR physics)
PATTERN_CREATIVE_WEIGHT_CANONICAL = 0.74  # operational tuning (not TNFR physics)
PATTERN_REGENERATIVE_WEIGHT_CANONICAL = 0.6  # operational tuning (not TNFR physics)
PATTERN_BOOTSTRAP_WEIGHT_CANONICAL = 1.07  # operational tuning (not TNFR physics)
PATTERN_EXPLORE_WEIGHT_CANONICAL = (
    PATTERN_BOOTSTRAP_WEIGHT_CANONICAL  # Same as bootstrap
)
PATTERN_STABILIZE_WEIGHT_CANONICAL = 0.62  # operational tuning (not TNFR physics)
PATTERN_COMPLEX_WEIGHT_CANONICAL = (
    PATTERN_STABILIZE_WEIGHT_CANONICAL  # Same as stabilize
)
PATTERN_COMPRESS_WEIGHT_CANONICAL = 0.93  # operational tuning (not TNFR physics)
PATTERN_LINEAR_WEIGHT_CANONICAL = 0.18  # operational tuning (not TNFR physics)

# ============================================================================
# OPTIMIZATION ORCHESTRATOR (dynamics/optimization_orchestrator.py)
# ============================================================================
OPT_ORCH_DENSITY_THRESHOLD_CANONICAL = 0.1  # operational tuning (not TNFR physics)
OPT_ORCH_FFT_BOOST_CANONICAL = 1.16  # operational tuning (not TNFR physics)
OPT_ORCH_SMALL_PENALTY_CANONICAL = 0.34  # operational tuning (not TNFR physics)
OPT_ORCH_VECTORIZED_BOOST_CANONICAL = 0.6  # operational tuning (not TNFR physics)
OPT_ORCH_ARITHMETIC_BOOST_CANONICAL = 0.06  # operational tuning (not TNFR physics)
OPT_ORCH_DENSE_BOOST_CANONICAL = 0.37  # operational tuning (not TNFR physics)
OPT_ORCH_BEST_THRESHOLD_CANONICAL = 0.7  # operational tuning (not TNFR physics)

# ============================================================================
# MULTI-MODAL CACHE (dynamics/multi_modal_cache.py)
# ============================================================================
MULTIMODAL_CACHE_SPECTRAL_IMPORTANCE_CANONICAL = (
    1.16  # operational tuning (not TNFR physics)
)
MULTIMODAL_CACHE_TETRAD_IMPORTANCE_CANONICAL = (
    PI  # π (incidental tetrad-computation importance weight)
)
MULTIMODAL_CACHE_TARGET_CANONICAL = 0.74  # operational tuning (not TNFR physics)

# ============================================================================
# FFT ENGINES (dynamics/fft_engine.py, fft_cache_coordinator.py)
# ============================================================================
FFT_ENGINE_COUPLING_CANONICAL = 0.1  # operational tuning (not TNFR physics)
FFT_OPT_SEQUENTIAL_IMPROVEMENT_CANONICAL = 0.11  # operational tuning (not TNFR physics)

# ============================================================================
# EMERGENT MATHEMATICAL PATTERNS (engines/pattern_discovery/mathematical_patterns.py)
# ============================================================================
PATTERNS_HIGH_CONFIDENCE_CANONICAL = 0.75  # operational tuning (not TNFR physics)
PATTERNS_RSQUARED_THRESHOLD_CANONICAL = 0.44  # operational tuning (not TNFR physics)
PATTERNS_SLOPE_THRESHOLD_CANONICAL = 0.34  # operational tuning (not TNFR physics)
PATTERNS_ENTROPY_THRESHOLD_CANONICAL = 1.04  # operational tuning (not TNFR physics)
PATTERNS_DIVERGENCE_THRESHOLD_CANONICAL = 0.34  # operational tuning (not TNFR physics)
PATTERNS_RSQUARED_HIGH_CANONICAL = 0.44  # operational tuning (not TNFR physics)
PATTERNS_SLOPE_MINIMAL_CANONICAL = 0.1  # operational tuning (not TNFR physics)
PATTERNS_COMPRESSION_SIGNIFICANT_CANONICAL = (
    0.6  # operational tuning (not TNFR physics)
)
PATTERNS_HORIZON_PREDICTIVE_CANONICAL = 1.16  # operational tuning (not TNFR physics)
PATTERNS_CONFIDENCE_BROKEN_CANONICAL = 0.74  # operational tuning (not TNFR physics)

# ============================================================================
# SELF-OPTIMIZING ENGINE (dynamics/self_optimizing_engine.py)
# ============================================================================
SELF_OPT_COMPRESSION_HIGH_CANONICAL = 1.16  # operational tuning (not TNFR physics)
SELF_OPT_CHIRALITY_THRESHOLD_CANONICAL = 0.62  # operational tuning (not TNFR physics)
SELF_OPT_SYMMETRY_THRESHOLD_CANONICAL = 0.34  # operational tuning (not TNFR physics)
SELF_OPT_COUPLING_LOW_CANONICAL = 0.49  # operational tuning (not TNFR physics)
SELF_OPT_ENERGY_HIGH_CANONICAL = 1.16  # operational tuning (not TNFR physics)
SELF_OPT_DENSITY_SPARSE_CANONICAL = 0.16  # operational tuning (not TNFR physics)
SELF_OPT_DENSITY_DENSE_CANONICAL = 0.74  # operational tuning (not TNFR physics)
SELF_OPT_IMPROVEMENT_SIGNIFICANT_CANONICAL = (
    0.7  # operational tuning (not TNFR physics)
)
SELF_OPT_CACHE_LOW_FRACTION_CANONICAL = 0.34  # operational tuning (not TNFR physics)
SELF_OPT_SPEEDUP_HIGH_CANONICAL = 1.16  # operational tuning (not TNFR physics)
SELF_OPT_CACHE_EXPANSION_CANONICAL = 0.7  # operational tuning (not TNFR physics)
SELF_OPT_CACHE_HIGH_FRACTION_CANONICAL = 0.74  # operational tuning (not TNFR physics)
SELF_OPT_SPEEDUP_LOW_CANONICAL = 0.6  # operational tuning (not TNFR physics)
SELF_OPT_CACHE_CONTRACTION_CANONICAL = 0.74  # operational tuning (not TNFR physics)

# ============================================================================
# DISSONANCE PROPAGATION (dynamics/propagation.py default decay)
# ============================================================================
EMERGENT_FREQ_BALANCE_CANONICAL = 0.46  # operational tuning (not TNFR physics)

# ============================================================================
# NODAL OPTIMIZER (dynamics/nodal_optimizer.py + shared coupling default)
# ============================================================================
NODAL_OPT_COUPLING_CANONICAL = 0.1  # operational tuning (not TNFR physics)
NODAL_OPT_TARGET_DT_CANONICAL = 0.1  # operational tuning (not TNFR physics)

# ============================================================================
# STRUCTURAL CACHE (dynamics/structural_cache.py)
# ============================================================================
STRUCT_CACHE_INTERPOLATE_CANONICAL = 0.1  # operational tuning (not TNFR physics)

# ============================================================================
# OPERATOR PATTERN SCORING (operators/patterns.py — structural-complexity and
# domain-suitability weights; references EMERGENT_FREQ_BALANCE above)
# ============================================================================
OPERATORS_PATTERN_UNIQUE_WEIGHT_CANONICAL = (
    0.49  # operational tuning (not TNFR physics)
)
OPERATORS_PATTERN_TRANSITION_WEIGHT_CANONICAL = (
    EMERGENT_FREQ_BALANCE_CANONICAL  # = 0.46 (operational transition weight)
)
OPERATORS_PATTERN_DESTABILIZER_WEIGHT_CANONICAL = (
    0.16  # operational tuning (not TNFR physics)
)
OPERATORS_PATTERN_STABILIZER_WEIGHT_CANONICAL = (
    0.07  # operational tuning (not TNFR physics)
)
OPERATORS_THERAPEUTIC_HIGH_CANONICAL = 0.49  # operational tuning (not TNFR physics)
OPERATORS_EDUCATIONAL_HIGH_CANONICAL = 0.3  # operational tuning (not TNFR physics)
OPERATORS_CREATIVE_BASE_CANONICAL = 0.6  # operational tuning (not TNFR physics)
OPERATORS_ORGANIZATIONAL_CANONICAL = 0.37  # operational tuning (not TNFR physics)
