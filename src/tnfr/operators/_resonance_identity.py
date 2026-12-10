"""Resonance proposal, identity and observation helpers."""

from __future__ import annotations

import cmath
import math
from fractions import Fraction
from typing import Any, Iterable

from .._exact_time import finite_represented_real
from ..errors import TNFRValueError
from ..utils import angle_diff
from ._capacity_rails import capacity_within_rails
from ._neighbor_epi_kernel import neighbor_epi_proposed_kind
from ._phase_gate import phase_limit_is_canonical

__all__ = [
    "RA_RUNTIME_AMPLIFICATION_TRIGGER",
    "normalize_resonance_epi_kind",
    "resonance_capacity_proposal",
    "resonance_event_metrics",
    "resonance_identity_failures",
    "resonance_kind_identity_compatible",
    "resonance_neighbor_circular_mean",
    "resonance_phase_limit_compatible",
    "resonance_proposed_epi_kind",
    "resonance_sign",
    "resonance_sign_identity_compatible",
    "validate_resonance_runtime_factors",
]


# Existing engine activation threshold for the conditional RA capacity boost.
# This is operational binary64 policy, not a derived structural constant.
RA_RUNTIME_AMPLIFICATION_TRIGGER = 1e-9


def resonance_capacity_proposal(
    value: Any,
    amplification_factor: float,
    *,
    active: bool,
    rails: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Validate raw capacity and the configured RA amplification before writes.

    Capacity remains a nonnegative represented real even when the neighbor
    signal does not activate amplification. The factor is validated by the
    shared runtime factor contract before this arithmetic is reached.

    ``rails`` is the admitted capacity interval of the configured clock.
    From a capacity inside it the amplified proposal stops at its ceiling,
    so the applied ratio can be smaller than the configured one.
    """
    try:
        before = finite_represented_real(value, "Resonance capacity")[0]
    except (TypeError, ValueError) as exc:
        raise TNFRValueError(
            str(exc),
            context={"operator": "Resonance", "failed_condition": "capacity_domain"},
        ) from exc
    if before < 0.0:
        raise TNFRValueError(
            "Resonance capacity must be nonnegative",
            context={"operator": "Resonance", "failed_condition": "capacity_domain"},
        )
    after = before * (1.0 + amplification_factor) if active else before
    if math.isfinite(after):
        after = capacity_within_rails(before, after, rails)
    if not math.isfinite(after) or after < before:
        raise TNFRValueError(
            "Resonance capacity proposal must be finite and nondecreasing",
            context={
                "operator": "Resonance",
                "vf_before": before,
                "vf_proposed": after,
                "failed_condition": "finite_nondecreasing_capacity",
            },
        )
    return before, after


def normalize_resonance_epi_kind(value: object) -> str:
    """Normalize ``None`` and the empty string as an untracked EPI kind."""

    return "" if value is None or value == "" else str(value)


def validate_resonance_runtime_factors(
    mix_factor: float,
    vf_amplification_factor: float,
    phase_coupling_factor: float,
) -> tuple[str, ...]:
    """Return failures of the RA convex propagation/amplification domain."""

    from .factor_contracts import GlyphFactorValidationError, validate_glyph_factor

    failures = []
    for key, value in (
        ("RA_epi_diff", mix_factor),
        ("RA_vf_amplification", vf_amplification_factor),
        ("RA_phase_coupling", phase_coupling_factor),
    ):
        try:
            validate_glyph_factor(key, value)
        except GlyphFactorValidationError as exc:
            failures.append(str(exc))
    return tuple(failures)


def resonance_phase_limit_compatible(limit: float, canonical_limit: float) -> bool:
    """Whether an RA phase gate is finite and no weaker than the canonical gate."""

    return phase_limit_is_canonical(limit, canonical_limit)


def _has_exact_antipodal_pairing(phases: tuple[float, ...]) -> bool:
    """Detect an exactly balanced unweighted antipodal phase multiset."""

    if not phases or len(phases) % 2:
        return False
    unmatched = list(range(len(phases)))
    while unmatched:
        left = unmatched.pop(0)
        partner_position = next(
            (
                position
                for position, right in enumerate(unmatched)
                if abs(angle_diff(phases[left], phases[right])) == math.pi
            ),
            None,
        )
        if partner_position is None:
            return False
        unmatched.pop(partner_position)
    return True


def resonance_neighbor_circular_mean(
    phases: Iterable[float],
) -> tuple[float | None, bool]:
    """Return RA's circular mean with an operational undefined-resultant guard.

    Exact antipodal pairing is checked in angle space because libm evaluates
    ``exp(i*pi/2)`` with a tiny real residual.  This avoids selecting an
    arbitrary direction for that sufficient cancellation class without a
    numerical tolerance.  The separate exactly-zero binary64 check catches
    further represented cancellations; this is not a universal symbolic test
    for every mathematically cancelling phase multiset.
    """

    values = tuple(phases)
    if not values:
        return None, False
    if _has_exact_antipodal_pairing(values):
        return None, False
    phasors = tuple(cmath.exp(1j * theta) for theta in values)
    resultant = complex(
        sum(value.real for value in phasors) / len(phasors),
        sum(value.imag for value in phasors) / len(phasors),
    )
    if resultant.real == 0.0 and resultant.imag == 0.0:
        return None, False
    phase = cmath.phase(resultant)
    if phase < 0.0:
        phase += 2.0 * math.pi
    return phase, True


def resonance_sign(value: float) -> int:
    """Return the strict sign class ``-1``, ``0``, or ``1``."""

    return -1 if value < 0.0 else (1 if value > 0.0 else 0)


def resonance_event_metrics(
    *,
    node: Any,
    compatible_neighbor_count: int,
    neighbor_epi_mean: float,
    neighbor_phase_mean: float | None,
    epi_before: Any,
    epi_after: float,
    vf_before: float,
    vf_after: float,
    phase_before: float,
    phase_after: float | None,
) -> dict[str, Any]:
    """Observe one admitted target against its compatible pre-event inputs.

    The old names ``neighbors_influenced`` and ``epi_propagated`` refer to
    the count and mean of the inputs. RA writes the target. The optional
    phase observation compares shortest-arc distances to the same frozen
    resultant modulo the represented period, including when other nodes
    take part in a Jacobi stage.
    """
    coordinate_changed = phase_after is not None and phase_after != phase_before
    alignment_strengthened = False
    if (
        phase_after is not None
        and coordinate_changed
        and neighbor_phase_mean is not None
    ):
        # Exact differences keep a small negative displacement distinct from a
        # full turn even when floating-point modulo rounds both to math.tau.
        period = Fraction.from_float(math.tau)
        mean = Fraction.from_float(neighbor_phase_mean)

        def distance(phase: float) -> Fraction:
            gap = (Fraction.from_float(phase) - mean) % period
            return min(gap, period - gap)

        alignment_strengthened = distance(phase_after) < distance(phase_before)
    return {
        "operator": "RA",
        "node": node,
        "compatible_neighbor_count": compatible_neighbor_count,
        "neighbor_epi_mean": neighbor_epi_mean,
        "neighbor_phase_mean": neighbor_phase_mean,
        "neighbors_influenced": compatible_neighbor_count,
        "epi_propagated": neighbor_epi_mean,
        "identity_preserved": True,
        "epi_before": epi_before,
        "epi_after": epi_after,
        "vf_before": vf_before,
        "vf_after": vf_after,
        "vf_amplification": vf_after / vf_before if vf_before > 0 else 1.0,
        "phase_before": phase_before,
        "phase_after": phase_after,
        "phase_coordinate_changed": coordinate_changed,
        "phase_alignment_strengthened": alignment_strengthened,
    }


def resonance_sign_identity_compatible(before: float, proposed: float) -> bool:
    """Whether RA avoids a strict negative-to-positive or positive-to-negative flip.

    Exact zero is the neutral boundary: arriving at zero or departing from zero
    does not invert a pre-existing nonzero sign identity.
    """

    before_sign = resonance_sign(before)
    proposed_sign = resonance_sign(proposed)
    return before_sign == 0 or proposed_sign == 0 or before_sign == proposed_sign


def resonance_kind_identity_compatible(before: str, proposed: str) -> bool:
    """Whether a proposed RA kind preserves an established nonempty kind."""

    return not before or proposed == before


def resonance_proposed_epi_kind(
    current_kind: str,
    neighbor_value_kinds: Iterable[tuple[float, str]],
    proposed_target_epi: float,
    *,
    fallback_kind: str = "RA",
) -> str:
    """Reproduce the runtime's dominant-neighbour kind selection without mutation."""

    return neighbor_epi_proposed_kind(
        current_kind,
        neighbor_value_kinds,
        proposed_target_epi,
        fallback_kind=fallback_kind,
        unlabeled_magnitude_dominates=True,
    )


def resonance_identity_failures(
    before_epi: float,
    proposed_epi: float,
    before_kind: str,
    proposed_kind: str,
) -> tuple[str, ...]:
    """Return independent failed RA identity clauses in stable order."""

    failures = []
    if not resonance_sign_identity_compatible(before_epi, proposed_epi):
        failures.append("nonzero_epi_sign_would_flip")
    if not resonance_kind_identity_compatible(before_kind, proposed_kind):
        failures.append("established_epi_kind_would_change")
    return tuple(failures)
