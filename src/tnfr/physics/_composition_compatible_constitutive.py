"""Static analytic counterfamily for profile-preserving C9 composition.

The proof owner is COMPOSITION_COMPATIBLE_CONSTITUTIVE_LAWS.md. This family
preserves the two named interfaces and the sine target jets, but changes the
complete nonlinear current. No source, capture, trajectory or event selector
is inferred. The admitted amplitude is a sufficient nonnegative-storage domain.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction as Q
from typing import TypeVar

from .._exact_time import RealInput
from .._exact_time import exact_or_represented_real as _exact
from ..mathematics._rational_interval import I, cos, sin
from ._sine_constitutive_inheritance import (
    _ConstitutiveInheritance,
    _derive_constitutive_inheritance,
    _interface,
)
from .phase_response import _admit_relative_phasors
from .relational_observations import _ordered


def _amplitude(value: RealInput) -> Q:
    coefficient = _exact(value, "deformation")
    if abs(coefficient) > Q(1, 324):
        raise ValueError("deformation requires the proved interval [-1/324,1/324]")
    return coefficient


@dataclass(frozen=True)
class _CompositionCompatibleLaw:
    """Exact finite Fourier law; target moments do not certify acquisition.

    Moments are storage, individual edge current, tangent and quadratic field,
    in that order. Edge-current matching is stronger than the symmetric target
    equilibrium requirement, where incident odd currents already cancel. This
    explicit family satisfies all four; the general classification needs only
    the other three moments plus independent potential nonnegativity.
    """

    deformation: Q
    current_coefficients: tuple[tuple[int, Q], ...]
    target_moments: tuple[Q, Q, Q, Q]
    potential_relative_lower_bound: Q
    current_derivative_bounds: tuple[Q, ...]
    scope: tuple[str, ...] = (
        "odd_analytic_periodic_current_with_even_nonnegative_own_potential",
        "V=1-cos(delta)+epsilon*cos(delta)*(1-cos(9*delta))**2",
        "same_profile_for_matching_and_three_offset_C9_interfaces_only",
        "target_storage_current_tangent_and_quadratic_field_match_sine",
        "complete_rows_require_derived_clock_form_and_reciprocal_maps",
        "no_transferred_source_recovery_capture_or_identity_certificate",
    )


def _derive_composition_compatible_law(
    *, deformation: RealInput
) -> _CompositionCompatibleLaw:
    """Admit and expose one member of the proved finite counterfamily."""
    e = _amplitude(deformation)
    coefficients = (
        (1, 1 - Q(3, 2) * e),
        (8, 8 * e),
        (10, 10 * e),
        (17, -Q(17, 4) * e),
        (19, -Q(19, 4) * e),
    )
    signs = tuple(1 if n % 9 == 1 else -1 for n, _ in coefficients)
    moments = (
        sum((b / n for n, b in coefficients), Q(0)),
        sum((s * b for s, (_, b) in zip(signs, coefficients)), Q(0)),
        sum((n * b for n, b in coefficients), Q(0)),
        sum((s * n**2 * b for s, (n, b) in zip(signs, coefficients)), Q(0)),
    )
    bounds = tuple(
        sum((abs(b) * n**order for n, b in coefficients), Q(0)) for order in range(4)
    )
    return _CompositionCompatibleLaw(
        deformation=e,
        current_coefficients=coefficients,
        target_moments=moments,
        potential_relative_lower_bound=1 - 162 * abs(e),
        current_derivative_bounds=bounds,
    )


_PhasorValue = TypeVar("_PhasorValue", Q, I)


def _registered_edge_components(
    phasor: tuple[_PhasorValue, _PhasorValue], law: _CompositionCompatibleLaw
) -> tuple[_PhasorValue, tuple[_PhasorValue, ...], _PhasorValue, _PhasorValue]:
    """Evaluate the law and its registered quadratures on an admitted phasor.

    The cosine-current companion and its sine primitive retain the orientation
    of C9 interface offsets. They are derived from this law's signed residues,
    not extra state or the pressure of a newly installed runtime model.
    """
    cosine, sine = phasor
    zero = cosine * 0
    powers = [(zero + 1, zero)]
    for _ in range(19):
        c, s = powers[-1]
        powers.append((c * cosine - s * sine, s * cosine + c * sine))
    potential = sum(
        (b * (1 - powers[n][0]) / n for n, b in law.current_coefficients), zero
    )
    jet = tuple(
        sum(
            (
                b
                * n**order
                * (powers[n][1], powers[n][0], -powers[n][1], -powers[n][0])[order]
                for n, b in law.current_coefficients
            ),
            zero,
        )
        for order in range(4)
    )
    companion_current = sum(
        (
            (1 if n % 9 == 1 else -1) * b * powers[n][0]
            for n, b in law.current_coefficients
        ),
        zero,
    )
    companion_potential = sum(
        (
            (1 if n % 9 == 1 else -1) * b * powers[n][1] / n
            for n, b in law.current_coefficients
        ),
        zero,
    )
    return potential, jet, companion_current, companion_potential


def _edge_values(
    phasor: tuple[_PhasorValue, _PhasorValue], law: _CompositionCompatibleLaw
) -> tuple[_PhasorValue, tuple[_PhasorValue, ...]]:
    """Retain the original potential/current-jet view of the shared evaluator."""
    potential, jet, _, _ = _registered_edge_components(phasor, law)
    return potential, jet


def _edge_potential_current_bounds(
    angle: I | int | Q, law: _CompositionCompatibleLaw
) -> tuple[I, ...]:
    """Enclose potential/current for an admitted phase lift or interval.

    The caller admits the primitive law and angle before using this internal
    adapter. The outward sine/cosine rectangle encloses every corresponding
    phasor; polynomial evaluation reuses the exact Fourier owner without
    requiring independent rectangle corners to lie on the unit circle.
    The zero member preserves the existing sine observation arithmetic.
    """
    phase = I.coerce(angle)
    cosine, sine = cos(phase), sin(phase)
    if law.deformation == 0:
        return 1 - cosine, sine
    potential, jet = _edge_values((cosine, sine), law)
    return potential, jet[0]


def _deformation_current_bounds(angle: I | int | Q) -> I:
    """Enclose the deformation derivative of current without subtracting laws.

    This is the derivative of the owned factor potential
    ``cos(delta)*(1-cos(9*delta))**2``. Its factored evaluation retains the
    high-order target zero that subtraction of separately enclosed currents
    would discard. The supplied angle is an admitted lift or interval.
    """
    phase = I.coerce(angle)
    sine, cosine = sin(phase), cos(phase)
    high = 1 - cos(9 * phase)
    return -sine * high**2 + 18 * cosine * high * sin(9 * phase)


@dataclass(frozen=True)
class _CompositionCompatibleEdge:
    """Static edge potential and current jets in its own constitutive law."""

    deformation: Q
    phasor: tuple[Q, Q]
    potential: Q
    current_derivatives: tuple[Q, ...]


def _observe_composition_compatible_edge(
    *, deformation: RealInput, relative_phase_phasor: Iterable[RealInput]
) -> _CompositionCompatibleEdge:
    """Re-admit the amplitude and circular observation before arithmetic."""
    e = _amplitude(deformation)
    phase = _admit_relative_phasors((relative_phase_phasor,), "relative_phase_phasor")[
        0
    ]
    law = _derive_composition_compatible_law(deformation=e)
    potential, jet = _edge_values(phase, law)
    return _CompositionCompatibleEdge(e, phase, potential, jet)


@dataclass(frozen=True)
class _CompositionCompatiblePair:
    """Both rows on the registered invariant family, with full storage.

    Geometry is the rebuilt zero-deformation sine reference: only its fixed
    support, clock, chart, reciprocal coefficient and target baseline are
    reused. The current and potential come from ``law``, not that reference.
    This is a supplied static family state, not an acquired-object report.
    """

    law: _CompositionCompatibleLaw
    geometry: _ConstitutiveInheritance
    form: tuple[Q, Q]
    relative_phase_phasor: tuple[Q, Q]
    current_bounds: I
    form_rate_bounds: tuple[I, I]
    phase_rate_bounds: tuple[I, I]
    chart_form_bounds: tuple[I, I]
    chart_form_rate_bounds: tuple[I, I]
    chart_phase_rate_bounds: tuple[I, I]
    full_storage_bounds: I
    loss: Q
    storage_rate: Q
    storage_rate_from_rows_bounds: I


def _observe_composition_compatible_pair(
    *,
    interface: str,
    deformation: RealInput,
    form: Iterable[RealInput],
    relative_phase_phasor: Iterable[RealInput],
) -> _CompositionCompatiblePair:
    """Compute the own-law restriction without integrating or attaching nodes."""
    name, e = _interface(interface), _amplitude(deformation)
    raw = _ordered(form, "form", limit=3)
    if len(raw) != 2:
        raise ValueError("form requires two registered component forms")
    values = _exact(raw[0], "form[0]"), _exact(raw[1], "form[1]")
    phase = _admit_relative_phasors((relative_phase_phasor,), "relative_phase_phasor")[
        0
    ]
    law = _derive_composition_compatible_law(deformation=e)
    geometry = _derive_constitutive_inheritance(interface=name, deformation=Q(0))
    potential, jet = _edge_values(phase, law)
    r, gamma = geometry.first_harmonic_multiplier_bounds, geometry.gamma_bounds
    k, q, scale = (
        geometry.collective_clock_factor,
        geometry.cross_degree,
        geometry.form_chart_scale_bounds,
    )
    u = values[1] - values[0]
    current = r * jet[0]
    dx, dphase = k * (u + gamma * current), -k * gamma * u
    energy = geometry.aligned_target_storage_bounds + 9 * q * (
        Q(1, 2) * u**2 + r * potential
    )
    loss = 18 * q * k * u**2
    rate = -18 * q * u * dx - 18 * q * current * dphase
    return _CompositionCompatiblePair(
        law=law,
        geometry=geometry,
        form=values,
        relative_phase_phasor=phase,
        current_bounds=current,
        form_rate_bounds=(dx, -dx),
        phase_rate_bounds=(dphase, -dphase),
        chart_form_bounds=(I(values[0]) / scale, I(values[1]) / scale),
        chart_form_rate_bounds=(dx / (k * scale), -dx / (k * scale)),
        chart_phase_rate_bounds=(dphase / k, -dphase / k),
        full_storage_bounds=energy,
        loss=loss,
        storage_rate=-loss,
        storage_rate_from_rows_bounds=rate,
    )
