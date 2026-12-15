"""Internal shared utilities for TNFR physics module.

Centralises small helper functions used across multiple physics submodules
to eliminate duplication and ensure a single source of truth.

This module is PRIVATE (leading underscore) — it is not exported via
``__init__.py`` and should only be imported by sibling modules inside
``tnfr.physics``.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Any, Iterable

from numpy.typing import DTypeLike

from .._exact_time import finite_represented_real
from ..constants.aliases import ALIAS_DNFR, ALIAS_THETA
from ..mathematics.unified_numerical import compute_phase_difference, kahan_sum_nd, np

# ---------------------------------------------------------------------------
# Numeric validation
# ---------------------------------------------------------------------------


def finite_real_scalar(value: Any, name: str) -> float:
    """Admit one represented real, preserving the existing signed-zero branch.

    Python and NumPy booleans are integer-like, so an unchecked ``float``
    conversion silently turns state labels into physical zero/one values.  All
    physics readers that require a scalar state channel should use this helper
    before applying channel-specific sign constraints. The shared represented
    boundary rejects nonzero inputs lost during binary64 materialization.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real scalar, not boolean")
    try:
        result = finite_represented_real(value, name)[0]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite real scalar: {exc}") from exc
    return math.copysign(0.0, value) if result == 0.0 else result


def finite_real_series(
    values: Any,
    name: str,
    *,
    nonnegative: bool = False,
    nonempty: bool = False,
) -> np.ndarray:
    """Return a strict finite one-dimensional real series.

    Validation precedes float coercion so logical and textual samples cannot
    silently become physical zero/one values or parsed numbers. A detached
    float64 array is returned after every element has passed the scalar
    contract, including rejection of nonzero materialization loss. Ordinary
    numeric arrays and plain sequences of binary16/32/64 floats use equivalent
    vector checks; invalid inputs retain indexed scalar errors. Signed zeros
    are preserved.
    """

    if isinstance(values, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a numeric one-dimensional series")
    try:
        if type(values) is np.ndarray and values.dtype.kind in "iuf":
            raw = values
        elif (
            type(values) in (list, tuple)
            and len(values) >= 8
            and all(
                type(value) in (float, np.float16, np.float32, np.float64)
                for value in values
            )
        ):
            # These exact scalar types convert losslessly to binary64. This
            # narrow path cannot erase a Boolean, exact-rational underflow or
            # custom conversion before the shared admission checks below.
            raw = np.asarray(values, dtype=float)
        else:
            raw = np.asarray(values, dtype=object)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric one-dimensional series") from exc
    if raw.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional series")
    if nonempty and raw.size == 0:
        raise ValueError(f"{name} must not be empty")

    if raw.dtype.kind in "iuf" and raw.size >= 8:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            result = np.array(raw, dtype=float, copy=True)
        if np.all(np.isfinite(result)) and not np.any((raw != 0) & (result == 0)):
            if nonnegative and np.any(result < 0.0):
                raise ValueError(f"{name} must contain nonnegative magnitudes")
            return result

    normalized: list[float] = []
    for index, value in enumerate(raw):
        if isinstance(value, (bool, np.bool_)):
            raise ValueError(
                f"{name} must contain only finite real numeric values; "
                f"item {index} is boolean"
            )
        if isinstance(value, (str, bytes, bytearray)):
            raise ValueError(
                f"{name} must contain only finite real numeric values; "
                f"item {index} is textual"
            )
        try:
            normalized.append(finite_real_scalar(value, f"{name}[{index}]"))
        except ValueError as exc:
            raise ValueError(
                f"{name} must contain only finite real numeric values; "
                f"item {index} is invalid"
            ) from exc

    result = np.asarray(normalized, dtype=float)
    if nonnegative and np.any(result < 0.0):
        raise ValueError(f"{name} must contain nonnegative magnitudes")
    return result


# ---------------------------------------------------------------------------
# Phase / angle helpers
# ---------------------------------------------------------------------------


def wrap_angle(angle: float) -> float:
    """Return represented-trig displacement in the half-open [-pi, pi) chart.

    This uses atan2(sin(angle), cos(angle)), mapping an exactly returned +pi
    to -pi. It is not modulo arithmetic with the represented constant 2*pi:
    rounded multiples can fall on either side of the cut, especially for large
    coordinates. Exact period invariance is not a binary64 guarantee; this
    half-open reader also does not promise signed antisymmetry at the cut.
    """
    wrapped = float(compute_phase_difference(angle, 0.0))
    return -math.pi if wrapped == math.pi else wrapped


def get_phase(G: Any, node: Any) -> float:
    """Read the first present phase alias as a finite represented real.

    A missing channel retains the zero convention. An invalid authoritative
    alias raises instead of being coerced or replaced by a later alias.
    """
    node_data = G.nodes[node]
    for alias in ALIAS_THETA:
        if alias in node_data:
            return finite_represented_real(node_data[alias], f"phase[{node!r}]")[0]
    return 0.0


def get_dnfr(G: Any, node: Any) -> float:
    """Read authoritative pressure under the finite binary64 scalar contract.

    Missing pressure means zero. A present invalid alias is rejected before
    coercion, including logical/textual values and nonzero underflow; it is
    never replaced by a valid secondary alias.
    """
    node_data = G.nodes[node]
    for alias in ALIAS_DNFR:
        if alias in node_data:
            return finite_represented_real(node_data[alias], f"pressure[{node!r}]")[0]
    return 0.0


def compensated_sum(values: Iterable[float], *, dtype: DTypeLike = float) -> float:
    """Accumulate signed field contributions, retaining an extended dtype.

    longdouble aliases float64 on some platforms, including Windows. In that
    case use fsum; otherwise the shared compensated accumulator keeps NumPy
    scalar precision until its final public float conversion.
    """
    precision_dtype: np.dtype[Any] = np.dtype(dtype)
    if np.finfo(precision_dtype).eps < np.finfo(float).eps:
        return kahan_sum_nd(((value,) for value in values), dims=1)[0]
    return math.fsum(values)


def neighborhood_arrays(
    G: Any, nodes: list[Any], *, dtype: type = np.float64
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return neighbor indices, center indices and unique-neighbor counts.

    The local-field contracts average over ``G.neighbors(node)``. This means
    successors on a directed graph, one contribution per parallel neighbor,
    and one contribution from a self-loop. NetworkX's degree counts do not
    have these semantics: they include incoming arcs and count loops twice.
    Build numerators and denominators together so every vectorized read-out
    agrees with the scalar neighborhood definition.
    """
    node_to_idx = {node: index for index, node in enumerate(nodes)}
    neighbor_indices: list[int] = []
    center_indices: list[int] = []
    counts: np.ndarray = np.zeros(len(nodes), dtype=dtype)
    for center_index, node in enumerate(nodes):
        for neighbor in G.neighbors(node):
            neighbor_indices.append(node_to_idx[neighbor])
            center_indices.append(center_index)
            counts[center_index] += 1
    return (
        np.asarray(neighbor_indices, dtype=np.intp),
        np.asarray(center_indices, dtype=np.intp),
        counts,
    )


# ---------------------------------------------------------------------------
# Safe division
# ---------------------------------------------------------------------------


def safe_div(
    numerator: np.ndarray,
    denominator: np.ndarray | float,
    eps: float = 1e-12,
) -> np.ndarray:
    """Element-wise division guarded against division by zero.

    Uses the ``a / (b + eps)`` strategy which is simple, differentiable,
    and sufficient for TNFR telemetry computations.
    """
    return numerator / (denominator + eps)


def safe_div_mask(
    numerator: np.ndarray,
    denominator: np.ndarray,
    fallback: float = 0.0,
) -> np.ndarray:
    """Element-wise division using a mask for zero denominators.

    Returns *fallback* where |denominator| < 1e-12.  Useful when the
    eps-offset strategy would bias results.
    """
    result = np.full_like(numerator, fallback, dtype=float)
    mask = np.abs(denominator) > 1e-12
    result[mask] = numerator[mask] / denominator[mask]
    return result
