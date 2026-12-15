"""Rational upper bounds for comparison flows and decay convolutions.

For two solutions remaining in the same convex smooth-domain tube, let
``M[i,i] >= sup J[i,i]`` and ``M[i,j] >= sup abs(J[i,j])`` for ``i != j``.
Componentwise absolute separation then satisfies the upper-Dini comparison
inequality ``D+ abs(error) <= M abs(error)``. This kernel encloses the resulting
``exp(h*M) radius``; the caller must establish the tube and Jacobian premises.
An endpoint enclosure error for the center solution may be added afterwards.

Shifting the diagonal makes the exponential series nonnegative. Outward
dyadic arithmetic bounds every term, and an infinity-norm geometric tail
bounds all omitted terms. The negative scalar exponential uses the existing
exact-time Taylor owner. Neither empirical exponentials nor matrix libraries
participate in the bound. The unit-scaled work limits are numerical policies.

The prepared two-decay convolution reuses supplied exponential enclosures;
it evaluates no exponential and imposes no new exponent-work budget.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Set
from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import islice
from typing import TypeVar

from .._exact_time import exact_or_represented_real, exp_unit_bounds
from ._exact_linear_algebra import exact_matrix_inverse, exact_square_matrix_product
from ._rational_interval import I

__all__: tuple[str, ...] = (
    "comparison_flow_upper",
    "decay_convolution_upper",
    "scalar_affine_upper",
    "COMPARISON_FLOW_METHOD",
    "MAX_COMPARISON_DIMENSION",
    "nonnegative_exponential_upper",
    "NonnegativeExponentialUpper",
    "NONNEGATIVE_EXPONENTIAL_METHOD",
    "MAX_NONNEGATIVE_EXPONENTIAL_STEP",
)

COMPARISON_FLOW_METHOD = "metzler_shift_nonnegative_series32_dyadic128_norm_tail_v1"
_TERMS = 32
MAX_COMPARISON_DIMENSION = 24
MAX_NONNEGATIVE_EXPONENTIAL_STEP = _TERMS


_T = TypeVar("_T")
_Matrix = tuple[tuple[Q, ...], ...]
_MatrixInput = Iterable[Iterable[int | Q]]


def _convolution_fraction(value: object, label: str) -> Q:
    """Admit prepared Fractions before any comparison or arithmetic."""
    if not isinstance(value, Q):
        raise TypeError(f"{label} must be an exact Fraction")
    return exact_or_represented_real(value, label)


def _convolution_decay_pair(values: Iterable[Q], label: str) -> tuple[Q, Q]:
    raw = _ordered(values, label)
    if len(raw) != 2:
        raise ValueError(f"{label} requires two ordered endpoints")
    lower, upper = (
        _convolution_fraction(value, f"{label}[{index}]")
        for index, value in enumerate(raw)
    )
    if not 0 <= lower <= upper <= 1:
        raise ValueError(f"{label} must satisfy 0 <= lower <= upper <= 1")
    return lower, upper


def decay_convolution_upper(
    first_rate: Q,
    second_rate: Q,
    time: Q,
    first_exp: Iterable[Q],
    second_exp: Iterable[Q],
) -> Q:
    """Enclose the convolution of two nonnegative-rate exponential decays.

    Return an upper bound for the integral from zero to ``time`` of
    ``exp(-first_rate*(time-s))*exp(-second_rate*s)``. Every scalar must be
    a prepared Fraction; fixed-width integer payloads normalize before
    arithmetic. Rates and time are nonnegative, and each ordered endpoint
    pair lies in [0,1]. The caller establishes that the pairs enclose
    ``exp(-rate*time)`` at the matching rate; consistency checks here do
    not authenticate that association or establish a dynamical premise.

    The simple bound ``time*slow_upper`` avoids division by a small rate
    difference. For unequal rates, the difference-of-exponentials bound
    supplies a second upper bound and their minimum is retained. Zero
    time and equal rates are regular exact branches. No float conversion,
    dyadic rounding, exponential evaluation or new work limit is introduced.
    """
    first_rate, second_rate, time = (
        _convolution_fraction(value, label)
        for value, label in (
            (first_rate, "first_rate"),
            (second_rate, "second_rate"),
            (time, "time"),
        )
    )
    first_exp = _convolution_decay_pair(first_exp, "first_exp")
    second_exp = _convolution_decay_pair(second_exp, "second_exp")
    if min(first_rate, second_rate, time) < 0:
        raise ValueError("decay rates and time must be nonnegative")
    for rate, bounds in ((first_rate, first_exp), (second_rate, second_exp)):
        if rate * time == 0 and bounds[1] != 1:
            raise ValueError("a zero decay exponent requires bounds containing one")
        if bounds[1] == 0:
            raise ValueError("a finite decay exponent requires a positive upper bound")
    if not time:
        return Q(0)
    slower_exp = first_exp if first_rate <= second_rate else second_exp
    faster_exp = second_exp if first_rate <= second_rate else first_exp
    if slower_exp[1] < faster_exp[0]:
        raise ValueError("exponential bounds contradict decay-rate ordering")
    simple = time * slower_exp[1]
    if first_rate == second_rate:
        if faster_exp[1] < slower_exp[0]:
            raise ValueError("equal-rate exponential bounds must overlap")
        return simple
    difference = (slower_exp[1] - faster_exp[0]) / abs(first_rate - second_rate)
    return min(simple, difference)


def scalar_affine_upper(
    radius: int | float | Q,
    rate: int | float | Q,
    duration: int | float | Q,
    defect: int | float | Q,
) -> Q:
    """Enclose an affine scalar comparison with signed logarithmic growth.

    Bound ``exp(rate*h)*radius + phi(rate,h)*defect`` for nonnegative
    radius, duration and forcing. The caller proves the underlying Dini
    inequality and its whole-time domain. This arithmetic supplies neither
    a trajectory nor that domain. Both growth and decay retain outward
    rounding; the admitted numerical range is ``abs(rate*h)<=1``. Nonzero
    rates below the interval grid retain their exact denominator when
    enclosing ``phi=(exp(rate*h)-1)/rate``.
    """
    radius, rate, duration, defect = (
        exact_or_represented_real(value, name)
        for value, name in (
            (radius, "radius"),
            (rate, "rate"),
            (duration, "duration"),
            (defect, "defect"),
        )
    )
    if min(radius, duration, defect) < 0 or abs(rate * duration) > 1:
        raise ValueError("comparison requires nonnegative bounds and |rate*h|<=1")
    if duration == 0:
        return I(radius).hi
    if rate == 0:
        return I(radius + defect * duration).hi
    lower, upper = exp_unit_bounds(abs(rate * duration))
    exponential = I(lower, upper)
    if rate < 0:
        exponential = 1 / exponential
    if I(rate).contains(0):
        # A nonzero exact rate may include zero after dyadic rounding.
        # Divide the exact endpoints first, also avoiding cancellation when
        # exp(rate*h) differs from one by less than a dyadic grid interval.
        if rate < 0:
            lower, upper = 1 / upper, 1 / lower
        endpoints = ((lower - 1) / rate, (upper - 1) / rate)
        phi = I(min(endpoints), max(endpoints))
    else:
        phi = (exponential - 1) / rate
    return (exponential * radius + phi * defect).hi


def _exact(value: object) -> Q:
    if isinstance(value, Q):
        return exact_or_represented_real(value, "comparison value")
    if type(value) is int:
        return Q(value)
    raise TypeError("comparison flow requires exact Fraction or integer values")


def _ordered(values: Iterable[_T], label: str) -> tuple[_T, ...]:
    if isinstance(values, (str, bytes, bytearray, Mapping, Set)):
        raise TypeError(f"{label} must be an ordered iterable")
    try:
        return tuple(values)
    except TypeError as exc:
        raise TypeError(f"{label} must be an ordered iterable") from exc


def comparison_flow_upper(
    matrix: _MatrixInput, radii: Iterable[Q | int], duration: Q | int
) -> tuple[Q, ...]:
    """Bound ``exp(duration*matrix) radii`` componentwise from above.

    The matrix must be square and Metzler (nonnegative off-diagonals), with
    signed diagonal entries. Its dimension is admitted from one to twenty-four;
    this work cap is numerical policy, not a mathematical restriction of the
    comparison theorem. Radii must match that dimension, and radii and
    duration must be nonnegative.
    Values must already be exact rationals or integers; floats and booleans
    are rejected. For ``alpha=max(0,-min(diagonal))`` and ``N=M+alpha*Id``,
    the admitted numerical domain is ``h*max_row_sum(N)<=1`` and
    ``alpha*h<=1``. Unsupported domains raise rather than claiming a bound.

    All returned fractions are nonnegative outward 128-bit dyadic bounds.
    If ``v_k=(h*N)**k*r/k!`` and ``x=h*||N||_inf``, the omitted vector tail
    after degree p is componentwise at most
    ``||v_p||_inf*x/(p+1)/(1-x/(p+2))``. The computed nonnegative upper
    terms also bound ``v_p``, so their rounding cannot invalidate this tail.
    """
    rows = _ordered(matrix, "matrix")
    rows = tuple(_ordered(row, "matrix row") for row in rows)
    dimension = len(rows)
    if not 1 <= dimension <= MAX_COMPARISON_DIMENSION:
        raise ValueError(
            f"comparison matrix dimension must lie between 1 and {MAX_COMPARISON_DIMENSION}"
        )
    if any(len(row) != dimension for row in rows):
        raise ValueError("comparison matrix must be square")
    rows = tuple(tuple(_exact(value) for value in row) for row in rows)
    radius = tuple(_exact(value) for value in _ordered(radii, "radii"))
    if len(radius) != dimension:
        raise ValueError("comparison radii must match the matrix dimension")
    h = _exact(duration)
    if h < 0 or any(value < 0 for value in radius):
        raise ValueError("comparison duration and radii must be nonnegative")
    if any(
        rows[i][j] < 0 for i in range(dimension) for j in range(dimension) if i != j
    ):
        raise ValueError("comparison matrix must have nonnegative off-diagonals")

    alpha = max(Q(0), -min(rows[i][i] for i in range(dimension)))
    shifted = tuple(
        tuple(value + (alpha if i == j else 0) for j, value in enumerate(row))
        for i, row in enumerate(rows)
    )
    norm_step = h * max(sum(row, Q(0)) for row in shifted)
    if norm_step > 1 or alpha * h > 1:
        raise ValueError("comparison flow requires h*norm(N)<=1 and alpha*h<=1")
    if h == 0 or not any(radius):
        return tuple(I(value).hi for value in radius)

    term = tuple(I(value).hi for value in radius)
    partial = term
    scaled = tuple(tuple(h * value for value in row) for row in shifted)
    for order in range(1, _TERMS + 1):
        term = tuple(
            I(sum((value * term[j] for j, value in enumerate(row)), Q(0)) / order).hi
            for row in scaled
        )
        partial = tuple(I(left + right).hi for left, right in zip(partial, term))
    tail = max(term) * norm_step / (_TERMS + 1) / (1 - norm_step / (_TERMS + 2))
    positive_exp_lower, _ = exp_unit_bounds(alpha * h)
    decay_upper = I(1 / positive_exp_lower).hi
    return tuple(I((value + tail) * decay_upper).hi for value in partial)


NONNEGATIVE_EXPONENTIAL_METHOD = "exact_nonnegative_series32_resolvent_tail_v1"


@dataclass(frozen=True)
class NonnegativeExponentialUpper:
    """Exact entrywise upper matrix, with its polynomial and positive tail."""

    matrix: tuple[tuple[Q, ...], ...]
    duration: Q
    scaled_row_sum_upper_bound: Q
    partial_sum: tuple[tuple[Q, ...], ...]
    tail_upper_bound: tuple[tuple[Q, ...], ...]
    upper: tuple[tuple[Q, ...], ...]
    method: str = NONNEGATIVE_EXPONENTIAL_METHOD


def _bounded_comparison_row(
    values: Iterable[_T], label: str, limit: int
) -> tuple[_T, ...]:
    """Read only the declared work budget and one excess ordered item."""
    if isinstance(values, (str, bytes, bytearray, Mapping, Set)):
        raise TypeError(f"{label} must be an ordered iterable")
    try:
        return tuple(islice(iter(values), limit + 1))
    except TypeError as exc:
        raise TypeError(f"{label} must be an ordered iterable") from exc


def nonnegative_exponential_upper(
    matrix: _MatrixInput, duration: int | Q
) -> NonnegativeExponentialUpper:
    """Bound a nonnegative matrix exponential without losing support paths.

    Entries and duration must be exact Fractions or integers. Admit dimension
    1..24, nonnegative entries and time, and ``h*max_row_sum(matrix)<=32``
    before matrix arithmetic. These are numerical resource policies; the
    underlying positive-series inequality holds for larger domains with a
    suitable truncation order. Ordered iterables consume at most one excess
    item beyond their admitted dimensions.

    For B=h*matrix and N=32, return the polynomial through degree N plus
    ``B**(N+1)/(N+1)! * (Id-B/(N+2))**(-1)``. The inverse is the positive
    Neumann series since its scaled row norm is at most 32/34. Its kth
    coefficient bounds the remaining factorial coefficient from above.
    Exact products retain invariant-block zeros and arbitrarily small path
    weights. There is no scalar tail placed at unreachable entries, no
    floating matrix exponential, and no dyadic display rounding.
    """
    raw = _bounded_comparison_row(matrix, "matrix", MAX_COMPARISON_DIMENSION)
    size = len(raw)
    if not 1 <= size <= MAX_COMPARISON_DIMENSION:
        raise ValueError(
            f"comparison matrix dimension must lie between 1 and {MAX_COMPARISON_DIMENSION}"
        )
    raw = tuple(_bounded_comparison_row(row, "matrix row", size) for row in raw)
    if any(len(row) != size for row in raw):
        raise ValueError("comparison matrix must be square")
    rows = tuple(tuple(_exact(value) for value in row) for row in raw)
    h = _exact(duration)
    if h < 0 or any(value < 0 for row in rows for value in row):
        raise ValueError("nonnegative exponential requires nonnegative matrix and time")
    norm_step = h * max(sum(row, Q(0)) for row in rows)
    if norm_step > MAX_NONNEGATIVE_EXPONENTIAL_STEP:
        raise ValueError("nonnegative exponential requires h*norm(matrix)<=32")

    identity = tuple(tuple(Q(i == j) for j in range(size)) for i in range(size))
    scaled = tuple(tuple(h * value for value in row) for row in rows)
    term = partial = identity
    for order in range(1, _TERMS + 1):
        product = exact_square_matrix_product(term, scaled)
        term = tuple(tuple(value / order for value in row) for row in product)
        partial = tuple(
            tuple(a + b for a, b in zip(left, right))
            for left, right in zip(partial, term)
        )
    product = exact_square_matrix_product(term, scaled)
    first_omitted = tuple(
        tuple(value / (_TERMS + 1) for value in row) for row in product
    )
    resolvent = exact_matrix_inverse(
        tuple(
            tuple(identity[i][j] - value / (_TERMS + 2) for j, value in enumerate(row))
            for i, row in enumerate(scaled)
        )
    )
    tail = exact_square_matrix_product(first_omitted, resolvent)
    upper = tuple(
        tuple(a + b for a, b in zip(left, right)) for left, right in zip(partial, tail)
    )
    return NonnegativeExponentialUpper(rows, h, norm_step, partial, tail, upper)


METZLER_EXPONENTIAL_METHOD = "exact_metzler_shift_series32_resolvent_enclosure_v1"


@dataclass(frozen=True)
class MetzlerExponentialBounds:
    """Entrywise rational enclosure of one supplied Metzler exponential.

    The exact rational matrix is the model being enclosed. This arithmetic
    establishes neither its physical law nor an observation or state bound.
    """

    matrix: tuple[tuple[Q, ...], ...]
    duration: Q
    diagonal_shift: Q
    shifted_matrix: tuple[tuple[Q, ...], ...]
    positive_kernel: NonnegativeExponentialUpper
    decay_bounds: tuple[Q, Q]
    lower: tuple[tuple[Q, ...], ...]
    upper: tuple[tuple[Q, ...], ...]
    method: str = METZLER_EXPONENTIAL_METHOD


def _admit_metzler_exponential(
    matrix: _MatrixInput, duration: int | Q
) -> tuple[_Matrix, Q, Q, _Matrix]:
    """Admit every coefficient and both work limits without numerical kernels."""
    raw = _bounded_comparison_row(matrix, "matrix", MAX_COMPARISON_DIMENSION)
    size = len(raw)
    if not 1 <= size <= MAX_COMPARISON_DIMENSION:
        raise ValueError(
            f"comparison matrix dimension must lie between 1 and {MAX_COMPARISON_DIMENSION}"
        )
    raw = tuple(_bounded_comparison_row(row, "matrix row", size) for row in raw)
    if any(len(row) != size for row in raw):
        raise ValueError("comparison matrix must be square")
    rows = tuple(tuple(_exact(value) for value in row) for row in raw)
    h = _exact(duration)
    if h < 0:
        raise ValueError("Metzler exponential duration must be nonnegative")
    if any(
        value < 0 for i, row in enumerate(rows) for j, value in enumerate(row) if i != j
    ):
        raise ValueError("exponential matrix must be Metzler")
    shift = max(Q(0), -min(rows[i][i] for i in range(size)))
    shifted = tuple(
        tuple(value + (shift if i == j else 0) for j, value in enumerate(row))
        for i, row in enumerate(rows)
    )
    if shift * h > 1:
        raise ValueError("Metzler exponential requires diagonal_shift*h<=1")
    if h * max(sum(row, Q(0)) for row in shifted) > MAX_NONNEGATIVE_EXPONENTIAL_STEP:
        raise ValueError("Metzler exponential requires h*norm(shifted_matrix)<=32")
    return rows, h, shift, shifted


def metzler_exponential_bounds(
    matrix: _MatrixInput, duration: int | Q
) -> MetzlerExponentialBounds:
    """Enclose exp(h*M) entrywise with exact rational lower and upper matrices.

    Admit exact Fraction/integer entries, a Metzler matrix of dimension 1..24,
    and h>=0. With alpha=max(0,-min(diag(M))) and N=M+alpha*Id, the numerical
    resource policies alpha*h<=1 and h*norm_infinity(N)<=32 are checked before
    exponential or inverse work. Ordered input reads are bounded.

    The shared nonnegative kernel gives P<=exp(h*N)<=U. The shared scalar
    enclosure l<=exp(alpha*h)<=u then gives P/u<=exp(h*M)<=U/l. Rational
    products preserve structural zeros and small entries without a dyadic
    display grid. No numerical matrix exponential or new series is used.
    """
    rows, h, shift, shifted = _admit_metzler_exponential(matrix, duration)
    positive = nonnegative_exponential_upper(shifted, h)
    scalar_lower, scalar_upper = exp_unit_bounds(shift * h)
    decay = (1 / scalar_upper, 1 / scalar_lower)
    lower = tuple(
        tuple(value * decay[0] for value in row) for row in positive.partial_sum
    )
    upper = tuple(tuple(value * decay[1] for value in row) for row in positive.upper)
    return MetzlerExponentialBounds(
        rows, h, shift, shifted, positive, decay, lower, upper
    )


__all__ += (
    "MetzlerExponentialBounds",
    "metzler_exponential_bounds",
    "METZLER_EXPONENTIAL_METHOD",
)


def _prepared_exponential_series_tail_upper(exponent: Q | int, degree: int) -> Q:
    """Bound the positive scalar exponential tail after a finite degree.

    Admit an exact exponent in [0,1] and an ordinary integer degree in
    [0,32]. For x=exponent the first omitted term is x**(degree+1)/(degree+1)!,
    and every later term ratio is at most x/(degree+2). These explicit work
    limits are numerical policies. No exponential, matrix or trajectory is
    evaluated, and the returned rational is zero exactly at x=0.
    """
    exponent = _exact(exponent)
    if not 0 <= exponent <= 1:
        raise ValueError("exponential tail requires an exact exponent in [0,1]")
    if type(degree) is not int or not 0 <= degree <= _TERMS:
        raise ValueError("exponential tail degree must be an integer in [0,32]")
    term = Q(1)
    for order in range(1, degree + 2):
        term = term * exponent / order
    return term / (1 - exponent / (degree + 2))
