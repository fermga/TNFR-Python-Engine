"""Picard/Taylor steps retaining a full positive-metric uncertainty ball.

The caller either supplies a proved logarithmic growth bound or requests an
exact matrix certificate computed from the whole-tube interval Jacobian.
Coordinate boxes are used for domain/derivative enclosures and observation
only; they never replace the retained metric radius.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction as Q

from .._exact_time import exp_unit_bounds
from ._comparison_flow import MAX_COMPARISON_DIMENSION, _exact, _ordered
from ._exact_linear_algebra import exact_matrix_inverse, exact_symmetric_semidefinite
from ._interval_taylor import MAX_ORDER
from ._rational_interval import I, IntervalValue, sqrt
from ._validated_taylor import (
    AutonomousField,
    Box,
    Domain,
    PrescribedTimeField,
    StepResult,
    TimedDomain,
    flow_jets,
    interval_jacobian,
    picard_tube,
)

METRIC_TAYLOR_METHOD = "retained_spd_ball_picard_taylor_dyadic128_scalar_growth_v1"
METRIC_TAYLOR_LMI_METHOD = (
    "retained_spd_ball_picard_taylor_dyadic128_tube_lmi_growth_v1"
)
PRESCRIBED_TIME_METRIC_TAYLOR_METHOD = (
    "prescribed_time_retained_spd_ball_picard_taylor_dyadic128_scalar_growth_v1"
)
PRESCRIBED_TIME_METRIC_TAYLOR_LMI_METHOD = (
    "prescribed_time_retained_spd_ball_picard_taylor_dyadic128_tube_lmi_growth_v1"
)
_Metric = tuple[tuple[Q, ...], ...]
_MetricInput = Iterable[Iterable[int | Q]]

_AUTONOMOUS_PREMISES = (
    "flow_is_the_declared_smooth_autonomous_complete_field_on_the_whole_tube",
    "domain_margins_certify_all_consumed_model_and_growth_bound_hypotheses",
    "supremum_of_the_metric_logarithmic_Jacobian_norm_on_the_convex_tube_is_at_most_growth_rate",
    "initial_uncertainty_is_the_declared_metric_ball_not_its_coordinate_projection",
)
_PRESCRIBED_TIME_PREMISES = (
    "flow_is_the_declared_smooth_prescribed_time_complete_field_on_the_whole_step",
    "domain_margins_certify_all_consumed_model_and_growth_bound_hypotheses",
    "supremum_of_the_same_time_metric_logarithmic_state_Jacobian_norm_on_the_time_state_tube_is_at_most_growth_rate",
    "initial_uncertainty_is_the_declared_metric_ball_not_its_coordinate_projection",
    "clock_and_inputs_are_prescribed_exactly_and_switches_bound_separate_steps",
)


@dataclass(frozen=True)
class MetricLogarithmicBound:
    """Exact sufficient logarithmic growth bound on a supplied convex tube."""

    tube: tuple[I, ...]
    metric: tuple[tuple[Q, ...], ...]
    jacobian_bounds: tuple[tuple[I, ...], ...]
    symmetric_jacobian_bounds: tuple[tuple[I, ...], ...]
    majorant: tuple[tuple[Q, ...], ...]
    rate_bounds: tuple[Q, Q]
    bisections_requested: int
    bisections_performed: int
    growth_rate_upper_bound: Q | None
    slack_matrix: tuple[tuple[Q, ...], ...]
    certified: bool
    reason: str | None
    prescribed_time_interval: I | None = None


@dataclass(frozen=True)
class ValidatedMetricTaylorStep:
    """One conditional enclosure with its radius retained in the same metric."""

    time: Q
    duration: Q
    order: int
    metric: tuple[tuple[Q, ...], ...]
    initial_center: tuple[Q, ...]
    initial_radius: Q
    initial_box: tuple[I, ...]
    coordinate_projection_factors: tuple[Q, ...]
    tube: tuple[I, ...]
    picard_interior_margin: Q
    domain_lower_bounds: tuple[Q, ...]
    growth_rate_upper_bound: Q
    growth_factor_upper_bound: Q
    propagated_initial_radius: Q
    center_polynomial_bounds: tuple[I, ...]
    local_remainder_bounds: tuple[I, ...]
    center_solution_endpoint: tuple[I, ...]
    local_coordinate_error_bounds: tuple[Q, ...]
    local_metric_error_upper_bound: Q
    endpoint_center: tuple[Q, ...]
    endpoint_radius: Q
    endpoint: tuple[I, ...]
    growth_certificate: MetricLogarithmicBound | None = None
    method: str = METRIC_TAYLOR_METHOD
    conditional_premises: tuple[str, ...] = _AUTONOMOUS_PREMISES
    prescribed_time_interval: I | None = None


def _admit_metric(metric: _MetricInput, dimension: int) -> _Metric:
    rows = tuple(_ordered(row, "metric row") for row in _ordered(metric, "metric"))
    if len(rows) != dimension or any(len(row) != dimension for row in rows):
        raise ValueError("metric must be square and match the center dimension")
    admitted = tuple(tuple(_exact(value) for value in row) for row in rows)
    if not exact_symmetric_semidefinite(admitted, strict=True):
        raise ValueError("metric must be symmetric positive definite")
    return admitted


def _admit_rate_search(rate_bounds: Iterable[int | Q], bisections: int) -> tuple[Q, Q]:
    if type(bisections) is not int or not 0 <= bisections <= 16:
        raise ValueError(
            "growth bisections must be an integer between zero and sixteen"
        )
    values = tuple(
        _exact(value) for value in _ordered(rate_bounds, "growth rate bounds")
    )
    if len(values) != 2 or values[0] > values[1]:
        raise ValueError("growth rate bounds must be two ordered exact endpoints")
    return values[0], values[1]


def certify_metric_logarithmic_bound(
    tube: Iterable[IntervalValue],
    metric: _MetricInput,
    flow: AutonomousField | PrescribedTimeField,
    *,
    rate_bounds: Iterable[int | Q],
    bisections: int = 8,
    prescribed_time: IntervalValue | None = None,
) -> MetricLogarithmicBound:
    """Certify a whole-tube rate by exact PSD tests within a fixed bracket.

    For the symmetric interval S=J.T W+W J, its midpoint C plus the diagonal
    row sums of interval radii is a Loewner upper bound M. Indeed each symmetric
    off-diagonal error obeys 2|z_i*z_j|<=z_i^2+z_j^2. Thus 2*gamma*W-M PSD
    proves the actual field's logarithmic norm is at most gamma on the tube.

    Only the declared rational bracket is used. A failing upper endpoint
    returns an unavailable certificate, without expanding the bracket. Each
    successful bisection retains an exactly verified upper bound; the lower
    endpoint is a search parameter, not a claimed lower bound on the norm.
    The smooth-field and interval derivative contracts remain caller premises.
    With prescribed time, the field consumes ``(time, state)`` and the
    Jacobian differentiates state only while enclosing every common time in
    the supplied interval.
    """
    rates = _admit_rate_search(rate_bounds, bisections)
    tube = tuple(I.coerce(value) for value in _ordered(tube, "metric growth tube"))
    dimension = len(tube)
    if not 1 <= dimension <= MAX_COMPARISON_DIMENSION:
        raise ValueError("metric growth dimension outside the shared comparison domain")
    admitted_metric = _admit_metric(metric, dimension)
    clock = None if prescribed_time is None else I.coerce(prescribed_time)
    jacobian = interval_jacobian(tube, flow, prescribed_time=clock)
    weighted = tuple(
        tuple(
            sum(
                (
                    admitted_metric[i][k] * jacobian[k][j]
                    for k in range(dimension)
                    if admitted_metric[i][k]
                ),
                I(0),
            )
            for j in range(dimension)
        )
        for i in range(dimension)
    )
    symmetric = tuple(
        tuple(weighted[i][j] + weighted[j][i] for j in range(dimension))
        for i in range(dimension)
    )
    radii = tuple(sum((value.radius for value in row), Q(0)) for row in symmetric)
    majorant = tuple(
        tuple(
            symmetric[i][j].midpoint + (radii[i] if i == j else 0)
            for j in range(dimension)
        )
        for i in range(dimension)
    )

    def slack(rate: Q) -> _Metric:
        return tuple(
            tuple(
                2 * rate * admitted_metric[i][j] - majorant[i][j]
                for j in range(dimension)
            )
            for i in range(dimension)
        )

    lower, upper = rates
    matrix = slack(upper)
    certified = exact_symmetric_semidefinite(matrix)
    performed = 0
    if certified:
        lower_matrix = slack(lower)
        if exact_symmetric_semidefinite(lower_matrix):
            upper, matrix = lower, lower_matrix
        else:
            for _ in range(bisections):
                candidate = (lower + upper) / 2
                candidate_matrix = slack(candidate)
                performed += 1
                if exact_symmetric_semidefinite(candidate_matrix):
                    upper, matrix = candidate, candidate_matrix
                else:
                    lower = candidate
    return MetricLogarithmicBound(
        tube=tube,
        metric=admitted_metric,
        jacobian_bounds=jacobian,
        symmetric_jacobian_bounds=symmetric,
        majorant=majorant,
        rate_bounds=rates,
        bisections_requested=bisections,
        bisections_performed=performed,
        growth_rate_upper_bound=upper if certified else None,
        slack_matrix=matrix,
        certified=certified,
        reason=None if certified else "declared_growth_upper_endpoint_not_certified",
        prescribed_time_interval=clock,
    )


def _growth_upper(exponent: Q) -> Q:
    if abs(exponent) > 1:
        raise ValueError("metric growth requires abs(growth_rate*duration)<=1")
    lower, upper = exp_unit_bounds(abs(exponent))
    return I(upper if exponent >= 0 else 1 / lower).hi


def _metric_error_upper(metric: _Metric, coordinate_errors: tuple[Q, ...]) -> Q:
    scale = max(coordinate_errors)
    if scale == 0:
        return Q(0)
    normalized = tuple(value / scale for value in coordinate_errors)
    square = sum(
        (
            abs(value) * normalized[i] * normalized[j]
            for i, row in enumerate(metric)
            for j, value in enumerate(row)
        ),
        Q(0),
    )
    # Round only the normalized square. Rounding error^2 to the absolute
    # dyadic grid first would introduce a spurious square-root precision floor.
    return scale * sqrt(I(square)).hi


def metric_coordinate_projection_factors(metric: _MetricInput) -> tuple[Q, ...]:
    """Return outward coordinate projection factors ``sqrt((M^-1)_{ii})``."""
    rows = _ordered(metric, "metric")
    if not 1 <= len(rows) <= MAX_COMPARISON_DIMENSION:
        raise ValueError("metric dimension outside the shared comparison domain")
    admitted = _admit_metric(rows, len(rows))
    return _metric_coordinate_projection_factors(admitted)


def _metric_coordinate_projection_factors(admitted_metric: _Metric) -> tuple[Q, ...]:
    """Project an already admitted metric without repeating its SPD test."""
    inverse = exact_matrix_inverse(admitted_metric)
    return tuple(sqrt(I(inverse[i][i])).hi for i in range(len(admitted_metric)))


def metric_difference_dual_norms(
    metric: _MetricInput, oriented_edges: Iterable[Iterable[int]]
) -> tuple[Q, ...]:
    """Return outward ``M^-1`` dual norms for difference rows ``e_right - e_left``.

    On the ball ``||z - z_0||_M <= R``, Cauchy--Schwarz bounds each difference
    ``|(z_right - z_left) - (z_{0,right} - z_{0,left})|`` by
    ``sqrt((M^-1)_{ll} - 2*(M^-1)_{lr} + (M^-1)_{rr}) * R``, avoiding the
    larger independent-coordinate sum ``(sqrt((M^-1)_{ll}) + sqrt((M^-1)_{rr})) * R``.
    """
    rows = _ordered(metric, "metric")
    dimension = len(rows)
    if not 1 <= dimension <= MAX_COMPARISON_DIMENSION:
        raise ValueError("metric dimension outside the shared comparison domain")
    admitted = _admit_metric(rows, dimension)
    edges = _ordered(oriented_edges, "oriented edges")
    if not edges:
        raise ValueError("oriented edges must not be empty")
    inverse = exact_matrix_inverse(admitted)
    norms = []
    for edge in edges:
        pair = _ordered(edge, "oriented edge")
        if (
            len(pair) != 2
            or type(pair[0]) is not int
            or type(pair[1]) is not int
            or not (0 <= pair[0] < dimension and 0 <= pair[1] < dimension)
            or pair[0] == pair[1]
        ):
            raise ValueError("each oriented edge must be two distinct node indices")
        left, right = pair
        square = inverse[left][left] - 2 * inverse[left][right] + inverse[right][right]
        norms.append(sqrt(I(square)).hi)
    return tuple(norms)


def enclose_metric_ball_differences(
    center_differences: Iterable[IntervalValue],
    radius: int | Q,
    dual_norms: Iterable[int | Q],
) -> Box:
    """Enclose difference functionals on ``||z - z_0||_M <= radius``."""
    r = _exact(radius)
    if r < 0:
        raise ValueError("metric ball radius must be nonnegative")
    centers = tuple(
        I.coerce(value) for value in _ordered(center_differences, "center differences")
    )
    factors = tuple(_exact(value) for value in _ordered(dual_norms, "dual norms"))
    if not centers or len(centers) != len(factors):
        raise ValueError("center differences and dual norms must have equal length")
    if min(factors) <= 0:
        raise ValueError("dual norms must be strictly positive")
    return tuple(
        center + I(-factor * r, factor * r)
        for center, factor in zip(centers, factors, strict=True)
    )


def metric_taylor_observation_boxes(
    step: ValidatedMetricTaylorStep,
    flow: AutonomousField | PrescribedTimeField,
    *,
    bin_count: int,
) -> tuple[tuple[Q, Q, Box], ...]:
    """Enclose every time in equal bins of one already admitted metric step.

    Return ``(elapsed_lower, elapsed_upper, coordinate_box)`` triples, with
    exact rational elapsed endpoints. Center jets are rebuilt at the original
    step time. The retained whole-tube Taylor remainder is scaled by
    ``(elapsed/duration)**(order+1)``; it is not an endpoint-only error.
    The incoming metric ball receives its whole-step growth bound, including
    time zero when the supplied rate is negative. No observation box replaces
    that ball, resets the source, or starts another flow step.

    This arithmetic requires an already admitted ``ValidatedMetricTaylorStep``
    for the same supplied field. It does not authenticate a serialized step,
    reestablish its Picard/domain or Jacobian premises, or validate the origin
    of its retained derivative remainder. Evidence readers must establish
    those associations first. Cached projection/growth factors are unused:
    they are rebuilt from the exact metric, rate, radius and duration.
    Prescribed-time fields retain the original absolute Taylor start time.
    The bin-count limit is a work policy, not a mathematical restriction.
    """
    if type(step) is not ValidatedMetricTaylorStep:
        raise TypeError("an admitted ValidatedMetricTaylorStep is required")
    if not callable(flow):
        raise TypeError("flow must be callable")
    if type(bin_count) is not int or not 1 <= bin_count <= 4096:
        raise ValueError("bin_count must be an integer between 1 and 4096")
    center = tuple(_exact(value) for value in _ordered(step.initial_center, "center"))
    size = len(center)
    if not 1 <= size <= MAX_COMPARISON_DIMENSION:
        raise ValueError("observation dimension outside the shared metric domain")
    duration, time, radius, rate = map(
        _exact,
        (step.duration, step.time, step.initial_radius, step.growth_rate_upper_bound),
    )
    if duration <= 0 or min(time, radius) < 0:
        raise ValueError("require positive duration and nonnegative time/radius")
    order = step.order
    if type(order) is not int or not 1 <= order <= MAX_ORDER:
        raise ValueError("observation order outside the shared Taylor domain")
    remainder = tuple(
        I.coerce(value)
        for value in _ordered(step.local_remainder_bounds, "Taylor remainder")
    )
    if len(remainder) != size:
        raise ValueError("Taylor remainder must retain every coordinate")
    clock = step.prescribed_time_interval
    if clock is not None and (
        type(clock) is not I or clock != I(time, time + duration)
    ):
        raise ValueError("prescribed time interval differs from the admitted step")
    # Admit the metric against the state dimension before projecting it or
    # evaluating any supplied field; the projection kernel assumes admission.
    metric = _admit_metric(step.metric, size)
    projections = _metric_coordinate_projection_factors(metric)
    growth = max(Q(1), _growth_upper(rate * duration))
    errors = tuple(growth * radius * factor for factor in projections)
    series = flow_jets(
        tuple(I(value) for value in center),
        order,
        flow,
        prescribed_time=I(time) if clock is not None else None,
    )
    result = []
    for index in range(bin_count):
        lower, upper = duration * index / bin_count, duration * (index + 1) / bin_count
        elapsed = I(lower, upper)
        # Normalize before interval division: duration**(order+1) may be
        # smaller than the absolute interval grid without being zero.
        scale = I(Q(index, bin_count), Q(index + 1, bin_count)) ** (order + 1)
        box = []
        for row, residual, error in zip(series, remainder, errors, strict=True):
            value = row[-1]
            for coefficient in reversed(row[:-1]):
                value = value * elapsed + coefficient
            box.append(value + residual * scale + I(-error, error))
        result.append((lower, upper, tuple(box)))
    return tuple(result)


def validated_metric_taylor_step(
    center: Iterable[int | Q],
    radius: int | Q,
    metric: _MetricInput,
    duration: int | Q,
    flow: AutonomousField | PrescribedTimeField,
    domain: Domain | TimedDomain,
    *,
    growth_rate: int | Q | None = None,
    growth_rate_bounds: Iterable[int | Q] | None = None,
    growth_bisections: int = 8,
    order: int,
    time: int | Q = Q(0),
    time_dependent: bool = False,
    domain_failure: str = "whole_tube_domain_not_admitted",
) -> StepResult[ValidatedMetricTaylorStep]:
    """Return a retained-ball step, or a failed tube and explicit reason.

    Inputs are exact rationals; booleans and floating approximations are not
    silently admitted. Dimension/order/Picard work limits match the existing
    Taylor owner. The scalar exponential additionally requires
    ``abs(growth_rate*duration)<=1``; negative rates retain contraction.

    Exactly one of growth_rate or growth_rate_bounds is required. The former
    retains the caller's proof obligation; the latter computes the interval
    Jacobian/PSD certificate on the actual admitted tube, using at most sixteen
    declared bisections and no bracket expansion.

    The whole initial coordinate projection receives strict Picard admission,
    enclosing the center solution and every actual initial point.
    The endpoint radius is ``exp(gamma*h)*radius + local_metric_error``.
    The latter contains the full Taylor remainder and outward arithmetic,
    including rounding an exact nondyadic initial center. No observation box
    is converted back to a radius, and no tube intersection shrinks the ball.

    With ``time_dependent=True``, ``flow(time, state)`` and
    ``domain(time_interval, state_box)`` consume a prescribed external clock.
    The first argument is a solution jet for Taylor recurrence, an interval
    for Picard admission, and a constant-time jet for the state Jacobian.
    The same-time growth premise ranges over the whole time/state tube;
    no clock coordinate, clock uncertainty or input uncertainty is invented.
    The declared field must be smooth on the entire step: callers split at
    every nonsmooth input switch and retain the state/radius across it.
    """
    if type(time_dependent) is not bool:
        raise TypeError("time_dependent must be a Boolean")
    center = tuple(_exact(value) for value in _ordered(center, "center"))
    dimension = len(center)
    if not 1 <= dimension <= MAX_COMPARISON_DIMENSION:
        raise ValueError(
            f"validated state dimension must lie between 1 and {MAX_COMPARISON_DIMENSION}"
        )
    radius, duration, time = map(_exact, (radius, duration, time))
    if radius < 0 or duration <= 0 or time < 0:
        raise ValueError("require nonnegative radius/time and positive duration")
    if type(order) is not int or not 1 <= order <= MAX_ORDER:
        raise ValueError("Taylor order outside the shared jet domain")
    if (growth_rate is None) == (growth_rate_bounds is None):
        raise ValueError("supply exactly one growth rate or growth rate bracket")
    if type(growth_bisections) is not int or not 0 <= growth_bisections <= 16:
        raise ValueError(
            "growth bisections must be an integer between zero and sixteen"
        )
    if growth_rate_bounds is not None:
        growth_rate_bounds = _admit_rate_search(growth_rate_bounds, growth_bisections)
    else:
        effective_rate = _exact(growth_rate)
        growth = _growth_upper(effective_rate * duration)
    metric = _admit_metric(metric, dimension)
    clock = I(time, time + duration) if time_dependent else None
    projection = _metric_coordinate_projection_factors(metric)
    box = tuple(
        I(value - factor * radius, value + factor * radius)
        for value, factor in zip(center, projection)
    )
    admission, failed, reason = picard_tube(
        box,
        duration,
        flow,
        domain,
        domain_failure=domain_failure,
        prescribed_time=clock,
    )
    if admission is None:
        return None, failed, reason
    tube, margin, bounds = admission
    certificate = None
    try:
        if growth_rate_bounds is not None:
            certificate = certify_metric_logarithmic_bound(
                tube,
                metric,
                flow,
                rate_bounds=growth_rate_bounds,
                bisections=growth_bisections,
                prescribed_time=clock,
            )
            if not certificate.certified:
                return None, tube, certificate.reason
            assert certificate.growth_rate_upper_bound is not None
            effective_rate = certificate.growth_rate_upper_bound
            growth = _growth_upper(effective_rate * duration)
        series = flow_jets(
            tuple(I(value) for value in center),
            order,
            flow,
            prescribed_time=I(time) if time_dependent else None,
        )
        remainder = tuple(
            row[-1] * duration ** (order + 1)
            for row in flow_jets(tube, order + 1, flow, prescribed_time=clock)
        )
        polynomial = []
        for row in series:
            value = row[-1]
            for coefficient in reversed(row[:-1]):
                value = value * duration + coefficient
            polynomial.append(value)
        center_endpoint = tuple(
            value + error for value, error in zip(polynomial, remainder)
        )
        if any(
            max(value.lo, bound.lo) > min(value.hi, bound.hi)
            for value, bound in zip(center_endpoint, tube)
        ):
            raise ArithmeticError("disjoint center endpoint and whole-time enclosures")
        endpoint_center = tuple(value.midpoint for value in center_endpoint)
        coordinate_error = tuple(value.radius for value in center_endpoint)
        local_error = _metric_error_upper(metric, coordinate_error)
        propagated = I(growth * radius).hi
        endpoint_radius = I(propagated + local_error).hi
        endpoint = tuple(
            I(value - factor * endpoint_radius, value + factor * endpoint_radius)
            for value, factor in zip(endpoint_center, projection)
        )
    except (ValueError, ZeroDivisionError, ArithmeticError) as exc:
        return None, tube, f"Taylor_metric_unavailable: {exc}"
    return (
        ValidatedMetricTaylorStep(
            time=time,
            duration=duration,
            order=order,
            metric=metric,
            initial_center=center,
            initial_radius=radius,
            initial_box=box,
            coordinate_projection_factors=projection,
            tube=tube,
            picard_interior_margin=margin,
            domain_lower_bounds=bounds,
            growth_rate_upper_bound=effective_rate,
            growth_factor_upper_bound=growth,
            propagated_initial_radius=propagated,
            center_polynomial_bounds=tuple(polynomial),
            local_remainder_bounds=remainder,
            center_solution_endpoint=center_endpoint,
            local_coordinate_error_bounds=coordinate_error,
            local_metric_error_upper_bound=local_error,
            endpoint_center=endpoint_center,
            endpoint_radius=endpoint_radius,
            endpoint=endpoint,
            growth_certificate=certificate,
            method=(
                (
                    PRESCRIBED_TIME_METRIC_TAYLOR_METHOD
                    if certificate is None
                    else PRESCRIBED_TIME_METRIC_TAYLOR_LMI_METHOD
                )
                if time_dependent
                else (
                    METRIC_TAYLOR_METHOD
                    if certificate is None
                    else METRIC_TAYLOR_LMI_METHOD
                )
            ),
            conditional_premises=(
                _PRESCRIBED_TIME_PREMISES if time_dependent else _AUTONOMOUS_PREMISES
            ),
            prescribed_time_interval=clock,
        ),
        None,
        None,
    )
