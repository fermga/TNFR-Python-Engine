"""Symbolic calculus for the unforced form row ``dEPI/dt = nu_f * DELTA_NFR``.

The helpers express its integral, product rule and solution with supplied
constant parameters. The exponential example supplies its own pressure law.
These calculations do not establish grammar U2, bifurcation, full-state
equilibrium or stability, and do not select operators or a complete model.

SymPy is imported at the first use of a helper or of a symbol of this
module: importing it took a quarter of the time of ``import tnfr``. Its
absence is still told when this module is imported, so the facades that
omit these helpers without SymPy omit them as before. A SymPy that is
installed and fails to import raises its own error at that first use.
"""

from __future__ import annotations

import importlib.util
import math
from typing import TYPE_CHECKING, Any

from .._exact_time import finite_represented_real, nonnegative_represented_time

if TYPE_CHECKING:
    import sympy as sp

if importlib.util.find_spec("sympy") is None:
    # The facades of the package read the absence of SymPy from this import.
    raise ModuleNotFoundError("No module named 'sympy'", name="sympy")

# ============================================================================
# SYMBOLIC VARIABLES (TNFR canonical)
# ============================================================================

#: The symbols of this module, created with SymPy at their first use: the
#: time ``t``, the positive capacity ``nu_f``, the signed pressure
#: ``DELTA_NFR``, the form ``EPI`` and the coherence ``C`` as functions of
#: time, and the phase ``phi``.
_SYMBOL_NAMES = ("t", "nu_f", "DELTA_NFR", "EPI", "C", "phi")


def _sympy() -> Any:
    """Return SymPy, importing it and creating the symbols at the first call."""
    import sympy

    namespace = globals()
    if "t" not in namespace:
        namespace.update(
            # Time variable
            t=sympy.Symbol("t", real=True, positive=True),
            # Positive-capacity symbol for the calculations below.
            nu_f=sympy.Symbol("nu_f", real=True, positive=True),
            # Nodal gradient (reorganization pressure): positive or negative
            DELTA_NFR=sympy.Symbol("DELTA_NFR", real=True),
            # EPI as function of time
            EPI=sympy.Function("EPI"),
            # Coherence
            C=sympy.Function("C"),
            # Phase
            phi=sympy.Symbol("phi", real=True),
        )
    return sympy


def _symbol(name: str) -> Any:
    """A symbol of this module, created with SymPy at its first use."""
    _sympy()
    return globals()[name]


def __getattr__(name: str) -> Any:
    """Serve the symbols of the module, which exist from their first use."""
    if name in _SYMBOL_NAMES:
        return _symbol(name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *_SYMBOL_NAMES})


# ============================================================================
# NODAL EQUATION
# ============================================================================


def get_nodal_equation() -> sp.Eq:
    """
    Return the unforced scalar form row.

    ∂EPI/∂t = νf · ΔNFR

    Returns:
        Sympy equation with symbolic capacity and signed pressure.

    A zero product freezes this form row only. Other state rows and the
    pressure law must be specified separately; full equilibrium does not follow.
    """
    sp = _sympy()
    t, form = _symbol("t"), _symbol("EPI")
    return sp.Eq(
        sp.Derivative(form(t), t),
        _symbol("nu_f") * _symbol("DELTA_NFR"),
        evaluate=False,
    )


def solve_nodal_equation_constant_params(
    nu_f_val: float | sp.Expr,
    delta_nfr_val: float | sp.Expr,
    EPI_0: float | sp.Expr,
    t0: float | sp.Expr = 0,
) -> sp.Expr:
    """
    Solve nodal equation analytically for constant νf and ΔNFR.

    Solution: EPI(t) = EPI_0 + νf · ΔNFR · (t - t0)

    Args:
        nu_f_val: Held reorganization capacity
        delta_nfr_val: Held signed pressure
        EPI_0: Initial EPI value
        t0: Initial time

    Returns:
        Symbolic expression for EPI(t)

    All arguments are held scalar expressions independent of ``t``. Each is
    sympified before arithmetic; supplied symbols are retained without
    placeholder substitution or solver-generated integration constants.
    The increment stays factored to avoid losing the initial form when
    expanding approximate coefficients around a large time origin. Approximate
    inputs retain their SymPy precision; this is not an exact-arithmetic or
    execution-admission certificate.
    """
    sp = _sympy()
    t = _symbol("t")
    capacity = sp.sympify(nu_f_val)
    pressure = sp.sympify(delta_nfr_val)
    initial_form = sp.sympify(EPI_0)
    initial_time = sp.sympify(t0)
    rate = capacity * pressure
    if rate.is_zero is True:
        return initial_form
    return initial_form + sp.Mul(rate, t - initial_time, evaluate=False)


# ============================================================================
# INTEGRATION UNDER SUPPLIED LAWS
# ============================================================================


def integrated_evolution_symbolic() -> sp.Integral:
    """
    Return the symbolic form increment integrated over a supplied interval.

    EPI(t_f) = EPI(t_0) + ∫[t_0 to t_f] νf(τ) · ΔNFR(τ) dτ

    Returns:
        Integral of capacity times pressure, without the initial form value.

    No capacity or pressure evolution law is selected here. Convergence,
    coherence and grammar admission require their own hypotheses.
    """
    sp = _sympy()
    tau = sp.Symbol("tau", real=True, positive=True)
    t_0, t_f = sp.symbols(("t_0", "t_f"), real=True, positive=True)

    nu_f_func = sp.Function("nu_f")
    delta_nfr_func = sp.Function("DELTA_NFR")

    integrand = nu_f_func(tau) * delta_nfr_func(tau)

    return sp.Integral(integrand, (tau, t_0, t_f))


def check_convergence_exponential(
    growth_rate: float, time_horizon: float
) -> tuple[bool, str, float | None]:
    """
    Integrate a supplied exponential pressure with unit capacity and amplitude.

    The prescribed law is ``DELTA_NFR(t) = exp(growth_rate * t)``.

    Args:
        growth_rate: Finite represented λ (exponential rate).
        time_horizon: Finite nonnegative represented integration limit.

    Returns:
        ``(converges, explanation, integral_value)``. The Boolean concerns
        the improper integral over ``[0, infinity)`` under this supplied law.
        The value instead concerns the supplied finite horizon, or is ``None``
        when it cannot be materialized as a finite nonzero-preserving float.

    For real finite rates and a finite nonnegative horizon the mathematical
    integral is finite for every rate. Over an infinite horizon it converges
    only for a negative rate; zero rate gives linear form growth. This does not
    establish grammar U2, equilibrium or an operator-selection rule.
    """
    growth_rate, exact_rate = finite_represented_real(growth_rate, "growth_rate")
    _, exact_horizon = nonnegative_represented_time(time_horizon, "time_horizon")
    sp = _sympy()
    from sympy.core.evalf import PrecisionExhausted

    nu_f = _symbol("nu_f")
    lambda_sym = sp.Symbol("lambda", real=True)
    tau = sp.Symbol("tau", real=True, positive=True)
    DELTA_NFR_0 = sp.Symbol("DELTA_NFR_0", real=True, positive=True)
    T = sp.Symbol("T", real=True, positive=True)

    # Exponential growth model
    delta_nfr_exp = DELTA_NFR_0 * sp.exp(lambda_sym * tau)

    # Assume constant νf for simplicity
    integrand = nu_f * delta_nfr_exp

    # Integrate
    integral = sp.integrate(integrand, (tau, 0, T))
    integral_simplified = sp.simplify(integral)

    # Substitute actual values
    integral_value = integral_simplified.subs(
        [
            (lambda_sym, sp.Rational(exact_rate.numerator, exact_rate.denominator)),
            (T, sp.Rational(exact_horizon.numerator, exact_horizon.denominator)),
            (nu_f, 1),  # Normalized
            (DELTA_NFR_0, 1),
        ]
    )

    converges = growth_rate < 0

    if growth_rate < 0:
        explanation = f"Convergent improper integral: λ={growth_rate} < 0"
    elif growth_rate == 0:
        explanation = (
            f"Divergent improper integral: λ={growth_rate} = 0 (linear form growth)"
        )
    else:
        explanation = f"Divergent improper integral: λ={growth_rate} > 0"

    try:
        # Small represented rates require extra precision for exp(lambda*T)-1.
        val = float(integral_value.evalf(17, maxn=1000, strict=True))
    except (OverflowError, TypeError, ValueError, PrecisionExhausted):
        val = None
    if val is not None and (
        not math.isfinite(val) or (val == 0.0 and exact_horizon != 0)
    ):
        val = None

    return converges, explanation, val


# ============================================================================
# PRODUCT RULE FOR THE UNFORCED FORM ROW
# ============================================================================


def compute_second_derivative_symbolic() -> sp.Expr:
    """
    Return the product-rule expression for the second form derivative.

    ∂²EPI/∂t² = ∂(νf · ΔNFR)/∂t = (∂νf/∂t)·ΔNFR + νf·(∂ΔNFR/∂t)

    Returns:
        Symbolic second derivative expression

    The identity assumes differentiable capacity and pressure in the same
    clock, with no additive source in the form row. Its magnitude alone does
    not establish stability, bifurcation or admission of a named operator.
    """
    sp = _sympy()
    t = _symbol("t")
    # Second derivative (product rule)
    nu_f_func = sp.Function("nu_f")
    delta_nfr_func = sp.Function("DELTA_NFR")

    # ∂²EPI/∂t² = d/dt(νf · ΔNFR)
    second_deriv = sp.Derivative(nu_f_func(t), t) * delta_nfr_func(t) + nu_f_func(
        t
    ) * sp.Derivative(delta_nfr_func(t), t)

    return second_deriv


# ============================================================================
# UTILITIES
# ============================================================================


def latex_export(expr: sp.Expr) -> str:
    """
    Export symbolic expression to LaTeX format.

    Args:
        expr: Sympy expression

    Returns:
        LaTeX string for documentation/papers
    """
    return str(_sympy().latex(expr))


def pretty_print(expr: sp.Expr) -> str:
    """
    Pretty-print symbolic expression.

    Args:
        expr: Sympy expression

    Returns:
        Human-readable string representation
    """
    return str(_sympy().pretty(expr))
