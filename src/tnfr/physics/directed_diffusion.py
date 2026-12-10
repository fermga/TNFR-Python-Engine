r"""Directed non-normal structural dynamics.

The structural-diffusion operator ``L_rw = I − D_out⁻¹ W`` uses outgoing
conductance. Even for an undirected graph its matrix need not be symmetric:
on positive-strength vertices, symmetric W makes it similar through D^(1/2)
to the symmetric normalized Laplacian. Raw Euclidean normality is a separate
property. On a non-normal operator the naive orthogonal spectral reading
does not apply:

* ``eigh`` requires a symmetric/Hermitian representation;
* a stable spectrum (``spectral_abscissa(−L) ≤ 0``) does **not** exclude
  **transient amplification** of ``‖e^{−tL}‖``;
* right eigenvectors are not orthogonal, so ``Q Qᴴ`` is not the spectral
  projector — the correct object is the Schur / Riesz form.

Directed **circulant** Cayley graphs (the residue digraphs of R2) are a benign
special case: they are normal, so their transient gain is ``1`` and the R2/C4
spectral machinery applies unchanged.  This module separates the two regimes and
certifies the non-normal one with numpy-only measures (transient gain,
pseudospectral / Kreiss bound), gating the Schur residual on SciPy.

**U2 scope.** These matrix diagnostics do not prove grammar sufficiency or
convergence for arbitrary pressure laws. Semigroup norms depend on the chosen
metric, and a diffusion generator retains stationary modes. Its nonpositive
spectral abscissa does not imply decay of the full state to zero. The canonical
U2 metric and generalized bound remain open.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from numbers import Real
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike

from ..mathematics._weight_normalization import normalize_weights
from ..mathematics.unified_numerical import trapezoid
from .spectral_projectors import (
    commutator_norm,
    derived_tolerance,
    is_normal,
    matrix_exponential,
    pseudospectral_bound,
    schur_residual,
    scipy_available,
    spectral_abscissa,
    transient_gain,
)

__all__ = [
    "directed_rw_laplacian",
    "directed_cayley_adjacency",
    "is_directed_circulant",
    "DirectedDynamicsCertificate",
    "certify_directed_dynamics",
    "NormKind",
    "stationary_distribution",
    "state_norm",
    "induced_operator_norm",
    "transient_gain_in_norm",
    "stationary_transient_gain",
    "is_stationary_contraction",
    "net_reorganization",
    "total_reorganization",
    "U2IntegralReadings",
    "u2_integral_readings",
    "consensus_projection",
    "nonconsensus_abscissa",
    "sustained_gain",
    "structural_time",
    "clock_change_residual",
    "reorganization_time_invariance_residual",
    "total_variation_bound",
    "dissipative_envelope_bound",
    "stationary_envelope_constants",
    "stationary_envelope_bound",
    "StructuralTimeCertificate",
    "certify_structural_time",
]


def _row_normalized_transition(adjacency: ArrayLike) -> np.ndarray:
    """Validated outgoing transition with absorbing zero-strength rows.

    Divide rows directly instead of forming reciprocal strengths, which can
    overflow for subnormal conductance. Scaling each nonzero row by its largest
    entry first also avoids overflow in a sum of finite conductances. Returned
    storage is independent of the input matrix.
    """
    try:
        if np.iscomplexobj(adjacency):
            raise ValueError("Adjacency must contain real conductance")
        weights = np.asarray(adjacency, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Adjacency must be a square real matrix") from exc
    if weights.ndim != 2 or weights.shape[0] != weights.shape[1]:
        raise ValueError("Adjacency must be a square real matrix")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
        raise ValueError("Adjacency requires finite nonnegative conductance")

    transition, row_scale, _ = normalize_weights(weights)
    sinks = np.flatnonzero(row_scale == 0.0)
    transition[sinks, sinks] = 1.0
    return transition


def _outgoing_laplacian(transition: np.ndarray) -> np.ndarray:
    """Assemble I - P with an explicit escape rate at holding or absorbing rows."""
    laplacian = -transition
    np.fill_diagonal(laplacian, 0.0)
    diagonal = np.ones(len(transition))
    holding = np.diag(transition) > 0.0
    # Subtracting an almost unit holding probability erases weak transitions.
    # An absorbing sink has no off-diagonal mass and hence has zero escape.
    if np.any(holding):
        diagonal[holding] = -laplacian.sum(axis=1)[holding]
    np.fill_diagonal(laplacian, diagonal)
    return laplacian


def directed_rw_laplacian(adjacency: ArrayLike) -> np.ndarray:
    r"""Outgoing random-walk Laplacian ``L_rw = I − P`` (convention C1).

    Input is a square matrix of finite nonnegative conductance. Positive rows
    use ``P_ij = W_ij / sum_j W_ij``. Zero-strength rows are absorbing in P and
    zero in L: the sink's own state is fixed, but it can still influence nodes
    with arcs pointing to it. Self-loops contribute once to row strength.
    """
    transition = _row_normalized_transition(adjacency)
    return _outgoing_laplacian(transition)


def directed_cayley_adjacency(n: int, connection: Iterable[int]) -> np.ndarray:
    r"""Directed circulant Cayley adjacency on ``ℤ/nℤ`` (edge ``i → i + s``).

    A circulant is **normal**, so its directed diffusion has no transient growth
    — the benign special case (R2 residue digraphs).
    """
    conn = {int(s) % n for s in connection}
    w = np.zeros((n, n), dtype=float)
    for i in range(n):
        for s in conn:
            w[i][(i + s) % n] = 1.0
    return w


def is_directed_circulant(adjacency: ArrayLike, *, tol: float | None = None) -> bool:
    r"""Whether the adjacency is circulant (each row a cyclic shift of row 0)."""
    w = np.asarray(adjacency, dtype=float)
    n = w.shape[0]
    if tol is None:
        tol = derived_tolerance(w)
    first = w[0]
    for i in range(1, n):
        if not np.allclose(w[i], np.roll(first, i), atol=max(tol, 1e-12)):
            return False
    return True


@dataclass(frozen=True)
class DirectedDynamicsCertificate:
    """Spectral / transient certificate for a directed diffusion generator ``−L``.

    Attributes
    ----------
    normal:
        Whether ``L`` is normal (``L Lᴴ = Lᴴ L``).
    commutator:
        ``‖L Lᴴ − Lᴴ L‖₂`` (zero iff normal).
    abscissa:
        Spectral abscissa ``α(−L) = max Re λ(−L)``. Diffusion retains stationary
        modes; a nonpositive value does not imply full-state decay to zero.
    asymptotically_stable:
        Legacy flag for ``abscissa ≤ tol`` (no positive spectral growth),
        not a claim that the stationary subspace decays.
    transient_gain:
        Peak ``‖e^{−tL}‖₂``; ``> 1`` ⇒ transient amplification.
    has_transient_amplification:
        ``transient_gain > 1 + tol``.
    pseudospectral_bound:
        Kreiss lower bound on the transient gain from the resolvent.
    schur_residual:
        ``‖L − Q T Qᴴ‖₂`` if SciPy is available, else ``None`` (gated).
    """

    normal: bool
    commutator: float
    abscissa: float
    asymptotically_stable: bool
    transient_gain: float
    has_transient_amplification: bool
    pseudospectral_bound: float
    schur_residual: float | None


def certify_directed_dynamics(
    adjacency: ArrayLike, *, t_max: float = 10.0, samples: int = 200
) -> DirectedDynamicsCertificate:
    r"""Certify the directed diffusion generator ``−L_rw`` of a digraph.

    Measures normality, spectral growth (abscissa), and transient
    behaviour (gain + pseudospectral bound) — the transient measures are what a
    stable spectrum alone cannot provide for a non-normal operator.
    """
    laplacian = directed_rw_laplacian(adjacency)
    generator = -laplacian  # the diffusion flow ∂x/∂t = −L x
    tol = derived_tolerance(laplacian)
    commutator = commutator_norm(laplacian)
    normal = is_normal(laplacian, tol=tol)
    abscissa = spectral_abscissa(generator)
    gain = transient_gain(generator, t_max=t_max, samples=samples)
    kreiss = pseudospectral_bound(generator)
    schur = schur_residual(laplacian) if scipy_available() else None
    return DirectedDynamicsCertificate(
        normal=normal,
        commutator=commutator,
        abscissa=abscissa,
        asymptotically_stable=abscissa <= tol,
        transient_gain=gain,
        has_transient_amplification=gain > 1.0 + tol,
        pseudospectral_bound=kreiss,
        schur_residual=schur,
    )


# ════════════════════════════════════════════════════════════════════════════
# Metric layer and U2 integral semantics
# The Euclidean transient gain of a non-normal generator can exceed 1. But
# the physical reading of U2 depends on the NORM, and the report shows the growth
# may be a metric artefact: in the stationary-weighted norm L²(π) the diffusion
# semigroup is a contraction (Jensen), so its transient gain is ≤ 1. This layer
# exposes both norms and both integral readings WITHOUT deciding U2 — that
# decision (which norm is canonical) stays OPEN until the gate in AGENTS.md §6 is
# met.
# ════════════════════════════════════════════════════════════════════════════
class NormKind(Enum):
    """The norm in which a state / operator gain is measured.

    ``EUCLIDEAN`` is the unweighted per-node ℓ² norm (the canonical TNFR
    per-node structural energy corresponds to this unweighted sum).
    ``STATIONARY`` is the ``L²(π)`` norm weighted by the stationary distribution
    ``π`` of the random walk, in which the diffusion semigroup is a contraction.
    """

    EUCLIDEAN = "euclidean"
    STATIONARY = "stationary"


def stationary_distribution(
    adjacency: ArrayLike, *, tol: float | None = None
) -> np.ndarray:
    r"""Strictly positive stationary ``π`` for the outgoing walk ``P = I−L``.

    Uses the same validated transition as :func:`directed_rw_laplacian`,
    including absorbing zero-strength rows. Solves the equivalent left-null
    equation for the escape-rate Laplacian, scaled by its largest entry to
    retain slow transport, and verifies balance and unit total mass. The stationary-norm API retains its strict positivity gate;
    it does not return an arbitrary sink-supported measure of a reducible
    graph. A strongly connected finite walk has a unique positive stationary
    distribution; the one-node absorbing walk is also supported.
    """
    transition = _row_normalized_transition(adjacency)
    if not len(transition):
        raise ValueError("A stationary distribution requires at least one node")
    if tol is None:
        tol = derived_tolerance(transition)
    if not np.isfinite(tol) or tol < 0.0:
        raise ValueError("Stationary tolerance must be finite and nonnegative")
    laplacian = _outgoing_laplacian(transition)
    scale = np.max(np.abs(laplacian))
    if scale:
        laplacian /= scale
    vals, vecs = np.linalg.eig(laplacian.T)
    idx = int(np.argmin(np.abs(vals)))
    pi = np.real(vecs[:, idx])
    total = pi.sum()
    if abs(total) < np.finfo(float).eps:
        raise ValueError("degenerate stationary vector (graph not irreducible)")
    pi = pi / total
    if np.min(pi) <= tol:
        raise ValueError(
            "stationary distribution is not strictly positive; the L²(π) norm "
            "requires positive stationary weights"
        )
    residual_tolerance = max(tol, len(transition) * np.finfo(float).eps)
    if (
        not np.all(np.isfinite(pi))
        or abs(vals[idx]) > residual_tolerance
        or np.max(np.abs(pi @ laplacian)) > residual_tolerance
        or abs(float(pi.sum()) - 1.0) > residual_tolerance
    ):
        raise ValueError("Stationary eigenvector does not satisfy the walk balance")
    return pi


def state_norm(
    vec: ArrayLike, *, kind: NormKind = NormKind.EUCLIDEAN, pi: np.ndarray | None = None
) -> float:
    r"""Norm of a state vector in the chosen metric.

    ``EUCLIDEAN``: ``‖v‖₂``.  ``STATIONARY``: ``‖v‖_{2,π} = √(Σ π_i v_i²)``.
    """
    v = np.asarray(vec, dtype=float)
    if kind is NormKind.EUCLIDEAN:
        return float(np.linalg.norm(v, 2))
    if pi is None:
        raise ValueError("the stationary norm requires the distribution pi")
    p = np.asarray(pi, dtype=float)
    return float(np.sqrt(np.sum(p * v * v)))


def induced_operator_norm(
    matrix: ArrayLike,
    *,
    kind: NormKind = NormKind.EUCLIDEAN,
    pi: np.ndarray | None = None,
) -> float:
    r"""Operator norm induced by the chosen state norm.

    ``EUCLIDEAN``: spectral norm ``‖M‖₂``.  ``STATIONARY``:
    ``‖M‖_{2,π} = ‖S M S⁻¹‖₂`` with ``S = diag(√π)`` (the similarity that turns
    the π-weighted inner product into the standard one).
    """
    m = np.asarray(matrix, dtype=float)
    if kind is NormKind.EUCLIDEAN:
        return float(np.linalg.norm(m, 2))
    if pi is None:
        raise ValueError("the stationary norm requires the distribution pi")
    s = np.sqrt(np.asarray(pi, dtype=float))
    return float(np.linalg.norm((s[:, None] * m) / s[None, :], 2))


def transient_gain_in_norm(
    generator: ArrayLike,
    *,
    kind: NormKind = NormKind.EUCLIDEAN,
    pi: np.ndarray | None = None,
    t_max: float = 12.0,
    samples: int = 180,
) -> float:
    r"""``max_{t∈[0, t_max]} ‖e^{tA}‖`` in the chosen norm.

    In the ``EUCLIDEAN`` norm a non-normal stable ``A`` can give ``> 1``; in the
    ``STATIONARY`` norm the diffusion semigroup is a contraction so it is ``≤ 1``.
    """
    a = np.asarray(generator, dtype=float)
    gain = 0.0
    for t in np.linspace(0.0, t_max, samples):
        gain = max(
            gain,
            induced_operator_norm(matrix_exponential(a * t), kind=kind, pi=pi),
        )
    return gain


def stationary_transient_gain(
    adjacency: ArrayLike, *, t_max: float = 12.0, samples: int = 180
) -> float:
    r"""Peak ``‖e^{−tL}‖_{2,π}`` of the diffusion semigroup (should be ``≤ 1``)."""
    pi = stationary_distribution(adjacency)
    generator = -directed_rw_laplacian(adjacency)
    return transient_gain_in_norm(
        generator, kind=NormKind.STATIONARY, pi=pi, t_max=t_max, samples=samples
    )


def is_stationary_contraction(
    adjacency: ArrayLike, *, t_max: float = 12.0, samples: int = 180
) -> bool:
    r"""Whether the diffusion semigroup contracts in ``L²(π)`` (gain ``≤ 1``).

    True for every (strongly connected) directed graph — the Euclidean transient
    amplification does not appear in the stationary-weighted energy.
    """
    pi = stationary_distribution(adjacency)
    generator = -directed_rw_laplacian(adjacency)
    tol = derived_tolerance(generator)
    gain = transient_gain_in_norm(
        generator, kind=NormKind.STATIONARY, pi=pi, t_max=t_max, samples=samples
    )
    return gain <= 1.0 + tol


def net_reorganization(
    generator: ArrayLike,
    x0: ArrayLike,
    *,
    kind: NormKind = NormKind.EUCLIDEAN,
    pi: np.ndarray | None = None,
    t_infinity: float = 60.0,
) -> float:
    r"""Net displacement ``‖x(∞) − x(0)‖`` — the norm of the **signed** integral
    ``∫₀^∞ ẋ dt = x(∞) − x(0)`` (reorganizations may cancel)."""
    a = np.asarray(generator, dtype=float)
    x0 = np.asarray(x0, dtype=float)
    x_inf = matrix_exponential(a * t_infinity) @ x0
    return state_norm(x_inf - x0, kind=kind, pi=pi)


def total_reorganization(
    generator: ArrayLike,
    x0: ArrayLike,
    *,
    kind: NormKind = NormKind.EUCLIDEAN,
    pi: np.ndarray | None = None,
    t_max: float = 60.0,
    samples: int = 400,
) -> float:
    r"""Sampled structural variation on ``[0, t_max]``.

    This is the accumulated reorganization with **no cancellation** (``≥``
    net) over the declared finite window. It is not an infinite-horizon
    integral unless a separate tail argument is supplied.
    """
    a = np.asarray(generator, dtype=float)
    x0 = np.asarray(x0, dtype=float)
    ts = np.linspace(0.0, t_max, samples)
    speeds = [
        state_norm(a @ (matrix_exponential(a * t) @ x0), kind=kind, pi=pi) for t in ts
    ]
    return float(trapezoid(speeds, ts))


@dataclass(frozen=True)
class U2IntegralReadings:
    """The two finite-window readings of the U2 convergence integral.

    ``net`` is the signed displacement over the declared terminal time
    (cancellation allowed); ``total`` is the sampled structural variation (no
    cancellation). Which one U2 canonically means is **OPEN**; ``net ≤ total``
    is a finite-window comparison.
    """

    norm_kind: str
    net: float
    total: float

    @property
    def net_le_total(self) -> bool:
        return self.net <= self.total + 1e-9


def u2_integral_readings(
    adjacency: ArrayLike,
    x0: ArrayLike,
    *,
    kind: NormKind = NormKind.EUCLIDEAN,
    t_max: float = 60.0,
    samples: int = 400,
) -> U2IntegralReadings:
    r"""Both U2 integral readings for the diffusion of ``x0`` on the digraph.

    Exposes signed displacement vs total variation without deciding which is the
    canonical U2 quantity (the decision is gated in AGENTS.md §6).
    """
    generator = -directed_rw_laplacian(adjacency)
    pi = stationary_distribution(adjacency) if kind is NormKind.STATIONARY else None
    net = net_reorganization(generator, x0, kind=kind, pi=pi, t_infinity=t_max)
    total = total_reorganization(
        generator, x0, kind=kind, pi=pi, t_max=t_max, samples=samples
    )
    return U2IntegralReadings(kind.value, net, total)


# ════════════════════════════════════════════════════════════════════════════
# Structural-time theorem (scalar common frequency)
# For a scalar frequency ν_f(t) ≥ 0 the linear EPI transport ẋ = −ν_f(t) L x has
# the exact solution x(t) = e^{−s(t) L} x₀ with s(t) = ∫₀^t ν_f (all ν_f(τ) L
# commute, L constant). ν_f is a CLOCK CHANGE (mobility), not a mass: it rescales
# the speed along a FIXED state-space trajectory. On the non-consensus subspace
# Q = I − 1πᵀ the semigroup decays (‖e^{−sL}Q‖ ≤ M e^{−ωs}), so the total
# reorganization is finite: J ≤ M‖LQ‖‖x₀‖/ω. Linear EPI channel, fixed graph.
# ════════════════════════════════════════════════════════════════════════════
def consensus_projection(adjacency: ArrayLike) -> np.ndarray:
    r"""Projection ``Q = I − 1 πᵀ`` out of the stationary consensus mode.

    ``Q`` annihilates the consensus (``Q·1 = 0``, ``πᵀQ = 0``), is idempotent,
    and commutes with ``L`` (``L·1 = 0`` and ``πᵀL = 0`` give ``LQ = QL = L``).
    """
    pi = stationary_distribution(adjacency)
    n = len(pi)
    return np.eye(n) - np.outer(np.ones(n), pi)


def nonconsensus_abscissa(adjacency: ArrayLike, *, tol: float | None = None) -> float:
    r"""``ω = min_{λ≠0} Re λ(L)`` — the relaxation rate on the non-consensus
    subspace (the spectral gap of the diffusion generator)."""
    laplacian = directed_rw_laplacian(adjacency)
    if tol is None:
        tol = derived_tolerance(laplacian)
    eig = np.linalg.eigvals(laplacian)
    nonzero = eig[np.abs(eig) > tol]
    if nonzero.size == 0:
        return 0.0
    return float(np.min(nonzero.real))


def sustained_gain(
    adjacency: ArrayLike, *, t_max: float = 40.0, samples: int = 200
) -> float:
    r"""``M = sup_{s≥0} ‖e^{−sL} Q‖₂`` — the sustained non-consensus gain.

    ``M = 1`` for a normal generator (contraction); ``M > 1`` for a non-normal
    one (the transient cost that a stable spectrum alone does not show).
    """
    laplacian = directed_rw_laplacian(adjacency)
    q = consensus_projection(adjacency)
    gain = 0.0
    for s in np.linspace(0.0, t_max, samples):
        gain = max(
            gain, float(np.linalg.norm(matrix_exponential(-laplacian * s) @ q, 2))
        )
    return gain


def structural_time(vf: Callable[[float], float], t_grid: ArrayLike) -> np.ndarray:
    r"""Capacity exposure ``s(t) = ∫_{t_grid[0]}^t ν_f(τ) dτ``.

    This cumulative trapezoidal approximation starts at zero at the supplied
    grid origin. It is not a phase-synchronization clock or a physical-time
    calibration.
    """
    t = np.asarray(t_grid, dtype=float)
    vals = np.array([float(vf(ti)) for ti in t], dtype=float)
    ds = (vals[1:] + vals[:-1]) / 2.0 * np.diff(t)
    return np.concatenate([[0.0], np.cumsum(ds)])


def _rk4_transport(
    laplacian: np.ndarray,
    x0: ArrayLike,
    vf: Callable[[float], float],
    t_grid: np.ndarray,
) -> np.ndarray:
    r"""RK4 integration of ``ẋ = −ν_f(t) L x`` on ``t_grid`` (returns x(t))."""
    x = np.asarray(x0, dtype=float).copy()
    out = [x.copy()]
    for i in range(len(t_grid) - 1):
        t, h = t_grid[i], t_grid[i + 1] - t_grid[i]

        def f(tt: float, xx: np.ndarray) -> np.ndarray:
            return -float(vf(tt)) * (laplacian @ xx)

        k1 = f(t, x)
        k2 = f(t + h / 2, x + h / 2 * k1)
        k3 = f(t + h / 2, x + h / 2 * k2)
        k4 = f(t + h, x + h * k3)
        x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(x.copy())
    return np.array(out)


def clock_change_residual(
    adjacency: ArrayLike, x0: ArrayLike, vf: Callable[[float], float], t_grid: ArrayLike
) -> float:
    r"""``max_t ‖x_RK4(t) − e^{−s(t)L} x₀‖`` for ``ẋ = −ν_f(t) L x``.

    A numerical (non-exponential) integrator of the time-varying ODE converges to
    the clock-changed exponential ``e^{−s(t)L} x₀`` — the structural-time theorem.
    """
    laplacian = directed_rw_laplacian(adjacency)
    t = np.asarray(t_grid, dtype=float)
    x_rk4 = _rk4_transport(laplacian, x0, vf, t)
    s = structural_time(vf, t)
    x0v = np.asarray(x0, dtype=float)
    x_exact = np.array([matrix_exponential(-laplacian * si) @ x0v for si in s])
    return float(np.max(np.abs(x_rk4 - x_exact)))


def reorganization_time_invariance_residual(
    adjacency: ArrayLike, x0: ArrayLike, vf: Callable[[float], float], t_grid: ArrayLike
) -> float:
    r"""Relative residual of the change-of-variables identity

    ``∫ ν_f(t) ‖L e^{−s(t)L} Q x₀‖ dt = ∫ ‖L e^{−sL} Q x₀‖ ds``,

    i.e. the total reorganization is **invariant** under the ``ν_f`` clock change
    (it depends on the trajectory, not the speed).
    """
    laplacian = directed_rw_laplacian(adjacency)
    q = consensus_projection(adjacency)
    x0v = np.asarray(x0, dtype=float)
    t = np.asarray(t_grid, dtype=float)
    s = structural_time(vf, t)

    def speed(si: float) -> float:
        return float(
            np.linalg.norm(laplacian @ (matrix_exponential(-laplacian * si) @ q @ x0v))
        )

    lhs = float(trapezoid([float(vf(ti)) * speed(si) for ti, si in zip(t, s)], t))
    s_grid = np.linspace(0.0, s[-1], len(t))
    rhs = float(trapezoid([speed(si) for si in s_grid], s_grid))
    return abs(lhs - rhs) / max(rhs, np.finfo(float).eps)


def total_variation_bound(
    adjacency: ArrayLike, x0: ArrayLike, *, t_max: float = 60.0, samples: int = 600
) -> tuple[float, float, bool]:
    r"""``(J_window, bound, comparison_holds)`` on a finite window.

    ``J_window`` is the trapezoidal integral on ``[0, t_max]``. The comparison
    is an analytic dissipative envelope when the restricted logarithmic norm is
    strictly negative; otherwise the bound is infinite and the result is
    explicitly inconclusive beyond the sampled window.
    """
    if not np.isfinite(t_max) or t_max < 0.0:
        raise ValueError("t_max must be finite and nonnegative")
    if samples < 2:
        raise ValueError("samples must be at least 2")
    laplacian = directed_rw_laplacian(adjacency)
    q = consensus_projection(adjacency)
    x0v = np.asarray(x0, dtype=float)
    ts = np.linspace(0.0, t_max, samples)
    speeds = [
        float(
            np.linalg.norm(laplacian @ (matrix_exponential(-laplacian * s) @ q @ x0v))
        )
        for s in ts
    ]
    j = float(trapezoid(speeds, ts))
    bound = dissipative_envelope_bound(adjacency, x0v)
    return j, bound, j <= bound * (1.0 + 1e-6)


def dissipative_envelope_bound(adjacency: ArrayLike, x0: ArrayLike) -> float:
    r"""Analytic total-variation envelope for a strictly dissipative restriction.

    If ``mu = lambda_min((L_sub+L_sub.T)/2) > 0``, then
    ``||exp(-s L_sub)||₂ <= exp(-mu s)``. This yields the named bound
    ``||L V||₂ ||Q||₂ ||x0||₂ / mu`` for the full structural-time integral.
    Return infinity when ``mu <= 0``: no sampled peak is promoted to a tail
    certificate.
    """
    from .transient_u2 import nonconsensus_basis

    laplacian = directed_rw_laplacian(adjacency)
    q = consensus_projection(adjacency)
    basis = nonconsensus_basis(adjacency)
    restricted = basis.T @ laplacian @ basis
    mu = float(np.min(np.linalg.eigvalsh((restricted + restricted.T) / 2.0)))
    if mu <= 0.0:
        return float("inf")
    return (
        float(np.linalg.norm(laplacian @ basis, 2))
        * float(np.linalg.norm(q, 2))
        * float(np.linalg.norm(np.asarray(x0, dtype=float), 2))
        / mu
    )


def _finite_real_vector(values: ArrayLike, size: int, message: str) -> np.ndarray:
    """Admit original scalar kinds before binary64 conversion.

    Booleans, complex values, text and nonfinite entries are refused instead
    of being coerced, and the vector must be aligned with the node order.
    """
    try:
        raw = np.asarray(values, dtype=object)
        if raw.shape != (size,) or any(
            isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            for value in raw
        ):
            raise ValueError(message)
        vector = np.array(raw, dtype=float)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not np.all(np.isfinite(vector)):
        raise ValueError(message)
    return vector


def stationary_envelope_constants(
    adjacency: ArrayLike, *, capacity: ArrayLike | None = None
) -> tuple[float, float]:
    r"""``(M, omega)`` of the Euclidean envelope given by stationary-metric decay.

    For fixed positive capacity ``nu`` (unit when omitted) the flow
    ``x' = −diag(nu) L x`` conserves the mean weighted by ``h_i = π_i/nu_i``,
    and the centred energy ``V = ½ Σ h_i y_i²`` obeys
    ``V' = −½ Σ_ij π_i P_ij (y_i − y_j)² ≤ −2 omega V``. Here ``omega`` is the
    first positive generalized eigenvalue of ``B_π v = λ diag(h) v`` and
    ``B_π = Π − (ΠP + PᵀΠ)/2`` is the Laplacian of the symmetrized stationary
    flow. Because ``h_min ‖y‖₂² ≤ 2V ≤ h_max ‖y‖₂²``, every centred state obeys
    ``‖y(t)‖₂ ≤ M e^{−omega t} ‖y(0)‖₂`` with ``M = √(h_max/h_min)``.

    ``omega`` is positive on a strongly connected graph, including generators
    whose Euclidean logarithmic norm certifies nothing. On symmetric
    conductance ``π ∝ d`` and ``omega`` is the rate of the symmetric diffusion
    theorem. The envelope is a sufficient bound in the Euclidean norm and does
    not select the canonical U2 metric. A rate at or below the derived
    tolerance is returned as ``0.0``: no rate is certified. A single node
    returns ``(1.0, inf)``.
    """
    pi = stationary_distribution(adjacency)
    size = len(pi)
    weights = pi
    if capacity is not None:
        message = "capacity must be a finite positive vector aligned with adjacency"
        rates = _finite_real_vector(capacity, size, message)
        if np.any(rates <= 0.0):
            raise ValueError(message)
        weights = pi / rates
    if size == 1:
        return 1.0, float("inf")
    flow = pi[:, None] * directed_rw_laplacian(adjacency)
    root = np.sqrt(weights)
    reduced = (flow + flow.T) / 2.0 / root[:, None] / root[None, :]
    omega = float(np.linalg.eigvalsh(reduced)[1])
    if omega <= derived_tolerance(reduced):
        omega = 0.0
    return float(np.sqrt(np.max(weights) / np.min(weights))), omega


def stationary_envelope_bound(adjacency: ArrayLike, x0: ArrayLike) -> float:
    r"""Total-variation envelope from the stationary-metric decay rate.

    With ``(M, omega)`` of :func:`stationary_envelope_constants` at unit
    capacity, ``J = ∫₀^∞ ‖L e^{−sL} Q x0‖₂ ds ≤ M ‖L V‖₂ ‖Q x0‖₂ / omega``.
    The bound is finite for every strongly connected graph, including the
    generators for which :func:`dissipative_envelope_bound` returns infinity.
    Return infinity when no positive rate is certified.
    """
    from .transient_u2 import nonconsensus_basis

    gain, omega = stationary_envelope_constants(adjacency)
    q = consensus_projection(adjacency)
    state = _finite_real_vector(
        x0, len(q), "x0 must be a finite vector aligned with adjacency"
    )
    if len(q) == 1:
        return 0.0
    if omega <= 0.0:
        return float("inf")
    laplacian = directed_rw_laplacian(adjacency)
    basis = nonconsensus_basis(adjacency)
    return (
        gain
        * float(np.linalg.norm(laplacian @ basis, 2))
        * float(np.linalg.norm(q @ state, 2))
        / omega
    )


@dataclass(frozen=True)
class StructuralTimeCertificate:
    """Numerical checks of the scalar-frequency structural-time theorem.

    ``observation_window_structural`` is the accumulated capacity exposure
    from the supplied grid origin, not its last external time coordinate.
    ``total_reorganization`` is a quadrature over that exposure window.
    """

    nonconsensus_abscissa: float
    sustained_gain: float  # M
    clock_change_residual: float
    reorganization_invariance_residual: float
    total_reorganization: float
    total_reorganization_bound: float
    bound_holds: bool
    observation_window_structural: float
    tail_status: str


def certify_structural_time(
    adjacency: ArrayLike, x0: ArrayLike, vf: Callable[[float], float], t_grid: ArrayLike
) -> StructuralTimeCertificate:
    r"""Bundle the structural-time theorem checks for a digraph and ``ν_f(t)``."""
    omega = nonconsensus_abscissa(adjacency)
    m = sustained_gain(adjacency)
    clock = clock_change_residual(adjacency, x0, vf, t_grid)
    invariance = reorganization_time_invariance_residual(adjacency, x0, vf, t_grid)
    t = np.asarray(t_grid, dtype=float)
    if t.ndim != 1 or len(t) < 2 or not np.all(np.isfinite(t)):
        raise ValueError("t_grid must contain at least two finite times")
    if np.any(np.diff(t) < 0.0):
        raise ValueError("t_grid must be nondecreasing")
    exposure = structural_time(vf, t)
    horizon = float(exposure[-1])
    j, bound, holds = total_variation_bound(
        adjacency, x0, t_max=horizon, samples=max(2, len(t))
    )
    return StructuralTimeCertificate(
        nonconsensus_abscissa=omega,
        sustained_gain=m,
        clock_change_residual=clock,
        reorganization_invariance_residual=invariance,
        total_reorganization=j,
        total_reorganization_bound=bound,
        bound_holds=holds,
        observation_window_structural=horizon,
        tail_status="UNASSESSED_FINITE_WINDOW",
    )
