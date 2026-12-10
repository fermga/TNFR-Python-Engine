r"""Exact Krylov and Hankel rank utilities (R2 arithmetic-pulse support).

For rational ``L`` and seed ``v``, the reachable Krylov dimension is
``dim span{v, Lv, L²v, …}``. The scalar moment sequence ``μ_m = vᵀ Lᵐ v``
also depends on the output ``vᵀ``: its full Hankel rank counts the reachable
part visible to that output and can be smaller. For example,
``L = [[0, 0], [-1, 1]]`` and ``v = [1, 0]`` give Krylov dimension two but
moments ``(1, 0, 0, ...)`` and Hankel rank one.

Equality holds for a real symmetric operator with the same nonzero seed as
input and output, or more generally when the output is observable on the
reachable subspace. The pointed circulant arithmetic fixtures establish
their own equality through nonzero Fourier participation in both input and
output. A reversible operator needs its appropriate metric or a separately
proved observability condition; these functions do not infer one.

The functions compute ranks separately over ℚ using :class:`fractions.Fraction`.
A user-shortened moment sequence can undercount the full Hankel rank.
Integer and rational inputs remain exact; other admitted real coefficients
retain their binary64 values before rational arithmetic. Such a represented
matrix does not certify an ideal irrational model. No physical-state or
particle interpretation follows from these finite linear-algebra identities.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence
from fractions import Fraction

from ._exact_linear_algebra import (
    _ExactRowBasis,
    _ordered,
    _rational_matrix,
    _rational_vector,
)
from ._integer_admission import _integer_argument

__all__ = [
    "matvec",
    "moment_sequence",
    "hankel_matrix",
    "exact_rank",
    "krylov_dimension",
    "krylov_basis",
    "hankel_rank",
]

# Inputs are admitted at the boundary; recurrence arithmetic consumes Fractions.
Matrix = Iterable[Iterable[object]]
Vector = Iterable[object]
RationalMatrix = tuple[tuple[Fraction, ...], ...]
RationalVector = tuple[Fraction, ...]


def _system(L: Matrix, v: Vector) -> tuple[RationalMatrix, RationalVector]:
    matrix = _rational_matrix(L, "matrix", allow_empty=True)
    vector = _rational_vector(v, "vector")
    if len(matrix) != len(vector) or any(len(row) != len(vector) for row in matrix):
        raise ValueError("matrix must be square and match the vector dimension")
    return matrix, vector


def _count(value: int) -> int:
    count = _integer_argument(value, "count")
    if count < 0:
        raise ValueError("count must be nonnegative")
    return count


def _matvec(L: RationalMatrix, v: Sequence[Fraction]) -> list[Fraction]:
    return [sum((a * b for a, b in zip(row, v)), Fraction(0)) for row in L]


def matvec(L: Matrix, v: Vector) -> list[Fraction]:
    """Square matrix-vector product after shared real admission (exact)."""
    matrix, vector = _system(L, v)
    return _matvec(matrix, vector)


def _dot(u: Sequence[Fraction], v: Sequence[Fraction]) -> Fraction:
    return sum((a * b for a, b in zip(u, v)), Fraction(0))


def moment_sequence(L: Matrix, v: Vector, count: int) -> list[Fraction]:
    """The moments ``μ_m = vᵀ Lᵐ v`` for ``m = 0 … count−1`` (exact)."""
    count = _count(count)
    matrix, vector = _system(L, v)
    return _moments(matrix, vector, count)


def _moments(L: RationalMatrix, v: RationalVector, count: int) -> list[Fraction]:
    """Advance already admitted coordinates only as far as the last moment."""
    moments: list[Fraction] = []
    w = list(v)
    for index in range(count):
        moments.append(_dot(v, w))
        if index + 1 < count:
            w = _matvec(L, w)
    return moments


def hankel_matrix(moments: Vector) -> list[list[Fraction]]:
    """The ``r×r`` Hankel matrix ``H_{ij} = μ_{i+j}`` (``r = ⌈len/2⌉``)."""
    admitted = _rational_vector(moments, "moments")
    r = (len(admitted) + 1) // 2
    return [[admitted[i + j] for j in range(r)] for i in range(r)]


def exact_rank(matrix: Matrix) -> int:
    """Exact rank of the admitted rational matrix, including empty shapes.

    Integer division must not introduce floating arithmetic. Reject ragged
    rows and invalid scalars before pivot selection, even for zero columns.
    """
    admitted = _rational_matrix(matrix, "matrix", allow_empty=True)
    M = [list(row) for row in admitted]
    rows = len(M)
    cols = len(M[0]) if rows else 0
    if any(len(row) != cols for row in M):
        raise ValueError("matrix must be rectangular")
    used = [False] * rows
    rank = 0
    for col in range(cols):
        piv = next((r for r in range(rows) if not used[r] and M[r][col] != 0), None)
        if piv is None:
            continue
        used[piv] = True
        rank += 1
        pivot = M[piv][col]
        M[piv] = [x / pivot for x in M[piv]]
        for r in range(rows):
            if r != piv and M[r][col] != 0:
                factor = M[r][col]
                M[r] = [a - factor * b for a, b in zip(M[r], M[piv])]
    return rank


def krylov_dimension(L: Matrix, v: Vector) -> int:
    """``dim span{v, Lv, L²v, …}`` (exact incremental row reduction)."""
    matrix, vector = _system(L, v)
    n = len(vector)
    basis = _ExactRowBasis(n)
    w = list(vector)
    for dimension in range(n):
        if not basis.add(w):
            return dimension
        if dimension + 1 < n:
            w = _matvec(matrix, w)
    return n


def krylov_basis(L: Matrix, seeds: Iterable[Vector]) -> tuple[RationalVector, ...]:
    """Basis of the smallest ``L``-invariant subspace containing the seeds.

    The returned vectors are exact images ``Lᵏ s`` of the seeds, accepted in
    breadth-first order whenever one adds a direction, so their span is
    ``span{Lᵏ s : k ≥ 0, s ∈ seeds}``. A zero or dependent seed contributes
    nothing, and no seeds give the empty basis. The basis is not normalized
    in any metric: a consumer that needs one supplies it.
    """
    matrix = _rational_matrix(L, "matrix", allow_empty=True)
    n = len(matrix)
    if any(len(row) != n for row in matrix):
        raise ValueError("matrix must be square")
    frontier = deque(
        _rational_vector(seed, f"seeds[{index}]")
        for index, seed in enumerate(_ordered(seeds, "seeds"))
    )
    if any(len(seed) != n for seed in frontier):
        raise ValueError("every seed must match the matrix dimension")
    basis = _ExactRowBasis(n)
    accepted: list[RationalVector] = []
    while frontier and len(accepted) < n:
        vector = frontier.popleft()
        if basis.add(vector):
            accepted.append(vector)
            frontier.append(tuple(_matvec(matrix, vector)))
    return tuple(accepted)


def hankel_rank(L: Matrix, v: Vector, *, count: int | None = None) -> int:
    """Rank of the Hankel moment matrix of ``(L, v)`` (exact)."""
    matrix, vector = _system(L, v)
    n = len(vector)
    if count is None:
        count = max(0, 2 * n - 1)
    count = _count(count)
    return exact_rank(hankel_matrix(_moments(matrix, vector, count)))
