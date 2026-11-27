"""Shared distance-power row reduction for structural potential observers."""

import math
from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from typing import Any

from numpy.typing import DTypeLike

from ..mathematics.unified_numerical import np
from ..types import NodeId, TNFRGraph
from ._edge_semantics import structural_distance_rows
from ._helpers import compensated_sum


def streamed_potential(
    G: TNFRGraph,
    nodes: Sequence[NodeId],
    delta_nfr: Mapping[NodeId, float],
    alpha: float,
    dtype: DTypeLike,
) -> dict[NodeId, float]:
    """Sum admitted pressure over positive outgoing distances, one row at a time."""
    potential = {}
    for source, lengths in structural_distance_rows(G, nodes, fixed_metric=True):
        pairs = (
            (delta_nfr[target], distance)
            for target, distance in lengths.items()
            if target != source and distance > 0.0
        )
        potential[source] = potential_row_sum(pairs, alpha, dtype=dtype)
    return potential


def potential_row_sum(
    pairs: Iterable[tuple[float, float]], alpha: float, *, dtype: DTypeLike = float
) -> float:
    """Sum pressure/distance**alpha over admitted positive finite distances.

    Ordinary rows retain the selected floating dtype and compensated sum.
    Exceptional canonical inverse-square rows use the exact rational values
    of the represented pressure and distances before final float conversion.
    This prevents intermediate square overflow/underflow or signed cancellation
    from discarding a representable potential. It does not change path sums
    into exact rational shortest paths or certify landmark approximations.
    """
    pairs = tuple((source, distance) for source, distance in pairs if source != 0)
    if not pairs:
        return 0.0
    pressure = np.asarray([pair[0] for pair in pairs], dtype=dtype)
    distances = np.asarray([pair[1] for pair in pairs], dtype=dtype)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        powers = distances**alpha
        contributions = pressure / powers
    precision_dtype: np.dtype[Any] = np.dtype(dtype)
    unsafe = (
        np.any(~np.isfinite(powers))
        or np.any(powers == 0)
        or np.any(np.abs(powers) < np.finfo(precision_dtype).tiny)
        or np.any(~np.isfinite(contributions))
        or np.any((pressure != 0) & (contributions == 0))
    )
    if not unsafe:
        try:
            result = compensated_sum(contributions, dtype=dtype)
            if math.isfinite(result):
                return result
        except (OverflowError, ValueError):
            pass
    if alpha != 2.0:
        raise ValueError(
            "potential distance-power arithmetic exceeds the selected finite range"
        )
    exact = sum(
        (
            Fraction.from_float(float(source))
            / Fraction.from_float(float(distance)) ** 2
            for source, distance in pairs
        ),
        Fraction(),
    )
    try:
        return float(exact)
    except OverflowError:
        return math.inf if exact > 0 else -math.inf
