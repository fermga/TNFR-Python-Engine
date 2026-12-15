r"""Canonical coherence and auxiliary structural affinities.

The canonical total coherence is

.. math::
    C(t) = \frac{1}{1 + \operatorname{mean}|\Delta\mathrm{NFR}|
                         + \operatorname{mean}|d\mathrm{EPI}/dt|},

implemented by :func:`tnfr.metrics.common.compute_coherence` and re-exported
from this module.  :func:`coherence_matrix` computes a different object: a
bounded pairwise structural-affinity matrix from phase, EPI, frequency and Si.
The historical ``coherence operator`` name is retained by public APIs, but the
matrix is not another definition of ``C(t)`` and is not positive semidefinite
in general.

For example, under the default neighbour scope, three structurally identical
nodes on a path produce ``W = I + A_path``.  Its eigenvalues are
``1, 1 - sqrt(2), 1 + sqrt(2)``, so one is negative.  The matrix is real
symmetric because the implementation symmetrizes graph support, and every
stored entry lies in ``[0, 1]``.  Those facts make it an admissible auxiliary
Hermitian affinity in the legacy Hamiltonian model; they do not make it a
constitutive coherence observable or a Lyapunov functional.

Similarity Components
---------------------

Matrix elements :math:`w_{ij}` are computed from four structural similarity components:

.. math::
    w_{ij} = w_{\text{phase}} \cdot s_{\text{phase}}(i,j)
           + w_{\text{EPI}} \cdot s_{\text{EPI}}(i,j)
           + w_{\nu_f} \cdot s_{\nu_f}(i,j)
           + w_{\text{Si}} \cdot s_{\text{Si}}(i,j)

where:

- :math:`s_{\text{phase}}(i,j) = \frac{1}{2}\left(1 + \cos(\theta_i - \theta_j)\right)` : Phase similarity
- :math:`s_{\text{EPI}}(i,j) = 1 - \frac{|\text{EPI}_i - \text{EPI}_j|}{\Delta_{\text{EPI}}}` : Structural form similarity
- :math:`s_{\nu_f}(i,j) = 1 - \frac{|\nu_{f,i} - \nu_{f,j}|}{\Delta_{\nu_f}}` : Frequency similarity
- :math:`s_{\text{Si}}(i,j) = 1 - |\text{Si}_i - \text{Si}_j|` : Stability similarity

and :math:`w_{\text{phase}}, w_{\text{EPI}}, w_{\nu_f}, w_{\text{Si}}` are structural weights
(canonical defaults: phase 0.34, EPI 0.33, :math:`\nu_f` 0.20, Si 0.13; normalized to sum 1).

Implementation Map
------------------

**Core Functions**:

- :func:`coherence_matrix` : Constructs the auxiliary affinity matrix ``W``
- :func:`compute_coherence` : Canonical scalar coherence :math:`C(t)`
  (imported from :mod:`tnfr.metrics.common`)
- :func:`compute_wij_phase_epi_vf_si` : Computes similarity components :math:`(s_{\text{phase}}, s_{\text{EPI}}, s_{\nu_f}, s_{\text{Si}})`

**Helper Functions**:

- :func:`_combine_similarity` : Weighted combination: :math:`w_{ij} = \sum_k w_k s_k`
- :func:`_compute_wij_phase_epi_vf_si_vectorized` : Vectorized computation for all pairs
- :func:`_wij_vectorized` : Builds full matrix with NumPy acceleration
- :func:`_coherence_numpy` : Serializes dense or sparse NumPy payloads
- :func:`_coherence_python` : Serializes pure-Python payloads, optionally in workers

Theoretical References
----------------------

The constitutive definition and its scope are stated in ``AGENTS.md`` and
``theory/FUNDAMENTAL_THEORY.md``.  The affinity matrix is an implementation
diagnostic; no positive-spectrum or trace representation of canonical
coherence is assumed.

Examples
--------

**Basic coherence computation**:

>>> import networkx as nx
>>> from tnfr.metrics.coherence import coherence_matrix
>>> from tnfr.metrics.common import compute_coherence
>>> G = nx.Graph()
>>> G.add_edge("a", "b")
>>> G.nodes["a"].update({"EPI": 0.5, "nu_f": 0.8, "phase": 0.0, "Si": 0.7})
>>> G.nodes["b"].update({"EPI": 0.6, "nu_f": 0.7, "phase": 0.1, "Si": 0.8})
>>> C = compute_coherence(G)
>>> 0 <= C <= 1
True

**Matrix representation**:

>>> nodes, W = coherence_matrix(G)
>>> len(nodes) == 2
True
>>> len(W) > 0  # Sparse or dense according to configuration
True

Notes
-----

- Matrix elements use the NumPy vectorized path or the pure-Python fallback
- Sparse or dense storage is selected explicitly by ``COHERENCE.store_mode``
- Pure-Python worker count is selected explicitly by ``COHERENCE.n_jobs``
- Trigonometric values are cached to avoid redundant cos/sin evaluations

See Also
--------

compute_coherence : Total coherence :math:`C(t)` computation
sense_index.compute_Si : Sense Index :math:`\text{Si}` computation
observers.kuramoto_order : Kuramoto order parameter :math:`r`
observers.phase_sync : Phase synchronization metrics
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from itertools import islice
from numbers import Integral, Real
from sys import float_info
from typing import Any, MutableMapping, TypeAlias, cast

from .._exact_time import bounded_represented_real
from ..alias import get_attr, set_attr
from ..config.parsing import parse_bool
from ..config.selector_thresholds import resolve_selector_thresholds
from ..constants import get_param

# Retain the module's historical constant re-exports after moving their writes.
from ..constants.aliases import ALIAS_D2VF as ALIAS_D2VF  # noqa: F401
from ..constants.aliases import ALIAS_DEPI, ALIAS_DNFR, ALIAS_DSI
from ..constants.aliases import ALIAS_DVF as ALIAS_DVF  # noqa: F401
from ..constants.aliases import ALIAS_EPI, ALIAS_SI, ALIAS_VF
from ..errors import TNFRValueError
from ..glyph_history import append_metric, ensure_history
from ..mathematics.unified_numerical import np
from ..observers import (
    DEFAULT_GLYPH_LOAD_SPAN,
    DEFAULT_WBAR_SPAN,
    glyph_load,
    kuramoto_order,
    phase_sync,
)
from ..sense import sigma_vector
from ..types import (
    CoherenceMetric,
    FloatArray,
    FloatMatrix,
    GlyphLoadDistribution,
    HistoryState,
    NodeId,
    ParallelWijPayload,
    SigmaVector,
    TNFRGraph,
    require_finite_real_scalar_epi,
)
from ..utils import (
    CallbackEvent,
    callback_manager,
    clamp01,
    ensure_node_index_map,
    get_logger,
    normalize_weights,
    resolve_chunk_size,
)
from .capacity_rates import (
    CapacityRateObservation,
    aggregate_capacity_rates,
    commit_capacity_rate_observations,
    plan_capacity_rate_observations,
)
from .common import (
    _dispersion_coherence,
    _equilibrium_tolerances,
    _finite_scalar,
    _materialize_weight_mapping,
    _stored_metric_values,
    compute_coherence,
    is_structural_equilibrium,
    min_max_range,
)
from .trig_cache import TrigCache, _get_trig_cache, compute_theta_trig, get_trig_cache

logger = get_logger(__name__)

GLYPH_LOAD_STABILIZERS_KEY = "glyph_load_stabilizers"


@dataclass
class SimilarityInputs:
    """Similarity inputs and optional trigonometric caches."""

    th_vals: Sequence[float] | FloatArray
    epi_vals: Sequence[float] | FloatArray
    vf_vals: Sequence[float] | FloatArray
    si_vals: Sequence[float] | FloatArray
    cos_vals: Sequence[float] | None = None
    sin_vals: Sequence[float] | None = None


CoherenceMatrixDense = list[list[float]]
CoherenceMatrixSparse = list[tuple[int, int, float]]
CoherenceMatrixPayload = CoherenceMatrixDense | CoherenceMatrixSparse
PhaseSyncWeights: TypeAlias = (
    Sequence[float]
    | CoherenceMatrixSparse
    | CoherenceMatrixDense
    | FloatArray
    | FloatMatrix
)


def _is_sparse_affinity_payload(value: Any) -> bool:
    """Identify the canonical sparse ``(row, column, weight)`` payload."""

    return (
        type(value) is list
        and len(value) > 0
        and all(
            type(entry) is tuple
            and len(entry) == 3
            and isinstance(entry[0], Integral)
            and not isinstance(entry[0], bool)
            and isinstance(entry[1], Integral)
            and not isinstance(entry[1], bool)
            and isinstance(entry[2], Real)
            and not isinstance(entry[2], bool)
            for entry in value
        )
    )


def _validated_affinity_weight(value: Any) -> float:
    """Return a finite nonnegative affinity weight."""

    # A native float is already its own binary64 representation.
    if type(value) is float and math.isfinite(value) and value >= 0.0:
        return value
    try:
        return bounded_represented_real(value, "affinity weight", minimum=0)[0]
    except (TypeError, ValueError) as exc:
        raise TNFRValueError(
            f"affinity weights must be finite and nonnegative: {exc}"
        ) from exc


def _partition_sparse_phase_sync_weights(
    weights: PhaseSyncWeights, size: int
) -> list[CoherenceMatrixSparse] | None:
    """Admit and group one sparse payload for an all-node observation.

    Every entry is checked before any row is returned, including entries in
    otherwise unused rows. Row order, duplicate entries and diagonal entries
    are preserved. Dense payloads keep the existing public reader's admission.
    The partition belongs only to this call; it caches no graph or phase state.
    """
    if not _is_sparse_affinity_payload(weights):
        return None
    rows: list[CoherenceMatrixSparse] = [[] for _ in range(size)]
    for entry in cast(CoherenceMatrixSparse, weights):
        i, j, value = entry
        if not 0 <= i < size or not 0 <= j < size:
            raise TNFRValueError("sparse affinity index is out of range")
        _validated_affinity_weight(value)
        # Reuse immutable entries instead of duplicating the sparse payload.
        # The public reducer still admits each consumed row's source weights.
        rows[i].append(entry)
    return rows


SimilarityComponents = tuple[float, float, float, float]
VectorizedComponents: TypeAlias = tuple[
    FloatMatrix, FloatMatrix, FloatMatrix, FloatMatrix
]
ScalarOrArray: TypeAlias = float | FloatArray

MetricValue: TypeAlias = CoherenceMetric
MetricProvider = Callable[[], MetricValue]
MetricRecord: TypeAlias = tuple[MetricValue | MetricProvider, str]


def _similarity_axis_scale(low: float, high: float) -> tuple[float, float]:
    """Return a finite coordinate scale and scaled observed span.

    Computing ``high - low`` directly can overflow even when both endpoints are
    finite binary64 values.  Similarity only needs the dimensionless ratio, so
    form the span after scaling both endpoints into ``[-1, 1]``.
    """

    if high <= low:
        return 1.0, 1.0
    scale = max(abs(low), abs(high))
    if scale == 0.0:
        return 1.0, 1.0
    return scale, high / scale - low / scale


def _bounded_normalized_delta(left: float, right: float, span: float) -> float:
    """Return ``min(abs(left-right) / span, 1)`` without overflow."""

    span = span if span > 0.0 else 1.0
    if left == right:
        return 0.0
    if math.isinf(span):
        return 0.0
    scale = max(abs(left), abs(right), abs(span))
    if scale == 0.0:
        return 0.0
    difference = abs(left / scale - right / scale)
    scaled_span = span / scale
    if scaled_span == 0.0 or difference >= scaled_span:
        return 1.0
    return difference / scaled_span


def _bounded_normalized_delta_matrix(values: FloatArray, span: float) -> FloatMatrix:
    """Vectorized counterpart of :func:`_bounded_normalized_delta`."""

    if values.size == 0:
        return cast(FloatMatrix, np.empty((0, 0), dtype=float))
    span = span if span > 0.0 else 1.0
    if math.isinf(span):
        return cast(FloatMatrix, np.zeros((values.size, values.size), dtype=float))
    scale = max(float(np.max(np.abs(values))), abs(span))
    if scale == 0.0:
        return cast(FloatMatrix, np.zeros((values.size, values.size), dtype=float))
    scaled = values / scale
    difference = np.abs(scaled[:, None] - scaled[None, :])
    scaled_span = span / scale
    if scaled_span == 0.0:
        return cast(FloatMatrix, np.where(difference == 0.0, 0.0, 1.0))
    return cast(FloatMatrix, np.minimum(difference / scaled_span, 1.0))


def _compute_wij_phase_epi_vf_si_vectorized(
    epi: FloatArray,
    vf: FloatArray,
    si: FloatArray,
    cos_th: FloatArray,
    sin_th: FloatArray,
    epi_range: float,
    vf_range: float,
) -> VectorizedComponents:
    """Vectorized computation of similarity components.

    All parameters are expected to be NumPy arrays already cast to ``float``
    when appropriate. ``epi_range`` and ``vf_range`` are normalized inside the
    function to avoid division by zero.
    """

    epi_range = epi_range if epi_range > 0 else 1.0
    vf_range = vf_range if vf_range > 0 else 1.0
    s_phase = 0.5 * (
        1.0 + cos_th[:, None] * cos_th[None, :] + sin_th[:, None] * sin_th[None, :]
    )
    s_epi = 1.0 - _bounded_normalized_delta_matrix(epi, epi_range)
    s_vf = 1.0 - _bounded_normalized_delta_matrix(vf, vf_range)
    s_si = 1.0 - _bounded_normalized_delta_matrix(si, 1.0)
    return s_phase, s_epi, s_vf, s_si


def compute_wij_phase_epi_vf_si(
    inputs: SimilarityInputs,
    i: int | None = None,
    j: int | None = None,
    *,
    trig: Any | None = None,
    G: TNFRGraph | None = None,
    nodes: Sequence[NodeId] | None = None,
    epi_range: float = 1.0,
    vf_range: float = 1.0,
) -> SimilarityComponents | VectorizedComponents:
    r"""Compute components of the auxiliary structural-affinity matrix.

    Returns the four bounded similarities
    :math:`(s_{\text{phase}}, s_{\text{EPI}}, s_{\nu_f}, s_{\text{Si}})`
    combined into :math:`w_{ij}`.  They do not define canonical ``C(t)`` and
    do not imply that the assembled, support-masked matrix is positive
    semidefinite.

    Mathematical Foundation
    -----------------------

    Each similarity component measures structural resemblance between nodes :math:`i` and :math:`j`
    in a specific dimension:

    **Phase similarity** (synchronization):

    .. math::
        s_{\text{phase}}(i,j) = \frac{1}{2}\left(1 + \cos(\theta_i - \theta_j)\right)

    Range: [0, 1] where 1 = perfect synchrony, 0 = anti-phase.

    **EPI similarity** (structural form):

    .. math::
        s_{\text{EPI}}(i,j) = 1 - \frac{|\text{EPI}_i - \text{EPI}_j|}{\Delta_{\text{EPI}}}

    Range: [0, 1] where 1 = identical structure, 0 = maximally different.

    **Frequency similarity** (reorganization rate):

    .. math::
        s_{\nu_f}(i,j) = 1 - \frac{|\nu_{f,i} - \nu_{f,j}|}{\Delta_{\nu_f}}

    Range: [0, 1] where 1 = matching frequencies.

    **Si similarity** (stability):

    .. math::
        s_{\text{Si}}(i,j) = 1 - |\text{Si}_i - \text{Si}_j|

    Range: [0, 1] where 1 = equal reorganization stability.

    These components are combined via weighted sum to obtain :math:`w_{ij}`:

    .. math::
        w_{ij} = w_{\text{phase}} \cdot s_{\text{phase}} + w_{\text{EPI}} \cdot s_{\text{EPI}}
               + w_{\nu_f} \cdot s_{\nu_f} + w_{\text{Si}} \cdot s_{\text{Si}}

    The resulting :math:`w_{ij}` is a pairwise structural affinity.

    Parameters
    ----------
    inputs : SimilarityInputs
        Container with structural data:

        - `th_vals` : Sequence[float] - Phase values :math:`\theta` in radians
        - `epi_vals` : Sequence[float] - EPI values
        - `vf_vals` : Sequence[float] - Structural frequencies :math:`\nu_f` in Hz_str
        - `si_vals` : Sequence[float] - Sense Index values
        - `cos_vals` : Sequence[float] | None - Precomputed :math:`\cos\theta` (optional cache)
        - `sin_vals` : Sequence[float] | None - Precomputed :math:`\sin\theta` (optional cache)

    i : int | None, optional
        Index of first node for pairwise computation. If None, vectorized mode is used.
    j : int | None, optional
        Index of second node for pairwise computation. If None, vectorized mode is used.
    trig : Any | None, optional
        Trigonometric cache object with `cos` and `sin` dictionaries. If None, computed on demand.
    G : TNFRGraph | None, optional
        Source graph (used to retrieve cached trigonometric values if available).
    nodes : Sequence[NodeId] | None, optional
        Node identifiers corresponding to indices in `inputs` arrays.
    epi_range : float, default=1.0
        Normalization range :math:`\Delta_{\text{EPI}}` for EPI similarity.
        Should be :math:`\text{EPI}_{\max} - \text{EPI}_{\min}`.
    vf_range : float, default=1.0
        Normalization range :math:`\Delta_{\nu_f}` for frequency similarity.
        Should be :math:`\nu_{f,\max} - \nu_{f,\min}`.

    Returns
    -------
    SimilarityComponents or VectorizedComponents
        **Pairwise mode** (i and j provided):
            tuple of (s_phase, s_epi, s_vf, s_si) : tuple[float, float, float, float]
            Normalized similarity scores :math:`\in [0,1]` for the pair (i, j).

        **Vectorized mode** (i=None, j=None, np provided):
            tuple of (S_phase, S_epi, S_vf, S_si) : tuple[FloatMatrix, FloatMatrix, FloatMatrix, FloatMatrix]
            Matrices of shape (N, N) containing all pairwise similarities.

    Raises
    ------
    ValueError
        If pairwise mode is requested (i or j provided) but both are not specified.

    See Also
    --------
    coherence_matrix : Constructs the full auxiliary affinity matrix
    compute_coherence : Global scalar :math:`C = 1/(1 + \overline{|\Delta\text{NFR}|} + \overline{|d\text{EPI}|})`
    _combine_similarity : Weighted combination of similarity components

    Notes
    -----

    **Performance**:

    - Vectorized mode batches pairwise array operations; relative runtime is
      workload- and hardware-dependent and is not inferred by this function.
    - Trigonometric caching avoids repeated cos/sin evaluations.
    - Use `get_trig_cache(G)` to populate cache before repeated calls.

    **Normalization**:

    - `epi_range` and `vf_range` should reflect actual network ranges for proper scaling
    - If ranges are 0, defaults to 1.0 to avoid division by zero
    - Si similarity uses absolute difference (already bounded to [0,1])

    Examples
    --------

    **Pairwise computation**:

    >>> from tnfr.metrics.coherence import compute_wij_phase_epi_vf_si, SimilarityInputs
    >>> inputs = SimilarityInputs(
    ...     th_vals=[0.0, 0.1],
    ...     epi_vals=[0.5, 0.6],
    ...     vf_vals=[0.8, 0.7],
    ...     si_vals=[0.7, 0.8]
    ... )
    >>> s_phase, s_epi, s_vf, s_si = compute_wij_phase_epi_vf_si(
    ...     inputs, i=0, j=1, epi_range=1.0, vf_range=1.0
    ... )
    >>> 0.9 < s_phase < 1.0  # Nearly synchronized (theta_diff = 0.1 rad)
    True
    >>> 0.8 < s_epi < 1.0    # Similar EPI values
    True

    **Vectorized computation**:

    >>> import numpy as np
    >>> S_phase, S_epi, S_vf, S_si = compute_wij_phase_epi_vf_si(
    ...     inputs, epi_range=1.0, vf_range=1.0
    ... )
    >>> S_phase.shape  # All pairwise similarities
    (2, 2)
    >>> np.allclose(S_phase[0, 1], S_phase[1, 0])  # Symmetric
    True

    **With graph and caching**:

    >>> import networkx as nx
    >>> from tnfr.metrics.trig_cache import get_trig_cache
    >>> G = nx.Graph()
    >>> G.add_edge(0, 1)
    >>> G.nodes[0].update({"phase": 0.0, "EPI": 0.5, "nu_f": 0.8, "Si": 0.7})
    >>> G.nodes[1].update({"phase": 0.1, "EPI": 0.6, "nu_f": 0.7, "Si": 0.8})
    >>> trig = get_trig_cache(G)  # Precompute cos/sin
    >>> # ... use trig in repeated calls for efficiency
    """

    trig = trig or (get_trig_cache(G) if G is not None else None)
    cos_vals = inputs.cos_vals
    sin_vals = inputs.sin_vals
    if cos_vals is None or sin_vals is None:
        th_vals = inputs.th_vals
        pairs = zip(nodes or range(len(th_vals)), th_vals)
        trig_local = compute_theta_trig(pairs)
        index_iter = nodes if nodes is not None else range(len(th_vals))
        if trig is not None and nodes is not None:
            cos_map, sin_map = trig.cos, trig.sin
            cos_vals = [cos_map.get(n, trig_local.cos[n]) for n in nodes]
            sin_vals = [sin_map.get(n, trig_local.sin[n]) for n in nodes]
        else:
            cos_vals = [trig_local.cos[i] for i in index_iter]
            sin_vals = [trig_local.sin[i] for i in index_iter]
        inputs.cos_vals = cos_vals
        inputs.sin_vals = sin_vals

    epi_vals = inputs.epi_vals
    vf_vals = inputs.vf_vals
    si_vals = inputs.si_vals

    if np is not None and i is None and j is None:
        epi = cast(FloatArray, np.asarray(epi_vals, dtype=float))
        vf = cast(FloatArray, np.asarray(vf_vals, dtype=float))
        si = cast(FloatArray, np.asarray(si_vals, dtype=float))
        cos_th = cast(FloatArray, np.asarray(cos_vals, dtype=float))
        sin_th = cast(FloatArray, np.asarray(sin_vals, dtype=float))
        return _compute_wij_phase_epi_vf_si_vectorized(
            epi,
            vf,
            si,
            cos_th,
            sin_th,
            epi_range,
            vf_range,
        )

    if i is None or j is None:
        raise TNFRValueError("i and j are required for non-vectorized computation")
    epi_range = epi_range if epi_range > 0 else 1.0
    vf_range = vf_range if vf_range > 0 else 1.0
    cos_i = cos_vals[i]
    sin_i = sin_vals[i]
    cos_j = cos_vals[j]
    sin_j = sin_vals[j]
    s_phase = 0.5 * (1.0 + (cos_i * cos_j + sin_i * sin_j))
    s_epi = 1.0 - _bounded_normalized_delta(epi_vals[i], epi_vals[j], epi_range)
    s_vf = 1.0 - _bounded_normalized_delta(vf_vals[i], vf_vals[j], vf_range)
    s_si = 1.0 - _bounded_normalized_delta(si_vals[i], si_vals[j], 1.0)
    return s_phase, s_epi, s_vf, s_si


def _combine_similarity(
    s_phase: ScalarOrArray,
    s_epi: ScalarOrArray,
    s_vf: ScalarOrArray,
    s_si: ScalarOrArray,
    phase_w: float,
    epi_w: float,
    vf_w: float,
    si_w: float,
) -> ScalarOrArray:
    """Combine similarity components into one bounded affinity ``w_ij``.

    Entrywise bounds do not imply a positive-semidefinite assembled matrix.
    """
    wij = phase_w * s_phase + epi_w * s_epi + vf_w * s_vf + si_w * s_si
    if np is not None:
        return cast(FloatArray, np.clip(wij, 0.0, 1.0))
    return clamp01(float(wij))


def _wij_components_weights(
    G: TNFRGraph,
    nodes: Sequence[NodeId] | None,
    inputs: SimilarityInputs,
    wnorm: Mapping[str, float],
    i: int | None = None,
    j: int | None = None,
    epi_range: float = 1.0,
    vf_range: float = 1.0,
) -> tuple[
    ScalarOrArray,
    ScalarOrArray,
    ScalarOrArray,
    ScalarOrArray,
    float,
    float,
    float,
    float,
]:
    """Return similarity components together with their weights.

    This consolidates repeated computations ensuring that both the
    similarity components and the corresponding weights are derived once and
    consistently across different implementations.
    """

    s_phase, s_epi, s_vf, s_si = compute_wij_phase_epi_vf_si(
        inputs,
        i,
        j,
        G=G,
        nodes=nodes,
        epi_range=epi_range,
        vf_range=vf_range,
    )
    phase_w = wnorm["phase"]
    epi_w = wnorm["epi"]
    vf_w = wnorm["vf"]
    si_w = wnorm["si"]
    return s_phase, s_epi, s_vf, s_si, phase_w, epi_w, vf_w, si_w


def _wij_vectorized(
    G: TNFRGraph,
    nodes: Sequence[NodeId],
    inputs: SimilarityInputs,
    wnorm: Mapping[str, float],
    epi_min: float,
    epi_max: float,
    vf_min: float,
    vf_max: float,
    self_diag: bool,
) -> FloatMatrix:
    epi_scale, epi_range = _similarity_axis_scale(epi_min, epi_max)
    vf_scale, vf_range = _similarity_axis_scale(vf_min, vf_max)
    scaled_inputs = SimilarityInputs(
        th_vals=inputs.th_vals,
        epi_vals=np.asarray(inputs.epi_vals, dtype=float) / epi_scale,
        vf_vals=np.asarray(inputs.vf_vals, dtype=float) / vf_scale,
        si_vals=inputs.si_vals,
        cos_vals=inputs.cos_vals,
        sin_vals=inputs.sin_vals,
    )
    (
        s_phase,
        s_epi,
        s_vf,
        s_si,
        phase_w,
        epi_w,
        vf_w,
        si_w,
    ) = _wij_components_weights(
        G,
        nodes,
        scaled_inputs,
        wnorm,
        epi_range=epi_range,
        vf_range=vf_range,
    )
    wij_matrix = cast(
        FloatMatrix,
        _combine_similarity(s_phase, s_epi, s_vf, s_si, phase_w, epi_w, vf_w, si_w),
    )
    if self_diag:
        np.fill_diagonal(wij_matrix, 1.0)
    else:
        np.fill_diagonal(wij_matrix, 0.0)
    return wij_matrix


def _compute_wij_value_raw(
    i: int,
    j: int,
    epi_vals: Sequence[float],
    vf_vals: Sequence[float],
    si_vals: Sequence[float],
    cos_vals: Sequence[float],
    sin_vals: Sequence[float],
    weights: tuple[float, float, float, float],
    epi_range: float,
    vf_range: float,
) -> float:
    epi_range = epi_range if epi_range > 0 else 1.0
    vf_range = vf_range if vf_range > 0 else 1.0
    phase_w, epi_w, vf_w, si_w = weights
    cos_i = cos_vals[i]
    sin_i = sin_vals[i]
    cos_j = cos_vals[j]
    sin_j = sin_vals[j]
    s_phase = 0.5 * (1.0 + (cos_i * cos_j + sin_i * sin_j))
    s_epi = 1.0 - _bounded_normalized_delta(epi_vals[i], epi_vals[j], epi_range)
    s_vf = 1.0 - _bounded_normalized_delta(vf_vals[i], vf_vals[j], vf_range)
    s_si = 1.0 - _bounded_normalized_delta(si_vals[i], si_vals[j], 1.0)
    wij = phase_w * s_phase + epi_w * s_epi + vf_w * s_vf + si_w * s_si
    return clamp01(wij)


_PARALLEL_WIJ_DATA: ParallelWijPayload | None = None


def _init_parallel_wij(data: ParallelWijPayload) -> None:
    """Store immutable state for parallel ``wij`` computation."""

    global _PARALLEL_WIJ_DATA
    _PARALLEL_WIJ_DATA = data


def _parallel_wij_worker(
    pairs: Sequence[tuple[int, int]],
) -> list[tuple[int, int, float]]:
    """Compute coherence weights for ``pairs`` using shared state."""

    if _PARALLEL_WIJ_DATA is None:
        raise RuntimeError("Parallel coherence data not initialized")

    data = _PARALLEL_WIJ_DATA
    epi_vals: Sequence[float] = data["epi_vals"]
    vf_vals: Sequence[float] = data["vf_vals"]
    si_vals: Sequence[float] = data["si_vals"]
    cos_vals: Sequence[float] = data["cos_vals"]
    sin_vals: Sequence[float] = data["sin_vals"]
    weights: tuple[float, float, float, float] = data["weights"]
    epi_range: float = data["epi_range"]
    vf_range: float = data["vf_range"]

    compute = _compute_wij_value_raw
    return [
        (
            i,
            j,
            compute(
                i,
                j,
                epi_vals,
                vf_vals,
                si_vals,
                cos_vals,
                sin_vals,
                weights,
                epi_range,
                vf_range,
            ),
        )
        for i, j in pairs
    ]


def _wij_pairs(
    G: TNFRGraph,
    nodes: Sequence[NodeId],
    node_to_index: Mapping[NodeId, int],
    inputs: SimilarityInputs,
    wnorm: Mapping[str, float],
    epi_min: float,
    epi_max: float,
    vf_min: float,
    vf_max: float,
    neighbors_only: bool,
    n_jobs: int | None = 1,
) -> Iterable[tuple[int, int, float]]:
    n = len(nodes)
    cos_vals = inputs.cos_vals
    sin_vals = inputs.sin_vals
    if cos_vals is None or sin_vals is None:
        th_vals = inputs.th_vals
        trig_local = compute_theta_trig(zip(nodes, th_vals))
        cos_vals = [trig_local.cos[n] for n in nodes]
        sin_vals = [trig_local.sin[n] for n in nodes]
        inputs.cos_vals = cos_vals
        inputs.sin_vals = sin_vals
    assert cos_vals is not None
    assert sin_vals is not None
    epi_scale, epi_range = _similarity_axis_scale(epi_min, epi_max)
    vf_scale, vf_range = _similarity_axis_scale(vf_min, vf_max)
    epi_vals = [value / epi_scale for value in inputs.epi_vals]
    vf_vals = [value / vf_scale for value in inputs.vf_vals]
    si_vals = list(inputs.si_vals)
    cos_vals_list = list(cos_vals)
    sin_vals_list = list(sin_vals)
    inputs.epi_vals = epi_vals
    inputs.vf_vals = vf_vals
    inputs.si_vals = si_vals
    inputs.cos_vals = cos_vals_list
    inputs.sin_vals = sin_vals_list
    weights = (
        float(wnorm["phase"]),
        float(wnorm["epi"]),
        float(wnorm["vf"]),
        float(wnorm["si"]),
    )
    pair_list: list[tuple[int, int]] = []
    if neighbors_only:
        seen: set[tuple[int, int]] = set()
        for u, v in G.edges():
            i = node_to_index[u]
            j = node_to_index[v]
            if i == j:
                continue
            pair = (i, j) if i < j else (j, i)
            if pair in seen:
                continue
            seen.add(pair)
            pair_list.append(pair)
        pair_list.sort()
    else:
        for i in range(n):
            for j in range(i + 1, n):
                pair_list.append((i, j))

    total_pairs = len(pair_list)
    max_workers = 1
    if n_jobs is not None:
        try:
            max_workers = int(n_jobs)
        except (TypeError, ValueError):
            max_workers = 1
    if max_workers <= 1 or total_pairs == 0:
        for i, j in pair_list:
            wij_ij = _compute_wij_value_raw(
                i,
                j,
                epi_vals,
                vf_vals,
                si_vals,
                cos_vals,
                sin_vals,
                weights,
                epi_range,
                vf_range,
            )
            yield i, j, wij_ij
        return

    approx_chunk = math.ceil(total_pairs / max_workers) if max_workers else None
    chunk_size = resolve_chunk_size(
        approx_chunk,
        total_pairs,
        minimum=1,
    )
    payload: ParallelWijPayload = {
        "epi_vals": tuple(epi_vals),
        "vf_vals": tuple(vf_vals),
        "si_vals": tuple(si_vals),
        "cos_vals": tuple(cos_vals),
        "sin_vals": tuple(sin_vals),
        "weights": weights,
        "epi_range": float(epi_range),
        "vf_range": float(vf_range),
    }

    with ProcessPoolExecutor(
        max_workers=max_workers, initializer=_init_parallel_wij, initargs=(payload,)
    ) as executor:
        futures = []
        for start in range(0, total_pairs, chunk_size):
            chunk = pair_list[start : start + chunk_size]
            futures.append(executor.submit(_parallel_wij_worker, chunk))
        for future in futures:
            yield from future.result()


def _compute_stats(
    values: Iterable[float] | Any,
    row_sum: Iterable[float] | Any,
    n: int,
    self_diag: bool,
) -> tuple[float, float, float, list[float], int]:
    """Return aggregate statistics for ``values`` and normalized row sums.

    ``values`` and ``row_sum`` can be any iterables. They are normalized to
    either NumPy arrays or Python lists depending on the availability of
    NumPy. The computation then delegates to the appropriate numerical
    functions with minimal branching.
    """

    if np is not None:
        if not isinstance(values, np.ndarray):
            values_arr = np.asarray(list(values), dtype=float)
        else:
            values_arr = cast(Any, values.astype(float))
        if not isinstance(row_sum, np.ndarray):
            row_arr = np.asarray(list(row_sum), dtype=float)
        else:
            row_arr = cast(Any, row_sum.astype(float))
        count_val = int(values_arr.size)
        min_val = float(values_arr.min()) if values_arr.size else 0.0
        max_val = float(values_arr.max()) if values_arr.size else 0.0
        mean_val = float(values_arr.mean()) if values_arr.size else 0.0
    else:
        values_list = list(values)
        row_arr = list(row_sum)
        count_val = len(values_list)
        min_val = min(values_list) if values_list else 0.0
        max_val = max(values_list) if values_list else 0.0
        mean_val = sum(values_list) / len(values_list) if values_list else 0.0

    row_count = n if self_diag else n - 1
    denom = max(1, row_count)
    if np is not None:
        Wi = (row_arr / denom).astype(float).tolist()  # type: ignore[operator]
    else:
        Wi = [float(row_arr[i]) / denom for i in range(n)]
    return min_val, max_val, mean_val, Wi, count_val


def _coherence_numpy(
    wij: Any,
    mode: str,
    thr: float,
) -> tuple[int, Any, Any, CoherenceMatrixPayload]:
    """Aggregate coherence weights using vectorized operations.

    Produces the structural weight matrix ``W`` along with the list of off
    diagonal values and row sums ready for statistical analysis.
    """

    n = wij.shape[0]
    off_diagonal = ~np.eye(n, dtype=bool)
    values = wij[off_diagonal]
    row_sum = wij.sum(axis=1)
    if mode == "dense":
        W = wij.tolist()
    else:
        stored = off_diagonal & (wij != 0.0) & (wij >= thr)
        idx = np.where(stored)
        W = [(int(i), int(j), float(wij[i, j])) for i, j in zip(idx[0], idx[1])]
    return n, values, row_sum, W


def _coherence_python_worker(
    args: tuple[Sequence[Sequence[float]], int, str, float],
) -> tuple[int, list[float], list[float], CoherenceMatrixSparse]:
    rows, start, mode, thr = args
    values: list[float] = []
    row_sum: list[float] = []
    sparse: list[tuple[int, int, float]] = []
    dense_mode = mode == "dense"

    for offset, row in enumerate(rows):
        i = start + offset
        total = 0.0
        for j, w in enumerate(row):
            total += w
            if i != j:
                values.append(w)
                if not dense_mode and w != 0.0 and w >= thr:
                    sparse.append((i, j, w))
        row_sum.append(total)

    return start, values, row_sum, sparse


def _coherence_python(
    wij: Sequence[Sequence[float]] | FloatMatrix,
    mode: str,
    thr: float,
    n_jobs: int | None = 1,
) -> tuple[int, list[float], list[float], CoherenceMatrixPayload]:
    """Aggregate coherence weights using pure Python loops."""

    n = len(wij)
    values: list[float] = []
    row_sum = [0.0] * n

    if n_jobs is not None:
        try:
            max_workers = int(n_jobs)
        except (TypeError, ValueError):
            max_workers = 1
    else:
        max_workers = 1

    if max_workers <= 1:
        if mode == "dense":
            W: CoherenceMatrixDense = [list(row) for row in wij]
            for i in range(n):
                for j in range(n):
                    w = W[i][j]
                    if i != j:
                        values.append(w)
                    row_sum[i] += w
        else:
            W_sparse: CoherenceMatrixSparse = []
            for i in range(n):
                row_i = wij[i]
                for j in range(n):
                    w = row_i[j]
                    if i != j:
                        values.append(w)
                        if w != 0.0 and w >= thr:
                            W_sparse.append((i, j, w))
                    row_sum[i] += w
        return n, values, row_sum, W if mode == "dense" else W_sparse

    approx_chunk = math.ceil(n / max_workers) if max_workers else None
    chunk_size = resolve_chunk_size(
        approx_chunk,
        n,
        minimum=1,
    )
    tasks = []
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        for start in range(0, n, chunk_size):
            rows = wij[start : start + chunk_size]
            tasks.append(
                executor.submit(
                    _coherence_python_worker,
                    (tuple(tuple(row) for row in rows), start, mode, thr),
                )
            )
        results = [task.result() for task in tasks]

    results.sort(key=lambda item: item[0])
    sparse_entries: list[tuple[int, int, float]] | None = (
        [] if mode != "dense" else None
    )
    for start, chunk_values, chunk_row_sum, chunk_sparse in results:
        values.extend(chunk_values)
        for offset, total in enumerate(chunk_row_sum):
            row_sum[start + offset] = total
        if sparse_entries is not None:
            sparse_entries.extend(chunk_sparse)

    if mode == "dense":
        W_dense: CoherenceMatrixDense = [list(row) for row in wij]
        return n, values, row_sum, W_dense
    sparse_result: CoherenceMatrixSparse = (
        sparse_entries if sparse_entries is not None else []
    )
    return n, values, row_sum, sparse_result


def _finalize_wij(
    G: TNFRGraph,
    nodes: Sequence[NodeId],
    wij: FloatMatrix | Sequence[Sequence[float]],
    mode: str,
    thr: float,
    scope: str,
    self_diag: bool,
    *,
    n_jobs: int = 1,
    record_history: bool = True,
) -> tuple[list[NodeId], CoherenceMatrixPayload]:
    """Finalize the coherence matrix ``wij`` and store results in history.

    When ``np`` is provided and ``wij`` is a NumPy array, the computation is
    performed using vectorized operations. Otherwise a pure Python loop-based
    approach is used.
    """

    use_np = np is not None and isinstance(wij, np.ndarray)
    if use_np:
        assert np is not None
        n, values, row_sum, W = _coherence_numpy(wij, mode, thr)
    else:
        n, values, row_sum, W = _coherence_python(wij, mode, thr, n_jobs=n_jobs)

    min_val, max_val, mean_val, Wi, count_val = _compute_stats(
        values, row_sum, n, self_diag
    )
    stats = {
        "min": min_val,
        "max": max_val,
        "mean": mean_val,
        "n_edges": count_val,
        "mode": mode,
        "scope": scope,
    }

    if record_history:
        _record_affinity(G, W, Wi, stats)
    return list(nodes), W


def _record_affinity(
    G: TNFRGraph, W: CoherenceMatrixPayload, Wi: list[float], stats: dict[str, Any]
) -> None:
    hist = ensure_history(G)
    cfg = get_param(G, "COHERENCE")
    append_metric(hist, cfg.get("history_key", "W_sparse"), W)
    append_metric(hist, cfg.get("Wi_history_key", "W_i"), Wi)
    append_metric(hist, cfg.get("stats_history_key", "W_stats"), stats)


def _affinity_flag(raw: Any, name: str) -> bool:
    if isinstance(raw, (str, bool)) or isinstance(raw, Integral) and raw in (0, 1):
        return parse_bool(raw)
    if np is not None and isinstance(raw, np.bool_):
        return bool(raw)
    raise ValueError(f"{name} must be an explicit Boolean")


def coherence_matrix(
    G: TNFRGraph,
    use_numpy: bool | None = None,
    *,
    n_jobs: int | None = None,
    _force_dense: bool = False,
    _record_history: bool = True,
) -> tuple[list[NodeId] | None, CoherenceMatrixPayload | None]:
    """Compute the auxiliary structural-affinity matrix ``W``.

    Entries combine phase, EPI, frequency and Si similarities.  The configured
    support mask is symmetric, including for directed input graphs, and each
    retained entry is in ``[0, 1]``.  The matrix is therefore real symmetric,
    but it need not be positive semidefinite.  It is distinct from canonical
    total coherence ``C(t)``.

    Under neighbour scope and the default unit-diagonal policy, identical
    nodes on the three-node path give ``W = I + A_path`` with the negative
    eigenvalue ``1 - sqrt(2)``.  This is the minimal counterexample within
    that policy to the historical positive-semidefinite claim.

    Parameters
    ----------
    G:
        Graph with node attributes: theta, EPI, vf, Si
    use_numpy:
        Force NumPy (True), pure Python (False), or auto-detect (None)
    n_jobs:
        Worker processes for Python fallback (None or ≤1 = serial)

    The private force-dense and record-history controls let internal consumers
    read the complete affinity without making a storage policy part of their
    matrix or appending metric history.

    Returns
    -------
    nodes:
        Ordered node list matching matrix indexing
    W:
        Coherence matrix (dense or sparse per configuration)

    See Also
    --------
    compute_coherence : Global scalar C = 1/(1 + mean|ΔNFR| + mean|dEPI|)

    Examples
    --------
    >>> import networkx as nx
    >>> graph = nx.path_graph(2)
    >>> nodes, W = coherence_matrix(graph)
    >>> nodes
    [0, 1]
    >>> W
    [(0, 1, 1.0), (1, 0, 1.0)]
    """

    cfg = get_param(G, "COHERENCE")
    if not _affinity_flag(cfg.get("enabled", True), "enabled"):
        return None, None

    node_to_index: Mapping[NodeId, int] = ensure_node_index_map(G)
    nodes: list[NodeId] = list(node_to_index.keys())
    n = len(nodes)
    if n == 0:
        return nodes, []

    # NumPy handling for optional vectorized operations
    use_np = np is not None if use_numpy is None else (use_numpy and np is not None)

    cfg_jobs = cfg.get("n_jobs")
    parallel_jobs = n_jobs if n_jobs is not None else cfg_jobs

    # Precompute indices to avoid repeated list.index calls within loops

    trig = get_trig_cache(G)
    th_vals = list(trig.theta_values)
    epi_vals = [
        get_attr(
            G.nodes[node],
            ALIAS_EPI,
            0.0,
            strict=True,
            conv=require_finite_real_scalar_epi,
        )
        for node in nodes
    ]
    vf_vals = list(_stored_metric_values(G, nodes, ALIAS_VF))
    si_vals = list(_stored_metric_values(G, nodes, ALIAS_SI))
    if use_np:
        assert np is not None
        si_vals = np.clip(si_vals, 0.0, 1.0)
    else:
        si_vals = [clamp01(v) for v in si_vals]
    epi_min, epi_max = min_max_range(epi_vals)
    vf_min, vf_max = min_max_range(vf_vals)

    fields = ("phase", "epi", "vf", "si")
    wdict = _materialize_weight_mapping(
        cfg.get("weights", {}), fields, name="affinity weights"
    )
    wnorm = normalize_weights(wdict, fields, default=0.0)

    scope = str(cfg.get("scope", "neighbors")).lower()
    if scope not in {"all", "neighbors"}:
        raise ValueError("affinity scope must be all or neighbors")
    neighbors_only = scope == "neighbors"
    self_diag = _affinity_flag(cfg.get("self_on_diag", True), "self_on_diag")
    mode = "dense" if _force_dense else str(cfg.get("store_mode", "sparse")).lower()
    thr = _finite_scalar(cfg.get("threshold", 0.0), name="affinity threshold")
    if mode not in ("sparse", "dense"):
        raise ValueError("affinity storage mode must be sparse or dense")
    cos_vals = list(trig.cos_values)
    sin_vals = list(trig.sin_values)
    inputs = SimilarityInputs(
        th_vals=th_vals,
        epi_vals=epi_vals,
        vf_vals=vf_vals,
        si_vals=si_vals,
        cos_vals=cos_vals,
        sin_vals=sin_vals,
    )
    if neighbors_only and mode == "sparse":
        pairs = _wij_pairs(
            G,
            nodes,
            node_to_index,
            inputs,
            wnorm,
            epi_min,
            epi_max,
            vf_min,
            vf_max,
            True,
            n_jobs=1 if use_np else parallel_jobs,
        )
        triples: CoherenceMatrixSparse = []
        row_sums = [float(self_diag)] * n
        pair_count = 0
        lo, hi = 1.0, 0.0
        edge_weights: list[float] = []
        for i, j, value in pairs:
            if _record_history:
                row_sums[i] += value
                row_sums[j] += value
                edge_weights.append(value)
                pair_count += 1
                lo, hi = min(lo, value), max(hi, value)
            if value != 0.0 and value >= thr:
                triples.extend(((i, j, value), (j, i, value)))
        triples.sort()
        if _record_history:
            count = n * (n - 1)
            stats = {
                "min": lo if count and 2 * pair_count == count else 0.0,
                "max": hi,
                "mean": (2 * math.fsum(edge_weights) / count) if count else 0.0,
                "n_edges": count,
                "mode": mode,
                "scope": scope,
            }
            denom = max(1, n if self_diag else n - 1)
            _record_affinity(G, triples, [total / denom for total in row_sums], stats)
        return nodes, triples
    if use_np:
        assert np is not None
        wij_matrix = _wij_vectorized(
            G,
            nodes,
            inputs,
            wnorm,
            epi_min,
            epi_max,
            vf_min,
            vf_max,
            self_diag,
        )
        if neighbors_only:
            adj = np.eye(n, dtype=bool)
            for u, v in G.edges():
                i = node_to_index[u]
                j = node_to_index[v]
                adj[i, j] = True
                adj[j, i] = True
            wij_matrix = cast(FloatMatrix, np.where(adj, wij_matrix, 0.0))
        wij: FloatMatrix | CoherenceMatrixDense = wij_matrix
    else:
        pairs = _wij_pairs(
            G,
            nodes,
            node_to_index,
            inputs,
            wnorm,
            epi_min,
            epi_max,
            vf_min,
            vf_max,
            neighbors_only,
            n_jobs=parallel_jobs,
        )
        dense = [[0.0] * n for _ in range(n)]
        if self_diag:
            for i in range(n):
                dense[i][i] = 1.0
        for i, j, value in pairs:
            dense[i][j] = dense[j][i] = value
        wij = dense

    return _finalize_wij(
        G,
        nodes,
        wij,
        mode,
        thr,
        scope,
        self_diag,
        n_jobs=parallel_jobs if not use_np else 1,
        record_history=_record_history,
    )


def local_phase_sync_weighted(
    G: TNFRGraph,
    n: NodeId,
    nodes_order: Sequence[NodeId] | None = None,
    W_row: PhaseSyncWeights | None = None,
    node_to_index: Mapping[NodeId, int] | None = None,
) -> float:
    """Compute local phase synchrony using explicit weights.

    ``nodes_order`` is the node ordering used to build the affinity. ``W_row``
    contains a dense row, a full dense matrix, or the canonical sparse list of
    exact ``(i, j, w)`` tuples. Dense NumPy arrays are accepted in one or two
    dimensions. A Python list of exact three-tuples is reserved for the sparse
    payload; use nested lists or a two-dimensional array for a dense 3x3.
    """
    if W_row is None or nodes_order is None:
        raise TNFRValueError(
            "nodes_order and W_row are required for weighted phase synchrony"
        )

    i = node_to_index.get(n) if node_to_index is not None else None
    if i is None:
        i = nodes_order.index(n)
    trig = _get_trig_cache(G)
    return _local_phase_sync_from_trig(G, n, i, nodes_order, W_row, trig)


def _all_local_phase_sync_weighted(
    G: TNFRGraph,
    nodes_order: Sequence[NodeId],
    weights: PhaseSyncWeights,
) -> dict[NodeId, float]:
    """Observe all rows from one live phase capture owned by this call.

    No caller-supplied snapshot is accepted. The ordinary public one-node
    reader independently revalidates live state on every invocation.
    """
    rows = _partition_sparse_phase_sync_weights(weights, len(nodes_order))
    if not nodes_order:
        return {}
    trig = _get_trig_cache(G)
    return {
        node: _local_phase_sync_from_trig(
            G, node, index, nodes_order, weights if rows is None else rows[index], trig
        )
        for index, node in enumerate(nodes_order)
    }


def _local_phase_sync_from_trig(
    G: TNFRGraph,
    n: NodeId,
    i: int,
    nodes_order: Sequence[NodeId],
    W_row: PhaseSyncWeights,
    trig: TrigCache,
) -> float:
    """Reduce one admitted row using this observation's captured phases."""
    terms = []
    for j, weight in _affinity_row_weights(i, len(nodes_order), W_row):
        nj = nodes_order[j]
        if nj == n:
            continue
        cos_j = trig.cos.get(nj)
        sin_j = trig.sin.get(nj)
        if cos_j is None or sin_j is None:
            trig_j = compute_theta_trig(((nj, G.nodes[nj]),))
            cos_j = trig_j.cos[nj]
            sin_j = trig_j.sin[nj]
        terms.append((weight, cos_j, sin_j))
    return _weighted_phase_magnitude(terms)


def _affinity_row_weights(
    i: int, size: int, W_row: PhaseSyncWeights
) -> Iterable[tuple[int, float]]:
    """Yield admitted column weights in source order, retaining duplicates."""
    if _is_sparse_affinity_payload(W_row):
        sparse_entries = cast(CoherenceMatrixSparse, W_row)
        for ii, jj, w in sparse_entries:
            if not 0 <= ii < size or not 0 <= jj < size:
                raise TNFRValueError("sparse affinity index is out of range")
            weight = _validated_affinity_weight(w)
            if ii == i:
                yield jj, weight
        return

    if np is not None and isinstance(W_row, np.ndarray):
        if W_row.ndim == 1:
            if W_row.shape != (size,):
                raise TNFRValueError("dense affinity row has the wrong length")
            row_vals = W_row
        elif W_row.ndim == 2:
            if W_row.shape != (size, size):
                raise TNFRValueError("dense affinity matrix has the wrong shape")
            row_vals = W_row[i]
        else:
            raise TNFRValueError("dense weights must have one or two dimensions")
    elif isinstance(W_row, Sequence) and not isinstance(W_row, (str, bytes)):
        if len(W_row) == 0:
            return
        first = W_row[0]
        if isinstance(first, Real) and not isinstance(first, bool):
            if len(W_row) != size:
                raise TNFRValueError("dense affinity row has the wrong length")
            row_vals = cast(Sequence[float], W_row)
        else:
            dense_matrix = cast(CoherenceMatrixDense, W_row)
            if len(dense_matrix) != size or any(
                not isinstance(row, Sequence)
                or isinstance(row, (str, bytes))
                or len(row) != size
                for row in dense_matrix
            ):
                raise TNFRValueError("dense affinity matrix has the wrong shape")
            row_vals = dense_matrix[i]
    else:
        raise TNFRValueError("weights must be a dense row, matrix, or sparse list")

    for j, weight in enumerate(row_vals):
        yield j, _validated_affinity_weight(weight)


def _weighted_phase_magnitude(terms: Sequence[tuple[float, float, float]]) -> float:
    """Preserve ordinary row order; rescale extreme finite weight reductions."""
    num = 0 + 0j
    den = 0.0
    largest = 0.0
    for weight, cosine, sine in terms:
        den += weight
        num += weight * complex(cosine, sine)
        largest = max(largest, weight)
    if largest == 0.0:
        return 0.0
    if (
        largest < float_info.min
        or not math.isfinite(den)
        or not math.isfinite(num.real)
        or not math.isfinite(num.imag)
    ):
        # Common positive scaling preserves the weighted mean and prevents
        # overflow or subnormal multiplication from changing its direction.
        scaled = [(weight / largest, cosine, sine) for weight, cosine, sine in terms]
        den = math.fsum(weight for weight, _, _ in scaled)
        num = complex(
            math.fsum(weight * cosine for weight, cosine, _ in scaled),
            math.fsum(weight * sine for weight, _, sine in scaled),
        )
    result = abs(num / den)
    if not math.isfinite(result):
        raise TNFRValueError("weighted phase synchrony must be finite")
    return result


def local_phase_sync(G: TNFRGraph, n: NodeId) -> float:
    """Compute affinity-weighted local phase synchronization for node ``n``.

    This read-only query suppresses coherence-history recording; the explicit
    coherence callback remains the metric-recording boundary.
    """
    nodes, W = coherence_matrix(G, _record_history=False)
    if nodes is None or W is None:
        return 0.0
    return local_phase_sync_weighted(G, n, nodes_order=nodes, W_row=W)


def _coherence_step(G: TNFRGraph, ctx: dict[str, Any] | None = None) -> None:
    del ctx

    if not get_param(G, "COHERENCE").get("enabled", True):
        return
    coherence_matrix(G)


def register_coherence_callbacks(G: TNFRGraph) -> None:
    """Attach coherence matrix maintenance to the ``AFTER_STEP`` event."""

    callback_manager.register_callback(
        G,
        event=CallbackEvent.AFTER_STEP.value,
        func=_coherence_step,
        name="coherence_step",
    )


# ---------------------------------------------------------------------------
# Coherence and observer-related metric updates
# ---------------------------------------------------------------------------


def _record_metrics(
    hist: HistoryState,
    *pairs: MetricRecord,
    evaluate: bool = False,
) -> None:
    """Record metric values for the trace history."""

    metrics = cast(MutableMapping[str, list[Any]], hist)
    for payload, key in pairs:
        if evaluate:
            provider = cast(MetricProvider, payload)
            append_metric(metrics, key, provider())
        else:
            append_metric(metrics, key, payload)


def _update_coherence(G: TNFRGraph, hist: HistoryState) -> None:
    """Update network coherence and related means."""

    coherence_payload = cast(
        tuple[CoherenceMetric, float, float],
        compute_coherence(G, return_means=True),
    )
    C, dnfr_mean, depi_mean = coherence_payload
    _record_metrics(
        hist,
        (C, "C_steps"),
        (dnfr_mean, "dnfr_mean"),
        (depi_mean, "depi_mean"),
    )

    cs = hist["C_steps"]
    if cs:
        window = min(len(cs), DEFAULT_WBAR_SPAN)
        w = max(1, window)
        # Bounded histories use deques; retain chronological summation while
        # reading only the requested tail rather than copying the whole trace.
        tail = (
            tuple(islice(reversed(cs), w))[::-1] if isinstance(cs, deque) else cs[-w:]
        )
        wbar = sum(tail) / w
        _record_metrics(hist, (wbar, "W_bar"))


def _update_phase_sync(G: TNFRGraph, hist: HistoryState) -> None:
    """Capture phase synchrony and Kuramoto order."""

    ps = phase_sync(G)
    ko = kuramoto_order(G)
    _record_metrics(
        hist,
        (ps, "phase_sync"),
        (ko, "kuramoto_R"),
    )


def _update_sigma(G: TNFRGraph, hist: HistoryState) -> None:
    """Record glyph load and associated Σ⃗ vector."""

    metrics = cast(MutableMapping[str, list[Any]], hist)
    if "glyph_load_estab" in metrics:
        raise TNFRValueError(
            "History payloads using 'glyph_load_estab' are no longer supported. "
            "Rename the series to 'glyph_load_stabilizers' before loading the graph.",
            suggestion="Rename the series to 'glyph_load_stabilizers' before loading the graph.",
        )
    if metrics.get(GLYPH_LOAD_STABILIZERS_KEY) is None:
        metrics.setdefault(GLYPH_LOAD_STABILIZERS_KEY, [])

    gl: GlyphLoadDistribution = glyph_load(G, window=DEFAULT_GLYPH_LOAD_SPAN)
    stabilizers = float(gl.get("_stabilizers", 0.0))
    disruptors = float(gl.get("_disruptors", 0.0))
    _record_metrics(
        hist,
        (stabilizers, GLYPH_LOAD_STABILIZERS_KEY),
        (disruptors, "glyph_load_disr"),
    )

    dist: GlyphLoadDistribution = {k: v for k, v in gl.items() if not k.startswith("_")}
    sig: SigmaVector = sigma_vector(dist)
    _record_metrics(
        hist,
        (sig.get("x", 0.0), "sense_sigma_x"),
        (sig.get("y", 0.0), "sense_sigma_y"),
        (sig.get("mag", 0.0), "sense_sigma_mag"),
        (sig.get("angle", 0.0), "sense_sigma_angle"),
    )


_STABILITY_OBSERVATION_REVISION = "_stability_observation_revision"


def _stability_observation_revision(G: TNFRGraph) -> int:
    """Read the append revision used to distinguish new bounded samples."""
    revision = G.graph.get(_STABILITY_OBSERVATION_REVISION, 0)
    if isinstance(revision, bool) or not isinstance(revision, Integral):
        raise TypeError("stability observation revision must be a nonnegative integer")
    if revision < 0:
        raise ValueError("stability observation revision must be nonnegative")
    return int(revision)


def _track_stability(
    G: TNFRGraph,
    hist: MutableMapping[str, Any],
    dt: float,
    eps_dnfr: float,
    eps_depi: float,
    *,
    n_jobs: int | None = None,
    _capacity_observations: Mapping[Any, CapacityRateObservation] | None = None,
) -> None:
    """Track stored-state diagnostics and timestamped capacity secants.

    ``dt`` and ``n_jobs`` remain accepted for compatibility; capacity rates use
    actual retained ``G.graph['_t']`` observations and one shared reduction.
    Missing timestamps/capacities and insufficient samples produce explicit
    unavailable values, never a fabricated zero derivative. ``delta_Si`` stays
    a per-observation increment, independent of a time denominator.

    The private prepared batch is used only by the metrics callback after its
    preflight. Its caller must hold graph, node and time state fixed until this
    commit; it is not a sealed execution certificate.
    """
    del dt, n_jobs
    revision = _stability_observation_revision(G)
    eps_dnfr, eps_depi = _equilibrium_tolerances(eps_dnfr, eps_depi)
    nodes = tuple(G.nodes)
    count = len(nodes)
    pressures = tuple(
        _finite_scalar(value, name="dnfr")
        for value in _stored_metric_values(G, nodes, ALIAS_DNFR)
    )
    rates = tuple(
        _finite_scalar(value, name="depi")
        for value in _stored_metric_values(G, nodes, ALIAS_DEPI)
    )
    senses = tuple(
        _finite_scalar(value, name="Si")
        for value in _stored_metric_values(G, nodes, ALIAS_SI)
    )
    deltas = []
    for node, current in zip(nodes, senses):
        previous = G.nodes[node].get("_prev_Si")
        previous = (
            current
            if previous is None
            else _finite_scalar(previous, name="previous Si")
        )
        deltas.append(_finite_scalar(current - previous, name="delta Si"))
    stable = sum(
        is_structural_equilibrium(pressure, rate, eps_dnfr=eps_dnfr, eps_depi=eps_depi)
        for pressure, rate in zip(pressures, rates)
    )
    observations = (
        plan_capacity_rate_observations(G)
        if _capacity_observations is None
        else _capacity_observations
    )
    mean_second, coverage = aggregate_capacity_rates(observations)
    stable_fraction = stable / count if count else 0.0
    delta_mean = math.fsum(deltas) / count if count else 0.0

    # All channel reads, retained samples, chronology and reductions are
    # validated before the first graph-owned diagnostic or history write.
    commit_capacity_rate_observations(G, observations)
    for node, current, delta in zip(nodes, senses, deltas):
        G.nodes[node]["_prev_Si"] = current
        set_attr(G.nodes[node], ALIAS_DSI, delta)
    hist.setdefault("stable_frac", []).append(stable_fraction)
    hist.setdefault("delta_Si", []).append(delta_mean)
    hist.setdefault("B", []).append(mean_second)
    hist.setdefault("capacity_rate_coverage", []).append(coverage)
    G.graph[_STABILITY_OBSERVATION_REVISION] = revision + 1


def _si_chunk_stats(
    values: Sequence[float], si_hi: float, si_lo: float
) -> tuple[float, int, int, int]:
    """Compute partial Si aggregates for ``values``.

    The helper keeps the logic shared between the sequential and parallel
    fallbacks when NumPy is unavailable.
    """

    total = 0.0
    count = 0
    hi_count = 0
    lo_count = 0
    for s in values:
        if math.isnan(s):
            continue
        total += s
        count += 1
        if s >= si_hi:
            hi_count += 1
        if s <= si_lo:
            lo_count += 1
    return total, count, hi_count, lo_count


def _record_si_unavailable(hist: MutableMapping[str, list[Any]]) -> None:
    """Append the explicit unavailable sample to the three Si series."""

    for key in ("Si_mean", "Si_hi_frac", "Si_lo_frac"):
        hist[key].append(None)


def _aggregate_si(
    G: TNFRGraph,
    hist: MutableMapping[str, list[Any]],
    *,
    n_jobs: int | None = None,
) -> None:
    """Aggregate the stored Si of the nodes that carry one.

    The three series receive one sample together, so they stay aligned with
    the step. Without any stored Si, including an empty graph, that sample is
    ``None``: an absent observation is not a zero mean, and a zero low
    fraction would read as a passing value. Readers keep that availability;
    the delayed-mixing gate does not evaluate a window that holds one.
    """

    thresholds = resolve_selector_thresholds(G)
    si_hi, si_lo = thresholds["si_hi"], thresholds["si_lo"]
    try:

        node_ids = list(G.nodes)
        if not node_ids:
            _record_si_unavailable(hist)
            return

        sis = []
        for node in node_ids:
            raw = get_attr(
                G.nodes[node],
                ALIAS_SI,
                None,
                conv=lambda value: value,  # Preserve NaN sentinels
            )
            try:
                sis.append(float(raw) if raw is not None else math.nan)
            except (TypeError, ValueError):
                sis.append(math.nan)

        if np is not None:
            sis_array = np.asarray(sis, dtype=float)
            valid = sis_array[~np.isnan(sis_array)]
            n = int(valid.size)
            if n:
                hist["Si_mean"].append(float(valid.mean()))
                hi_frac = np.count_nonzero(valid >= si_hi) / n
                lo_frac = np.count_nonzero(valid <= si_lo) / n
                hist["Si_hi_frac"].append(float(hi_frac))
                hist["Si_lo_frac"].append(float(lo_frac))
            else:
                _record_si_unavailable(hist)
            return

        if n_jobs is not None and n_jobs > 1:
            approx_chunk = math.ceil(len(sis) / n_jobs) if n_jobs else None
            chunk_size = resolve_chunk_size(
                approx_chunk,
                len(sis),
                minimum=1,
            )
            futures = []
            with ProcessPoolExecutor(max_workers=n_jobs) as executor:
                for idx in range(0, len(sis), chunk_size):
                    chunk = sis[idx : idx + chunk_size]
                    futures.append(
                        executor.submit(_si_chunk_stats, chunk, si_hi, si_lo)
                    )
            totals = [future.result() for future in futures]
            total = sum(part[0] for part in totals)
            count = sum(part[1] for part in totals)
            hi_count = sum(part[2] for part in totals)
            lo_count = sum(part[3] for part in totals)
        else:
            total, count, hi_count, lo_count = _si_chunk_stats(sis, si_hi, si_lo)

        if count:
            hist["Si_mean"].append(total / count)
            hist["Si_hi_frac"].append(hi_count / count)
            hist["Si_lo_frac"].append(lo_count / count)
        else:
            _record_si_unavailable(hist)
    except (KeyError, AttributeError, TypeError) as exc:
        logger.debug("Si aggregation failed: %s", exc)


def compute_global_coherence(G: TNFRGraph) -> float:
    """Compute the dispersion-based auxiliary coherence (scale-invariant).

    C_disp = 1 - (σ_ΔNFR / max|ΔNFR|)

    This is an **auxiliary** structural-stability diagnostic that measures how
    *uniformly* reorganization pressure (ΔNFR) is distributed across the
    network. It is invariant under proportional scaling of ΔNFR (both σ and
    max scale together) and under the global sign of ΔNFR (normalization uses
    the magnitude scale max|ΔNFR|), which makes it useful as a homogeneity
    probe but means it does **not** track absolute pressure magnitude.

    .. note::
        The **primary** canonical total coherence ``C(t)`` of the engine is
        :func:`tnfr.metrics.common.compute_coherence`
        (``1/(1 + mean|ΔNFR| + mean|dEPI|)``), the value recorded in
        ``history['C_steps']``. This dispersion form is a complementary,
        scale-invariant view, not the value the dynamics records.

    Parameters
    ----------
    G : TNFRGraph
        Network graph with nodes containing ΔNFR attributes

    Returns
    -------
    float
        Global coherence value in [0, 1] where:
        - 1.0 = perfect coherence (no reorganization pressure variance)
        - 0.0 = maximum incoherence (extreme ΔNFR dispersion)

    Raises
    ------
    TypeError, ValueError
        If a provided pressure is not a finite real scalar. Missing pressure
        aliases retain their zero default.

    Notes
    -----
    **Mathematical Foundation:**

    Global coherence quantifies the network's structural stability by measuring
    how uniformly reorganization pressure is distributed across nodes:

    - **σ_ΔNFR**: Standard deviation of ΔNFR values measures dispersion
    - **max|ΔNFR|**: Magnitude scale provides sign-invariant normalization
    - **C_disp**: Higher values indicate more uniform structural pressure

    **Special Cases:**

    - Empty network: Returns 1.0 (perfect coherence by definition)
    - All ΔNFR = 0: Returns 1.0 (no reorganization pressure)
    - ΔNFR_max = 0: Returns 1.0 (degenerate case, no pressure)

    **TNFR Context:**

    This dispersion diagnostic complements the primary coherence ``C(t)``
    (:func:`tnfr.metrics.common.compute_coherence`) when assessing IL
    (Coherence) operator effectiveness. IL pressure contraction makes the
    primary ``C(t)`` nondecreasing before an external pressure refresh. This
    dispersion form can rise, fall or remain unchanged because it measures the
    pressure distribution rather than its absolute magnitude; a uniform
    all-target scaling leaves it invariant.

    See Also
    --------
    compute_local_coherence : Local coherence for node neighborhoods
    tnfr.metrics.common.compute_coherence : Primary canonical total coherence C(t).

    Examples
    --------
    >>> import networkx as nx
    >>> from tnfr.metrics.coherence import compute_global_coherence
    >>> from tnfr.constants import DNFR_PRIMARY
    >>> G = nx.Graph()
    >>> G.add_nodes_from([1, 2, 3])
    >>> G.nodes[1][DNFR_PRIMARY] = 0.1
    >>> G.nodes[2][DNFR_PRIMARY] = 0.2
    >>> G.nodes[3][DNFR_PRIMARY] = 0.15
    >>> C_global = compute_global_coherence(G)
    >>> 0.0 <= C_global <= 1.0
    True
    """
    return _dispersion_coherence(_stored_metric_values(G, G.nodes(), ALIAS_DNFR))


def compute_local_coherence(G: TNFRGraph, node: Any, radius: int = 1) -> float:
    """Compute local dispersion-based coherence for a node neighborhood.

    Local counterpart of :func:`compute_global_coherence` (the scale-invariant
    dispersion diagnostic, **not** the primary ``C(t)``):
    C_local = 1 - (σ_ΔNFR_local / max|ΔNFR|_local)

    This measures structural stability within a node's local vicinity, useful
    for identifying coherence gradients and structural weak points in networks.

    Parameters
    ----------
    G : TNFRGraph
        Network graph
    node : Any
        Central node for local coherence computation
    radius : int, default=1
        Neighborhood radius:
        - 1 = immediate neighbors (default)
        - 2 = neighbors + neighbors-of-neighbors
        - etc.

    Returns
    -------
    float
        Local coherence value in [0, 1] where:
        - 1.0 = perfect local coherence
        - 0.0 = maximum local incoherence

    Raises
    ------
    TypeError, ValueError
        If a selected neighborhood pressure is not a finite real scalar.
        Missing pressure aliases retain their zero default.

    Notes
    -----
    **Use Cases:**

    - **Hotspot Detection**: Identify regions of structural instability
    - **IL Targeting**: Prioritize nodes needing coherence stabilization
    - **Network Health**: Monitor local vs. global coherence balance
    - **Bifurcation Risk**: Low local dispersion coherence may flag structural splits

    **Radius Selection:**

    - **radius=1**: Fast, captures immediate structural environment
    - **radius=2**: Better for mesoscale patterns, slower
    - **radius>2**: Approaches global coherence, expensive

    **Special Cases:**

    - Isolated node (no neighbors): Returns 1.0
    - All neighborhood ΔNFR = 0: Returns 1.0
    - Single-node neighborhood: Returns 1.0 (no variance)

    See Also
    --------
    compute_global_coherence : Global network coherence

    Examples
    --------
    >>> import networkx as nx
    >>> from tnfr.metrics.coherence import compute_local_coherence
    >>> from tnfr.constants import DNFR_PRIMARY
    >>> G = nx.Graph()
    >>> G.add_edges_from([(1, 2), (2, 3), (3, 4)])
    >>> for n in [1, 2, 3, 4]:
    ...     G.nodes[n][DNFR_PRIMARY] = 0.1 * n
    >>> C_local = compute_local_coherence(G, node=2, radius=1)
    >>> 0.0 <= C_local <= 1.0
    True
    """
    import networkx as nx

    # Get neighborhood
    if radius == 1:
        neighbors = set(G.neighbors(node)) | {node}
    else:
        neighbors = set(
            nx.single_source_shortest_path_length(G, node, cutoff=radius).keys()
        )

    return _dispersion_coherence(_stored_metric_values(G, neighbors, ALIAS_DNFR))
