r"""Sense Index computation for TNFR networks.

The **Sense Index** (:math:`\text{Si}`) is a configurable structural diagnostic.
It combines relative nodal capacity, alignment with the circular mean of
neighbor phases and relative pressure magnitude.

It is a diagnostic of the earlier formalization, normalized by maxima over
the graph. The reference law of the canon, ``tnfr.pulse``, does not read it
(``theory/PULSE_FOUNDATIONS.md``, section 10).

Diagnostic definition
-----------------------

The Sense Index is defined as a weighted combination:

.. math::
    \text{Si} = \alpha \cdot \nu_{f,\text{norm}}
              + \beta \cdot (1 - \text{disp}_\theta)
              + \gamma \cdot (1 - |\Delta\text{NFR}|_{\text{norm}})

**Component definitions**:

1. **Relative capacity** :math:`\nu_{f,\text{norm}}`:

   .. math::
       \nu_{f,\text{norm}} = \frac{|\nu_f|}{\nu_{f,\max}}

   A value of one means the node attains the positive network maximum.
   Its unforced rate of form change also depends on its signed pressure.

2. **Phase dispersion** :math:`\text{disp}_\theta`:

   .. math::
       \text{disp}_\theta = \frac{|\operatorname{wrap}(\theta - \bar{\theta})|}{\pi}

   where :math:`\bar{\theta}` is the circular mean of neighbor phases:

   .. math::
       \bar{\theta} = \text{atan2}\left(\sum_{j \in N(i)} \sin\theta_j, \sum_{j \in N(i)} \cos\theta_j\right)

   Measures phase misalignment with neighbors.
   A defined mean gives zero for alignment and one for opposite phase.

3. **Normalized reorganization magnitude** :math:`|\Delta\text{NFR}|_{\text{norm}}`:

   .. math::
       |\Delta\text{NFR}|_{\text{norm}} = \frac{|\Delta\text{NFR}|}{\Delta\text{NFR}_{\max}}

   Measures structural pressure relative to network maximum.
   Zero denotes zero stored pressure. One denotes the positive maximum
   of the stored pressure magnitudes.

**Structural weights**:

- :math:`\alpha`: Relative-capacity weight
- :math:`\beta`: Phase-alignment weight
- :math:`\gamma`: Relative-pressure weight
- ``get_Si_weights`` normalizes the graph's ``SI_WEIGHTS`` configuration.
  Defaults belong to ``tnfr.constants``; the real-valued normalization has
  :math:`\alpha + \beta + \gamma = 1`, subject to floating-point rounding.

**Final clamping**: :math:`\text{Si}_{\text{final}} = \max(0, \min(1, \text{Si}))`

Interpretation and scope
------------------------

A larger value favors the configured mixture of relative capacity, alignment
and small relative pressure. It does not prove stability, predict bifurcation,
or uniquely determine nodal evolution. Absolute pressure sign and capacity
scale are lost. Graph-wide normalization can change a local Si when an
uncoupled component changes. Both backends refresh normalization maxima from
the current stored capacity and pressure aliases; they do not recompute the
pressure law or derive a new capacity.

Computing Si does not evolve EPI, capacity, phase or support. The engine can
consume it in configured adaptation, selection and coupling policies. Those
consumers are additional dynamical assumptions, not consequences of defining
this observable or writing its coefficients in terms of pi. A derived
observable may enter a separately justified law, but its diagnostic formula
alone supplies no such derivation. See ``theory/DIAGNOSTIC_AND_GRAMMAR_SCOPE.md``
section 7 for the mathematical distinction and explicit counterexamples.

Implementation Map
------------------

**Core Functions**:

- :func:`compute_Si` : Network-wide Si computation (vectorized when possible)
- :func:`compute_Si_node` : Single-node Si calculation
- :func:`get_Si_weights` : Extract or default Si weights from graph

The NumPy path reuses aligned phase and edge arrays with call-local scratch. With
NumPy unavailable, the Python path can send node chunks to worker processes
when the configured worker count exceeds one.
Theoretical References
----------------------

- **Diagnostic and control scope**: ``theory/DIAGNOSTIC_AND_GRAMMAR_SCOPE.md``
- **Nodal channel compatibility**: ``theory/FORCED_SUPPORT_BALANCE.md``
- **Configured defaults**: ``tnfr.constants``

Examples
--------

**Basic network-wide computation**:

>>> import networkx as nx
>>> from tnfr.metrics.sense_index import compute_Si
>>> G = nx.Graph()
>>> G.add_edge("sensor", "relay")
>>> G.nodes["sensor"].update({"nu_f": 0.9, "delta_nfr": 0.3, "phase": 0.0})
>>> G.nodes["relay"].update({"nu_f": 0.4, "delta_nfr": 0.05, "phase": 0.1})
>>> G.graph["SI_WEIGHTS"] = {"alpha": 0.5, "beta": 0.3, "gamma": 0.2}
>>> result = compute_Si(G, inplace=False)
>>> round(result["sensor"], 3), round(result["relay"], 3)
(0.79, 0.679)

The heavier :math:`\alpha` weight privileges the sensor's fast :math:`\nu_f`
(Si ≈ 0.79) over the relay (Si ≈ 0.679): the sensor's high :math:`\nu_f` term
outweighs its larger :math:`\Delta\text{NFR}`, while the relay's slower
frequency caps its index despite calmer :math:`\Delta\text{NFR}`.

**Single-node computation**:

>>> from tnfr.metrics.sense_index import compute_Si_node
>>> node_attrs = {
...     "nu_f": 0.8,
...     "delta_nfr": 0.2,
...     "phase": 0.5,
...     "neighbors": [{"phase": 0.4}, {"phase": 0.6}]
... }
>>> Si = compute_Si_node(
...     "node_id",
...     node_attrs,
...     alpha=0.4, beta=0.3, gamma=0.3,
...     vfmax=1.0, dnfrmax=1.0,
...     phase_dispersion=0.0,  # Already computed
...     inplace=False
... )
>>> 0.8 < Si < 0.9  # Index under the specified diagnostic weights
True

**In-place update**:

>>> G = nx.Graph()
>>> G.add_node("a", nu_f=0.8, delta_nfr=0.2, phase=0.0)
>>> _ = compute_Si(G, inplace=True)  # Writes to G.nodes[n]['Si']
>>> "Si" in G.nodes["a"]
True

See Also
--------

coherence.compute_coherence : Total network coherence :math:`C(t)`
coherence.coherence_matrix : Auxiliary pairwise structural-affinity matrix
observers.kuramoto_order : Kuramoto order parameter for phase synchrony
observers.phase_sync : Phase synchronization metrics

Notes
-----

**Sensitivity analysis**:

The normalized weights and the slopes of the unclipped score with respect
to relative capacity, phase dispersion and relative pressure are available
through `tnfr.trace.si_weights_field` after computing the index.

For an isolated node the phase dispersion is zero. The same holds when the
represented neighbor resultant is exactly zero: no mean direction exists and
none is chosen, so the term does not depend on the phase origin. That value is
a convention of the read-out, not evidence of alignment. A zero network maximum
sets the corresponding normalized capacity or pressure term to zero.
"""

from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from time import perf_counter
from typing import Any, Iterable, Iterator, Mapping, MutableMapping, cast

from .._exact_time import finite_represented_real
from ..alias import get_theta_attr, set_attr
from ..constants.aliases import ALIAS_DNFR, ALIAS_SI, ALIAS_VF
from ..errors import TNFRValueError
from ..mathematics.unified_numerical import np
from ..types import GraphLike, NodeAttrMap
from ..utils import angle_diff, angle_diff_array, clamp01, resolve_chunk_size
from ..utils.numeric import _clipped_ratio
from .common import (
    _coerce_jobs,
    _finite_scalar,
    _get_vf_dnfr_max,
    _stored_metric_scalar,
    ensure_neighbors_map,
    merge_and_normalize_weights,
)
from .trig import neighbor_phase_mean_bulk, neighbor_phase_mean_list
from .trig_cache import _get_trig_cache

PHASE_DISPERSION_KEY = "dSi_dphase_disp"
_SI_APPROX_BYTES_PER_NODE = 64
_VALID_SENSITIVITY_KEYS = frozenset(
    {"dSi_dvf_norm", PHASE_DISPERSION_KEY, "dSi_ddnfr_norm"}
)
__all__ = ("get_Si_weights", "compute_Si_node", "compute_Si", "observe_sense_index")


def _normalise_si_sensitivity_mapping(
    mapping: Mapping[str, float], *, warn: bool
) -> dict[str, float]:
    """Preserve structural sensitivities compatible with the Si operator.

    Parameters
    ----------
    mapping : Mapping[str, float]
        Mapping of raw sensitivity weights keyed by structural derivatives.
    warn : bool
        Compatibility flag kept for trace helpers. It is not used directly but
        retained so upstream logging keeps a consistent signature.

    Returns
    -------
    dict[str, float]
        Sanitised mapping containing only the supported sensitivity keys.

    Raises
    ------
    TNFRValueError
        If the mapping defines keys outside of the supported sensitivity set.

    Examples
    --------
    >>> _normalise_si_sensitivity_mapping({"dSi_dvf_norm": 1.0}, warn=False)
    {'dSi_dvf_norm': 1.0}
    >>> try:
    ...     _normalise_si_sensitivity_mapping({"unknown": 1.0}, warn=False)
    ... except TNFRValueError:
    ...     print("Unsupported sensitivity key rejected")
    Unsupported sensitivity key rejected
    """

    normalised = dict(mapping)
    _ = warn  # kept for API compatibility with trace helpers
    unexpected = sorted(k for k in normalised if k not in _VALID_SENSITIVITY_KEYS)
    if unexpected:
        allowed = ", ".join(sorted(_VALID_SENSITIVITY_KEYS))
        received = ", ".join(unexpected)
        raise TNFRValueError(
            "Si sensitivity mappings accept only {%s}; unexpected key(s): %s"
            % (allowed, received),
            context={"allowed": allowed, "received": received},
        )
    return normalised


def get_Si_weights(G: GraphLike) -> tuple[float, float, float]:
    """Read the configured weights and publish the matching trace coefficients.

    Missing fields inherit their defaults. Nonnegative finite coefficients
    are normalized over the three channels. An all-zero declaration selects
    the shared uniform mixture.

    >>> import networkx as nx
    >>> G = nx.Graph()
    >>> G.graph["SI_WEIGHTS"] = {"alpha": 2.0, "beta": 1.0, "gamma": 1.0}
    >>> get_Si_weights(G)
    (0.5, 0.25, 0.25)
    """

    weights = merge_and_normalize_weights(G, "SI_WEIGHTS", ("alpha", "beta", "gamma"))
    existing = G.graph.get("_Si_sensitivity")
    if isinstance(existing, Mapping):
        _normalise_si_sensitivity_mapping(existing, warn=True)

    alpha, beta, gamma = weights["alpha"], weights["beta"], weights["gamma"]
    G.graph["_Si_weights"] = weights
    G.graph["_Si_sensitivity"] = {
        "dSi_dvf_norm": alpha,
        PHASE_DISPERSION_KEY: -beta,
        "dSi_ddnfr_norm": -gamma,
    }
    G.graph.pop("_Si_weights_key", None)  # Retire cache metadata on older graphs.
    return alpha, beta, gamma


def compute_Si_node(
    n: Any,
    nd: NodeAttrMap,
    *,
    alpha: float,
    beta: float,
    gamma: float,
    vfmax: float,
    dnfrmax: float,
    phase_dispersion: float | None = None,
    inplace: bool,
    **kwargs: Any,
) -> float:
    """Evaluate how a node's structure tilts Si within its local resonance.

    Parameters
    ----------
    n : Any
        Node identifier whose structural perception is computed.
    nd : Mapping[str, Any]
        Stored capacity and pressure. In-place writes require mutable attributes.
    alpha : float
        Normalised weight on capacity relative to its supplied maximum. The
        three weights must be nonnegative and sum to one within 1e-14.
    beta : float
        Normalised weight on alignment with the mean neighbor phase.
    gamma : float
        Normalised weight on the complement of relative pressure magnitude.
    vfmax : float
        Nonnegative maximum. A zero scale uses divisor one, as in graph Si.
    dnfrmax : float
        Nonnegative maximum |ΔNFR|, with the same zero-scale convention.
    phase_dispersion : float, optional
        Phase dispersion ratio in ``[0, 1]`` for the node against its
        neighbours. The value must be supplied by the caller.
    inplace : bool
        Whether to write the resulting Si back to ``nd``.
    **kwargs : Any
        Additional keyword arguments are not accepted and will raise.

    Returns
    -------
    float
        The clamped Si value in ``[0, 1]``.

    Raises
    ------
    TypeError
        If ``phase_dispersion`` is missing or unsupported keyword arguments
        are provided.

    Examples
    --------
    >>> nd = {"nu_f": 1.0, "delta_nfr": 0.1}
    >>> compute_Si_node(
    ...     "n0",
    ...     nd,
    ...     alpha=0.4,
    ...     beta=0.3,
    ...     gamma=0.3,
    ...     vfmax=1.0,
    ...     dnfrmax=1.0,
    ...     phase_dispersion=0.2,
    ...     inplace=False,
    ... )
    0.91
    """

    if kwargs:
        unexpected = ", ".join(sorted(kwargs))
        raise TypeError(f"Unexpected keyword argument(s): {unexpected}")

    if phase_dispersion is None:
        raise TypeError("Missing required keyword-only argument: 'phase_dispersion'")

    alpha = _finite_scalar(alpha, name="alpha")
    beta = _finite_scalar(beta, name="beta")
    gamma = _finite_scalar(gamma, name="gamma")
    if (
        min(alpha, beta, gamma) < 0
        or max(alpha, beta, gamma) > 1
        or not math.isclose(alpha + beta + gamma, 1.0, rel_tol=1e-14)
    ):
        raise ValueError("Si coefficients must be nonnegative normalized weights")
    phase_dispersion = _finite_scalar(phase_dispersion, name="phase_dispersion")
    if not 0.0 <= phase_dispersion <= 1.0:
        raise ValueError("phase_dispersion must be in [0, 1]")
    vfmax = _finite_scalar(vfmax, name="vfmax")
    dnfrmax = _finite_scalar(dnfrmax, name="dnfrmax")
    if min(vfmax, dnfrmax) < 0:
        raise ValueError("Si maxima must be nonnegative")

    vf = _stored_metric_scalar(nd, ALIAS_VF)
    vf_norm = _clipped_ratio(vf, vfmax or 1.0, absolute=True)

    dnfr = _stored_metric_scalar(nd, ALIAS_DNFR)
    dnfr_norm = _clipped_ratio(dnfr, dnfrmax or 1.0, absolute=True)

    Si = alpha * vf_norm + beta * (1.0 - phase_dispersion) + gamma * (1.0 - dnfr_norm)
    Si = clamp01(Si)
    if inplace:
        set_attr(cast(MutableMapping[str, Any], nd), ALIAS_SI, Si)
    return Si


def _compute_si_python_chunk(
    chunk: Iterable[tuple[Any, tuple[Any, ...], float, float, float]],
    *,
    cos_th: dict[Any, float],
    sin_th: dict[Any, float],
    alpha: float,
    beta: float,
    gamma: float,
    vfmax: float,
    dnfrmax: float,
) -> dict[Any, float]:
    """Propagate Si contributions for a node chunk using pure Python.

    The fallback keeps the νf/phase/ΔNFR balance explicit so that structural
    effects remain traceable even without vectorised support.

    Parameters
    ----------
    chunk : Iterable[tuple[Any, tuple[Any, ...], float, float, float]]
        Iterable of node payloads ``(node, neighbors, theta, vf, dnfr)``.
    cos_th : dict[Any, float]
        Cached cosine values keyed by node identifiers.
    sin_th : dict[Any, float]
        Cached sine values keyed by node identifiers.
    alpha : float
        Normalised weight for relative capacity.
    beta : float
        Normalised weight for phase dispersion.
    gamma : float
        Normalised weight for ΔNFR dispersion.
    vfmax : float
        Maximum |νf| reference for normalisation.
    dnfrmax : float
        Maximum |ΔNFR| reference for normalisation.

    Returns
    -------
    dict[Any, float]
        Mapping of node identifiers to their clamped Si values.

    Examples
    --------
    >>> result = _compute_si_python_chunk(
    ...     [("n0", ("n1",), 0.0, 0.5, 0.1)],
    ...     cos_th={"n1": 1.0},
    ...     sin_th={"n1": 0.0},
    ...     alpha=0.5,
    ...     beta=0.3,
    ...     gamma=0.2,
    ...     vfmax=1.0,
    ...     dnfrmax=1.0,
    ... )
    >>> {node: round(value, 2) for node, value in result.items()}
    {'n0': 0.73}
    """

    results: dict[Any, float] = {}
    for n, neigh, theta, vf, dnfr in chunk:
        th_bar = neighbor_phase_mean_list(
            neigh, cos_th=cos_th, sin_th=sin_th, fallback=theta
        )
        phase_dispersion = abs(angle_diff(theta, th_bar)) / math.pi
        vf_norm = _clipped_ratio(vf, vfmax, absolute=True)
        dnfr_norm = _clipped_ratio(dnfr, dnfrmax, absolute=True)
        Si = (
            alpha * vf_norm
            + beta * (1.0 - phase_dispersion)
            + gamma * (1.0 - dnfr_norm)
        )
        results[n] = clamp01(Si)
    return results


def _iter_python_payload_chunks(
    nodes_data: Iterable[tuple[Any, NodeAttrMap]],
    *,
    neighbors: Mapping[Any, Iterable[Any]],
    thetas: Mapping[Any, float],
    chunk_size: int,
) -> Iterator[tuple[tuple[Any, tuple[Any, ...], float, float, float], ...]]:
    """Yield lazily constructed Si payload chunks for the Python fallback.

    Each batch keeps the structural triad explicit—θ, νf, and ΔNFR—so that the
    downstream worker preserves the coherence balance enforced by the Si
    operator.  Streaming prevents a single monolithic buffer that would skew
    memory pressure on dense graphs while still producing deterministic ΔNFR
    sampling. The iterator is consumed lazily by :func:`compute_Si` so that the
    Python fallback can submit and harvest chunk results incrementally, keeping
    both memory usage and profiling telemetry representative of the streamed
    execution.
    """

    if chunk_size <= 0:
        return

    buffer: list[tuple[Any, tuple[Any, ...], float, float, float]] = []
    for node, data in nodes_data:
        theta = thetas.get(node, 0.0)
        vf = _stored_metric_scalar(data, ALIAS_VF)
        dnfr = _stored_metric_scalar(data, ALIAS_DNFR)
        neigh = tuple(neighbors[node])
        buffer.append((node, neigh, theta, vf, dnfr))
        if len(buffer) >= chunk_size:
            yield tuple(buffer)
            buffer.clear()

    if buffer:
        yield tuple(buffer)


def compute_Si(
    G: GraphLike,
    *,
    inplace: bool = True,
    n_jobs: int | None = None,
    chunk_size: int | None = None,
    profile: MutableMapping[str, Any] | None = None,
) -> dict[Any, float] | Any:
    """Compute the configured Sense Index from the current nodal observations.

    The three terms measure relative capacity, alignment with neighboring
    phases and the complement of relative pressure magnitude. The default
    weights and any graph overrides determine their relative contributions.
    Parameters
    ----------
    G : GraphLike
        Graph that exposes nodal capacity, structural pressure and phase
        attributes for each node.
    inplace : bool, default: True
        If ``True``, write the results into mutable node attributes.
    n_jobs : int or None, optional
        Maximum number of worker processes for the pure-Python fallback. Use
        ``None`` to auto-detect the configuration.
    chunk_size : int or None, optional
        Maximum number of nodes processed per batch when building the Si
        mapping. ``None`` derives a safe value from the node count, the
        available CPUs, and conservative memory heuristics. Non-positive values
        fall back to the automatic mode. Graphs may also provide a default via
        ``G.graph["SI_CHUNK_SIZE"]``.
    profile : MutableMapping[str, Any] or None, optional
        Mutable mapping that aggregates wall-clock durations for the internal
        stages of the computation. The mapping receives the keys
        ``"cache_rebuild"``, ``"neighbor_phase_mean_bulk"``,
        ``"normalize_clamp"`` and ``"inplace_write"`` accumulating seconds for
        each step, plus ``"path"`` describing whether the vectorised (NumPy)
        or fallback implementation executed the call. When the Python fallback
        streams chunk execution, ``"fallback_chunks"`` records how many payload
        batches completed. Reusing the mapping across invocations accumulates
        the timings and chunk counts.

    Returns
    -------
    dict[Any, float] | numpy.ndarray
        Mapping from node identifiers to their Si scores when ``inplace`` is
        ``False``. When ``inplace`` is ``True`` and the NumPy accelerated path
        is available the function updates the graph in place and returns the
        vector of Si values as a :class:`numpy.ndarray`. The pure-Python
        fallback always returns a mapping for compatibility.

    Raises
    ------
    ValueError
        Propagated if graph-level sensitivity settings include unsupported
        keys or invalid weights.

    Examples
    --------
    Build a minimal resonance graph with two nodes sharing a phase-locked
    edge. The structural weights bias the result towards phase coherence.

    >>> import networkx as nx
    >>> from tnfr.metrics.sense_index import compute_Si
    >>> G = nx.Graph()
    >>> G.add_edge("a", "b")
    >>> G.nodes["a"].update({"nu_f": 0.8, "delta_nfr": 0.2, "phase": 0.0})
    >>> G.nodes["b"].update({"nu_f": 0.6, "delta_nfr": 0.1, "phase": 0.1})
    >>> G.graph["SI_WEIGHTS"] = {"alpha": 0.3, "beta": 0.5, "gamma": 0.2}
    >>> {k: round(v, 3) for k, v in compute_Si(G, inplace=False).items()}
    {'a': 0.784, 'b': 0.809}
    """

    timings: dict[str, Any] | None = {} if profile is not None else None
    result = _observe_si(
        G, inplace=inplace, n_jobs=n_jobs, chunk_size=chunk_size, profile=timings
    )
    # A user-provided mapping may run arbitrary callbacks. Publish after the
    # observation so no support witness spans a callback boundary.
    if profile is not None and timings is not None:
        for key, value in timings.items():
            profile[key] = (
                value if key == "path" else float(profile.get(key, 0.0)) + value
            )
    return result


def observe_sense_index(G: GraphLike, nodes: Iterable[Any]) -> dict[Any, float]:
    """Return the Sense Index of selected nodes from the current state.

    Detached read of the quantity that :func:`compute_Si` stores. The
    configured weights, the two graph maxima and each node's dispersion from
    its neighbour phase mean are rebuilt from the stored capacity, pressure
    and phase. Nothing is written: no node attribute, no graph cache and no
    trigonometric cache, so a proposal that must leave its snapshot untouched
    can call it. The pressure is the stored one and is not refreshed.

    The values agree with ``compute_Si(G, inplace=False)`` up to the rounding
    of its vectorised arithmetic.
    """

    selected = tuple(dict.fromkeys(nodes))
    if not selected:
        return {}
    weights = merge_and_normalize_weights(G, "SI_WEIGHTS", ("alpha", "beta", "gamma"))
    vfmax = dnfrmax = 0.0
    for _node, data in G.nodes(data=True):
        vfmax = max(vfmax, abs(_stored_metric_scalar(data, ALIAS_VF)))
        dnfrmax = max(dnfrmax, abs(_stored_metric_scalar(data, ALIAS_DNFR)))

    def phase(node: Any) -> float:
        return get_theta_attr(
            G.nodes[node],
            0.0,
            strict=True,
            conv=lambda raw: finite_represented_real(raw, "phase")[0],
        )

    observed: dict[Any, float] = {}
    for node in selected:
        theta = phase(node)
        neighbors = tuple(G.neighbors(node))
        neighbor_phase = {neighbor: phase(neighbor) for neighbor in neighbors}
        mean = neighbor_phase_mean_list(
            neighbors,
            {neighbor: math.cos(value) for neighbor, value in neighbor_phase.items()},
            {neighbor: math.sin(value) for neighbor, value in neighbor_phase.items()},
            fallback=theta,
        )
        observed[node] = compute_Si_node(
            node,
            G.nodes[node],
            alpha=weights["alpha"],
            beta=weights["beta"],
            gamma=weights["gamma"],
            vfmax=vfmax,
            dnfrmax=dnfrmax,
            phase_dispersion=abs(angle_diff(theta, mean)) / math.pi,
            inplace=False,
        )
    return observed


def _observe_si(
    G: GraphLike,
    *,
    inplace: bool,
    n_jobs: int | None,
    chunk_size: int | None,
    profile: dict[str, Any] | None,
) -> dict[Any, float] | Any:
    if profile is not None:
        for key in (
            "cache_rebuild",
            "neighbor_phase_mean_bulk",
            "normalize_clamp",
            "inplace_write",
            "fallback_chunks",
        ):
            profile.setdefault(key, 0.0)

        def _profile_start() -> float:
            return perf_counter()

        def _profile_stop(key: str, start: float) -> None:
            profile[key] = float(profile.get(key, 0.0)) + (perf_counter() - start)

        def _profile_mark_path(path: str) -> None:
            profile["path"] = path

    else:

        def _profile_start() -> float:
            return 0.0

        def _profile_stop(key: str, start: float) -> None:
            return None

        def _profile_mark_path(path: str) -> None:
            return None

    alpha, beta, gamma = get_Si_weights(G)
    trig = _get_trig_cache(G)
    cos_th, sin_th, thetas = trig.cos, trig.sin, trig.theta

    pm_fn = partial(neighbor_phase_mean_list, cos_th=cos_th, sin_th=sin_th)

    if n_jobs is None:
        n_jobs = _coerce_jobs(G.graph.get("SI_N_JOBS"))
    else:
        n_jobs = _coerce_jobs(n_jobs)

    supports_vector = (
        np is not None
        and hasattr(np, "ndarray")
        and all(
            hasattr(np, attr)
            for attr in (
                "fromiter",
                "abs",
                "clip",
                "remainder",
                "zeros",
                "add",
                "bincount",
                "arctan2",
                "where",
                "divide",
                "errstate",
                "max",
            )
        )
    )

    chunk_pref = chunk_size if chunk_size is not None else G.graph.get("SI_CHUNK_SIZE")
    if not trig.order:
        return {}

    # The general graph read protocol also supports read-only node mappings.
    # Only the in-place branches below require writable attribute stores.
    writable_nodes = cast(Mapping[Any, MutableMapping[str, Any]], G.nodes)
    if supports_vector:
        _profile_mark_path("vectorized")
        cache_timer = _profile_start()
        # Both trig backends build arrays, dictionaries and edge indices in
        # this single node order, including after topology or phase changes.
        node_ids = trig.order
        count = len(node_ids)
        theta_arr = np.asarray(trig.theta_values, dtype=float)
        cos_arr = np.asarray(trig.cos_values, dtype=float)
        sin_arr = np.asarray(trig.sin_values, dtype=float)
        edge_src = trig.edge_src
        edge_dst = trig.edge_dst
        if edge_src is None or edge_dst is None or edge_src.shape != edge_dst.shape:

            def _build_edge_arrays() -> tuple[Any, Any]:
                sources: list[int] = []
                targets: list[int] = []
                for target_index, node in enumerate(node_ids):
                    for neighbor in G.neighbors(node):
                        sources.append(trig.index[neighbor])
                        targets.append(target_index)
                return np.asarray(sources, dtype=np.intp), np.asarray(
                    targets, dtype=np.intp
                )

            # This trig owner was already checked against ordered graph support.
            edge_src, edge_dst = _build_edge_arrays()
            trig.edge_src, trig.edge_dst = edge_src, edge_dst
        (
            neighbor_cos_sum,
            neighbor_sin_sum,
            neighbor_counts,
            mean_cos_buf,
            mean_sin_buf,
        ) = np.empty((5, count), dtype=float)

        phase_dispersion, raw_si, si_values = np.empty((3, count), dtype=float)
        # Scratch is private to this calculation. Fill it from live aliases
        # on every invocation so direct node writes are admitted exactly once.
        for index, node in enumerate(node_ids):
            data = G.nodes[node]
            raw_si[index] = abs(_stored_metric_scalar(data, ALIAS_VF))
            si_values[index] = abs(_stored_metric_scalar(data, ALIAS_DNFR))
        raw_vfmax = float(np.max(raw_si))
        raw_dnfrmax = float(np.max(si_values))
        G.graph["_vfmax"] = raw_vfmax
        G.graph["_dnfrmax"] = raw_dnfrmax
        _profile_stop("cache_rebuild", cache_timer)

        neighbor_timer = _profile_start()
        mean_theta, has_neighbors = neighbor_phase_mean_bulk(
            edge_src,
            edge_dst,
            cos_values=cos_arr,
            sin_values=sin_arr,
            theta_values=theta_arr,
            node_count=count,
            neighbor_cos_sum=neighbor_cos_sum,
            neighbor_sin_sum=neighbor_sin_sum,
            neighbor_counts=neighbor_counts,
            mean_cos=mean_cos_buf,
            mean_sin=mean_sin_buf,
        )
        _profile_stop("neighbor_phase_mean_bulk", neighbor_timer)
        norm_timer = _profile_start()
        # Both magnitudes are already bounded by their corresponding maxima.
        vf_nonzero = raw_si != 0.0
        np.divide(raw_si, raw_vfmax or 1.0, out=raw_si)
        if np.any(vf_nonzero & (raw_si == 0.0)):
            raise TNFRValueError("normalized capacity underflows binary64")
        dnfr_nonzero = si_values != 0.0
        np.divide(si_values, raw_dnfrmax or 1.0, out=si_values)
        if np.any(dnfr_nonzero & (si_values == 0.0)):
            raise TNFRValueError("normalized pressure underflows binary64")
        phase_dispersion.fill(0.0)
        neighbor_mask = np.asarray(has_neighbors, dtype=bool)
        neighbor_count = int(neighbor_mask.sum())
        use_chunked = False
        if neighbor_count:
            effective_chunk = resolve_chunk_size(
                chunk_pref,
                neighbor_count,
                approx_bytes_per_item=_SI_APPROX_BYTES_PER_NODE,
            )
            if effective_chunk <= 0 or effective_chunk >= neighbor_count:
                effective_chunk = neighbor_count
            else:
                use_chunked = True

        if neighbor_count and not use_chunked:
            angle_diff_array(
                theta_arr,
                mean_theta,
                np=np,
                out=phase_dispersion,
                where=neighbor_mask,
            )
            np.abs(phase_dispersion, out=phase_dispersion, where=neighbor_mask)
            np.divide(
                phase_dispersion,
                math.pi,
                out=phase_dispersion,
                where=neighbor_mask,
            )
        elif neighbor_count and use_chunked:
            neighbor_indices = np.nonzero(neighbor_mask)[0]
            chunk_theta, chunk_values = np.empty((2, effective_chunk), dtype=float)
            for start in range(0, neighbor_count, effective_chunk):
                end = min(start + effective_chunk, neighbor_count)
                slice_indices = neighbor_indices[start:end]
                chunk_len = end - start
                theta_view = chunk_theta[:chunk_len]
                values_view = chunk_values[:chunk_len]
                np.take(theta_arr, slice_indices, out=theta_view)
                np.take(mean_theta, slice_indices, out=values_view)
                angle_diff_array(theta_view, values_view, np=np, out=values_view)
                np.abs(values_view, out=values_view)
                np.divide(values_view, math.pi, out=values_view)
                phase_dispersion[slice_indices] = values_view
        np.multiply(raw_si, alpha, out=raw_si)
        np.subtract(1.0, phase_dispersion, out=phase_dispersion)
        np.multiply(phase_dispersion, beta, out=phase_dispersion)
        np.add(raw_si, phase_dispersion, out=raw_si)
        np.subtract(1.0, si_values, out=si_values)
        np.multiply(si_values, gamma, out=si_values)
        np.add(raw_si, si_values, out=raw_si)
        np.clip(raw_si, 0.0, 1.0, out=si_values)

        _profile_stop("normalize_clamp", norm_timer)

        if inplace:
            write_timer = _profile_start()
            for idx, node in enumerate(node_ids):
                set_attr(writable_nodes[node], ALIAS_SI, float(si_values[idx]))
            _profile_stop("inplace_write", write_timer)
            return np.copy(si_values)

        return {node: float(value) for node, value in zip(node_ids, si_values)}

    neighbors = ensure_neighbors_map(G)
    nodes_data = list(G.nodes(data=True))
    vfmax, dnfrmax = _get_vf_dnfr_max(G)

    out: dict[Any, float] = {}
    _profile_mark_path("fallback")
    if n_jobs is not None and n_jobs > 1:
        node_count = len(nodes_data)
        if node_count:
            effective_chunk = resolve_chunk_size(
                chunk_pref,
                node_count,
                approx_bytes_per_item=_SI_APPROX_BYTES_PER_NODE,
            )
            if effective_chunk <= 0:
                effective_chunk = node_count
            payload_chunks = _iter_python_payload_chunks(
                nodes_data,
                neighbors=neighbors,
                thetas=thetas,
                chunk_size=effective_chunk,
            )
            chunk_count = 0
            with ProcessPoolExecutor(max_workers=n_jobs) as executor:
                worker = partial(
                    _compute_si_python_chunk,
                    cos_th=cos_th,
                    sin_th=sin_th,
                    alpha=alpha,
                    beta=beta,
                    gamma=gamma,
                    vfmax=vfmax,
                    dnfrmax=dnfrmax,
                )
                payload_iter = iter(payload_chunks)
                futures: list[Any] = []
                for chunk in payload_iter:
                    futures.append(executor.submit(worker, chunk))
                    if len(futures) >= n_jobs:
                        future = futures.pop(0)
                        chunk_result = future.result()
                        chunk_count += 1
                        out.update(chunk_result)
                for future in futures:
                    chunk_result = future.result()
                    chunk_count += 1
                    out.update(chunk_result)
            if profile is not None:
                profile["fallback_chunks"] = float(
                    profile.get("fallback_chunks", 0.0)
                ) + float(chunk_count)
    else:
        for n, nd in nodes_data:
            theta = thetas.get(n, 0.0)
            neigh = neighbors[n]
            th_bar = pm_fn(neigh, fallback=theta)
            phase_dispersion = abs(angle_diff(theta, th_bar)) / math.pi
            norm_timer = _profile_start()
            out[n] = compute_Si_node(
                n,
                nd,
                alpha=alpha,
                beta=beta,
                gamma=gamma,
                vfmax=vfmax,
                dnfrmax=dnfrmax,
                phase_dispersion=phase_dispersion,
                inplace=False,
            )
            _profile_stop("normalize_clamp", norm_timer)

    if inplace:
        write_timer = _profile_start()
        for n, value in out.items():
            set_attr(writable_nodes[n], ALIAS_SI, value)
        _profile_stop("inplace_write", write_timer)
    return out
