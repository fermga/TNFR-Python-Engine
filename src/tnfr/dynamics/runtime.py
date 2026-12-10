"""Configured hybrid orchestration for TNFR dynamics.

Glyph selection executes registered operators when enabled. Nodal integration,
phase coordination, capacity adaptation and automatic REMESH also consume their
own supplied policies. Enabling glyphs does not derive those other rows from
operators or establish a complete canonical constitutive realization. Keep the
state, admission, history and decision schedule of this execution explicit.

This is the step of the general operator runtime of the earlier
formalization, a declared model. The reference law of the canon runs in
``tnfr.pulse`` and executes none of this orchestration (``theory/PULSE_FOUNDATIONS.md``, section 10).
"""

from __future__ import annotations

import inspect
import sys
from collections import deque
from collections.abc import Mapping, MutableMapping
from copy import deepcopy
from itertools import islice
from numbers import Integral
from typing import Any, cast

from .._exact_time import bounded_represented_real, finite_represented_real
from .._runtime_steps import prepare_runtime_step, runtime_step_scope
from .._spectral_expectation import (
    finite_spectral_real,
    resolve_compatibility_value,
    spectral_expectation_metadata,
    spectral_expectation_payload,
    validate_spectral_operator,
)
from ..alias import get_attr
from ..config.defaults_metric import METRIC_DEFAULTS
from ..config.operator_names import BIFURCATION_WINDOW
from ..constants import get_graph_param, get_param
from ..errors import TNFRValueError
from ..glyph_history import ensure_history
from ..metrics.coherence import _stability_observation_revision
from ..metrics.sense_index import compute_Si
from ..operators import apply_remesh_if_globally_stable
from ..telemetry import publish_graph_cache_metrics
from ..types import HistoryState, NodeId, TNFRGraph, require_finite_real_scalar_epi
from ..utils import CallbackEvent, callback_manager, normalize_optional_int
from ..validation import apply_canonical_clamps
from ..validation.window import validate_window
from . import adaptation, coordination, integrators, selectors
from .aliases import ALIAS_DNFR, ALIAS_EPI, ALIAS_SI, ALIAS_THETA, ALIAS_VF

try:  # pragma: no cover - optional NumPy dependency
    from ..mathematics.unified_numerical import np
except ImportError:  # pragma: no cover - optional dependency missing
    np = None  # type: ignore[assignment]

try:  # pragma: no cover - optional math extras
    from ..mathematics.dynamics import MathematicalDynamicsEngine
    from ..mathematics.projection import BasicStateProjector
    from ..mathematics.runtime import frequency_positive as runtime_frequency_positive
    from ..mathematics.runtime import (
        meets_spectral_expectation_threshold as runtime_spectral_threshold,
    )
    from ..mathematics.runtime import normalized as runtime_normalized
except Exception:  # pragma: no cover - fallback when extras not available
    MathematicalDynamicsEngine = None  # type: ignore[assignment]
    BasicStateProjector = None  # type: ignore[assignment]
    runtime_spectral_threshold = None  # type: ignore[assignment]
    runtime_frequency_positive = None  # type: ignore[assignment]
    runtime_normalized = None  # type: ignore[assignment]
from .dnfr import _invoke_dnfr_hook, default_compute_delta_nfr
from .remesh_history import append_remesh_epi_history_snapshot
from .sampling import update_node_sample as _update_node_sample

__all__ = (
    "ALIAS_VF",
    "ALIAS_DNFR",
    "ALIAS_EPI",
    "ALIAS_SI",
    "_normalize_job_overrides",
    "_resolve_jobs_override",
    "_refresh_delta_nfr",
    "_prepare_dnfr",
    "_record_mutation_flow_boundary",
    "_update_nodes",
    "_update_epi_hist",
    "_maybe_remesh",
    "_run_validators",
    "_run_before_callbacks",
    "_run_after_callbacks",
    "step",
    "run",
)


_MUTATION_TIME_HISTORY_KEY = "epi_time_history"
_MUTATION_TIME_HISTORY_MAXLEN = max(2, BIFURCATION_WINDOW + 1)


def _finite_mutation_sample_scalar(value: Any, field: str) -> float:
    """Return one finite non-Boolean runtime sample scalar."""

    try:
        return finite_represented_real(value, field)[0]
    except (TypeError, ValueError) as exc:
        raise TNFRValueError(
            str(exc),
            context={"field": field, "value": repr(value)},
        ) from exc


def _validated_mutation_time_history(
    raw: Any, *, node: NodeId
) -> list[tuple[float, float]]:
    """Materialize one existing physical history without accepting ambiguity."""

    if raw is None:
        return []
    if isinstance(raw, list):
        entries = tuple(list.__iter__(raw))
    elif isinstance(raw, tuple):
        entries = tuple(tuple.__iter__(raw))
    elif isinstance(raw, deque):
        entries = tuple(deque.__iter__(raw))
    else:
        raise TNFRValueError(
            "epi_time_history must be an indexed sequence of (time, EPI) pairs.",
            context={"node": node, "history_type": type(raw).__name__},
        )

    samples: list[tuple[float, float]] = []
    for index, entry in enumerate(entries):
        if isinstance(entry, list):
            pair = tuple(list.__iter__(entry))
        elif isinstance(entry, tuple):
            pair = tuple(tuple.__iter__(entry))
        elif isinstance(entry, deque):
            pair = tuple(deque.__iter__(entry))
        else:
            pair = ()
        if len(pair) != 2:
            raise TNFRValueError(
                "epi_time_history entries must be (time, EPI) pairs.",
                context={"node": node, "sample_index": index},
            )
        sample_time = _finite_mutation_sample_scalar(
            pair[0], f"epi_time_history[{index}].time"
        )
        sample_epi = _finite_mutation_sample_scalar(
            pair[1], f"epi_time_history[{index}].EPI"
        )
        if samples and sample_time <= samples[-1][0]:
            raise TNFRValueError(
                "epi_time_history timestamps must increase strictly.",
                context={
                    "node": node,
                    "sample_index": index,
                    "previous_time": samples[-1][0],
                    "current_time": sample_time,
                },
            )
        samples.append((sample_time, sample_epi))
    return samples[-_MUTATION_TIME_HISTORY_MAXLEN:]


def _record_mutation_flow_boundary(G: TNFRGraph) -> None:
    """Record a physical EPI boundary atomically across all runtime nodes.

    A changed EPI at the same timestamp is an instantaneous hybrid jump. Its
    history is restarted at that right-hand endpoint so the next secant
    measures only continuous nodal flow and cannot absorb the jump into
    ``dEPI/dt``. A custom integrator that changes EPI without advancing
    ``G.graph['_t']`` therefore creates no fabricated physical rate.
    Samples require the signed scalar EPI chart; a rich BEPI magnitude cannot
    replace its state or supply evidence for scalar Mutation admission.
    """

    # The event executor calls this function inside a graph transaction.  Use
    # the same raw NetworkX layout primitives here so a mapping/list subclass
    # cannot run user code merely because the recorder reads existing state.
    from ..operators.network_stage import (
        _networkx_runtime_layout,
        _runtime_mapping_items,
        _set_runtime_mapping_item,
    )

    layout = _networkx_runtime_layout(G)
    graph_items = _runtime_mapping_items(layout.graph_mapping)
    raw_time = next(
        (value for key, value in graph_items if type(key) is str and key == "_t"),
        0.0,
    )
    sample_time = _finite_mutation_sample_scalar(
        raw_time,
        "graph runtime time",
    )
    proposals: list[tuple[MutableMapping[Any, Any], deque[tuple[float, float]]]] = []
    for node, node_data in layout.node_data:
        node_id = cast(NodeId, node)
        node_items = _runtime_mapping_items(node_data)
        raw_epi = next(
            (
                value
                for alias in ALIAS_EPI
                for key, value in node_items
                if type(key) is str and key == alias
            ),
            0.0,
        )
        epi = require_finite_real_scalar_epi(
            raw_epi,
            f"node {node!r} EPI",
        )
        raw_history = next(
            (
                value
                for key, value in node_items
                if type(key) is str and key == _MUTATION_TIME_HISTORY_KEY
            ),
            None,
        )
        samples = _validated_mutation_time_history(
            raw_history,
            node=node_id,
        )
        if samples:
            previous_time, previous_epi = samples[-1]
            if sample_time < previous_time:
                raise TNFRValueError(
                    "Runtime time precedes the latest EPI sample.",
                    context={
                        "node": node,
                        "runtime_time": sample_time,
                        "history_time": previous_time,
                    },
                )
            if sample_time == previous_time:
                if epi != previous_epi:
                    samples = [(sample_time, epi)]
            else:
                samples.append((sample_time, epi))
        else:
            samples.append((sample_time, epi))
        proposals.append(
            (
                node_data,
                deque(
                    samples[-_MUTATION_TIME_HISTORY_MAXLEN:],
                    maxlen=_MUTATION_TIME_HISTORY_MAXLEN,
                ),
            )
        )

    for node_data, history in proposals:
        _set_runtime_mapping_item(
            node_data,
            _MUTATION_TIME_HISTORY_KEY,
            history,
        )


def _normalize_job_overrides(
    job_overrides: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Canonicalise job override keys for ΔNFR, νf and phase orchestration.

    Parameters
    ----------
    job_overrides : Mapping[str, Any] | None
        User-provided mapping whose keys may use legacy ``*_N_JOBS`` forms or
        mixed casing. The values tune the parallel workloads that update ΔNFR,
        νf adaptation and global phase coordination.

    Returns
    -------
    dict[str, Any]
        A dictionary where keys are upper-cased without the ``_N_JOBS`` suffix,
        ready for downstream lookup in the runtime schedulers.

    Notes
    -----
    ``None`` keys are silently skipped to preserve resiliency when
    orchestrating ΔNFR workers.

    Examples
    --------
    >>> _normalize_job_overrides({"dnfr_n_jobs": 2, "vf_adapt": 4})
    {'DNFR': 2, 'VF_ADAPT': 4}
    >>> _normalize_job_overrides(None)
    {}
    """
    if not job_overrides:
        return {}

    normalized: dict[str, Any] = {}
    for key, value in job_overrides.items():
        if key is None:
            continue
        key_str = str(key).upper()
        if key_str.endswith("_N_JOBS"):
            key_str = key_str[: -len("_N_JOBS")]
        normalized[key_str] = value
    return normalized


def _resolve_jobs_override(
    overrides: Mapping[str, Any],
    key: str,
    graph_value: Any,
    *,
    allow_non_positive: bool,
) -> int | None:
    """Resolve job overrides prioritising user hints over graph defaults.

    Parameters
    ----------
    overrides : Mapping[str, Any]
        Normalised overrides produced by :func:`_normalize_job_overrides` that
        steer the ΔNFR computation, νf adaptation or phase coupling workers.
    key : str
        Logical subsystem key such as ``"DNFR"`` or ``"VF_ADAPT"``.
    graph_value : Any
        Baseline job count stored in the graph configuration.
    allow_non_positive : bool
        Propagated policy describing whether zero or negative values are valid
        for the subsystem.

    Returns
    -------
    int | None
        Final job count that each scheduler will use, or ``None`` when no
        explicit override or valid fallback exists.

    Notes
    -----
    Preference resolution is pure and returns ``None`` instead of raising when
    overrides cannot be coerced into valid integers.

    Examples
    --------
    >>> overrides = _normalize_job_overrides({"phase": 0})
    >>> _resolve_jobs_override(overrides, "phase", 2, allow_non_positive=True)
    0
    >>> _resolve_jobs_override({}, "vf_adapt", 4, allow_non_positive=False)
    4
    """
    norm_key = key.upper()
    if overrides and norm_key in overrides:
        return normalize_optional_int(
            overrides.get(norm_key),
            allow_non_positive=allow_non_positive,
            strict=False,
            sentinels=None,
        )

    return normalize_optional_int(
        graph_value,
        allow_non_positive=allow_non_positive,
        strict=False,
        sentinels=None,
    )


_INTEGRATOR_CACHE_KEY = "_integrator_cache"


def _call_integrator_factory(factory: Any, G: TNFRGraph) -> Any:
    """Invoke an integrator factory respecting optional graph injection."""

    try:
        signature = inspect.signature(factory)
    except (TypeError, ValueError):
        return factory()

    params = list(signature.parameters.values())
    required = [
        p
        for p in params
        if p.default is inspect._empty
        and p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    ]

    if any(p.kind is inspect.Parameter.KEYWORD_ONLY for p in required):
        raise TypeError(
            "Integrator factory cannot require keyword-only arguments",
        )

    positional_required = [
        p
        for p in required
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    if len(positional_required) > 1:
        raise TypeError(
            "Integrator factory must accept at most one positional argument",
        )

    if positional_required:
        return factory(G)

    positional = [
        p
        for p in params
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    if len(positional) == 1:
        return factory(G)
    elif len(positional) > 1:
        raise TypeError(
            "Integrator factory must accept at most one positional argument",
        )

    # Check for any remaining required positional or keyword-only arguments
    remaining_required = [
        p
        for p in params
        if p.default is inspect._empty
        and p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    ]
    if remaining_required:
        raise TypeError(
            f"Integrator factory requires arguments: {', '.join(p.name for p in remaining_required)}"
        )
    return factory()


def _resolve_integrator_instance(G: TNFRGraph) -> integrators.AbstractIntegrator:
    """Return an integrator instance configured on ``G`` or a default."""

    cache_entry = G.graph.get(_INTEGRATOR_CACHE_KEY)
    candidate = G.graph.get("integrator")
    if (
        isinstance(cache_entry, tuple)
        and len(cache_entry) == 2
        and cache_entry[0] is candidate
        and isinstance(cache_entry[1], integrators.AbstractIntegrator)
    ):
        return cache_entry[1]

    if isinstance(candidate, integrators.AbstractIntegrator):
        instance = candidate
    elif inspect.isclass(candidate) and issubclass(
        candidate, integrators.AbstractIntegrator
    ):
        instance = candidate()
    elif callable(candidate):
        instance = cast(
            integrators.AbstractIntegrator,
            _call_integrator_factory(candidate, G),
        )
    elif candidate is None:
        instance = integrators.DefaultIntegrator()
    else:
        raise TypeError(
            "Graph integrator must be an AbstractIntegrator, subclass or callable",
        )

    if not isinstance(instance, integrators.AbstractIntegrator):
        raise TypeError(
            "Configured integrator must implement AbstractIntegrator.integrate",
        )

    G.graph[_INTEGRATOR_CACHE_KEY] = (candidate, instance)
    return instance


def _preflight_runtime_parameters(
    G: TNFRGraph,
    *,
    dt: float | None,
    job_overrides: Mapping[str, Any],
) -> None:
    """Reject invalid supplied built-in policies before beginning a step.

    The component owners validate again when consumed: callbacks can change
    configuration in between. This is not full-step rollback and does not
    instantiate or constrain an arbitrary custom integrator or its factory.
    """
    vf_jobs = _resolve_jobs_override(
        job_overrides,
        "VF_ADAPT",
        G.graph.get("VF_ADAPT_N_JOBS"),
        allow_non_positive=False,
    )
    adaptation._validated_parameters(G, vf_jobs)
    coordination._read_adaptive_params(G.graph)
    candidate = G.graph.get("integrator")
    if (
        candidate is None
        or candidate is integrators.DefaultIntegrator
        or type(candidate) is integrators.DefaultIntegrator
    ):
        integrators.prepare_integration_params(G, dt=dt)


def _run_before_callbacks(
    G: TNFRGraph,
    *,
    step_idx: int,
    dt: float | None,
    use_Si: bool,
    apply_glyphs: bool,
) -> None:
    """Notify ``BEFORE_STEP`` observers with execution context."""

    callback_manager.invoke_callbacks(
        G,
        CallbackEvent.BEFORE_STEP.value,
        {
            "step": step_idx,
            "dt": dt,
            "use_Si": use_Si,
            "apply_glyphs": apply_glyphs,
        },
    )


def _prepare_dnfr(
    G: TNFRGraph,
    *,
    use_Si: bool,
    job_overrides: Mapping[str, Any] | None = None,
) -> None:
    """Recompute ΔNFR (and optionally Si) ahead of an integration step."""

    overrides = job_overrides or {}
    n_jobs = _resolve_jobs_override(
        overrides,
        "DNFR",
        G.graph.get("DNFR_N_JOBS"),
        allow_non_positive=False,
    )
    _refresh_delta_nfr(G, n_jobs=n_jobs)

    if use_Si:
        si_jobs = _resolve_jobs_override(
            overrides,
            "SI",
            G.graph.get("SI_N_JOBS"),
            allow_non_positive=False,
        )
        dynamics_module = sys.modules.get("tnfr.dynamics")
        compute_si_fn = (
            getattr(dynamics_module, "compute_Si", None)
            if dynamics_module is not None
            else None
        )
        if compute_si_fn is None:
            compute_si_fn = compute_Si
        compute_si_fn(G, inplace=True, n_jobs=si_jobs)


def _refresh_delta_nfr(
    G: TNFRGraph,
    *,
    n_jobs: int | None,
) -> Any:
    """Refresh stored pressure through the effective graph callback.

    Signature-aware dispatch keeps legacy callbacks that accept only the graph
    usable without retrying a callback that raised ``TypeError`` internally.
    When a callable has no inspectable signature, a narrowly identified
    argument-binding error retains the historical no-``n_jobs`` fallback.
    The effective callback is returned so runtime evidence can identify it.
    """

    compute_dnfr_cb = G.graph.get(
        "compute_delta_nfr",
        default_compute_delta_nfr,
    )

    _invoke_dnfr_hook(compute_dnfr_cb, G, n_jobs=n_jobs)
    G.graph.pop("_sel_norms", None)
    return compute_dnfr_cb


def _update_nodes(
    G: TNFRGraph,
    *,
    dt: float | None,
    use_Si: bool,
    apply_glyphs: bool,
    step_idx: int,
    hist: HistoryState,
    job_overrides: Mapping[str, Any] | None = None,
) -> float:
    """Advance nodal state and return the duration supplied to its integrator."""

    # The left boundary makes the previous completed flow interval available
    # to native ZHIR selection. Any same-time EPI jump below restarts that
    # node's history before integration.
    _record_mutation_flow_boundary(G)
    _update_node_sample(G, step=step_idx)
    overrides = job_overrides or {}
    _prepare_dnfr(G, use_Si=use_Si, job_overrides=overrides)
    if apply_glyphs:
        selector = selectors._apply_selector(G)
        selectors._apply_glyphs(G, selector, hist)
        _record_mutation_flow_boundary(G)
    _dt = integrators._finite_output(get_param(G, "DT") if dt is None else dt, "dt")
    method = get_graph_param(G, "INTEGRATOR_METHOD", str)
    n_jobs = _resolve_jobs_override(
        overrides,
        "INTEGRATOR",
        G.graph.get("INTEGRATOR_N_JOBS"),
        allow_non_positive=True,
    )
    integrator = _resolve_integrator_instance(G)
    integrator.integrate(
        G,
        dt=_dt,
        t=None,
        method=cast(str | None, method),
        n_jobs=n_jobs,
    )
    for n, nd in G.nodes(data=True):
        apply_canonical_clamps(cast(MutableMapping[str, Any], nd), G, cast(NodeId, n))
    phase_jobs = _resolve_jobs_override(
        overrides,
        "PHASE",
        G.graph.get("PHASE_N_JOBS"),
        allow_non_positive=True,
    )
    coordination.coordinate_global_local_phase(G, None, None, n_jobs=phase_jobs)
    vf_jobs = _resolve_jobs_override(
        overrides,
        "VF_ADAPT",
        G.graph.get("VF_ADAPT_N_JOBS"),
        allow_non_positive=False,
    )
    adaptation.adapt_vf_after_structural_stability(G, n_jobs=vf_jobs)
    # Default integrators advance ``_t``. If a custom integrator does not,
    # same-time EPI changes reset the history and cannot masquerade as flow.
    _record_mutation_flow_boundary(G)
    return _dt


def _update_epi_hist(G: TNFRGraph) -> None:
    """Maintain the rolling EPI history used by remeshing heuristics."""

    append_remesh_epi_history_snapshot(G)


def _maybe_remesh(G: TNFRGraph) -> None:
    """Trigger remeshing when stability thresholds are satisfied."""

    apply_remesh_if_globally_stable(G)


def _run_validators(G: TNFRGraph) -> None:
    """Execute registered validators ensuring canonical invariants hold."""

    from ..validation import run_validators

    run_validators(G)


def _run_after_callbacks(G, *, step_idx: int) -> None:
    """Notify ``AFTER_STEP`` observers with the latest structural metrics."""

    h = ensure_history(G)
    ctx = {"step": step_idx}
    metric_pairs = [
        ("C", "C_steps"),
        ("stable_frac", "stable_frac"),
        ("phase_sync", "phase_sync"),
        ("glyph_disr", "glyph_load_disr"),
        ("Si_mean", "Si_mean"),
    ]
    for dst, src in metric_pairs:
        values = h.get(src)
        # An explicit unavailable sample is reported as an absent key, like an
        # empty series; it is never passed on as a number.
        if values and values[-1] is not None:
            ctx[dst] = values[-1]
    callback_manager.invoke_callbacks(G, CallbackEvent.AFTER_STEP.value, ctx)

    telemetry = G.graph.get("telemetry")
    if isinstance(telemetry, MutableMapping):
        history = telemetry.get("nu_f")
        history_key = "nu_f_history"
        if isinstance(history, list) and history_key not in telemetry:
            telemetry[history_key] = history
        payload = telemetry.get("nu_f_snapshot")
        if isinstance(payload, Mapping):
            bridge_raw = telemetry.get("nu_f_bridge")
            try:
                bridge = float(bridge_raw) if bridge_raw is not None else None
            except (TypeError, ValueError):
                bridge = None
            nu_f_summary = {
                "total_reorganisations": payload.get("total_reorganisations"),
                "total_duration": payload.get("total_duration"),
                "rate_hz_str": payload.get("rate_hz_str"),
                "rate_hz": payload.get("rate_hz"),
                "variance_hz_str": payload.get("variance_hz_str"),
                "variance_hz": payload.get("variance_hz"),
                "confidence_level": payload.get("confidence_level"),
                "ci_hz_str": {
                    "lower": payload.get("ci_lower_hz_str"),
                    "upper": payload.get("ci_upper_hz_str"),
                },
                "ci_hz": {
                    "lower": payload.get("ci_lower_hz"),
                    "upper": payload.get("ci_upper_hz"),
                },
                "bridge": bridge,
            }
            telemetry["nu_f"] = nu_f_summary
            math_summary = telemetry.get("math_engine")
            if isinstance(math_summary, MutableMapping):
                math_summary["nu_f"] = dict(nu_f_summary)


def _get_math_engine_config(G: TNFRGraph) -> MutableMapping[str, Any] | None:
    """Return the mutable math-engine configuration stored on ``G``."""

    cfg_raw = G.graph.get("MATH_ENGINE")
    if not isinstance(cfg_raw, Mapping) or not cfg_raw.get("enabled", False):
        return None
    if isinstance(cfg_raw, MutableMapping):
        return cfg_raw
    cfg_mutable: MutableMapping[str, Any] = dict(cfg_raw)
    G.graph["MATH_ENGINE"] = cfg_mutable
    return cfg_mutable


def _initialise_math_state(
    G: TNFRGraph,
    cfg: MutableMapping[str, Any],
    *,
    hilbert_space: Any,
    projector: BasicStateProjector,
) -> np.ndarray | None:
    """Project graph nodes into the Hilbert space to seed the math engine."""

    dimension = getattr(hilbert_space, "dimension", None)
    if dimension is None:
        raise AttributeError("Hilbert space configuration is missing 'dimension'.")

    vectors: list[np.ndarray] = []
    for _, nd in G.nodes(data=True):
        # The projector admits primitive types and the signed form chart.
        # Preconversion or silently omitting a failed node would replace the
        # supplied state/support with a different auxiliary preparation.
        epi = get_attr(nd, ALIAS_EPI, 0.0, strict=True, conv=lambda raw: raw)
        nu_f = get_attr(nd, ALIAS_VF, 0.0, strict=True, conv=lambda raw: raw)
        theta_val = get_attr(nd, ALIAS_THETA, 0.0, strict=True, conv=lambda raw: raw)
        vector = projector(epi=epi, nu_f=nu_f, theta=theta_val, dim=int(dimension))
        vectors.append(np.asarray(vector, dtype=np.complex128))

    if not vectors:
        return None

    stacked = np.vstack(vectors)
    averaged = np.mean(stacked, axis=0)
    atol = float(getattr(projector, "atol", 1e-9))
    norm = float(getattr(hilbert_space, "norm")(averaged))
    if np.isclose(norm, 0.0, atol=atol):
        averaged = vectors[0]
        norm = float(getattr(hilbert_space, "norm")(averaged))
    if np.isclose(norm, 0.0, atol=atol):
        return None
    normalised = averaged / norm
    cfg.setdefault("_state_origin", "projected")
    return normalised


def _advance_math_engine(
    G: TNFRGraph,
    *,
    dt: float,
    step_idx: int,
    hist: HistoryState,
) -> None:
    """Advance the optional math engine and record spectral telemetry."""

    cfg = _get_math_engine_config(G)
    if cfg is None:
        return

    if (
        np is None
        or MathematicalDynamicsEngine is None
        or runtime_normalized is None
        or runtime_spectral_threshold is None
    ):
        raise RuntimeError(
            "Mathematical dynamics require NumPy and tnfr.mathematics "
            "extras to be installed."
        )

    from ..mathematics._complex_arrays import (
        backend_complex_array,
        nonnegative_tolerance,
    )

    # Validation consumes the supplied tolerance, not a float coercion that
    # could turn booleans/text into a permissive certification threshold.
    atol = nonnegative_tolerance(
        cfg.get("atol", getattr(cfg.get("dynamics_engine"), "atol", 1e-9))
    )

    hilbert_space = cfg.get("hilbert_space")
    spectral_operator = resolve_compatibility_value(
        cfg.get("spectral_operator"),
        cfg.get("coherence_operator"),
        canonical_name="MATH_ENGINE['spectral_operator']",
        legacy_name="MATH_ENGINE['coherence_operator']",
    )
    threshold_raw = resolve_compatibility_value(
        cfg.get("spectral_expectation_threshold"),
        cfg.get("coherence_threshold"),
        canonical_name="MATH_ENGINE['spectral_expectation_threshold']",
        legacy_name="MATH_ENGINE['coherence_threshold']",
    )
    if hilbert_space is None or spectral_operator is None or threshold_raw is None:
        raise ValueError(
            "MATH_ENGINE requires 'hilbert_space', 'spectral_operator' and "
            "'spectral_expectation_threshold' entries."
        )
    spectral_operator = validate_spectral_operator(
        spectral_operator,
        dimension=getattr(hilbert_space, "dimension", None),
        label="MATH_ENGINE spectral_operator",
    )
    spectral_threshold = finite_spectral_real(
        threshold_raw,
        label="MATH_ENGINE spectral expectation threshold",
    )
    # Materialize canonical keys and keep historical aliases synchronized.
    cfg["spectral_operator"] = spectral_operator
    cfg["spectral_expectation_threshold"] = spectral_threshold
    cfg["coherence_operator"] = spectral_operator
    cfg["coherence_threshold"] = spectral_threshold
    metadata_provenance = cfg.get(
        "provenance", "tnfr.dynamics.runtime._advance_math_engine"
    )
    cfg.update(spectral_expectation_metadata(provenance=metadata_provenance))

    if BasicStateProjector is None:  # pragma: no cover - guarded by import above
        raise RuntimeError(
            "Mathematical dynamics require the BasicStateProjector helper."
        )

    projector = cfg.get("state_projector")
    if not isinstance(projector, BasicStateProjector):
        projector = BasicStateProjector()
        cfg["state_projector"] = projector

    engine = cfg.get("dynamics_engine")
    if not isinstance(engine, MathematicalDynamicsEngine):
        generator = cfg.get("generator_matrix")
        if generator is None:
            raise ValueError(
                "MATH_ENGINE requires either a 'dynamics_engine' instance or a "
                "'generator_matrix'."
            )
        engine = MathematicalDynamicsEngine(generator, hilbert_space=hilbert_space)
        cfg["dynamics_engine"] = engine

    state_vector = cfg.get("_state_vector")
    if state_vector is None:
        state_vector = _initialise_math_state(
            G,
            cfg,
            hilbert_space=hilbert_space,
            projector=projector,
        )
        if state_vector is None:
            return
    else:
        state_vector = backend_complex_array(
            state_vector, backend=engine.backend, label="MATH_ENGINE state vector"
        )
        dimension = getattr(hilbert_space, "dimension", state_vector.shape[0])
        if state_vector.shape != (int(dimension),):
            state_vector = _initialise_math_state(
                G,
                cfg,
                hilbert_space=hilbert_space,
                projector=projector,
            )
            if state_vector is None:
                return

    advanced = engine.step(state_vector, dt=float(dt), normalize=True)
    cfg["_state_vector"] = advanced
    # Observation adapters may use a different backend than the engine. Export
    # explicitly; NumPy cannot implicitly coerce a retained CUDA tensor.
    observed_state = engine.backend.to_numpy(advanced)

    label = f"step[{step_idx}]"

    normalized_passed, norm_value = runtime_normalized(
        observed_state,
        hilbert_space,
        atol=atol,
        label=label,
    )
    expectation_passed, expectation_value = runtime_spectral_threshold(
        observed_state,
        spectral_operator,
        spectral_threshold,
        normalise=False,
        atol=atol,
        label=label,
    )

    frequency_operator = cfg.get("frequency_operator")
    frequency_summary: dict[str, Any] | None = None
    if frequency_operator is not None:
        if runtime_frequency_positive is None:  # pragma: no cover - guarded above
            raise RuntimeError(
                "Frequency positivity checks require tnfr.mathematics extras."
            )
        freq_raw = runtime_frequency_positive(
            observed_state,
            frequency_operator,
            normalise=False,
            enforce=True,
            atol=atol,
            label=label,
        )
        frequency_summary = {
            "passed": bool(freq_raw.get("passed", False)),
            "value": float(freq_raw.get("value", 0.0)),
            "projection_passed": bool(freq_raw.get("projection_passed", False)),
            "spectrum_psd": bool(freq_raw.get("spectrum_psd", False)),
            "enforced": bool(freq_raw.get("enforce", True)),
        }
        if "spectrum_min" in freq_raw:
            frequency_summary["spectrum_min"] = float(freq_raw.get("spectrum_min", 0.0))

    expectation = spectral_expectation_payload(
        value=expectation_value,
        threshold=spectral_threshold,
        passed=expectation_passed,
        provenance="tnfr.dynamics.runtime._advance_math_engine",
        operator=spectral_operator,
    )
    summary = {
        "step": step_idx,
        "normalized": bool(normalized_passed),
        "norm": float(norm_value),
        "spectral_operator_expectation": expectation,
        # Historical result key retained as the same explicitly scoped payload.
        "coherence": expectation,
        "frequency": frequency_summary,
    }

    hist.setdefault("math_engine_summary", []).append(summary)
    hist.setdefault("math_engine_norm", []).append(summary["norm"])
    hist.setdefault("math_engine_normalized", []).append(summary["normalized"])
    hist.setdefault("math_engine_spectral_operator_expectation", []).append(
        expectation["value"]
    )
    hist.setdefault("math_engine_spectral_expectation_passed", []).append(
        expectation["passed"]
    )
    # Historical streams mirror the auxiliary spectral values only.
    hist.setdefault("math_engine_coherence", []).append(expectation["value"])
    hist.setdefault("math_engine_coherence_passed", []).append(expectation["passed"])

    if frequency_summary is None:
        hist.setdefault("math_engine_frequency", []).append(None)
        hist.setdefault("math_engine_frequency_passed", []).append(None)
        hist.setdefault("math_engine_frequency_projection_passed", []).append(None)
    else:
        hist.setdefault("math_engine_frequency", []).append(frequency_summary["value"])
        hist.setdefault("math_engine_frequency_passed", []).append(
            frequency_summary["passed"]
        )
        hist.setdefault("math_engine_frequency_projection_passed", []).append(
            frequency_summary["projection_passed"]
        )

    cfg["last_summary"] = summary
    telemetry = G.graph.setdefault("telemetry", {})
    telemetry["math_engine"] = deepcopy(summary)


def step(
    G: TNFRGraph,
    *,
    dt: float | None = None,
    use_Si: bool = True,
    apply_glyphs: bool = True,
    n_jobs: Mapping[str, Any] | None = None,
) -> None:
    """Advance the runtime one ΔNFR step updating νf, phase and glyphs.

    Parameters
    ----------
    G : TNFRGraph
        Graph whose nodes store EPI, νf and phase metadata. The graph must
        expose a ΔNFR hook under ``G.graph['compute_delta_nfr']`` and optional
        selector or callback registrations.
    dt : float | None, optional
        Time increment injected into the integrator. ``None`` falls back to the
        ``DT`` attribute stored in ``G.graph`` which keeps ΔNFR integration
        aligned with the nodal equation.
    use_Si : bool, default True
        Recompute the Sense Index before the configured selector and capacity
        policy consume it. This refresh does not add a nodal pressure channel.
        ``False`` skips recomputation; consumers can still read stored Si, so
        this flag does not disable diagnostic-dependent control. If no Si is
        stored, the capacity gate abstains and resets its stability count.
    apply_glyphs : bool, default True
        Enables canonical glyph selection so that phase and coherence glyphs
        continue to modulate ΔNFR.
    n_jobs : Mapping[str, Any] | None, optional
        Optional overrides that tune the parallel workers used for ΔNFR, phase
        coordination and νf adaptation. The mapping is processed by
        :func:`_normalize_job_overrides`.

    Returns
    -------
    None
        Mutates ``G`` in place by recomputing ΔNFR, νf and phase metrics.

    Notes
    -----
    Registered callbacks execute within :func:`step` and any exceptions they
    raise propagate according to the callback manager configuration.

    Pressure and optional Si are refreshed before glyph selection. Integration
    consumes the post-glyph stored pressure; subsequent phase coordination and
    capacity adaptation do not refresh pressure or Si. The adaptation gate
    therefore reads retained inputs, not diagnostics of the terminal state.
    Native phase coordination acts once per invocation, independently of ``dt``.

    Supplied built-in selector, phase and capacity policies are validated before
    history creation, callbacks or nodal writes. The default integrator's clock
    and method are also prevalidated. Consumption-time checks retain the raw
    timestep until represented-real admission, including changes made by
    callbacks or pressure hooks; this does not promise full-step rollback or
    impose the default integration scheme on custom integrators.

    When glyphs are enabled, shared batch grammar/history and lag admission
    also runs before callbacks and is repeated after pressure refresh. One
    selector batch occurs at this invocation's left boundary; integrator
    substeps do not add decisions, and a zero duration can still execute events.

    The zero-based callback/sampling ordinal is owned by the runtime, not by
    metric history or physical time. The first tracked invocation starts a new
    epoch at zero. Admission failure reserves nothing; once admitted, even a
    later failed invocation consumes its ordinal because partial state changes
    can remain. Both callback boundaries see the same active ordinal. Recursive
    execution on this graph is rejected; this counter does not imply rollback.

    Examples
    --------
    Register a hook that records phase synchrony while using the parametric
    selector to choose glyphs before advancing one runtime step.

    >>> from tnfr.utils import CallbackEvent, callback_manager
    >>> from tnfr.dynamics import selectors
    >>> from tnfr.dynamics.runtime import ALIAS_VF, get_attr
    >>> from tnfr.structural import create_nfr
    >>> G, node = create_nfr("seed", epi=0.2, vf=1.5)
    >>> callback_manager.register_callback(
    ...     G,
    ...     CallbackEvent.AFTER_STEP,
    ...     lambda graph, ctx: graph.graph.setdefault("phase_log", []).append(ctx.get("phase_sync")),
    ... )
    >>> G.graph["glyph_selector"] = selectors.ParametricGlyphSelector()
    >>> step(G, dt=0.05, n_jobs={"dnfr_n_jobs": 1})
    >>> get_attr(G.nodes[node], ALIAS_VF, None) is not None
    True
    """
    job_overrides = _normalize_job_overrides(n_jobs)
    step_idx = prepare_runtime_step(G.graph)
    _preflight_runtime_parameters(G, dt=dt, job_overrides=job_overrides)
    if apply_glyphs:
        history = G.graph.get("history")
        selectors._preflight_glyph_batch(G, {} if history is None else history)
    hist = ensure_history(G)
    with runtime_step_scope(G.graph, step_idx):
        _run_before_callbacks(
            G, step_idx=step_idx, dt=dt, use_Si=use_Si, apply_glyphs=apply_glyphs
        )
        resolved_dt = _update_nodes(
            G,
            dt=dt,
            use_Si=use_Si,
            apply_glyphs=apply_glyphs,
            step_idx=step_idx,
            hist=hist,
            job_overrides=job_overrides,
        )
        _advance_math_engine(
            G,
            dt=resolved_dt,
            step_idx=step_idx,
            hist=hist,
        )
        _update_epi_hist(G)
        _maybe_remesh(G)
        _run_validators(G)
        _run_after_callbacks(G, step_idx=step_idx)
        publish_graph_cache_metrics(G)


def _resolve_early_stop(G: TNFRGraph) -> tuple[int, float] | None:
    """Validate the configured stopping policy before any runtime progress."""
    config = get_param(G, "STOP_EARLY")
    if config is None:
        return None
    if not isinstance(config, Mapping):
        raise TypeError("STOP_EARLY must be a mapping or None")
    defaults = METRIC_DEFAULTS["STOP_EARLY"]
    enabled = config.get("enabled", defaults["enabled"])
    boolean_types = (bool,) if np is None else (bool, np.bool_)
    if not isinstance(enabled, boolean_types):
        raise TypeError("STOP_EARLY.enabled must be Boolean")
    if not enabled:
        return None
    window = validate_window(config.get("window", defaults["window"]), positive=True)
    fraction, _ = bounded_represented_real(
        config.get("fraction", defaults["fraction"]),
        "STOP_EARLY.fraction",
        minimum=0.0,
        maximum=1.0,
    )
    return window, fraction


def _stability_series(G: TNFRGraph) -> list | tuple | deque:
    """Read retained samples without creating or normalizing other history."""
    history = G.graph.get("history")
    series = (
        dict.get(history, "stable_frac")
        if isinstance(history, dict)
        else history.get("stable_frac") if isinstance(history, Mapping) else None
    )
    return series if isinstance(series, (list, tuple, deque)) else ()


def _stable_tail(series: list | tuple | deque, window: int, fraction: float) -> bool:
    """Require a contiguous valid tail; missing observations break the window."""
    if len(series) < window:
        return False
    tail = islice(reversed(series), window)
    for raw in tail:
        try:
            value, _ = bounded_represented_real(
                raw, "stable_frac observation", minimum=0.0, maximum=1.0
            )
        except (TypeError, ValueError, OverflowError):
            return False
        if not fraction <= value <= 1.0:
            return False
    return True


def run(
    G: TNFRGraph,
    steps: int,
    *,
    dt: float | None = None,
    use_Si: bool = True,
    apply_glyphs: bool = True,
    n_jobs: Mapping[str, Any] | None = None,
) -> None:
    """Iterate :func:`step` to evolve ΔNFR, νf and phase trajectories.

    Parameters
    ----------
    G : TNFRGraph
        Graph that stores the coherent structures. Callbacks and selectors
        configured on ``G.graph`` orchestrate glyph application and telemetry.
    steps : int
        Number of times :func:`step` is invoked. Each iteration integrates ΔNFR
        and νf according to ``dt`` and the configured selector.
    dt : float | None, optional
        Time increment for each step. ``None`` uses the graph's default ``DT``.
    use_Si : bool, default True
        Recompute the Sense Index before each iteration's configured control
        policies. ``False`` skips refresh, not consumers of stored Si; see
        :func:`step`.
    apply_glyphs : bool, default True
        Enables glyph selection and application per step.
    n_jobs : Mapping[str, Any] | None, optional
        Shared overrides forwarded to each :func:`step` call.

    Returns
    -------
    None
        The graph ``G`` is updated in place.

    Notes
    -----
    Enabled ``STOP_EARLY`` is a configured stopping policy, not a convergence
    certificate. It requires a newly recorded stability observation and a
    contiguous valid tail at the configured fraction. Missing or invalid
    samples break the window; retained telemetry alone cannot stop a new run.
    The built-in producer advances an observation revision even when a bounded
    history is full. Custom growing series can signal an append by increasing
    their length; replacing retained data alone does not establish freshness.
    The policy is validated and fixed for this invocation.

    Raises
    ------
    ValueError
        Raised when ``steps`` is negative because the runtime cannot evolve a
        negative number of ΔNFR updates.

    Examples
    --------
    Install a before-step callback and use the default glyph selector while
    running two iterations that synchronise phase and νf.

    >>> from tnfr.utils import CallbackEvent, callback_manager
    >>> from tnfr.dynamics import selectors
    >>> from tnfr.structural import create_nfr
    >>> G, node = create_nfr("seed", epi=0.3, vf=1.2)
    >>> callback_manager.register_callback(
    ...     G,
    ...     CallbackEvent.BEFORE_STEP,
    ...     lambda graph, ctx: graph.graph.setdefault("dt_trace", []).append(ctx["dt"]),
    ... )
    >>> G.graph["glyph_selector"] = selectors.default_glyph_selector
    >>> run(G, 2, dt=0.1)
    >>> len(G.graph["dt_trace"])
    2
    """
    if isinstance(steps, bool) or not isinstance(steps, Integral):
        raise TypeError("'steps' must be a non-negative integer")
    steps_int = int(steps)
    if steps_int < 0:
        raise ValueError("'steps' must be a non-negative integer")
    stop_policy = _resolve_early_stop(G)
    job_overrides = _normalize_job_overrides(n_jobs)
    for _ in range(steps_int):
        previous_series = _stability_series(G) if stop_policy is not None else ()
        previous_length = len(previous_series)
        previous_revision = (
            _stability_observation_revision(G) if stop_policy is not None else 0
        )
        step(
            G,
            dt=dt,
            use_Si=use_Si,
            apply_glyphs=apply_glyphs,
            n_jobs=job_overrides,
        )
        if stop_policy is not None:
            series = _stability_series(G)
            # Bounded histories retain their identity and length when full.
            # Their producer revision proves an append; copying or normalizing
            # an old series does not. Keep length growth for custom producers.
            fresh = (
                _stability_observation_revision(G) > previous_revision
                or len(series) > previous_length
            )
            if fresh and _stable_tail(series, *stop_policy):
                break
