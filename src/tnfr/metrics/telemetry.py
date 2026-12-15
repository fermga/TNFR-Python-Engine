"""Structural observations exported as JSON Lines and optional summaries.

``TelemetryEmitter.record`` reads canonical coherence, the arithmetic mean
of freshly computed configured Si, and independent structural fields. It
does not evolve EPI, pressure, capacity, phase or support. Observation owners
may maintain rebuildable caches and bookkeeping. Operator names and caller
metadata are context, not grammar admission or complete replay provenance.

Safe collection retains available observations and reports individual failures
in ``field_errors``; strict collection propagates them. Missing observations
are not replaced by zero. Export encoding and file failures always propagate.
JSON Lines are observations, not complete resumable checkpoints.

``TelemetryEvent`` freezes its field bindings, while its nested mappings remain
caller-accessible. Batching defaults to one record; ``flush`` serializes the
batch before appending it.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import TracebackType
from typing import Any, Iterable, Mapping, MutableMapping

from ..mathematics.unified_numerical import np
from ..utils.io import json_dumps
from .common import compute_coherence, finite_mean
from .sense_index import compute_Si

try:  # Physics field computations (canonical tetrad + extended suite)
    from ..physics.fields import compute_extended_canonical_suite  # returns dict
    from ..physics.fields import (
        compute_phase_curvature,
        compute_phase_gradient,
        compute_structural_potential,
        compute_unified_telemetry,
        estimate_coherence_length_with_provenance,
    )

    _UNIFIED_FIELDS_AVAILABLE = True
except Exception:  # pragma: no cover - graceful degradation
    compute_extended_canonical_suite = None  # type: ignore
    compute_structural_potential = None  # type: ignore
    compute_phase_gradient = None  # type: ignore
    compute_phase_curvature = None  # type: ignore
    estimate_coherence_length_with_provenance = None  # type: ignore
    compute_unified_telemetry = None  # type: ignore
    _UNIFIED_FIELDS_AVAILABLE = False

__all__ = ["TelemetryEmitter", "TelemetryEvent"]


def sense_index(G: Any) -> float:
    """Observe the mean of configured Si without storing derived node values."""
    values = compute_Si(G, inplace=False)
    if not values:
        raise ValueError("mean sense index is unavailable for an empty network")
    return finite_mean(values.values(), name="sense index")


def _numpy_json_default(value: Any) -> Any:
    """Adapt native numerical values for the shared JSON encoder only.

    General runtime objects remain unsupported: telemetry must not silently
    replace evidence with object attributes or repr strings.
    """
    if np is not None:
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


@dataclass(frozen=True, slots=True)
class TelemetryEvent:
    """Telemetry record with frozen field bindings and mutable nested mappings.

    Fields
    ------
    t_iso : str
        ISO8601 timestamp for wall-clock time.
    t_epoch : float
        Seconds since UNIX epoch.
    step : int | None
        Simulation step / operator index (if provided).
    operator : str | None
        Last applied operator mnemonic (AL, IL, OZ, etc.).
    metrics : Mapping[str, Any]
        Structural metrics dictionary.
    extra : Mapping[str, Any] | None
        User-supplied contextual additions (seed, run_id, notes, ...).
    """

    t_iso: str
    t_epoch: float
    step: int | None
    operator: str | None
    metrics: Mapping[str, Any]
    extra: Mapping[str, Any] | None = None


class TelemetryEmitter:
    """Unified telemetry collector for TNFR simulations.

    Parameters
    ----------
    path : str | Path
        Output file path (JSON Lines). Parent directories are created.
    flush_interval : int, default=1
        Number of events to batch before auto-flush. 1 = flush each event.
    include_extended : bool, default=True
        If True, also compute extended and unified suites when available;
        otherwise collect the independent tetrad without those suites.
    safe : bool, default=True
        If True, retain available metrics when individual computations fail.
        ``field_errors`` records unavailable field type/message; no zero is
        fabricated. Serialization and file errors still propagate.
    human_mirror : bool, default=False
        If True, writes a sibling *.log file with concise summaries.

    Notes
    -----
    The emitter does not evolve nodal state. Metric owners may refresh
    graph-owned cache and bookkeeping entries while collecting read-outs.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        flush_interval: int = 1,
        include_extended: bool = True,
        safe: bool = True,
        human_mirror: bool = False,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.flush_interval = max(1, int(flush_interval))
        self.include_extended = bool(include_extended)
        self.safe = bool(safe)
        self.human_mirror = bool(human_mirror)
        self._buffer: list[TelemetryEvent] = []
        self._start_time = time.perf_counter()
        self._human_path = self.path.with_suffix(".log") if self.human_mirror else None

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------
    def __enter__(self) -> "TelemetryEmitter":  # noqa: D401
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:  # noqa: D401
        try:
            self.flush()
        finally:
            # No open handles to close (using append mode on demand)
            pass

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def record(
        self,
        G: Any,
        *,
        step: int | None = None,
        operator: str | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> TelemetryEvent:
        """Capture a telemetry snapshot.

        Parameters
        ----------
        G : Any
            TNFR graph-like object with node attributes.
        step : int | None
            Simulation step index.
        operator : str | None
            Last operator mnemonic for sequencing context.
        extra : Mapping[str, Any] | None
            Additional context (seed, run_id, grammar_state, etc.).
        """

        metrics: MutableMapping[str, Any] = {}

        def _unavailable(field: str, error: Exception) -> None:
            metrics.setdefault("field_errors", {})[field] = {
                "type": type(error).__name__,
                "message": str(error),
            }

        def _compute() -> None:
            # Core reductions share the same explicit availability boundary.
            for field, compute in (
                ("coherence_total", compute_coherence),
                ("sense_index", sense_index),
            ):
                try:
                    metrics[field] = float(compute(G))
                except Exception as error:
                    if not self.safe:
                        raise
                    _unavailable(field, error)

            if self.include_extended:
                # Unified field telemetry.
                try:
                    from ..physics.fields import compute_unified_telemetry

                    unified_data = compute_unified_telemetry(G)

                    # Extract key unified metrics for top-level telemetry
                    if "complex_field" in unified_data:
                        cf = unified_data["complex_field"]
                        if "correlation" in cf:
                            metrics["k_phi_j_phi_correlation"] = float(
                                cf["correlation"]
                            )
                        if (
                            "psi_magnitude" in cf
                            and len(cf["psi_magnitude"]) > 0
                            and np is not None
                        ):
                            metrics["psi_magnitude_mean"] = float(
                                np.mean(cf["psi_magnitude"])
                            )

                    if "emergent_fields" in unified_data and np is not None:
                        ef = unified_data["emergent_fields"]
                        for field_name in [
                            "chirality",
                            "symmetry_breaking",
                            "coherence_coupling",
                        ]:
                            if field_name in ef and len(ef[field_name]) > 0:
                                metrics[f"{field_name}_mean"] = float(
                                    np.mean(ef[field_name])
                                )
                                metrics[f"{field_name}_std"] = float(
                                    np.std(ef[field_name])
                                )

                    if "tensor_invariants" in unified_data:
                        ti = unified_data["tensor_invariants"]
                        if "conservation_quality" in ti:
                            quality = ti["conservation_quality"]
                            metrics["conservation_quality"] = (
                                None if quality is None else float(quality)
                            )
                            metrics["conservation_sample_available"] = ti.get(
                                "conservation_sample_available", False
                            )
                            metrics["conservation_scope"] = ti.get(
                                "conservation_scope", "unspecified"
                            )
                        if (
                            "energy_density" in ti
                            and len(ti["energy_density"]) > 0
                            and np is not None
                        ):
                            metrics["energy_density_total"] = float(
                                np.sum(ti["energy_density"])
                            )

                    # Store complete unified data for detailed analysis
                    metrics["unified_fields"] = unified_data
                    # The successful composite already computed these
                    # observations. Reuse them rather than requesting again.
                    extended = unified_data.get("extended_canonical")
                    if isinstance(extended, Mapping):
                        metrics.update(extended)

                except Exception as error:
                    # Graceful degradation if unified fields not available
                    if not self.safe:
                        raise
                    _unavailable("unified_fields", error)
                    # A failed composite can still leave its independent
                    # extended observations available in safe mode.
                    if compute_extended_canonical_suite is not None:
                        try:
                            extended = compute_extended_canonical_suite(G)
                            if isinstance(extended, Mapping):
                                metrics.update(extended)
                        except Exception as extended_error:
                            _unavailable("extended_fields", extended_error)

            # These observations are independent. A failure of the unified
            # suite (for example undefined curvature) cannot hide valid Phi,
            # gradient or correlation evidence.
            for field, compute in (
                ("phi_s", compute_structural_potential),
                ("phase_grad", compute_phase_gradient),
                ("phase_curv", compute_phase_curvature),
            ):
                if compute is not None:
                    try:
                        metrics[field] = compute(G)
                    except Exception as error:
                        if not self.safe:
                            raise
                        _unavailable(field, error)
            # The length travels with its estimation method: a fit has
            # path-length units and the spectral fallback is dimensionless.
            if estimate_coherence_length_with_provenance is not None:
                try:
                    provenance = asdict(estimate_coherence_length_with_provenance(G))
                    metrics["xi_c"] = provenance.pop("value")
                    metrics["xi_c_provenance"] = provenance
                except Exception as error:
                    if not self.safe:
                        raise
                    _unavailable("xi_c", error)

        if self.safe:
            try:
                _compute()
            except Exception:
                # Swallow and proceed with partial metrics
                pass
        else:
            _compute()

        # Use timezone-aware UTC to avoid deprecation of datetime.utcnow()
        event = TelemetryEvent(
            t_iso=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            t_epoch=time.time(),
            step=step,
            operator=operator,
            metrics=dict(metrics),
            extra=dict(extra) if extra else None,
        )
        self._buffer.append(event)
        if len(self._buffer) >= self.flush_interval:
            self.flush()
        return event

    def flush(self) -> None:
        """Flush buffered telemetry events to disk."""
        if not self._buffer:
            return
        # Serialize the whole batch before opening the output. Unsupported
        # objects raise in safe and strict modes without partial JSON writes;
        # the buffer remains available for caller correction and retry.
        encoded = [
            json_dumps(asdict(event), ensure_ascii=False, default=_numpy_json_default)
            + "\n"
            for event in self._buffer
        ]
        mirror_lines = []
        if self._human_path is not None:
            for event in self._buffer:
                coh = event.metrics.get("coherence_total")
                si = event.metrics.get("sense_index")
                coh_text = "unavailable" if coh is None else f"{coh:.3f}"
                si_text = "unavailable" if si is None else f"{si:.3f}"
                phi = event.metrics.get("phi_s") or event.metrics.get(
                    "structural_potential"
                )
                mirror_lines.append(
                    f"[{event.step}] op={event.operator} C={coh_text} "
                    f"Si={si_text} Φ_s={phi} t={event.t_iso}\n"
                )
        # JSON Lines write
        with self.path.open("a", encoding="utf-8") as fh:
            fh.writelines(encoded)
        if self._human_path is not None:
            with self._human_path.open("a", encoding="utf-8") as hf:
                hf.writelines(mirror_lines)
        self._buffer.clear()

    # ------------------------------------------------------------------
    # Introspection / diagnostics
    # ------------------------------------------------------------------
    def stats(self) -> dict[str, Any]:
        """Return emitter internal statistics (buffer + runtime)."""
        stats_data = {
            "buffer_len": len(self._buffer),
            "flush_interval": self.flush_interval,
            "include_extended": self.include_extended,
            "uptime_sec": time.perf_counter() - self._start_time,
            "path": str(self.path),
        }
        return stats_data


# Convenience helper -------------------------------------------------------
def stream_telemetry(
    G: Any,
    *,
    emitter: TelemetryEmitter,
    steps: Iterable[int],
    operator_sequence: Iterable[str] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> list[TelemetryEvent]:
    """Record telemetry across a sequence of steps.

    Parameters
    ----------
    G : Any
        TNFR graph instance.
    emitter : TelemetryEmitter
        Active telemetry emitter.
    steps : Iterable[int]
        Step indices to record.
    operator_sequence : Iterable[str] | None
        Optional operator mnemonics aligned with steps.
    extra : Mapping[str, Any] | None
        Additional context (seed/run id).
    """

    events: list[TelemetryEvent] = []
    ops_iter = iter(operator_sequence) if operator_sequence is not None else None
    for s in steps:
        op_name = next(ops_iter) if ops_iter is not None else None
        events.append(emitter.record(G, step=s, operator=op_name, extra=extra))
    emitter.flush()
    return events
