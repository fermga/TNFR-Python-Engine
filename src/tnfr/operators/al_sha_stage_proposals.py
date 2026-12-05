"""Immutable pointwise stage proposals for Emission and Silence.

Emission (AL) and Silence (SHA) have target-local primary kernels, but their
public operators also maintain temporal lifecycle metadata.  This module
separates those two concerns without changing the public execution path:

``snapshot -> immutable proposal -> lifecycle commit -> structural commit``.

The caller supplies timestamps so proposal construction remains deterministic
and does not read the wall clock.  Proposal construction is read-only.  Commit
helpers deliberately retain the current metadata patch rules and use canonical
``NodeNX`` setters for structural writes, including the existing frequency
cache update performed by SHA.

These helpers do not select grammar fallbacks, run monitors, append histories,
collect metrics, refresh pressure, or declare a network schedule.  A network
executor must keep those operations in its outer transactional boundary and
must use the established Gauss--Seidel path whenever AL or SHA is replaced by
another glyph.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass, field
from numbers import Integral
from typing import Any

from .._exact_time import finite_represented_real
from ..alias import get_attr, set_attr_str
from ..constants.aliases import ALIAS_EMISSION_TIMESTAMP, ALIAS_EPI, ALIAS_VF
from ..constants.canonical import COUPLING_GENTLE, SHA_VF_FACTOR
from ..dynamics.feedback import StructuralFeedbackLoop
from ..errors import TNFRValueError
from ..types import Glyph, TNFRGraph
from ._argument_validation import finite_real, strict_bool
from ._capacity_rails import capacity_within_rails, resolve_capacity_rails
from ._epi_domain import require_real_scalar_epi

__all__ = [
    "EmissionStageProposal",
    "SilenceStageProposal",
    "commit_emission_lifecycle",
    "commit_emission_structure",
    "commit_silence_lifecycle",
    "commit_silence_structure",
    "emission_epi_proposal",
    "propose_emission_stage",
    "propose_silence_stage",
    "silence_capacity_proposal",
]


_LATENCY_KEYS = (
    "latent",
    "latency_start_time",
    "preserved_epi",
    "silence_duration",
    "was_initial_on_silence",
)


@dataclass(frozen=True, slots=True)
class EmissionStageProposal:
    """Frozen AL structural value and exact lifecycle patch intent."""

    node: Any
    epi_before: float
    epi_after: float
    latency_keys_to_clear: tuple[str, ...]
    warning_messages: tuple[str, ...]
    initialize_emission: bool
    emission_timestamp: str | None
    increment_lineage: bool
    lineage_activation_count_after: int | None
    glyph: Glyph = field(default=Glyph.AL, init=False)


@dataclass(frozen=True, slots=True)
class SilenceStageProposal:
    """Frozen SHA structural value and exact latency metadata values."""

    node: Any
    vf_before: float
    vf_after: float
    latency_start_time: str
    preserved_epi: float
    was_initial_on_silence: bool
    glyph: Glyph = field(default=Glyph.SHA, init=False)


@dataclass(frozen=True, slots=True)
class _GraphBoundsView:
    """Minimal read-only shape consumed by the canonical EPI boundary helper."""

    graph: Mapping[str, Any]


def _require_timestamp(timestamp: Any, *, operator: str) -> str:
    if not isinstance(timestamp, str) or not timestamp:
        raise TNFRValueError(
            f"{operator} stage timestamp must be a non-empty string",
            context={"operator": operator, "timestamp": repr(timestamp)},
        )
    return timestamp


def _raw_alias(
    graph: TNFRGraph,
    node: Any,
    aliases: tuple[str, ...],
    default: Any,
) -> Any:
    return get_attr(
        graph.nodes[node],
        aliases,
        default,
        strict=True,
        conv=lambda value: value,
    )


def _emission_lifecycle_fields(
    graph: TNFRGraph,
    node: Any,
    *,
    epi_before: float,
    timestamp: str,
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
    bool,
    str | None,
    bool,
    int | None,
]:
    """Read the AL lifecycle patch without modifying the source graph."""

    data = graph.nodes[node]
    clear_keys: tuple[str, ...] = ()
    messages: list[str] = []
    if strict_bool(data.get("latent", False), operator="Emission", label="latent"):
        silence_duration = finite_real(
            data.get("silence_duration", 0.0),
            operator="Emission",
            label="silence_duration",
            lower=0.0,
        )
        if "MAX_SILENCE_DURATION" in graph.graph:
            max_silence = finite_real(
                graph.graph["MAX_SILENCE_DURATION"],
                operator="Emission",
                label="MAX_SILENCE_DURATION",
                lower=0.0,
            )
            if silence_duration > max_silence:
                messages.append(
                    f"Node {node} reactivating after extended silence "
                    f"(duration: {silence_duration:.2f}, "
                    f"max: {max_silence:.2f})"
                )

        preserved_epi = data.get("preserved_epi")
        if preserved_epi is not None:
            preserved_epi = require_real_scalar_epi(
                preserved_epi, operator="Emission", label="preserved_epi"
            )
            epi_drift = finite_real(
                abs(epi_before - preserved_epi),
                operator="Emission",
                label="EPI latency drift",
            )
            is_initial = abs(preserved_epi) < 1e-6
            tolerance = (
                StructuralFeedbackLoop.EPI_THRESHOLD
                if is_initial
                else 0.01 * abs(preserved_epi)
            )
            if epi_drift > tolerance:
                node_type = "initial" if is_initial else "established"
                messages.append(
                    f"Node {node} ({node_type}) EPI drifted during silence "
                    f"(preserved: {preserved_epi:.3f}, "
                    f"current: {epi_before:.3f}, "
                    f"drift: {epi_drift:.3f}, tolerance: {tolerance:.3f})"
                )
        clear_keys = tuple(key for key in _LATENCY_KEYS if key in data)

    activated = strict_bool(
        data.get("_emission_activated", False),
        operator="Emission",
        label="_emission_activated",
    )
    initialize = not activated
    if initialize:
        # An explicit False is the same unactivated state as an absent flag.
        # Never erase retained AL provenance while initializing that state.
        emission_records = (
            "_emission_origin",
            "_structural_lineage",
            *ALIAS_EMISSION_TIMESTAMP,
        )
        if any(key in data for key in emission_records):
            raise TNFRValueError(
                "Inactive Emission state already carries emission provenance; "
                "resolve the inconsistent activation flag before emitting"
            )
    increment_lineage = not initialize and "_structural_lineage" in data
    activation_count_after = None
    if increment_lineage:
        lineage = data["_structural_lineage"]
        if not isinstance(lineage, MutableMapping):
            raise TNFRValueError(
                "Emission structural lineage must be a mutable mapping"
            )
        activation_count = lineage.get("activation_count")
        if (
            isinstance(activation_count, bool)
            or not isinstance(activation_count, Integral)
            or activation_count < 0
        ):
            raise TNFRValueError(
                "Emission activation_count must be a nonnegative integer"
            )
        activation_count_after = int(activation_count) + 1
    return (
        clear_keys,
        tuple(messages),
        initialize,
        timestamp if initialize else None,
        increment_lineage,
        activation_count_after,
    )


def propose_emission_stage(
    graph: TNFRGraph,
    node: Any,
    factors: Mapping[str, Any],
    *,
    timestamp: str,
) -> EmissionStageProposal:
    """Build a read-only AL proposal from one stage-start graph.

    ``factors`` may be the mapping returned by
    :func:`resolve_runtime_operator_factors`; an absent ``AL_boost`` retains
    the same canonical fallback as the direct glyph kernel.
    """

    timestamp = _require_timestamp(timestamp, operator="Emission")
    from . import get_factor

    boost = get_factor(dict(factors), "AL_boost", COUPLING_GENTLE)
    epi_before, epi_after = emission_epi_proposal(
        graph.graph,
        _raw_alias(graph, node, ALIAS_EPI, 0.0),
        boost,
    )
    (
        clear_keys,
        messages,
        initialize,
        emission_timestamp,
        increment_lineage,
        activation_count_after,
    ) = _emission_lifecycle_fields(
        graph,
        node,
        epi_before=epi_before,
        timestamp=timestamp,
    )
    return EmissionStageProposal(
        node=node,
        epi_before=epi_before,
        epi_after=epi_after,
        latency_keys_to_clear=clear_keys,
        warning_messages=messages,
        initialize_emission=initialize,
        emission_timestamp=emission_timestamp,
        increment_lineage=increment_lineage,
        lineage_activation_count_after=activation_count_after,
    )


def propose_silence_stage(
    graph: TNFRGraph,
    node: Any,
    factors: Mapping[str, Any],
    *,
    timestamp: str,
) -> SilenceStageProposal:
    """Build a read-only SHA proposal from one stage-start graph."""

    timestamp = _require_timestamp(timestamp, operator="Silence")
    from . import get_factor

    factor = get_factor(dict(factors), "SHA_vf_factor", SHA_VF_FACTOR)
    vf_before, vf_after = silence_capacity_proposal(
        _raw_alias(graph, node, ALIAS_VF, 0.0),
        factor,
        rails=resolve_capacity_rails(graph.graph),
    )
    preserved_epi = require_real_scalar_epi(
        _raw_alias(graph, node, ALIAS_EPI, 0.0),
        operator="Silence",
        label="preserved_epi",
    )
    return SilenceStageProposal(
        node=node,
        vf_before=vf_before,
        vf_after=vf_after,
        latency_start_time=timestamp,
        preserved_epi=preserved_epi,
        was_initial_on_silence=abs(preserved_epi) < 1e-6,
    )


def emission_epi_proposal(
    graph_attributes: Mapping[str, Any], value: Any, boost: float
) -> tuple[float, float]:
    """Apply the admitted boost and enforce AL's postcondition after projection.

    A positive boost followed by a configured soft projection can decrease a
    negative EPI near the lower boundary. Reject that incompatible result;
    changing the boundary policy or the requested boost is the caller's choice.
    """
    from . import _finite_operator_scalar, _validated_epi_assignment_value

    before = require_real_scalar_epi(
        value, operator="Emission", label="target EPI state"
    )
    raw = _finite_operator_scalar(before + boost, "AL EPI proposal")
    after = _validated_epi_assignment_value(_GraphBoundsView(graph_attributes), raw)
    if after < before:
        raise TNFRValueError(
            "Emission boundary projection must not decrease EPI",
            context={"operator": "Emission", "epi_before": before, "epi_after": after},
        )
    return before, after


def silence_capacity_proposal(
    value: Any, factor: float, *, rails: tuple[float, float] | None = None
) -> tuple[float, float]:
    """Admit capacity and reject loss of a positive attenuated value to zero.

    The factor is already admitted in ``[0, 1)``. An intentional zero factor
    or source capacity remains valid; a positive product rounded to zero does
    not represent that declared attenuation.

    ``rails`` is the admitted capacity interval of the configured clock.
    From a capacity inside it the attenuated proposal stops at its floor.
    """
    try:
        before = finite_represented_real(value, "SHA nu_f state")[0]
    except (TypeError, ValueError) as exc:
        raise TNFRValueError(str(exc)) from exc
    if before < 0.0:
        raise TNFRValueError("SHA nu_f state must be nonnegative")
    # The factor belongs to [0,1); the represented product is finite,
    # nonnegative and no larger than this admitted capacity.
    after = factor * before
    if before > 0.0 and factor > 0.0 and after == 0.0:
        raise TNFRValueError(
            "SHA capacity product is positive but underflows to represented zero",
            context={
                "operator": "Silence",
                "reason": "capacity_product_underflow",
                "nu_f_before": before,
                "factor": factor,
                "nu_f_after": after,
            },
        )
    return before, capacity_within_rails(before, after, rails)


def commit_emission_lifecycle(
    graph: TNFRGraph, proposal: EmissionStageProposal
) -> None:
    """Apply AL warnings and metadata in their current pre-glyph order."""

    for message in proposal.warning_messages:
        warnings.warn(message, stacklevel=3)

    data = graph.nodes[proposal.node]
    for key in proposal.latency_keys_to_clear:
        del data[key]

    if proposal.initialize_emission:
        timestamp = proposal.emission_timestamp
        if timestamp is None:
            raise RuntimeError("first Emission proposal lacks its timestamp")
        set_attr_str(data, ALIAS_EMISSION_TIMESTAMP, timestamp)
        data["_emission_activated"] = True
        data["_emission_origin"] = timestamp
        data["_structural_lineage"] = {
            "origin": timestamp,
            "activation_count": 1,
            "derived_nodes": [],
            "parent_emission": None,
        }
    elif proposal.increment_lineage:
        activation_count = proposal.lineage_activation_count_after
        if activation_count is None:
            raise RuntimeError("repeated Emission proposal lacks activation count")
        data["_structural_lineage"]["activation_count"] = activation_count


def commit_emission_structure(
    graph: TNFRGraph, proposal: EmissionStageProposal
) -> None:
    """Commit the already bounded AL EPI through the canonical setter."""

    from ..node import NodeNX
    from . import _set_epi_with_boundary_check

    node = NodeNX.from_graph(graph, proposal.node)
    _set_epi_with_boundary_check(node, proposal.epi_after, apply_clip=False)


def commit_silence_lifecycle(graph: TNFRGraph, proposal: SilenceStageProposal) -> None:
    """Apply the exact five-field SHA latency metadata overwrite."""

    data = graph.nodes[proposal.node]
    data["latent"] = True
    data["latency_start_time"] = proposal.latency_start_time
    data["preserved_epi"] = proposal.preserved_epi
    data["silence_duration"] = 0.0
    data["was_initial_on_silence"] = proposal.was_initial_on_silence


def commit_silence_structure(graph: TNFRGraph, proposal: SilenceStageProposal) -> None:
    """Commit the validated SHA capacity through the cache-aware setter."""

    from ..node import NodeNX

    NodeNX.from_graph(graph, proposal.node).vf = proposal.vf_after
