"""Exact JSON projections of detached relational model reports.

Projection preserves rational evidence and node order. It neither authenticates
the report nor reconstructs a live graph, model admission or execution history.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import fields, is_dataclass
from fractions import Fraction
from importlib import import_module
from typing import TYPE_CHECKING, Any, overload

from .._report_types import JSONValue

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from ..physics.relational_observations import (
        RelationalAttachmentObservation,
        RelationalPatternObservation,
        RelationalRelocationObservation,
        RelationalResetObservation,
    )
    from ..physics.support_transport import RegionalSupportCut, SupportTransportSnapshot

__all__ = ("relational_report_to_dict",)


# One dispatch registry: values are trusted import owners, never report metadata.
# The owning class identity is checked through the actual MRO before delegation.
_OWNER_MANAGED_REPORTS = {
    "PhaseInformationResponse": "tnfr.physics.phase_response",
    "PhaseMomentInformationAssessment": "tnfr.physics.phase_response",
    "PhaseMomentMotion": "tnfr.physics.phase_response",
    "SineStarMomentClosure": "tnfr.physics.phase_response",
}


def _is_owner_managed_report(report: Any) -> bool:
    """Recognize registered classes and their real subclasses lazily.

    A matching name/module only selects a trusted owner; it is not admission.
    An arbitrary object exposing ``to_dict`` remains unsupported.
    """
    # Bypass metaclass attribute overrides and metaclass MRO properties alike.
    for base in type.__dict__["__mro__"].__get__(type(report)):
        owner_name = _OWNER_MANAGED_REPORTS.get(base.__name__)
        if owner_name is not None and base.__module__ == owner_name:
            owner = import_module(owner_name)
            if base is getattr(owner, base.__name__):
                return True
    return False


def _validate_label(value: Any) -> None:
    if isinstance(value, tuple):
        for item in value:
            _validate_label(item)
    elif (
        value is None or type(value) is bool or type(value) is int or type(value) is str
    ):
        return
    elif type(value) is float and math.isfinite(value):
        return
    else:
        raise TypeError(
            "report export requires JSON scalar node labels or tuples of them"
        )


@overload
def _project(value: DataclassInstance) -> dict[str, JSONValue]: ...


@overload
def _project(value: object) -> JSONValue: ...


def _project(value: object) -> JSONValue:
    if isinstance(value, Fraction):
        return {
            "numerator": int(value.numerator),
            "denominator": int(value.denominator),
        }
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _project(getattr(value, field.name)) for field in fields(value)
        }
    if isinstance(value, tuple):
        return [_project(item) for item in value]
    if value is None or type(value) is bool or type(value) is int or type(value) is str:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("relational report contains a nonfinite float")
        return value
    raise TypeError(
        f"unsupported relational report value or node label: {type(value).__name__}; "
        "use JSON scalar labels or tuples of them"
    )


def _validate_label_groups(*groups: Iterable[object]) -> None:
    for labels in groups:
        for node in labels:
            _validate_label(node)


def _validate_cut_labels(cut: RegionalSupportCut) -> None:
    _validate_label_groups(cut.nodes, cut.region, cut.environment)
    for a, b, _ in cut.cut_edges:
        _validate_label(a)
        _validate_label(b)


def _validate_pattern_labels(report: RelationalPatternObservation) -> None:
    for region in report.regions:
        _validate_label_groups(region.nodes)
        if region.transport is not None:
            transport = region.transport
            _validate_label_groups(
                transport.source.nodes, transport.region, transport.environment
            )
        if region.boundary is not None:
            _validate_cut_labels(region.boundary.cut)


def _validate_support_change_labels(
    report: RelationalAttachmentObservation | RelationalRelocationObservation,
    bridges: Iterable[Iterable[object]],
    cuts: Iterable[RegionalSupportCut],
    partitions: Iterable[Iterable[object]] = (),
) -> None:
    _validate_label_groups(*bridges, *partitions)
    for port in report.ports:
        _validate_label(port.before.node)
        _validate_label(port.after.node)
    for snapshot in (report.transport_reset.before, report.transport_reset.after):
        _validate_label_groups(snapshot.nodes)
    for cut in cuts:
        _validate_cut_labels(cut)


def _reset_states(
    report: RelationalResetObservation,
) -> tuple[SupportTransportSnapshot, ...]:
    """Share label validation for standalone and nested support budgets."""
    for edge in (*report.edges_before, *report.edges_after):
        for node in edge:
            _validate_label(node)
    return (
        report.before,
        report.after,
        report.transport_reset.before,
        report.transport_reset.after,
    )


def relational_report_to_dict(report: Any) -> dict[str, Any]:
    """Project a supported relational report through its admission contract.

    The envelope has schema ``tnfr.relational-report.v1``, its concrete
    ``report_type`` and an exact projected ``report`` body. Owner-managed
    reports delegate to their ``to_dict`` method, preserving label admission,
    nested evidence, unavailable values and model-specific scope.

    Fractions become ``{numerator, denominator}`` records; tuples become
    ordered arrays, including tuple node labels. Opaque labels and nonfinite
    numbers reject. Save with ``export_to_json(relational_report_to_dict(report),
    path)`` to use the shared atomic writer. Projection is detached, not a
    typed round trip, resumable checkpoint or provenance authentication.
    Owner-managed reports rebuild the admission declared by their contract;
    no producer or trajectory runs.
    """
    if _is_owner_managed_report(report):
        return {
            "schema": "tnfr.relational-report.v1",
            "report_type": type(report).__name__,
            "report": report.to_dict()["report"],
        }

    from ..dynamics.relational import (
        RelationalConsensusTangent,
        RelationalExchangeField,
        RelationalExchangeStep,
        RelationalUniformTangent,
    )
    from ..physics.relational_capture import (
        RelationalCaptureCertificate,
        RelationalConsensusCaptureCertificate,
        RelationalConsensusFormationObstruction,
        RelationalCycleCaptureCertificate,
        RelationalDetachmentObservation,
        RelationalLocalCaptureCertificate,
        RelationalSectorCaptureCertificate,
        RelationalSectorGeometry,
        RelationalSeededFormationObstruction,
    )
    from ..physics.relational_cycle_memory import (
        RelationalCycleMemoryBounds,
        RelationalFiniteMemoryCertificate,
        RelationalMemoryReadoutCertificate,
    )
    from ..physics.relational_memory_contact import (
        RelationalMemoryContactCertificate,
        RelationalMemoryRetentionCertificate,
    )
    from ..physics.relational_observations import (
        RelationalAttachmentObservation,
        RelationalAttachmentSupplyAssessment,
        RelationalCoefficientJetBounds,
        RelationalCoefficientSampleBounds,
        RelationalJetSampleBounds,
        RelationalPatternObservation,
        RelationalRateContrastBounds,
        RelationalRateSampleBounds,
        RelationalRelocationObservation,
        RelationalResetObservation,
        RelationalSampleJetBudget,
    )
    from ..physics.relational_transit import RelationalTransitCertificate

    if not isinstance(
        report,
        (
            RelationalExchangeField,
            RelationalExchangeStep,
            RelationalUniformTangent,
            RelationalConsensusTangent,
            RelationalPatternObservation,
            RelationalAttachmentObservation,
            RelationalAttachmentSupplyAssessment,
            RelationalCoefficientJetBounds,
            RelationalCoefficientSampleBounds,
            RelationalJetSampleBounds,
            RelationalRateContrastBounds,
            RelationalRateSampleBounds,
            RelationalRelocationObservation,
            RelationalResetObservation,
            RelationalSampleJetBudget,
            RelationalCaptureCertificate,
            RelationalConsensusCaptureCertificate,
            RelationalConsensusFormationObstruction,
            RelationalCycleCaptureCertificate,
            RelationalDetachmentObservation,
            RelationalCycleMemoryBounds,
            RelationalFiniteMemoryCertificate,
            RelationalMemoryReadoutCertificate,
            RelationalMemoryContactCertificate,
            RelationalMemoryRetentionCertificate,
            RelationalLocalCaptureCertificate,
            RelationalSeededFormationObstruction,
            RelationalSectorCaptureCertificate,
            RelationalSectorGeometry,
            RelationalTransitCertificate,
        ),
    ):
        raise TypeError(
            "expected a relational field, step, joint tangent, pattern, attachment, relocation, reset, supply assessment, "
            "coefficient-jet, coefficient-sample, rate-contrast, sample-rate, sample-jet, sample-jet-budget, cycle-memory, sector-geometry, capture, detachment or continuous-transit report"
        )
    observation = (
        report.initial
        if isinstance(
            report,
            (RelationalTransitCertificate, RelationalConsensusCaptureCertificate),
        )
        else report
    )
    states: tuple[
        SupportTransportSnapshot | RelationalSectorGeometry | RelationalExchangeField,
        ...,
    ]
    if isinstance(
        observation,
        (
            RelationalAttachmentSupplyAssessment,
            RelationalCoefficientJetBounds,
            RelationalCoefficientSampleBounds,
            RelationalJetSampleBounds,
            RelationalRateContrastBounds,
            RelationalRateSampleBounds,
            RelationalSampleJetBudget,
            RelationalCycleMemoryBounds,
            RelationalFiniteMemoryCertificate,
            RelationalMemoryReadoutCertificate,
            RelationalMemoryContactCertificate,
            RelationalMemoryRetentionCertificate,
            RelationalSeededFormationObstruction,
        ),
    ):
        states = ()
    elif isinstance(observation, RelationalDetachmentObservation):
        states = (
            observation.before,
            *(component.field for component in observation.components),
            *_reset_states(observation.reset),
        )
        _validate_label_groups(
            *observation.removed_bridges,
            *(component.cycle for component in observation.components),
        )
    elif isinstance(observation, RelationalConsensusFormationObstruction):
        states = (observation.field,)
        _validate_label_groups(*observation.cycles)
    elif isinstance(observation, RelationalCycleCaptureCertificate):
        states = (observation.field,)
        _validate_label_groups(observation.cycle)
    elif isinstance(observation, RelationalSectorGeometry):
        states = (observation,)
        # Public dataclasses can be constructed with labels outside their nodes.
        _validate_label_groups(*observation.cycles, observation.bridge_cycle)
    elif isinstance(observation, RelationalAttachmentObservation):
        states = (*observation.components, observation.joined)
        _validate_support_change_labels(
            observation, (observation.bridge,), (observation.cut,)
        )
    elif isinstance(observation, RelationalRelocationObservation):
        states = (observation.before, observation.after)
        _validate_support_change_labels(
            observation,
            (observation.remove_bridge, observation.add_bridge),
            (observation.cut_before, observation.cut_after),
            observation.components,
        )
    elif isinstance(observation, RelationalResetObservation):
        states = _reset_states(observation)
    elif isinstance(
        observation, (RelationalUniformTangent, RelationalConsensusTangent)
    ):
        states = (observation.field,)
    elif isinstance(observation, RelationalExchangeStep):
        states = (observation.before, observation.after)
    elif isinstance(
        observation,
        (
            RelationalPatternObservation,
            RelationalCaptureCertificate,
            RelationalLocalCaptureCertificate,
            RelationalSectorCaptureCertificate,
        ),
    ):
        states = (observation.field,)
        # Undefined cycles can retain nodes absent from the admitted graph.
        # Those labels must not bypass admission through dataclass projection.
        for certificate in observation.winding:
            _validate_label_groups(certificate.cycle_nodes)
        if isinstance(observation, RelationalPatternObservation):
            _validate_pattern_labels(observation)
        else:
            _validate_label_groups(*observation.cycles)
            if isinstance(observation, RelationalSectorCaptureCertificate):
                _validate_label_groups(observation.bridge_cycle)
    else:
        states = (observation,)
    for state in states:
        _validate_label_groups(state.nodes)
        if isinstance(state, (RelationalExchangeField, RelationalSectorGeometry)):
            _validate_label_groups(*state.edges)
    projected = _project(report)
    if isinstance(
        report,
        (
            RelationalFiniteMemoryCertificate,
            RelationalMemoryReadoutCertificate,
            RelationalMemoryContactCertificate,
            RelationalMemoryRetentionCertificate,
        ),
    ):
        projected["admitted"] = report.admitted
    if isinstance(report, RelationalDetachmentObservation):
        projected["capture_admitted"] = report.capture_admitted
    if isinstance(
        report, (RelationalAttachmentObservation, RelationalRelocationObservation)
    ):
        projected["continuous_loss_change"] = _project(report.continuous_loss_change)
    if isinstance(
        report,
        (
            RelationalAttachmentObservation,
            RelationalRelocationObservation,
            RelationalResetObservation,
        ),
    ):
        projected["represented_zero_supply_passive"] = (
            report.represented_zero_supply_passive
        )
    return {
        "schema": "tnfr.relational-report.v1",
        "report_type": type(report).__name__,
        "report": projected,
    }
