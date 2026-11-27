"""Static signatures for the byte-pinned local-capacity history owner."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as Q

from ..mathematics._rational_interval import I
from ..mathematics._validated_taylor import ValidatedBoxTaylorStep
from ..physics._sine_flow import _HeldSineField
from ..physics.relational_sine_support import SineSupportExchangeComparison

PARENT: int

CAPACITY: Q

MEAN: Q

BOOST: Q

PUSH: Q

SOURCE_EPSILON: Q

SAMPLE_STEP: Q

TIMES: tuple[Q, Q, Q]

ORDER: int

ENDPOINT_BUDGET: Q

READER_BUDGET: Q

TRUE_ACCELERATION_LOWER: Q

@dataclass(frozen=True)
class SourceAdmission:
    source: SineSupportExchangeComparison
    radius_squared: I
    storage_excess: I
    max_form_deviation: Q
    max_phase_deviation: Q
    max_weight_deviation: Q
    parent_pressure: I

@dataclass(frozen=True)
class HistoryCertificate:
    admission: SourceAdmission
    times: tuple[Q, ...]
    represented_states: tuple[tuple[Q, ...], ...]
    steps: tuple[ValidatedBoxTaylorStep, ...]
    endpoint_bounds: tuple[tuple[I, ...], ...]
    state_error_bounds: tuple[tuple[Q, ...], ...]
    parent_error_bounds: tuple[Q, ...]
    true_parent_pressure_bounds: tuple[I, ...]
    represented_parent_pressure_bounds: tuple[I, ...]
    sample_error_bound: Q
    reader_error_bound: Q
    trigger_lower_bound: Q
    endpoint_budget_certified: bool

def _represented(value: object, label: str) -> Q: ...
def _support() -> tuple[set[tuple[int, int]], set[tuple[int, int]]]: ...
def prepare_field(
    report: SineSupportExchangeComparison,
) -> tuple[SineSupportExchangeComparison, _HeldSineField]: ...
def admit_source(report: SineSupportExchangeComparison) -> SourceAdmission: ...
def _parent_pressure(
    source: SineSupportExchangeComparison, state: tuple[I, ...]
) -> I: ...
def certify_history(
    report: SineSupportExchangeComparison, times: object, recorded_states: object
) -> HistoryCertificate: ...
