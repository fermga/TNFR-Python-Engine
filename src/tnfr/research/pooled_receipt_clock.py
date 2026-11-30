"""Predict stored pooled returns from fresh or retained local receipt evidence.

The caller establishes the prepared aligned unit-edge RA/OZ/NUL/UM/IL
prefix, positive deterministic OZ gain and unit weights, default strict
guards, capacity 1/2 on both held rows, and a common entry form equal to
half the original target. This calculation reads no graph and issues no
operator. An accepted duration remains conditional on that execution model.
"""

from __future__ import annotations

import math
import struct
from bisect import bisect_left
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations_with_replacement

from .._binary64 import uses_ieee_binary64_rounding
from .._exact_time import exact_or_represented_real, represented_fraction
from ..constants.canonical import DISSONANCE_AMPLIFICATION
from ..metrics.common import _dispersion_coherence
from ..operators._neighbor_epi_kernel import neighbor_epi_blend_value


@dataclass(frozen=True, slots=True)
class ReciprocalReturnMemory:
    """One receiver's common plan, retained across its execution."""

    donor_pressures: tuple[float, ...]
    peer_returned_pressures: tuple[float, ...]
    own_returned_pressure: float
    entry_form: float
    end_clock: float


@dataclass(frozen=True, slots=True)
class ReceiptRecoveryClock:
    """Compatible donor inputs, their post-IL pressures and the local clock choices."""

    donor_pressures: tuple[float, ...]
    peer_returned_pressures: tuple[float, ...]
    duration: float | None
    reason: str
    _later_durations: tuple[float, ...] = ()
    memory: ReciprocalReturnMemory | None = None

    @property
    def certified_durations(self) -> tuple[float, ...]:
        """Every admitted duration, in increasing order, including the first."""
        if self.duration is None:
            return ()
        return (self.duration, *self._later_durations)


def _suffix_pressure(pressure: float) -> float:
    # NUL, UM and IL each store their own represented result.
    return (pressure * 2.0 * 0.75) * 0.5


def _returned_pressure(local_gain_product: float, incoming: float) -> float:
    # Simultaneous OZ settles the gain product plus the delivered contribution.
    # Retain the actual NUL, UM, IL multiplication order.
    settled = math.fsum((local_gain_product, incoming))
    return _suffix_pressure(settled)


def _compatible_donors(
    own_pressure: float, magnitude: float, gain: float
) -> tuple[float, ...]:
    # All possible p are multiples of u. Rounding k*p in this band loses
    # at most u, and the subtraction from the rounded product is exact.
    unit = Fraction(1, 2**54)
    increment = Fraction(magnitude)
    slope = Fraction(gain) - 1
    low = max(Fraction(0.3), (increment - unit) / slope)
    high = min(Fraction(0.5), (increment + unit) / slope)
    donors = []
    for index in range(math.ceil(low / unit), math.floor(high / unit) + 1):
        donor = float(index * unit)
        if min(own_pressure, donor) < 0.4 and gain * donor - donor == magnitude:
            donors.append(donor)
    return tuple(donors)


def _stored_pool(
    entry: float, own_rate: float, peer_rate: float, duration: float
) -> float:
    own_form = entry + duration * own_rate
    peer_form = entry + duration * peer_rate
    return neighbor_epi_blend_value(own_form, peer_form, 0.5)


def earliest_stored_pooled_return(
    *,
    pre_oz_pressure: float,
    incoming_magnitude: float,
    gain: float,
    returned_pressure: float,
    entry_form: float,
    origin: float,
) -> ReceiptRecoveryClock:
    """Select the first clock-valid duration working for every compatible donor.

    Inputs are binary64 readings from the same uninterrupted prefix. The
    unknown peer's pre-OZ pressure ranges over represented [0.3, 0.5].
    A valid receipt has one to seven candidates. The report includes all
    clock-valid durations giving the same stored return. Inconsistent
    measurements or an unsupported preparation raise. A valid but
    unworkable recovery yields a decision with no duration.
    """
    if not uses_ieee_binary64_rounding():
        raise ValueError("pooled recovery requires nearest-even binary64")
    for label, value in (
        ("pre-OZ pressure", pre_oz_pressure),
        ("incoming magnitude", incoming_magnitude),
        ("gain", gain),
        ("returned pressure", returned_pressure),
        ("entry form", entry_form),
    ):
        represented_fraction(value, label)
    represented_fraction(origin, "origin")
    target = 2.0 * entry_form
    if (
        gain != DISSONANCE_AMPLIFICATION
        or not 0.3 <= pre_oz_pressure <= 0.5
        or not 0.3 <= target < 0.5
        or incoming_magnitude <= 0
        or origin < 0
    ):
        raise ValueError("unsupported pooled recovery preparation")
    own_product = pre_oz_pressure * gain
    if _returned_pressure(own_product, incoming_magnitude) != returned_pressure:
        raise ValueError("returned pressure is inconsistent with the OZ receipt")
    donors = _compatible_donors(pre_oz_pressure, incoming_magnitude, gain)
    if not donors:
        raise ValueError("no admissible donor for the OZ receipt")
    outgoing = own_product - pre_oz_pressure
    peer_pressures = tuple(_returned_pressure(p * gain, outgoing) for p in donors)
    max_pressure = max(returned_pressure, max(peer_pressures))
    if max_pressure > 0.5:  # An admissible successor RA is required on every lift.
        return ReceiptRecoveryClock(donors, peer_pressures, None, "strict_chart")

    own_rate = 0.5 * returned_pressure
    slow_rate = 0.5 * min(peer_pressures)
    fast_rate = 0.5 * max(peer_pressures)
    durations, reason = _stored_return_durations(
        entry_form, origin, (own_rate, slow_rate), (own_rate, fast_rate)
    )
    if durations:
        return ReceiptRecoveryClock(
            donors, peer_pressures, durations[0], reason, durations[1:]
        )
    return ReceiptRecoveryClock(donors, peer_pressures, None, reason)


def _stored_return_durations(
    entry_form: float,
    origin: float,
    slow_rates: tuple[float, float],
    fast_rates: tuple[float, float],
    *,
    absolute_error: float = 0.0,
) -> tuple[tuple[float, ...], str]:
    target = 2.0 * entry_form
    lower_target = target - absolute_error
    upper_target = target + absolute_error
    clock = represented_fraction(origin, "origin")
    largest_rate = max(fast_rates)

    # AL's two rounded operations and RA's blend increase monotonically in
    # both duration and peer pressure. With 0.3 <= P_i <= 0.5 all pools are
    # strictly below target at t=0.5 and above it at t=2. Positive float bit
    # patterns order this interval exactly, including its change of spacing.
    def pool_at_rank(rank: int) -> float:
        duration = struct.unpack(">d", rank.to_bytes(8, "big"))[0]
        return _stored_pool(entry_form, *slow_rates, duration)

    first_rank = int.from_bytes(struct.pack(">d", 0.5), "big")
    last_rank = int.from_bytes(struct.pack(">d", 2.0), "big")
    ranks = range(first_rank, last_rank + 1)
    rank = ranks[bisect_left(ranks, lower_target, key=pool_at_rank)]
    duration = struct.unpack(">d", rank.to_bytes(8, "big"))[0]
    reason = "no_common_return"
    admitted = []
    # Start where the slowest pool enters the observation interval. From
    # here the fastest pool and the strict endpoint bounds can only increase.
    while _stored_pool(entry_form, *fast_rates, duration) <= upper_target:
        highest_held_form = Fraction(entry_form) + Fraction(duration) * Fraction(
            largest_rate
        )
        if entry_form + duration * largest_rate >= 0.5 or highest_held_form >= 0.5:
            if reason == "no_common_return":
                reason = "strict_chart"
            break
        exact_end = clock + Fraction(duration)
        if Fraction(origin + duration) == exact_end:
            admitted.append(duration)
        else:
            reason = "unrepresentable_clock"
        duration = math.nextafter(duration, math.inf)
    if admitted:
        return tuple(admitted), "selected"
    return (), reason


def common_receipt_pooled_return(
    *,
    pre_oz_pressure: float,
    incoming_magnitude: float,
    gain: float,
    returned_pressure: float,
    entry_form: float,
    origin: float,
) -> ReceiptRecoveryClock:
    """Select a clock both receivers infer from the same pair of OZ magnitudes.

    On this prepared unit edge each receiver knows its own outgoing magnitude.
    If this equals its incoming magnitude, the peer knows the same value.
    Require every compatible pressure to request OZ; all pairings in the
    shared pressure class then transmit on the same branch. The two rows
    also have the common form, origin, capacities and suffix specified above.
    """
    own = earliest_stored_pooled_return(
        pre_oz_pressure=pre_oz_pressure,
        incoming_magnitude=incoming_magnitude,
        gain=gain,
        returned_pressure=returned_pressure,
        entry_form=entry_form,
        origin=origin,
    )
    if gain * pre_oz_pressure - pre_oz_pressure != incoming_magnitude:
        raise ValueError("common-receipt recovery requires equal OZ magnitudes")
    if pre_oz_pressure >= 0.4 or max(own.donor_pressures) >= 0.4:
        raise ValueError("every common-receipt pressure must request OZ")

    # Either receiver can reconstruct this entire class from its input. With
    # equal donations, each predicted peer pressure is also that candidate's
    # own returned pressure when used as the receiver in the same word.
    common = set(own.certified_durations)
    for pressure, returned in zip(
        own.donor_pressures, own.peer_returned_pressures, strict=True
    ):
        if not common:
            break
        if pressure == pre_oz_pressure:
            continue
        candidate = earliest_stored_pooled_return(
            pre_oz_pressure=pressure,
            incoming_magnitude=incoming_magnitude,
            gain=gain,
            returned_pressure=returned,
            entry_form=entry_form,
            origin=origin,
        )
        common.intersection_update(candidate.certified_durations)

    durations = sorted(common)
    if not durations:
        return ReceiptRecoveryClock(
            own.donor_pressures,
            own.peer_returned_pressures,
            None,
            "no_unanimous_return",
        )
    return ReceiptRecoveryClock(
        own.donor_pressures,
        own.peer_returned_pressures,
        durations[0],
        "selected",
        tuple(durations[1:]),
        ReciprocalReturnMemory(
            own.donor_pressures,
            own.peer_returned_pressures,
            returned_pressure,
            entry_form,
            origin + durations[0],
        ),
    )


def retained_silent_pooled_return(
    *,
    memory: ReciprocalReturnMemory,
    returned_pressure: float,
    entry_form: float,
    origin: float,
) -> ReceiptRecoveryClock:
    """Select a second common duration after the first return and a silent OZ.

    The caller establishes execution of the remembered common plan, its
    terminal RA, and the subsequent silent NUL/UM/IL suffix without
    intervening writes. A stored plan by itself supplies no new occasion.
    The memory comes from a successful common_receipt_pooled_return call.
    The live post-IL scalars must match its prediction.
    """
    if not uses_ieee_binary64_rounding():
        raise ValueError("pooled recovery requires nearest-even binary64")
    if not isinstance(memory, ReciprocalReturnMemory):
        raise ValueError("a successful first common return plan is required")
    for label, value in (
        ("returned pressure", returned_pressure),
        ("entry form", entry_form),
        ("origin", origin),
    ):
        represented_fraction(value, label)
    if entry_form != memory.entry_form or origin != memory.end_clock:
        raise ValueError("form or clock differs from the retained return")
    if min(memory.peer_returned_pressures) < 0.4:
        raise ValueError("retained pressure class does not guarantee OZ abstention")

    if _suffix_pressure(memory.own_returned_pressure) != returned_pressure:
        raise ValueError("post-IL pressure differs from the retained prediction")
    pressures = tuple(_suffix_pressure(p) for p in memory.peer_returned_pressures)
    durations, _ = _class_return_durations(entry_form, origin, pressures)
    if not durations:
        return ReceiptRecoveryClock(
            memory.donor_pressures, pressures, None, "no_unanimous_return"
        )
    return ReceiptRecoveryClock(
        memory.donor_pressures, pressures, durations[0], "selected", durations[1:]
    )


def _class_return_durations(
    entry_form: float, origin: float, pressures: tuple[float, ...]
) -> tuple[tuple[float, ...], str]:
    # Every diagonal pairing is possible. The slowest and fastest diagonal
    # pools must therefore both restore the target and bound all others.
    if max(pressures) > 0.5:
        return (), "strict_chart"
    slow = 0.5 * min(pressures)
    fast = 0.5 * max(pressures)
    return _stored_return_durations(entry_form, origin, (slow, slow), (fast, fast))


def recurrent_pooled_return(
    *,
    memory: ReciprocalReturnMemory | None,
    pre_decision_pressure: float,
    incoming_magnitude: float | None,
    gain: float,
    returned_pressure: float,
    entry_form: float,
    origin: float,
) -> ReceiptRecoveryClock:
    """Update the shared pressure class at a fresh RA decision and subsequent IL.

    Observe the member's pressure at RA, any contribution from this decision
    and its local state at IL. The caller establishes the completed stages,
    unit-edge delivery, and exactly one new receipt or a genuine silent vote.
    A reciprocal receipt may initialize the class. On every selected return,
    retain the new class and the predicted clock for the next application.
    """
    if memory is None:
        if incoming_magnitude is None:
            raise ValueError("initial recovery requires a fresh reciprocal receipt")
        return common_receipt_pooled_return(
            pre_oz_pressure=pre_decision_pressure,
            incoming_magnitude=incoming_magnitude,
            gain=gain,
            returned_pressure=returned_pressure,
            entry_form=entry_form,
            origin=origin,
        )
    if not isinstance(memory, ReciprocalReturnMemory):
        raise ValueError("a selected reciprocal return plan is required")
    if not uses_ieee_binary64_rounding():
        raise ValueError("pooled recovery requires nearest-even binary64")
    for label, value in (
        ("pre-decision pressure", pre_decision_pressure),
        ("gain", gain),
        ("returned pressure", returned_pressure),
        ("entry form", entry_form),
        ("origin", origin),
    ):
        represented_fraction(value, label)
    if gain != DISSONANCE_AMPLIFICATION or not 0.3 <= 2 * entry_form < 0.5:
        raise ValueError("unsupported pooled recovery preparation")
    if entry_form != memory.entry_form or origin != memory.end_clock:
        raise ValueError("form or clock differs from the retained return")
    if pre_decision_pressure != memory.own_returned_pressure:
        raise ValueError("pre-decision pressure differs from the retained return")
    prior = sorted(set(memory.peer_returned_pressures))
    if not prior or prior[0] < 0.3 or prior[-1] > 0.5:
        raise ValueError("retained pressures lie outside the admitted chart")

    if incoming_magnitude is None:
        # Silence on this transmitting unit edge identifies two nonrequests.
        donors = tuple(p for p in prior if p >= 0.4)
        pressures = tuple(_suffix_pressure(p) for p in donors)
        own = _suffix_pressure(pre_decision_pressure)
    else:
        represented_fraction(incoming_magnitude, "incoming magnitude")
        if gain * pre_decision_pressure - pre_decision_pressure != incoming_magnitude:
            raise ValueError("common-receipt recovery requires equal OZ magnitudes")
        donors = tuple(p for p in prior if gain * p - p == incoming_magnitude)
        if donors and donors[-1] >= 0.4:
            raise ValueError("every common-receipt pressure must request OZ")
        pressures = tuple(
            _returned_pressure(gain * p, incoming_magnitude) for p in donors
        )
        own = _returned_pressure(gain * pre_decision_pressure, incoming_magnitude)
    if pre_decision_pressure not in donors:
        raise ValueError("decision or receipt is inconsistent with the retained class")
    if own != returned_pressure:
        raise ValueError("post-IL pressure differs from the retained prediction")
    durations, reason = _class_return_durations(entry_form, origin, pressures)
    if not durations:
        return ReceiptRecoveryClock(donors, pressures, None, reason)
    duration = durations[0]
    return ReceiptRecoveryClock(
        donors,
        pressures,
        duration,
        reason,
        durations[1:],
        ReciprocalReturnMemory(donors, pressures, own, entry_form, origin + duration),
    )


def dispersion_refined_pooled_return(
    *,
    stopped: ReceiptRecoveryClock,
    returned_pressure: float,
    dispersion: float,
    entry_form: float,
    origin: float,
) -> ReceiptRecoveryClock:
    """Refine a clock refusal on a unit edge with two possible held pressures.

    Both members observed the same two-point pressure dispersion at the
    just-completed IL. The caller binds each member's scalar to its own
    radius-one record and its unmodified cut. The original shared class
    permits every ordered pairing of its two distinct pressures.
    """
    if not uses_ieee_binary64_rounding():
        raise ValueError("pooled recovery requires nearest-even binary64")
    if stopped.duration is not None or stopped.reason != "unrepresentable_clock":
        raise ValueError("dispersion refinement requires a clock refusal at this cut")
    for label, value in (
        ("returned pressure", returned_pressure),
        ("local dispersion", dispersion),
        ("entry form", entry_form),
        ("origin", origin),
    ):
        represented_fraction(value, label)
    candidates = set(stopped.peer_returned_pressures)
    if (
        len(candidates) != 2
        or not all(0.3 <= p <= 0.5 for p in candidates)
        or returned_pressure not in candidates
        or not 0.3 <= 2 * entry_form < 0.5
        or origin < 0
    ):
        raise ValueError("unsupported two-pressure dispersion preparation")

    compatible = {
        p
        for p in candidates
        if _dispersion_coherence((returned_pressure, p)) == dispersion
    }
    # Distinct represented pressures in this band always give a score
    # strictly below the diagonal score of one on a two-member edge.
    if len(compatible) != 1:
        raise ValueError(
            "local dispersion must identify one of the two partner pressures"
        )

    (peer,) = compatible
    # A distinct mixed score specifies the unordered mixed pair; a diagonal
    # score specifies each receiver's own diagonal. Both members evaluate
    # the same rounded pool for either orientation of the chosen pair.
    rates = (returned_pressure * 0.5, peer * 0.5)
    durations, reason = _stored_return_durations(entry_form, origin, rates, rates)
    donors = tuple(
        donor
        for donor, pressure in zip(
            stopped.donor_pressures, stopped.peer_returned_pressures, strict=True
        )
        if pressure == peer
    )
    pressures = (peer,) * len(donors)
    if not durations:
        return ReceiptRecoveryClock(donors, pressures, None, reason)
    return ReceiptRecoveryClock(donors, pressures, durations[0], reason, durations[1:])


@dataclass(frozen=True, slots=True)
class DispersionAgreement:
    """Local peer possibilities and timings certified for the agreement component."""

    possible_peers: tuple[float, ...]
    compatible_pairs: tuple[tuple[float, float], ...]
    certified_durations: tuple[float, ...]

    @property
    def duration(self) -> float | None:
        """Earliest jointly certified duration, if one exists."""
        return self.certified_durations[0] if self.certified_durations else None


def bounded_dispersion_pooled_return(
    *,
    baseline: ReceiptRecoveryClock,
    returned_pressure: float,
    dispersion: float | Fraction,
    absolute_error: float | Fraction,
    entry_form: float,
    origin: float,
) -> DispersionAgreement:
    """Choose a common recovery time using an independently perturbed IL reading.

    The caller supplies the local baseline from this same held-flow cut.
    Both members know the full three-pressure class and all pairings of it
    are possible. Each receiver knows its own pressure exactly. Its measured
    dispersion may be any real number within the closed absolute-error bound
    of the radius-one stored score, independently of its peer's observation.
    Rational readings and bounds retain their exact value at interval ties.
    """
    if not uses_ieee_binary64_rounding():
        raise ValueError("pooled recovery requires nearest-even binary64")
    for label, value in (
        ("returned pressure", returned_pressure),
        ("entry form", entry_form),
        ("origin", origin),
    ):
        represented_fraction(value, label)
    reading = exact_or_represented_real(dispersion, "local dispersion")
    error = exact_or_represented_real(absolute_error, "absolute error")
    if error < 0:
        raise ValueError("absolute error must be nonnegative")
    pressures = sorted(set(baseline.peer_returned_pressures))
    if (
        len(pressures) != 3
        or not all(0.3 <= p <= 0.5 for p in pressures)
        or returned_pressure not in pressures
        or not 0.3 <= 2 * entry_form < 0.5
        or origin < 0
    ):
        raise ValueError("unsupported three-pressure dispersion preparation")

    scores = {
        pair: Fraction(_dispersion_coherence(pair))
        for pair in combinations_with_replacement(pressures, 2)
    }
    direct = {
        pair
        for pair, score in scores.items()
        if returned_pressure in pair and abs(score - reading) <= error
    }
    if not direct:
        raise ValueError("no partner fits the local dispersion and its error bound")
    peers = {b if a == returned_pressure else a for a, b in direct}

    # Independent errors force agreement even on clean readings if some
    # allowed readings can coincide for a member in two possible pairs.
    # Take the transitive closure before certifying times for that member.
    component = set(direct)
    pending = list(direct)
    while pending:
        pair = pending.pop()
        for other, score in scores.items():
            if (
                other not in component
                and (pair[0] in other or pair[1] in other)
                and abs(scores[pair] - score) <= 2 * error
            ):
                component.add(other)
                pending.append(other)

    duration_sets = []
    for a, b in component:
        rates = (0.5 * a, 0.5 * b)
        durations, _ = _stored_return_durations(entry_form, origin, rates, rates)
        duration_sets.append(set(durations))
    common = duration_sets[0].intersection(*duration_sets[1:])
    return DispersionAgreement(
        tuple(sorted(peers)), tuple(sorted(component)), tuple(sorted(common))
    )
