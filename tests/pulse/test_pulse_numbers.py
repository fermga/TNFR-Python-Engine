"""The numbers of the pulse law, and where pi stands in them.

The flow of the law is of first order, so its own constant is e: the sink
ratio is ``1 - 1/e``. Every angle of the law is a share of a turn. The
exact models of the set, which run no engine code, hold the quarter turn
as 0.25 and read pi in one number, the registered rise of the exchange.

A lead, held here as arithmetic and no result: the tolerance of one step
of the exchange and the sum of relations at which the wave holds a unit
that far are equal at one rise, a number built from e alone, and the
registered rise lies 3.4 parts in ten thousand of its step from it.
"""

import math

import pytest

import tnfr.pulse as pulse
from tests.operators import _floor_rate_exchange as rates
from tests.operators import _floor_resonant_relation_model as relation
from tests.operators import _floor_supplied_numbers as numbers
from tnfr.constants.canonical import DELTA_PHI_MAX, VAL_SCALE_FACTOR


def test_the_law_reads_angles_in_turns_and_pi_in_one_supplied_number():
    assert pulse.SINK_RATIO == 1.0 - 1.0 / math.e
    # A quarter of a turn: the registered bound of U3 is that quarter in
    # radians, and the exact models hold it as a share of a turn.
    assert relation.GATE == 0.25 == pulse.QUARTER_TURN
    assert DELTA_PHI_MAX == math.pi / 2.0 == pulse.QUARTER_TURN * math.tau
    # The one number in which the exact models read pi.
    assert rates.RISE is VAL_SCALE_FACTOR
    assert pulse.REGISTERED_RISE == VAL_SCALE_FACTOR == 1.0 + 1.0 / (4.0 * math.pi)


def test_the_full_conductance_of_the_set_holds_as_far_as_the_gate():
    """The wave of one relation and the gate tolerate alike, since 2026-12-15."""
    full = pulse.FULL_CONDUCTANCE
    assert full == pytest.approx(numbers.relations_at(1.0 - pulse.QUARTER_TURN))
    assert full == pytest.approx(0.3132784, abs=5e-8)
    owned = numbers.tolerances(relations=full)
    assert owned["wave"] == pytest.approx(owned["gate"]) == pytest.approx(0.25)
    # One step of the exchange stays the registered step of Expansion: the
    # set holds two tolerances, that of its relations and that of a step.
    assert owned["exchange"] == pytest.approx(1.0 - 1.0 / pulse.REGISTERED_RISE)
    assert owned["exchange"] < 0.08
    # At that full conductance the wave of more units would hold further
    # than the gate lets a unit take a period, and below it one relation
    # holds less far: it is the least at which the gate is the edge of a
    # unit for every number of units that open it.
    edge = 1.0 - pulse.QUARTER_TURN

    def wave(total):
        return math.log(1.0 + 1.0 / (1.0 / (math.e - 1.0) + total))

    assert wave(full) == pytest.approx(edge, abs=1e-12)
    assert all(wave(count * full) < edge for count in (2, 3, 6))
    assert wave(0.99 * full) > edge


def test_the_wave_edge_is_built_from_e_alone():
    for edge in (0.5, 0.75, 0.9262883, 1.0):
        assert numbers.relations_at(edge) == pytest.approx(
            1.0 / math.expm1(edge) - 1.0 / (math.e - 1.0), abs=1e-15
        )
    assert numbers.relations_at(1.0) == 0.0


def test_the_two_tolerances_of_a_rate_meet_near_the_registered_rise():
    def gap(tolerance):
        """Wave edge at ``1 - tolerance`` minus the tolerance itself."""
        return numbers.relations_at(1.0 - tolerance) - tolerance

    low, high = 0.01, 0.2
    assert gap(low) < 0.0 < gap(high)
    for _ in range(200):
        middle = 0.5 * (low + high)
        if gap(middle) < 0.0:
            low = middle
        else:
            high = middle
    point = 0.5 * (low + high)
    assert point == pytest.approx(0.07373489, abs=5e-9)
    rise = 1.0 / (1.0 - point)
    assert rise == pytest.approx(1.07960452, abs=5e-9)

    # The registered step of Expansion lies 3.4 parts in ten thousand below
    # the step of that point, and the rises differ by 2.5 parts in 100,000.
    registered = pulse.REGISTERED_RISE
    assert (rise - 1.0) / (registered - 1.0) - 1.0 == pytest.approx(3.4e-4, abs=1e-5)
    assert rise / registered - 1.0 == pytest.approx(2.5e-5, abs=1e-6)
    # At the registered rise itself the two tolerances differ by under three
    # parts in 100,000.
    step = 1.0 - 1.0 / registered
    wave = numbers.relations_at(1.0 / registered)
    assert step == pytest.approx(0.073712, abs=5e-7)
    assert abs(wave / step - 1.0) < 3e-5
