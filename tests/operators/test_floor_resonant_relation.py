"""A relation that follows the resonance of its two units, on a pair.

Under the floor on pressure and at the adopted sink ratio, the conductance
of a relation is rewritten after the emissions of an instant. It moves by a
share toward its full value times the weight of the angle between its two
units, read before the rises. The weight is the registered phase affinity
above its value at the bound of U3. The exact model runs no engine code.

The state of rest of a pair and its independence of the share are proved in
the chapter. That the pair reaches it is a finite observation at the stated
starts.
"""

import math

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_emission_model as model
from tests.operators import _floor_resonant_relation_model as resonant
from tests.operators._floor_pressure_sweep import EVENTS_RATIO, estimate
from tnfr.constants.canonical import DELTA_PHI_MAX
from tnfr.metrics.phase_compatibility import compute_phase_coupling_strength

RATIO = EVENTS_RATIO
SINK = model.RAISED - model.BOOST / RATIO
SPAN = model.RAISED - SINK


def _at(angle):
    """Form of a unit at ``angle`` of its free fall, whose turn is one."""
    return SINK + SPAN * math.exp(-angle)


def _pair(full, begin, slower=0.0, step=1.0):
    support = nx.path_graph(2)
    support[0][1]["weight"] = begin
    return resonant.ResonantRelationModel(
        support, full=full, step=step, intrinsic=(1.0, 1.0 - slower), ratio=RATIO
    )


def _gap(system, state):
    turns = system.angles(state)
    gap = abs(turns[0] - turns[1]) % 1.0
    return min(gap, 1.0 - gap)


def test_the_weight_is_the_registered_affinity_above_the_bound_of_u3():
    """One at equal angles, and zero from a quarter turn."""
    assert resonant.GATE == pytest.approx(DELTA_PHI_MAX / (2.0 * math.pi))
    for apart in (0.0, 0.05, 0.1, 0.2, 0.25, 0.3, 0.5):
        affinity = compute_phase_coupling_strength(0.0, 2.0 * math.pi * apart)
        assert resonant.weight(apart) == pytest.approx(
            max(0.0, 2.0 * affinity - 1.0), abs=1e-12
        )
    assert resonant.weight(0.0) == 1.0 and resonant.weight(0.25) == 0.0


@pytest.mark.parametrize("full, step", [(0.1, 1.0), (0.3, 0.3), (0.3, 0.1)])
def test_unrelated_equal_units_end_together_exactly_inside_the_quarter_turn(full, step):
    """The relation grows to its full value, or stays at nothing."""
    for angle, together in (
        (0.05, True),
        (0.24, True),
        (0.26, False),
        (0.5, False),
        (0.74, False),
        (0.76, True),
    ):
        system = _pair(full, 0.0, step=step)
        record, state = system.run((model.RAISED, _at(angle)), 300)
        relation = float(system.between[0, 1])
        if together:
            assert relation == pytest.approx(full, abs=1e-9)
            assert all(emitted == (0, 1) for _clock, emitted in record[-8:])
            assert _gap(system, state) < 1e-9
        else:
            # No relation is ever written, and the offset is kept.
            assert relation == 0.0
            assert all(len(emitted) == 1 for _clock, emitted in record)
            assert _gap(system, state) == pytest.approx(
                min(angle, 1.0 - angle), abs=1e-9
            )


def test_a_slower_step_lets_a_relation_hold_units_that_start_further_apart():
    """The share of a step is the memory of the relation."""
    outcomes = {}
    for step in (1.0, 0.3, 0.1):
        system = _pair(0.3, 0.3, step=step)
        record, _state = system.run((model.RAISED, _at(0.4)), 300)
        outcomes[step] = (
            record[-1][1] == (0, 1),
            round(float(system.between[0, 1]), 6),
        )
    assert outcomes == {1.0: (False, 0.0), 0.3: (True, 0.3), 0.1: (True, 0.3)}
    # Half a turn apart the relation is lost at every step tried.
    for step in (1.0, 0.3, 0.1):
        system = _pair(0.3, 0.3, step=step)
        system.run((model.RAISED, _at(0.5)), 300)
        assert system.between[0, 1] < 1e-9


@pytest.mark.parametrize(
    "full, slower, rest",
    [(0.3, 0.05, 0.2370), (0.3, 0.1, 0.1536), (0.1, 0.03, 0.0838)],
)
def test_the_relation_of_unequal_units_rests_below_its_full_value(full, slower, rest):
    """At the conductance that the state of rest gives, whatever the step."""
    solved = resonant.resting_relation(slower, full, RATIO)
    assert solved == pytest.approx(rest, abs=1e-4) and solved < full
    apart, angle, fits = resonant.locked_pair(slower, solved, RATIO)
    assert fits and solved == pytest.approx(full * resonant.weight(angle), abs=1e-9)
    for step in (1.0, 0.3, 0.1):
        system = _pair(full, full, slower=slower, step=step)
        record, state = system.run((model.RAISED, model.RAISED), 400)
        assert all(emitted == (0, 1) for _clock, emitted in record[-40:])
        assert float(system.between[0, 1]) == pytest.approx(solved, abs=1e-7)
        assert state[1] - state[0] == pytest.approx(apart, abs=1e-7)
    # To first order in the slowdown, with a turn of one.
    guess = full
    for _ in range(200):
        guess = full * (1.0 - 4.0 * slower / (1.0 - math.exp(-(1.0 + 2.0 * guess))))
    assert guess < solved and guess == pytest.approx(solved, rel=0.15)


@pytest.mark.parametrize("full, edge", [(0.1, 0.0647), (0.3, 0.1157)])
def test_beyond_a_derived_slowdown_the_relation_has_no_state_of_rest(full, edge):
    """It is smaller than what a held relation holds, and below a quarter."""
    assert resonant.resting_relation(edge - 0.002, full, RATIO) is not None
    assert resonant.resting_relation(edge + 0.002, full, RATIO) is None
    assert edge < 0.25 and edge < 0.7 * estimate(RATIO, full)

    held = _pair(full, full, slower=0.97 * edge)
    record, _state = held.run((model.RAISED, model.RAISED), 400)
    assert all(emitted == (0, 1) for _clock, emitted in record[-40:])
    lost = _pair(full, full, slower=1.05 * edge)
    record, _state = lost.run((model.RAISED, model.RAISED), 800)
    tail = [emitted for _clock, emitted in record[-400:]]
    assert sum(len(emitted) == 2 for emitted in tail) < 400
    assert sum(0 in emitted for emitted in tail) > sum(1 in emitted for emitted in tail)
    # The relation then comes and goes with the angle of the two units.
    relations = np.array([float(written[0, 1]) for written in lost.relations[-400:]])
    assert relations.min() < 1e-9 and relations.max() > 0.2 * full


@pytest.mark.slow
@pytest.mark.parametrize(
    "full, adopted, half, at_the_window",
    [
        (0.1, 0.0647, 0.0463, True),
        (0.3, 0.1157, 0.0869, True),
        (0.9, 0.1683, 0.1316, False),
    ],
)
def test_the_largest_slowdown_of_a_relation_that_follows_resonance(
    full, adopted, half, at_the_window
):
    """By bisection, at the adopted ratio and at one half."""
    edge = resonant.largest_slowdown(full, RATIO)
    assert edge == pytest.approx(adopted, abs=2e-4)
    assert resonant.largest_slowdown(full, 0.5) == pytest.approx(half, abs=2e-4)
    assert edge < 0.25 and edge < 0.7 * estimate(RATIO, full)
    # Up to a full value of 0.3 the branch ends where the difference of a
    # joint emission fills the window. At 0.9 it ends before, where the
    # state of rest stops existing.
    relation = resonant.resting_relation(edge - 2e-5, full, RATIO)
    apart, angle, fits = resonant.locked_pair(edge - 2e-5, relation, RATIO)
    filled = apart / (relation * model.BOOST / (1.0 + 2.0 * relation))
    assert fits and 0.2 < resonant.weight(angle) < 0.7
    if at_the_window:
        assert filled == pytest.approx(1.0, abs=5e-3)
    else:
        assert 0.6 < filled < 0.9
