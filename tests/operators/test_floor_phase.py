"""The phase of the floor rule set: the angle of a form and its own row.

The angle of a unit is a chart of its form, so the form row is a row for
the angles, with a free rate given by the capacity and a coupling given by
the relations. A move of phase is then a move of form. The last tests add a
step of phase toward an emitter, the phase action of the registered
Resonance, and follow what it does to a pair. Everything runs on the exact
model; the phase row is also integrated here on its own.

The row, the chart and the factor of a small lead are proved in the
chapter. The outcomes of the pairs are finite observations.
"""

import math

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_emission_model as model
from tests.operators._floor_group_model import WeightedFloorModel
from tests.operators._floor_phase_model import (
    PhaseStepModel,
    angles,
    consensus_move,
    forms,
    phase_rates,
)
from tnfr.constants.canonical import COUPLING_GENTLE, DELTA_PHI_MAX

QUARTER = DELTA_PHI_MAX / (2.0 * math.pi)
PERIOD = math.log(1.0 / (1.0 - model.RATIO))


def _pair(coupling):
    support = nx.path_graph(2)
    support[0][1]["weight"] = coupling
    return support


def _weighted(size, seed):
    draw = np.random.default_rng(seed)
    support = nx.gnp_random_graph(size, 0.5, seed=seed)
    for left, right in support.edges:
        support[left][right]["weight"] = float(draw.uniform(0.02, 0.2))
    sinks, rates = draw.uniform(0.5, 1.5, size), draw.uniform(0.6, 1.4, size)
    start = model.FLOOR + model.BOOST * draw.uniform(0.05, 0.95, size)
    return WeightedFloorModel(support, sinks=sinks, intrinsic=rates), start


def _growth(coupling, ratio=model.RATIO):
    """Factor of a small lead over one cycle without any step, by Proposition 1."""
    return (
        (1.0 + coupling * ratio)
        * (1.0 - ratio) ** (2.0 * coupling + 1.0)
        / (1.0 - ratio - coupling * ratio)
    )


def test_the_form_row_is_a_row_for_the_angles():
    """Unequal rates, sinks and conductances: the rate of each angle from angles."""
    full, start = _weighted(8, 4)
    turns = angles(full, start)
    from_forms = -full.slope(start) / ((start - full.sink) * full.turn)
    assert phase_rates(full, turns) == pytest.approx(from_forms, abs=1e-12)
    assert forms(full, turns) == pytest.approx(start, abs=1e-12)
    # Without relations each angle advances at its sink rate over the turn.
    alone = WeightedFloorModel(nx.empty_graph(3), sinks=(1, 2, 3), intrinsic=(1, 1, 2))
    assert phase_rates(alone, (0.1, 0.5, 0.9)) == pytest.approx(
        np.array([1.0, 2.0, 6.0]) / alone.turn
    )


@pytest.mark.parametrize("support", [_pair(0.4), nx.cycle_graph(5)])
def test_a_phase_advanced_by_its_row_stays_the_angle_of_the_form(support):
    """RK4 on the phase row with a reset at one turn, against the exact forms."""
    nx.set_edge_attributes(support, 0.4, "weight")
    exact = WeightedFloorModel(support)
    size = len(exact.nodes)
    state = model.FLOOR + model.BOOST * np.linspace(0.15, 0.85, size)
    turns, clock, step = angles(exact, state), 0.0, 0.002
    record, _final = exact.run(state, 3 * size)
    emitted = []
    while len(emitted) < len(record):
        first = phase_rates(exact, turns)
        second = phase_rates(exact, turns + 0.5 * step * first)
        third = phase_rates(exact, turns + 0.5 * step * second)
        fourth = phase_rates(exact, turns + step * third)
        moved = turns + step * (first + 2.0 * second + 2.0 * third + fourth) / 6.0
        if moved.max() < 1.0:
            turns, clock = moved, clock + step
            continue
        # Locate the first full turn inside the step and reset it.
        leader = int(np.argmax((moved - 1.0) / (moved - turns)))
        part = (1.0 - turns[leader]) / (moved[leader] - turns[leader])
        turns = turns + part * (moved - turns)
        clock += part * step
        turns[leader] = 0.0
        emitted.append((clock, leader))
    for (clock, unit), (wanted, targets) in zip(emitted, record):
        assert targets == (unit,)
        assert clock == pytest.approx(wanted, abs=2e-5)


def test_capacity_is_the_angular_rate_at_one_sink_ratio():
    """A unit alone turns at `2 pi` times its capacity over the turn of its fall."""
    alone = nx.empty_graph(1)
    for ratio, equal in ((model.RATIO, False), (1.0 - math.exp(-2.0 * math.pi), True)):
        unit = WeightedFloorModel(alone, sinks=(1.0,), intrinsic=(1.3,), ratio=ratio)
        record, _state = unit.run([model.RAISED], 3)
        period = record[2][0] - record[1][0]
        capacity = 1.3
        assert 2.0 * math.pi / period == pytest.approx(
            2.0 * math.pi * capacity / unit.turn, rel=1e-9
        )
        assert (unit.turn == pytest.approx(2.0 * math.pi)) == equal


def test_a_move_of_phase_is_a_dilation_about_the_sink():
    full, start = _weighted(6, 9)
    turns = angles(full, start)
    for share in (-0.2, 0.07, 0.31):
        moved = full.sink + (start - full.sink) * math.exp(-full.turn * share)
        assert angles(full, moved) == pytest.approx(turns + share, abs=1e-12)
    # A step toward an emitter, which stands at zero, takes the shortest arc.
    assert consensus_move(0.2, [0.0], 0.25, QUARTER) == pytest.approx(-0.05)
    assert consensus_move(0.8, [0.0], 0.25, QUARTER) == pytest.approx(0.05)
    assert consensus_move(0.5, [0.0], 0.25, QUARTER) == 0.0
    # Every related unit inside the gate enters the mean; those outside do not.
    assert consensus_move(0.1, [0.0, 0.2, 0.6], 1.0, QUARTER) == pytest.approx(0.0)
    assert consensus_move(0.9, [0.0, 0.2], 0.5, QUARTER) == pytest.approx(0.05)


@pytest.mark.parametrize("coupling", [0.1, 0.3, 0.45])
@pytest.mark.parametrize("share", [0.0, COUPLING_GENTLE, 0.25])
def test_a_step_of_phase_multiplies_the_growth_of_a_small_lead(coupling, share):
    """One cycle: the factor of Proposition 1 times the square of what is left."""
    pair = PhaseStepModel(_pair(coupling), share=share, gate=QUARTER)
    lead = 1e-6
    state = np.array([model.RAISED - lead, model.RAISED])
    for _ in range(3):
        _elapsed, first, state = pair.event(state)
        _elapsed, second, state = pair.event(state)
        assert (first, second) == ((0,), (1,))
        after = model.RAISED - state[0]
        assert after / lead == pytest.approx(
            _growth(coupling) * (1.0 - share) ** 2, rel=2e-4
        )
        lead = after


def test_the_phase_step_of_resonance_holds_a_close_pair_below_a_derived_coupling():
    """The registered share, a quarter of `1/pi`, against the factor of a cycle."""
    share = COUPLING_GENTLE
    kept = (1.0 - share) ** 2
    assert _growth(0.42) * kept < 1.0 < _growth(0.45) * kept

    def tail(coupling, lead):
        pair = PhaseStepModel(_pair(coupling), share=share, gate=QUARTER)
        state = np.array([model.FLOOR + lead * model.BOOST, model.RAISED])
        record, _state = pair.run(state, 3000)
        return record[-4:]

    together = tail(0.3, 0.02)
    assert all(targets == (0, 1) for _clock, targets in together)
    assert together[-1][0] - together[-2][0] == pytest.approx(PERIOD, rel=1e-9)
    # Started apart, the same pair keeps its alternation: two states.
    apart = tail(0.3, 0.2)
    assert [targets for _clock, targets in apart[-2:]] in ([(0,), (1,)], [(1,), (0,)])
    spans = np.diff([clock for clock, _targets in apart])
    assert spans == pytest.approx([spans[0]] * 3, rel=1e-6)
    # Beyond the derived coupling a close pair does not end together. It
    # locks at a short lag inside the gate.
    beyond = tail(0.6, 0.02)
    assert all(len(targets) == 1 for _clock, targets in beyond)
    spans = np.diff([clock for clock, _targets in beyond])
    assert min(spans) / (spans[0] + spans[1]) < QUARTER
