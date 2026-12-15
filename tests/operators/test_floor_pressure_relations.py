"""Relations and events of the set under the floor on pressure.

The conductance law, the holding event and a Coherence after each Emission,
examined when the floor of a unit reads its pressure. The numerical model
advances forms and conductances in plain arithmetic and the exact model
solves the flow in closed form; neither runs engine code.

The identities of Coherence are proved in the chapter. The outcomes of the
conductance law and of the holding event are finite observations at the
stated parameters.
"""

import math

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_conductance_model as law
from tests.operators import _floor_emission_model as model
from tests.operators._floor_pressure_model import PressureFloorModel

SPAN = model.RAISED - model.SINK
HEIGHT = model.FLOOR - model.SINK
PERIOD = math.log(SPAN / HEIGHT)
KEEP = math.pi / (math.pi + 1.0)
PAIR = law.complete(2)


def _law(gain, slower, horizon, lead=1.0, rate=0.5, start=0.3):
    """Run a pair under the conductance law; return its tail and its relation."""
    system = law.ConductanceModel(
        PAIR, rate=rate, gain=gain, row="sum", share=1.0, intrinsic=(1.0, 1.0 - slower)
    )
    forms = np.array([model.FLOOR + lead * model.BOOST, model.RAISED])
    record, forms, held = system.run(forms, start * PAIR, horizon)
    tail = [units for clock, units in record if clock > horizon - 30.0]
    return tail, float(held[0, 1]), float(abs(forms[0] - forms[1]))


def test_the_relation_of_two_equal_units_starves_once_they_emit_together():
    for gain in (0.5, 2.0):
        tail, relation, apart = _law(gain, 0.0, 60.0, lead=0.5)
        assert all(units == (0, 1) for units in tail)
        assert relation < 1e-10 and apart < 1e-9


def test_the_relation_of_two_unequal_units_rests_at_what_holds_them():
    """At a gain of four the relation grows with the slowdown and holds the pair."""
    relations = []
    for slower in (0.05, 0.1, 0.2):
        tail, relation, _apart = _law(4.0, slower, 300.0)
        assert all(units == (0, 1) for units in tail)
        relations.append(relation)
    assert relations == pytest.approx([0.122, 0.222, 0.400], abs=3e-3)
    # At a gain of two the relation it keeps is too weak for a joint emission.
    tail, relation, _apart = _law(2.0, 0.05, 300.0)
    assert not any(units == (0, 1) for units in tail) and relation < 0.1
    fast = sum(0 in units for units in tail)
    assert fast == sum(1 in units for units in tail)
    tail, _relation, _apart = _law(1.0, 0.2, 300.0)
    assert sum(0 in units for units in tail) > sum(1 in units for units in tail) + 5


def _held_pair(coupling, slower, window):
    system = law.ConductanceModel(
        PAIR,
        rate=0.0,
        gain=0.0,
        row="sum",
        share=1.0,
        window=window,
        intrinsic=(1.0, 1.0 - slower),
    )
    forms = np.array([model.RAISED, model.RAISED])
    record, forms, _held = system.run(forms, coupling * PAIR, 40.0)
    return record, system.taken, forms


def test_the_holding_event_still_widens_the_tolerance_at_a_weak_coupling():
    """A slowdown beyond the tolerance of the floor and inside a quarter."""
    record, taken, _forms = _held_pair(0.1, 0.15, None)
    counts = [sum(unit in units for _clock, units in record) for unit in (0, 1)]
    assert counts[0] > counts[1] and not taken

    record, taken, forms = _held_pair(0.1, 0.15, 0.25)
    # The faster unit leads every event and the slower takes its form.
    assert all(units == (0,) for _clock, units in record[5:])
    assert len(taken) >= len(record) - 5
    assert record[-1][0] - record[-2][0] == pytest.approx(PERIOD, rel=0.02)
    assert abs(forms[0] - forms[1]) < 0.1 * model.BOOST


def test_an_emission_followed_by_coherence_is_an_emission_at_a_smaller_ratio():
    """For a unit alone the write of pressure shortens the fall that follows."""
    alone = PressureFloorModel(nx.empty_graph(1))
    state = np.array([model.SINK + KEEP * SPAN])
    elapsed, emitted, _state = alone.event(state)
    assert emitted == (0,)
    ratio = 1.0 - (1.0 - model.RATIO) / KEEP
    assert elapsed == pytest.approx(math.log(1.0 / (1.0 - ratio)), rel=1e-9)
    assert elapsed == pytest.approx(PERIOD - math.log(1.0 / KEEP), rel=1e-9)


@pytest.mark.parametrize("coupling", [0.1, 0.3, 0.9])
def test_coherence_of_a_pair_after_a_joint_emission(coupling):
    """Mean and difference of the two heights, and the contraction of a cycle."""
    support = nx.path_graph(2)
    support[0][1]["weight"] = coupling
    pair = PressureFloorModel(support)

    def cohere(state):
        heights = state - model.SINK
        rest = coupling * heights[::-1] / (1.0 + coupling)
        return model.SINK + rest + KEEP * (heights - rest)

    apart = 1e-4
    state = np.array([model.RAISED + apart, model.RAISED])
    moved = cohere(state)
    mean = (KEEP + coupling) / (1.0 + coupling)
    narrow = (KEEP * (1.0 + 2.0 * coupling) - coupling) / (1.0 + coupling)
    assert moved.mean() - model.SINK == pytest.approx(
        mean * (state.mean() - model.SINK), rel=1e-12
    )
    assert moved[0] - moved[1] == pytest.approx(narrow * apart, rel=1e-9)

    # One cycle with the move against one cycle without it.
    def cycle(with_coherence):
        current = cohere(state) if with_coherence else state
        _elapsed, emitted, after = pair.event(current)
        assert emitted == (0, 1)
        return (after[0] - after[1]) / apart

    plain, cohered = cycle(False), cycle(True)
    derived = narrow * ((1.0 + coupling) / (KEEP + coupling)) ** (1.0 + 2.0 * coupling)
    assert cohered / plain == pytest.approx(derived, rel=1e-3)
    assert 2.0 * KEEP - 1.0 < cohered / plain < 1.0
