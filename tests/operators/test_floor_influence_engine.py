"""The average of a unit with no relation, executed by the research law.

Three units on a triangle emit a third of a period apart and hold no
relation, so each is alone between two instants and the emissions of the two
others step its rate. ``run_floor_resonance`` runs them twice with the
exchange and the memory: in the second run one unit starts a share of its
turn down its fall. The move of every later emission is the average that
the chapter on the bound derives, of the last move of the unit and of the
moves of its two pairs in the order in which they emitted, and a difference
of two gaps shrinks by the reciprocal of the rise to the third power in each
period. The average is exact for a move of any size while the order of the
emissions stays, so it is read here on a move of two hundredths of a turn.

Each emission executes the registered Emission (AL). At each step of the
exchange the unit that did not emit executes the registered Expansion (VAL)
at the registered rise, with its form part off, and then the registered
Coherence (IL), and the emitter the registered Silence (SHA) at the
reciprocal factor, all under live grammar.

Research evidence for the floor rule set; the set is not canonical. The
exchange and the memory are rules of the research law.
"""

import math
import warnings

import networkx as nx
import pytest

from tests.operators import _floor_emission_model as model
from tests.operators import _floor_influence as influence
from tests.operators import _floor_rate_exchange as rates
from tests.operators._floor_pressure_sweep import EVENTS_RATIO as RATIO
from tnfr.research.floor_emission import (
    prepare_floor_units,
    set_capacity_by_total_conductance,
)
from tnfr.research.floor_resonance import run_floor_resonance

SINK = model.RAISED - model.BOOST / RATIO
SPAN = model.RAISED - SINK
RISE = rates.RISE
# The gap of three units of one rate that take turns, in their own time.
GAP = 1.0 / (1.0 + RISE + RISE**2)


def _at(angle):
    """Form of a unit at ``angle`` of its free fall, whose turn is one."""
    return SINK + SPAN * math.exp(-angle)


def _triangle(ahead, cycles):
    """The three units in turn, the first one ``ahead`` down its fall."""
    medium = nx.cycle_graph(3)
    # The unit 0 has just emitted. The unit 1 emits next: it has seen the two
    # others emit since its own emission, and the unit 2 has seen one.
    angles = [ahead, GAP * (1.0 + RISE), GAP]
    speeds = [1.0, RISE**2, RISE]
    graph = prepare_floor_units(
        nx.empty_graph(3),
        coupling=0.0,
        sink=SINK,
        forms=[_at(angle) for angle in angles],
        boost=model.BOOST,
    )
    set_capacity_by_total_conductance(graph, dict(enumerate(speeds)))
    memory = {0: (0.0, 3.0 * GAP), 1: (-2.0 * GAP, 3.0 * GAP), 2: (-GAP, 3.0 * GAP)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = run_floor_resonance(
            graph,
            medium=list(medium.edges),
            full=0.1,
            share=0.1,
            floor=model.FLOOR,
            boost=model.BOOST,
            horizon=cycles * 3.0 * GAP,
            step=0.02,
            stage=True,
            gate=rates.GATE,
            rhythm=True,
            exchange=RISE,
            memory=memory,
        )
    return graph, medium, result


@pytest.mark.parametrize(
    "ahead, cycles", [(0.02, 3.2), pytest.param(-0.02, 4.2, marks=pytest.mark.slow)]
)
def test_the_move_of_an_emission_in_the_research_law_is_the_average(ahead, cycles):
    graph, medium, base = _triangle(0.0, cycles)
    _other, _medium, moved = _triangle(ahead, cycles)
    count = int(cycles) * 3
    turn = [(1,), (2,), (0,)]
    assert [event.targets for event in base.events] == turn * int(cycles)
    assert [event.targets for event in moved.events] == turn * int(cycles)
    # The three hold no relation in either run, and no unit refuses a period.
    assert base.relations == () and moved.relations == ()
    assert (base.refusals, moved.refusals) == (0, 0)
    for place, event in enumerate(base.events):
        assert event.time == pytest.approx((place + 1) * GAP, abs=1e-6)
    moves = [
        later.time - sooner.time for sooner, later in zip(base.events, moved.events)
    ]
    # The two emissions before that of the unit 0 stay where they were, and
    # its own comes sooner by its start, at the rate that it then has.
    assert moves[:2] == pytest.approx([0.0, 0.0], abs=1e-9)
    assert moves[2] == pytest.approx(-ahead / RISE**2, rel=1e-6)
    last, since, read = {}, {unit: [] for unit in range(3)}, 0
    for event, move in zip(base.events, moves):
        (unit,) = event.targets
        if unit in last and len(since[unit]) == 2:
            told = float(influence.averaged(last[unit], since[unit]))
            assert move == pytest.approx(told, abs=1e-9)
            read += 1
        last[unit], since[unit] = move, []
        for other in medium[unit]:
            since[other].append(move)
    # Every emission but the first one of each unit is set against it.
    assert read == count - 3
    # Each of the two others first takes the share of the last pair to emit.
    kept, (early, late) = influence.weights(2)
    assert moves[3] == pytest.approx(late * moves[2], abs=1e-9)
    assert moves[4] == pytest.approx(early * moves[2] + late * moves[3], abs=1e-9)
    assert moves[5] == pytest.approx(
        kept * moves[2] + early * moves[3] + late * moves[4], abs=1e-9
    )
    # No later move is larger than the first one.
    assert max(abs(move) for move in moves[3:]) < abs(moves[2])
    if cycles > 4.0:
        # A difference of two gaps shrinks by the rise to minus three a period.
        gaps = [later - sooner for sooner, later in zip(moves, moves[1:])]
        assert gaps[4] / gaps[1] == pytest.approx(RISE**-3, rel=1e-6)
        assert gaps[8] / gaps[5] == pytest.approx(RISE**-3, rel=1e-6)
    # The registered stages ran under the live grammar.
    history = list(graph.nodes[0].get("glyph_history", ()))
    assert history[-2:] == ["AL", "SHA"]
    assert {"VAL", "IL"} <= set(graph.nodes[1].get("glyph_history", ()))
