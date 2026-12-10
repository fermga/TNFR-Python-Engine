"""The memory of emissions and its gate, executed by the research law.

``run_floor_resonance`` with ``stage`` keeps for every unit the time of its
last emission and the period that it holds, and writes the stored phase of a
unit that has emitted from that memory: its stage, as a share of a full
turn. Every emission is the registered Emission (AL) under live grammar, and
the weight of a pair is read with the registered phase affinity. With a
``gate`` a unit takes the time since its last emission as its period only
inside that share of a turn before the end of its own cycle. The exact model
gives the expected events, conductances and memory and runs no engine code.

Research evidence for the floor rule set; the set is not canonical. The
memory and its gate are rules of the research law: no registered operator
keeps them, and the registered Mutation (ZHIR) is not executed.
"""

import math
import warnings

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_emission_model as model
from tests.operators import _floor_stage_units as stage
from tests.operators._floor_pressure_sweep import EVENTS_RATIO as RATIO
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_THETA
from tnfr.research.floor_emission import (
    prepare_floor_units,
    set_capacity_by_total_conductance,
)
from tnfr.research.floor_resonance import run_floor_resonance

SINK = model.RAISED - model.BOOST / RATIO
SPAN = model.RAISED - SINK


def _at(angle):
    """Form of a unit at ``angle`` of its free fall, whose turn is one."""
    return SINK + SPAN * math.exp(-angle)


def _units(medium, forms, rates, begin):
    related = medium if begin > 0.0 else nx.empty_graph(medium.number_of_nodes())
    graph = prepare_floor_units(
        related, coupling=begin, sink=SINK, forms=forms, boost=model.BOOST
    )
    set_capacity_by_total_conductance(graph, dict(enumerate(rates)))
    return graph


def _run(graph, medium, horizon, full, share, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return run_floor_resonance(
            graph,
            medium=list(medium.edges),
            full=full,
            share=share,
            floor=model.FLOOR,
            boost=model.BOOST,
            horizon=horizon,
            step=0.02,
            **options,
        )


CASES = [
    # medium, angles, rates, full, share, conductance at the start, events,
    # gate, and whether the write reads the held periods
    (nx.path_graph(2), (0.0, 0.1), (1.0, 1.0), 0.3, 1.0, 0.0, 8, None, False),
    (nx.path_graph(2), (0.0, 0.0), (1.0, 0.95), 0.3, 0.3, 0.3, 14, None, False),
    (nx.path_graph(2), (0.0, 0.0), (1.0, 0.6), 0.9, 1.0, 0.9, 12, 0.25, False),
    (nx.path_graph(2), (0.0, 0.0), (1.0, 0.6), 0.9, 0.3, 0.9, 12, 0.25, True),
    (nx.path_graph(2), (0.0, 0.05), (1.0, 0.93), 0.3, 1.0, 0.0, 12, 0.25, True),
    pytest.param(
        nx.complete_graph(4),
        (0.0, 0.1, 0.45, 0.6),
        (1.0, 0.92, 0.85, 0.7),
        0.3,
        0.3,
        0.0,
        16,
        None,
        False,
        marks=pytest.mark.slow,
    ),
    pytest.param(
        nx.complete_graph(5),
        (0.0, 0.0, 0.0, 0.0, 0.0),
        (1.0, 0.9, 0.8, 0.7, 0.6),
        0.3,
        1.0,
        0.3,
        16,
        0.25,
        False,
        marks=pytest.mark.slow,
    ),
    pytest.param(
        nx.complete_graph(5),
        (0.0, 0.0, 0.0, 0.0, 0.0),
        (1.0, 0.9, 0.8, 0.7, 0.6),
        0.3,
        1.0,
        0.3,
        16,
        0.25,
        True,
        marks=pytest.mark.slow,
    ),
]


@pytest.mark.parametrize(
    "medium, angles, rates, full, share, begin, events, gate, rhythm", CASES
)
def test_the_memory_in_the_research_law_follows_the_exact_model(
    medium, angles, rates, full, share, begin, events, gate, rhythm
):
    size = medium.number_of_nodes()
    forms = [_at(angle) for angle in angles]
    support = medium.copy()
    nx.set_edge_attributes(support, begin, "weight")
    exact = stage.StageRelationModel(
        support,
        full=full,
        step=share,
        intrinsic=rates,
        ratio=RATIO,
        band=gate,
        rhythm=rhythm,
    )
    record, _state = exact.run(forms, events)

    graph = _units(medium, forms, rates, begin)
    assert graph.graph["GRAMMAR_REJECTION_MODE"] == "raise"
    options = {"stage": True, "rhythm": rhythm}
    if gate is not None:
        options["gate"] = gate
    result = _run(graph, medium, record[-1][0] + 0.003, full, share, **options)

    assert result.instants[-1] == len(record) - 1
    between = np.zeros((size, size))
    for left, right, weight in support.edges(data="weight"):
        between[left, right] = between[right, left] = weight
    for place, (clock, targets) in enumerate(record):
        emitted = set()
        for event, instant, rewritten in zip(
            result.events, result.instants, result.rewrites
        ):
            if instant != place:
                continue
            assert event.time == pytest.approx(clock, abs=1e-7)
            emitted.update(event.targets)
            for left, right, _weight, value in rewritten:
                between[left, right] = between[right, left] = value
        assert tuple(sorted(emitted)) == targets
        assert between == pytest.approx(exact.relations[place], abs=5e-6)
    for unit, (since, period) in enumerate(result.memory):
        if math.isnan(exact.last[unit]):
            assert since is None
        else:
            assert since == pytest.approx(exact.last[unit], abs=1e-7)
        assert period == pytest.approx(exact.period[unit], abs=1e-6)
    assert (result.refusals, result.breaks) == (exact.refusals, exact.breaks)
    if gate is not None and not rhythm:
        assert result.refusals > 0


def test_the_stored_phase_of_a_unit_that_has_emitted_is_its_stage():
    """Two unrelated units of rates 1 and 0.8, the second 0.3 of a turn ahead."""
    medium = nx.empty_graph(2)
    graph = _units(medium, [_at(0.0), _at(0.3)], (1.0, 0.8), 0.0)
    result = _run(graph, medium, 2.9, 0.3, 1.0, stage=True)
    times = [(round(event.time, 5), event.targets) for event in result.events]
    assert times == [(0.875, (1,)), (1.0, (0,)), (2.0, (0,)), (2.125, (1,))]
    # Each unit holds its last emission and the time between its last two.
    assert result.memory[0] == (pytest.approx(2.0, abs=1e-6), pytest.approx(1.0))
    assert result.memory[1] == (pytest.approx(2.125, abs=1e-6), pytest.approx(1.25))
    assert (result.refusals, result.breaks) == (0, 0)
    # The phases of the last instant were written before its rise: the first
    # unit stood an eighth of its period after its emission, and the second
    # at the end of the period that it has alone.
    first = float(get_attr(graph.nodes[0], ALIAS_THETA, 0.0))
    second = float(get_attr(graph.nodes[1], ALIAS_THETA, 0.0))
    assert first == pytest.approx(math.tau * 0.125, abs=1e-5)
    assert min(second, math.tau - second) < 1e-5


def test_the_gate_needs_the_memory_and_a_share_of_a_turn():
    medium = nx.path_graph(2)
    graph = _units(medium, [_at(0.0), _at(0.3)], (1.0, 0.8), 0.0)
    with pytest.raises(ValueError, match="gate needs the memory"):
        _run(graph, medium, 1.0, 0.3, 1.0, gate=0.25)
    with pytest.raises(ValueError, match="gate must lie"):
        _run(graph, medium, 1.0, 0.3, 1.0, stage=True, gate=0.75)
    with pytest.raises(TypeError, match="must be Booleans"):
        _run(graph, medium, 1.0, 0.3, 1.0, stage=1)
    with pytest.raises(ValueError, match="rhythm needs the memory"):
        _run(graph, medium, 1.0, 0.3, 1.0, rhythm=True)
