"""The reading of proportions, executed by the research law.

``run_floor_resonance`` with ``proportion`` writes a relation from the
stored phases and the periods of its two units read in their whole
proportion: the phase of the slower unit is counted as many times as the
whole number of periods of the quicker nearest to its own. The events are
the registered Emission (AL) stages, under live grammar, and the write is a
rule of the research law. The exact model gives the expected events,
conductances and memory, and runs no engine code. A slower unit comes to
emit at every second or third emission of a quicker one, and three units
come to the rhythms 1, 2 and 4, where the write as it stands gives them no
relation.

Research evidence for the floor rule set; the set is not canonical.
"""

import math
import warnings

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_emission_model as model
from tests.operators import _floor_proportions as prop
from tests.operators._floor_pressure_sweep import EVENTS_RATIO as RATIO
from tnfr.research.floor_emission import (
    prepare_floor_units,
    set_capacity_by_total_conductance,
)
from tnfr.research.floor_resonance import run_floor_resonance

SINK = model.RAISED - model.BOOST / RATIO
SPAN = model.RAISED - SINK
GATE = prop.BAND


def _at(angle):
    """Form of a unit at ``angle`` of its free fall, whose turn is one."""
    return SINK + SPAN * math.exp(-angle)


def _units(medium, forms, speeds):
    graph = prepare_floor_units(
        nx.empty_graph(medium.number_of_nodes()),
        coupling=0.0,
        sink=SINK,
        forms=forms,
        boost=model.BOOST,
    )
    set_capacity_by_total_conductance(graph, dict(enumerate(speeds)))
    return graph


def _run(graph, medium, horizon, full, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return run_floor_resonance(
            graph,
            medium=list(medium.edges),
            full=full,
            share=1.0,
            floor=model.FLOOR,
            boost=model.BOOST,
            horizon=horizon,
            step=0.02,
            stage=True,
            gate=GATE,
            **options,
        )


PAIR = nx.path_graph(2)
CASES = [
    # medium, angles, own periods, events and the units of the last instant
    (PAIR, (0.0, 0.1), (1.0, 2.05), 14, (0,)),
    pytest.param(PAIR, (0.0, 0.1), (1.0, 3.08), 30, (0,), marks=pytest.mark.slow),
    pytest.param(
        nx.complete_graph(3),
        (0.0, 0.1, 0.2),
        (1.0, 2.05, 4.2),
        40,
        (0, 1, 2),
        marks=pytest.mark.slow,
    ),
]


@pytest.mark.parametrize("medium, angles, periods, events, last", CASES)
def test_the_reading_of_proportions_in_the_research_law_follows_the_exact_model(
    medium, angles, periods, events, last
):
    size, full = medium.number_of_nodes(), 0.1
    forms = [_at(angle) for angle in angles]
    speeds = [1.0 / period for period in periods]
    support = medium.copy()
    nx.set_edge_attributes(support, 0.0, "weight")
    exact = prop.ProportionStageModel(
        support,
        full=full,
        step=1.0,
        intrinsic=speeds,
        ratio=RATIO,
        band=GATE,
        rhythm=True,
    )
    record, _state = exact.run(forms, events)
    assert record[-1][1] == last
    # The reading acts: the units hold relations, and the slower ones emit
    # at instants of the quickest.
    assert max(relation.max() for relation in exact.relations) > 0.5 * full
    assert sum(len(targets) > 1 for _clock, targets in record) >= 2

    graph = _units(medium, forms, speeds)
    assert graph.graph["GRAMMAR_REJECTION_MODE"] == "raise"
    horizon = record[-1][0] + 0.003
    result = _run(graph, medium, horizon, full, rhythm=True, proportion=True)

    assert result.instants[-1] == len(record) - 1
    between = np.zeros((size, size))
    for place, (clock, targets) in enumerate(record):
        emitted = set()
        for event, instant, rewritten in zip(
            result.events, result.instants, result.rewrites
        ):
            if instant != place:
                continue
            assert event.time == pytest.approx(clock, abs=1e-6)
            emitted.update(event.targets)
            for left, right, _weight, value in rewritten:
                between[left, right] = between[right, left] = value
        assert tuple(sorted(emitted)) == targets
        assert between == pytest.approx(exact.relations[place], abs=5e-6)
    for unit, (since, period) in enumerate(result.memory):
        assert since == pytest.approx(exact.last[unit], abs=1e-6)
        assert period == pytest.approx(exact.period[unit], abs=1e-6)
    assert (result.refusals, result.breaks) == (exact.refusals, exact.breaks)
    # Every occurrence of the run is a registered Emission.
    for unit in range(size):
        assert set(graph.nodes[unit].get("glyph_history", ())) == {"AL"}


def test_the_write_as_it_stands_gives_the_same_pair_no_relation():
    forms = [_at(0.0), _at(0.1)]
    graph = _units(PAIR, forms, (1.0, 1.0 / 2.05))
    result = _run(graph, PAIR, 4.2, 0.1, rhythm=True)
    assert len(result.events) >= 4
    for rewritten in result.rewrites:
        for _left, _right, _weight, value in rewritten:
            assert value == 0.0
    assert not graph.has_edge(0, 1) or graph[0][1]["weight"] == 0.0


def test_the_reading_of_proportions_needs_the_periods_and_excludes_the_words():
    graph = _units(PAIR, [_at(0.0), _at(0.1)], (1.0, 0.5))
    with pytest.raises(ValueError, match="rhythm=True"):
        _run(graph, PAIR, 1.0, 0.1, proportion=True)
    with pytest.raises(ValueError, match="words of the law"):
        _run(graph, PAIR, 1.0, 0.1, rhythm=True, proportion=True, words=True)
    with pytest.raises(TypeError, match="must be Booleans"):
        _run(graph, PAIR, 1.0, 0.1, rhythm=True, proportion=1)
