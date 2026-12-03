"""The phase of the floor rule set in the research law.

With a declared consensus the research law carries the angle of every unit
as its stored phase. After an emission a unit inside the U3 limit of an
emitter executes the registered Coupling on its relations, which moves its
stored phase, and the law moves its form by the dilation that keeps the
form the chart of the phase. The exact model gives the expected values and
runs no engine code.

The last tests execute the registered Resonance, Transition and Mutation
stages on that phase and commit their moves in the same way. They record
what each stage then does to the rhythm of a unit.
"""

import math
import warnings

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_emission_model as model
from tests.operators._floor_phase_model import PhaseStepModel, angles
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_EPI, ALIAS_THETA, ALIAS_VF
from tnfr.constants.canonical import (
    COUPLING_FINE,
    COUPLING_GENTLE,
    COUPLING_MODERATE,
    DELTA_PHI_MAX,
    UM_THETA_PUSH,
)
from tnfr.dynamics.dnfr import default_compute_delta_nfr
from tnfr.operators.coherence import Coherence
from tnfr.operators.coupling import Coupling
from tnfr.operators.emission import Emission
from tnfr.operators.expansion import Expansion
from tnfr.operators.mutation import Mutation
from tnfr.operators.network_stage import (
    execute_coupling_stage,
    execute_neighbor_stage,
    execute_pointwise_stage,
)
from tnfr.operators.resonance import Resonance
from tnfr.operators.transition import Transition
from tnfr.research.floor_emission import (
    commit_floor_phases,
    prepare_floor_units,
    run_floor_emission,
    write_floor_phases,
)

QUARTER = DELTA_PHI_MAX / (2.0 * math.pi)
REFRESH = {"compute_delta_nfr": default_compute_delta_nfr}
PHASE_ONLY = {
    "UM_BIDIRECTIONAL": False,
    "UM_FUNCTIONAL_LINKS": False,
    "UM_STABILIZE_DNFR": False,
    "UM_SYNC_VF": False,
}


def _at(turn, sink=model.SINK, raised=model.RAISED):
    """Form of a unit that has covered ``turn`` of its fall, at ``rho = 1/2``."""
    return sink + (raised - sink) * 0.5**turn


def _units(support, coupling, forms, sink=model.SINK):
    graph = prepare_floor_units(
        support, coupling=coupling, sink=sink, forms=list(forms), boost=model.BOOST
    )
    graph.graph["RANDOM_SEED"] = 3
    return graph


def _state(graph, node):
    data = graph.nodes[node]
    return tuple(
        get_attr(data, alias, 0.0) for alias in (ALIAS_EPI, ALIAS_VF, ALIAS_THETA)
    )


def _quiet(call, *args, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call(*args, **options)


def _phases(graph, sink=model.SINK):
    floor = sink + (model.FLOOR - model.SINK)
    return {"floor": floor, "boost": model.BOOST}


def test_the_stored_phase_is_the_angle_of_the_form():
    """A held node stands half a turn from its unit, outside every gate."""
    turns = (0.9, 0.3, 0.0)
    graph = _units(nx.path_graph(3), 0.2, [_at(turn) for turn in turns])
    written = write_floor_phases(graph, floor=model.FLOOR, boost=model.BOOST)
    for unit, turn in enumerate(turns):
        assert written[unit] == pytest.approx(2.0 * math.pi * turn, abs=1e-12)
        assert _state(graph, unit)[2] == written[unit]
        assert _state(graph, ("sink", unit))[2] == pytest.approx(
            (written[unit] + math.pi) % (2.0 * math.pi), abs=1e-12
        )
    # A held node shared by two units has no single unit to stand apart from.
    shared = _units(nx.path_graph(2), 0.2, (_at(0.2), _at(0.6)))
    shared.add_edge(1, ("sink", 0), weight=1.0)
    with pytest.raises(ValueError, match="single unit"):
        write_floor_phases(shared, floor=model.FLOOR, boost=model.BOOST)


def test_the_registered_coupling_moves_the_phase_and_the_law_commits_it_to_form():
    """A receiver at 0.85 of a turn, just after the emission of its relation."""
    graph = _units(nx.path_graph(2), 0.3, (_at(0.0), _at(0.85)))
    graph.graph.update(PHASE_ONLY)
    written = write_floor_phases(graph, floor=model.FLOOR, boost=model.BOOST)
    before = _state(graph, 1)
    _quiet(execute_coupling_stage, graph, Coupling(), (1,), **REFRESH)
    form, capacity, phase = _state(graph, 1)
    # The registered share of the gap to the emitter, which stands at zero.
    assert (form, capacity) == before[:2]
    assert phase == pytest.approx(
        before[2] + UM_THETA_PUSH * (2.0 * math.pi - before[2]), abs=1e-12
    )
    assert _state(graph, 0) == (_at(0.0), _state(graph, 0)[1], 0.0)

    moves = commit_floor_phases(graph, written, floor=model.FLOOR, boost=model.BOOST)
    turn = 0.85 + UM_THETA_PUSH * 0.15
    assert moves == {1: pytest.approx(UM_THETA_PUSH * 0.15, abs=1e-12)}
    assert _state(graph, 1)[0] == pytest.approx(_at(turn), abs=1e-12)
    assert _state(graph, 1)[2] == pytest.approx(2.0 * math.pi * turn, abs=1e-12)


@pytest.mark.parametrize(
    "support, coupling, start, share, events",
    [
        (nx.path_graph(2), 0.3, (0.02, 1.0), UM_THETA_PUSH, 8),
        (nx.path_graph(2), 0.3, (0.2, 1.0), UM_THETA_PUSH, 8),
        (nx.path_graph(3), 0.25, (0.05, 1.0, 0.15), UM_THETA_PUSH, 10),
        (nx.complete_graph(4), 0.2, (0.9, 0.3, 0.55, 0.1), COUPLING_GENTLE, 12),
        (nx.cycle_graph(5), 0.3, (0.05, 0.95, 0.5, 0.12, 0.7), UM_THETA_PUSH, 12),
    ],
)
def test_the_research_law_with_consensus_follows_the_exact_model(
    support, coupling, start, share, events
):
    forms = [model.FLOOR + model.BOOST * part for part in start]
    weighted = support.copy()
    nx.set_edge_attributes(weighted, coupling, "weight")
    exact = PhaseStepModel(weighted, share=share, gate=QUARTER)
    state, clock, expected = np.array(forms), 0.0, []
    for _ in range(events):
        elapsed, targets, state = exact.event(state)
        clock += elapsed
        expected.append((clock, targets, exact.moved, exact.turns, state.copy()))

    graph = _units(support, coupling, forms)
    configured = dict(graph.graph["GLYPH_FACTORS"])
    result = _quiet(
        run_floor_emission,
        graph,
        floor=model.FLOOR,
        boost=model.BOOST,
        horizon=expected[-1][0] + 0.004,
        step=0.02,
        consensus=share,
    )

    assert result.consensus == share
    assert graph.graph["GLYPH_FACTORS"] == configured
    assert not any(flag in graph.graph for flag in ("UM_SYNC_VF", "UM_STABILIZE_DNFR"))
    assert len(result.events) == len(expected)
    for event, (clock, targets, moved, turns, after) in zip(result.events, expected):
        assert event.time == pytest.approx(clock, abs=1e-7)
        assert event.targets == targets
        assert event.stepped == moved
        assert event.turns == pytest.approx(turns, abs=1e-7)
        assert event.forms_after == pytest.approx(after, abs=1e-7)
        assert len(event.couplings) == bool(moved)
    # A pair started apart keeps its alternation and never steps.
    stepped = sum(len(event.stepped) for event in result.events)
    assert (stepped == 0) == (start == (0.2, 1.0))
    # The graph leaves the run with the angle of every form as its phase.
    final = np.array(result.forms)
    for unit, turn in zip(support, angles(exact, final) % 1.0):
        assert _state(graph, unit)[2] == pytest.approx(2.0 * math.pi * turn, abs=1e-9)


def test_consensus_and_holding_are_two_events_of_one_window():
    graph = _units(nx.path_graph(2), 0.3, (_at(0.0), _at(0.85)))
    with pytest.raises(ValueError, match="one window"):
        run_floor_emission(
            graph,
            floor=model.FLOOR,
            boost=model.BOOST,
            horizon=1.0,
            step=0.02,
            consensus=UM_THETA_PUSH,
            holding=QUARTER,
        )


def test_the_registered_resonance_throws_back_a_unit_that_is_about_to_emit():
    """Its form part moves the unit away, and its phase part a little forward."""
    sink, raised = 0.0, 1.0
    keys = {"floor": 0.5, "boost": model.BOOST}
    graph = _units(nx.path_graph(2), 0.3, (raised, _at(0.85, sink, raised)), sink=sink)
    written = write_floor_phases(graph, **keys)
    form, capacity, phase = _state(graph, 1)
    _quiet(
        execute_neighbor_stage,
        graph,
        Resonance(),
        (1,),
        require_exact_operator=True,
        **REFRESH,
    )
    blended, raised_capacity, moved = _state(graph, 1)
    assert blended == pytest.approx(form + COUPLING_MODERATE * (raised - form))
    assert raised_capacity == pytest.approx(capacity * (1.0 + COUPLING_FINE))
    assert moved == pytest.approx(phase + COUPLING_GENTLE * (2.0 * math.pi - phase))

    moves = commit_floor_phases(graph, written, **keys)
    assert moves == {1: pytest.approx(COUPLING_GENTLE * 0.15, abs=1e-12)}
    turn = math.log2(raised / _state(graph, 1)[0])
    assert turn == pytest.approx(
        math.log2(raised / blended) + COUPLING_GENTLE * 0.15, abs=1e-12
    )
    assert math.log2(raised / blended) == pytest.approx(0.677, abs=1e-3)
    assert turn == pytest.approx(0.689, abs=1e-3)


def test_the_registered_transition_advances_the_rhythm_of_a_unit():
    """Its phase step, committed to form, is a share of a turn forward."""
    graph = _units(nx.empty_graph(1), 0.0, (_at(0.4),))
    written = write_floor_phases(graph, floor=model.FLOOR, boost=model.BOOST)
    _quiet(
        execute_pointwise_stage,
        graph,
        Transition(),
        (0,),
        require_exact_operator=True,
        **REFRESH,
    )
    advance = (_state(graph, 0)[2] - written[0]) / (2.0 * math.pi)
    assert 0.01 < advance < 0.04 and _state(graph, 0)[0] == _at(0.4)
    moves = commit_floor_phases(graph, written, floor=model.FLOOR, boost=model.BOOST)
    assert moves == {0: pytest.approx(advance, abs=1e-12)}
    assert _state(graph, 0)[0] == pytest.approx(_at(0.4 + advance), abs=1e-12)


def test_the_registered_mutation_shifts_the_rhythm_of_a_unit():
    """Admitted on the rise of an emission, with the context its grammar asks."""
    graph = _units(nx.empty_graph(1), 0.0, (model.FLOOR,))
    graph.graph["EDGE_AWARE_ENABLED"] = False
    for operator in (Emission, Coherence, Expansion):
        _quiet(
            execute_pointwise_stage,
            graph,
            operator(),
            (0,),
            require_exact_operator=True,
            **REFRESH,
        )
    form = _state(graph, 0)[0]
    graph.graph["_t"] = 1.0
    graph.nodes[0]["epi_time_history"] = [(0.9, form - model.BOOST), (1.0, form)]
    written = write_floor_phases(graph, floor=model.FLOOR, boost=model.BOOST)
    assert written[0] == 0.0
    _quiet(
        execute_pointwise_stage,
        graph,
        Mutation(),
        (0,),
        require_exact_operator=True,
        **REFRESH,
    )
    shift = (_state(graph, 0)[2] / (2.0 * math.pi) + 0.5) % 1.0 - 0.5
    assert (
        shift == pytest.approx(-0.25 / (2.0 * math.pi)) and _state(graph, 0)[0] == form
    )
    moves = commit_floor_phases(graph, written, floor=model.FLOOR, boost=model.BOOST)
    assert moves == {0: pytest.approx(shift, abs=1e-12)}
    assert _state(graph, 0)[0] == pytest.approx(_at(shift), abs=1e-12)
