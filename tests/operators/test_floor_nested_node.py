"""The registered Self-organization (THOL) stage on a unit of the floor rule set.

The stage is executed under live grammar, after the destabilizer that its
context rule asks. Supplied here, and by no rule of the set: the history of
form of the unit, Expansion as that destabilizer with its form part off,
and in the last tests the conductance of the relation of a child, its rate
and the absence of a floor for it.

The tests record what the nested node is, what the registered Coupling of a
birth does with it, what the readers of U5 return, and what a child related
to its parent alone does in the set, on the exact model and in the research
law. The exact model runs no engine code.
"""

import math
import warnings

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_emission_model as model
from tests.operators._floor_group_model import NestedPair
from tnfr.alias import get_attr, set_attr
from tnfr.constants.aliases import (
    ALIAS_DEPI,
    ALIAS_DNFR,
    ALIAS_EPI,
    ALIAS_THETA,
    ALIAS_VF,
)
from tnfr.constants.canonical import COUPLING_GENTLE, COUPLING_MODERATE
from tnfr.dynamics.dnfr import default_compute_delta_nfr
from tnfr.errors import TNFRValueError
from tnfr.operators import grammar
from tnfr.operators.birth_access_coupling import (
    execute_birth_access_coupling,
    observe_birth_association_access,
)
from tnfr.operators.emission import Emission
from tnfr.operators.expansion import Expansion
from tnfr.operators.grammar_core import GrammarValidator
from tnfr.operators.network_stage import (
    execute_pointwise_stage,
    execute_self_organization_stage,
)
from tnfr.operators.recursivity import Recursivity
from tnfr.operators.self_organization import SelfOrganization
from tnfr.physics.multiscale_coherence import assess_u5_parent_child_coherence
from tnfr.research.floor_emission import (
    prepare_floor_units,
    run_floor_emission,
    set_capacity_by_total_conductance,
)

BOOST = 0.5
REFRESH = {"compute_delta_nfr": default_compute_delta_nfr}
PERIOD = math.log(1.0 / (1.0 - model.RATIO))
# Registered shares of the form and of the capacity of a parent in its child.
FORM_SHARE, CAPACITY_SHARE = 0.3, 0.95
KINK = (0.04 - BOOST, -BOOST, 0.0)
SMOOTH = (0.04, 0.02, 0.0)


def _quiet(call, *args, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call(*args, **options)


def _state(graph, node):
    data = graph.nodes[node]
    return tuple(
        get_attr(data, alias, 0.0)
        for alias in (ALIAS_EPI, ALIAS_VF, ALIAS_THETA, ALIAS_DNFR)
    )


def _units(sink=0.0, heights=(0.5, 0.62)):
    """Units on a path, the first at its floor, with forms above ``sink``."""
    graph = prepare_floor_units(
        nx.path_graph(len(heights)),
        coupling=0.3,
        sink=sink,
        forms=[sink + height for height in heights],
        boost=BOOST,
    )
    graph.graph.update(RANDOM_SEED=3, EDGE_AWARE_ENABLED=False)
    return graph


def _emit(graph):
    _quiet(
        execute_pointwise_stage,
        graph,
        Emission(),
        (0,),
        require_exact_operator=True,
        **REFRESH,
    )


def _nest(graph, history=KINK):
    """Expansion, a supplied history of form and the Self-organization stage."""
    _quiet(
        execute_pointwise_stage,
        graph,
        Expansion(),
        (0,),
        require_exact_operator=True,
        **REFRESH,
    )
    if history is not None:
        form = get_attr(graph.nodes[0], ALIAS_EPI, 0.0)
        graph.nodes[0]["epi_history"] = [form + step for step in history]
    _quiet(execute_self_organization_stage, graph, SelfOrganization(), (0,), **REFRESH)


def _nested(sink=0.0, heights=(0.5, 0.62), times=1):
    graph = _units(sink, heights)
    _emit(graph)
    for _ in range(times):
        _nest(graph)
    return graph


def test_the_grammar_admits_the_stage_after_a_destabilizer_and_asks_a_closure():
    word = ["emission", "expansion", "self_organization", "silence"]
    assert grammar.validate_sequence(word).passed
    open_word = grammar.validate_sequence(word[:3])
    assert not open_word.passed and "U1b" in str(open_word.message)
    bare = grammar.validate_sequence(["emission", "self_organization", "silence"])
    assert not bare.passed and "U4b" in str(bare.message)


@pytest.mark.parametrize("history", [None, SMOOTH])
def test_without_a_kink_in_the_history_of_form_the_stage_changes_nothing(history):
    """The stages keep no history of form; a smooth one has no acceleration."""
    graph = _units()
    _emit(graph)
    assert "epi_history" not in graph.nodes[0]
    _quiet(
        execute_pointwise_stage,
        graph,
        Expansion(),
        (0,),
        require_exact_operator=True,
        **REFRESH,
    )
    if history is not None:
        graph.nodes[0]["epi_history"] = [1.0 + step for step in history]
    before = (_state(graph, 0), set(graph.nodes), set(graph.edges))
    _quiet(execute_self_organization_stage, graph, SelfOrganization(), (0,), **REFRESH)
    assert _state(graph, 0) == pytest.approx(before[0], abs=1e-12)
    assert (set(graph.nodes), set(graph.edges)) == before[1:]
    assert "sub_nodes" not in graph.nodes[0]
    assert list(graph.nodes[0]["glyph_history"])[-1] == "THOL"


def test_a_kink_of_the_history_nests_an_isolated_child_and_leaves_the_parent():
    graph = _units()
    _emit(graph)
    _quiet(
        execute_pointwise_stage,
        graph,
        Expansion(),
        (0,),
        require_exact_operator=True,
        **REFRESH,
    )
    graph.nodes[0]["epi_history"] = [1.0 + step for step in KINK]
    before, nodes, edges = _state(graph, 0), set(graph.nodes), set(graph.edges)
    _quiet(execute_self_organization_stage, graph, SelfOrganization(), (0,), **REFRESH)

    (child,) = set(graph.nodes) - nodes
    assert set(graph.edges) == edges and graph.degree(child) == 0
    assert _state(graph, 0) == pytest.approx(before, abs=1e-12)
    # The form of the child: a share of that of the parent plus a share of
    # the difference to the plain mean form of its neighbors, sink included.
    gradient = (0.0 + 0.62) / 2.0 - 1.0
    form, capacity, phase, pressure = _state(graph, child)
    assert form == pytest.approx(FORM_SHARE * 1.0 + COUPLING_MODERATE * gradient)
    assert capacity == pytest.approx(CAPACITY_SHARE * before[1])
    assert (phase, pressure) == (before[2], 0.0)
    assert graph.nodes[0]["sub_nodes"] == [child]
    assert graph.nodes[child]["parent_node"] == 0
    assert graph.graph["hierarchy"] == {0: [child]}
    record = graph.nodes[0]["sub_epis"][0]
    assert record["d2_epi"] == pytest.approx(BOOST + 0.04)
    assert record["network_signals"]["phase_variance"] * COUPLING_GENTLE == 0.0


def test_each_execution_nests_one_more_child():
    graph = _nested(times=3)
    children = graph.nodes[0]["sub_nodes"]
    assert len(children) == 3 and all(graph.degree(child) == 0 for child in children)
    forms = [_state(graph, child)[0] for child in children]
    assert forms == pytest.approx([forms[0]] * 3)
    assert observe_birth_association_access(graph, 0).status == "ambiguous"


def test_the_form_of_the_child_reads_the_zero_of_form():
    """Equal heights above three sinks: the child stands at different heights."""
    heights = []
    for sink in (0.0, -0.6, -1.0):
        graph = _nested(sink)
        (child,) = graph.nodes[0]["sub_nodes"]
        assert _state(graph, 0)[0] == pytest.approx(sink + 1.0)
        heights.append(_state(graph, child)[0] - sink)
    share = COUPLING_MODERATE * (0.31 - 1.0)
    assert heights == pytest.approx([0.3 + share, 0.12 + share + 0.6, 1.0])


def test_the_law_refuses_an_isolated_child_as_a_unit():
    graph = _nested()
    (child,) = graph.nodes[0]["sub_nodes"]
    with pytest.raises(ValueError, match="positive total conductance"):
        _quiet(
            run_floor_emission,
            graph,
            floor={0: 0.5, 1: 0.5, child: 0.1},
            boost=BOOST,
            horizon=1.0,
            step=0.02,
        )


def test_the_registered_coupling_of_a_birth_reads_the_zero_of_form():
    """Admitted with the sink at zero form, refused with the sink below it."""
    graph = _nested(heights=(0.5,))
    (child,) = graph.nodes[0]["sub_nodes"]
    assert observe_birth_association_access(graph, 0).status == "selected"
    parent, born = _state(graph, 0), _state(graph, child)
    outcome = _quiet(execute_birth_access_coupling, graph, 0)
    assert outcome.executed and 0.0 < graph[0][child]["weight"] <= 1.0
    after = _state(graph, 0)
    assert after[0] == parent[0] and _state(graph, child)[:3] == born[:3]
    # The stage moves the capacity of the parent toward that of its child.
    assert born[1] < after[1] < parent[1]
    assert list(graph.nodes[0]["glyph_history"])[-2:] == ["THOL", "UM"]

    graph = _nested(sink=model.SINK, heights=(0.5,))
    (child,) = graph.nodes[0]["sub_nodes"]
    with pytest.raises(TNFRValueError, match="final link admission"):
        _quiet(execute_birth_access_coupling, graph, 0)
    assert graph.degree(child) == 0


def test_the_research_law_runs_a_child_related_to_its_parent_alone():
    """Nest, relate by the registered Coupling, then the flow of the set."""
    conductance, lag, shift = 0.3, 1.0, -model.SINK
    graph = _nested(heights=(0.5,))
    (child,) = graph.nodes[0]["sub_nodes"]
    _quiet(execute_birth_access_coupling, graph, 0)
    graph[0][child]["weight"] = conductance
    set_capacity_by_total_conductance(graph, {0: 1.0, child: lag / conductance})
    start = [_state(graph, node)[0] - shift for node in (0, child)]
    assert start[1] < model.FLOOR < start[0] == pytest.approx(model.RAISED)

    exact = NestedPair(conductance, lag)
    state, clock, expected = np.array(start), 0.0, []
    for _ in range(7):
        elapsed, _targets, state = exact.event(state)
        clock += elapsed
        expected.append((clock, state.copy()))
    result = _quiet(
        run_floor_emission,
        graph,
        floor={0: model.FLOOR + shift, child: -1.0},
        boost=BOOST,
        horizon=expected[-1][0] + 0.004,
        step=0.02,
    )

    assert result.units == (0, child) and len(result.events) == len(expected)
    for event, (clock, after) in zip(result.events, expected):
        assert event.targets == (0,)
        assert event.time == pytest.approx(clock, abs=1e-7)
        assert event.forms_after == pytest.approx(after + shift, abs=1e-7)
    # The child rose into the band of its parent and stays there.
    assert model.FLOOR < expected[-1][1][1] < model.RAISED


def test_a_slow_child_holds_the_mean_form_of_its_parent():
    pair = NestedPair(0.3, 0.03)
    record, state = pair.run([model.RAISED, model.FLOOR + 0.5 * BOOST], 1500)
    period = record[-1][0] - record[-2][0]
    cycle = np.array([pair.flow(state, time) for time in np.linspace(0, period, 4001)])
    mean = float(np.trapezoid(cycle[:, 0], dx=period / 4000) / period)
    assert float(np.abs(cycle[:, 1] - mean).max()) < 0.005 * BOOST
    # The period of the parent is the boost over its mean height above the sink.
    assert period == pytest.approx(BOOST / (mean - model.SINK), rel=1e-6)
    assert period > PERIOD


def test_a_child_lengthens_the_period_of_its_parent():
    periods = []
    for conductance in (0.1, 0.3, 0.83):
        pair = NestedPair(conductance, 1.0)
        record, state = pair.run([model.RAISED, model.FLOOR + 0.5 * BOOST], 300)
        periods.append((record[-1][0] - record[-2][0]) / PERIOD)
        cycle = [pair.flow(state, time)[1] for time in np.linspace(0, 0.69, 50)]
        assert model.FLOOR < min(cycle) and max(cycle) < model.RAISED
    assert periods == sorted(periods)
    assert 1.003 < periods[0] < 1.005 and 1.03 < periods[2] < 1.04


@pytest.mark.parametrize("conductance, lag", [(0.3, 0.3), (0.83, 0.03), (0.1, 30.0)])
def test_a_child_leaves_a_shift_of_the_rhythm_of_its_parent_whole(conductance, lag):
    """A kick of a tenth of the boost: the later emissions keep their delay."""
    pair = NestedPair(conductance, lag)
    record, state = pair.run([model.RAISED, model.FLOOR + 0.5 * BOOST], 400)
    period = record[-1][0] - record[-2][0]
    base = pair.flow(state, 0.25 * period)
    kicked = base + np.array([0.1 * BOOST, 0.0])
    plain, _state_plain = pair.run(base, 300)
    moved, _state_moved = pair.run(kicked, 300)
    first, last = moved[0][0] - plain[0][0], moved[-1][0] - plain[-1][0]
    assert first > 0.05 and 0.9999 < last / first < 1.2


def test_the_sequence_rule_of_u5_does_not_read_a_nested_node():
    """It reads a declared depth of Recursivity and counts THOL as a stabilizer."""
    check = GrammarValidator.validate_multiscale_coherence
    word = ["emission", "expansion", "self_organization", "silence"]
    passed, message = check(word)
    assert passed and "not applicable" in message
    deep = [Emission(), Recursivity(depth=2), "silence"]
    passed, message = check(deep)
    assert not passed and "self_organization" in message
    passed, _message = check([Emission(), SelfOrganization(), *deep[1:]])
    assert passed


def test_the_parent_child_target_of_u5_fails_for_a_child_at_rest():
    """Unavailable on the stored state; with rates supplied, a child at rest."""
    graph = _nested()
    (child,) = graph.nodes[0]["sub_nodes"]
    with pytest.raises(ValueError, match="missing required stored dEPI"):
        assess_u5_parent_child_coherence(graph, 0, alpha=1.0)
    for node in (0, child):
        _form, capacity, _phase, pressure = _state(graph, node)
        set_attr(graph.nodes[node], ALIAS_DEPI, capacity * pressure)
    reading = assess_u5_parent_child_coherence(graph, 0, alpha=0.5)
    assert reading.child_coherences == (1.0,)
    assert 0.3 < reading.parent_coherence < 0.35 and not reading.satisfies_target
    assert assess_u5_parent_child_coherence(graph, 0, alpha=0.3).satisfies_target
