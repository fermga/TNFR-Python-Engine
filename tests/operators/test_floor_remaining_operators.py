"""What the registered operators without a role do to units of the floor rule set.

Each test executes one registered stage on a unit, under live grammar, and
records what it changes or why it is rejected. Forms are measured from the
sink and the stored phase of a unit is written from the angle of its form.
These are executed observations of the registered operators, and no rule of
the set.
"""

import math
import warnings

import networkx as nx
import pytest

from tnfr.alias import get_attr, set_attr
from tnfr.constants.aliases import ALIAS_EPI, ALIAS_THETA, ALIAS_VF
from tnfr.constants.canonical import DELTA_PHI_MAX
from tnfr.dynamics.dnfr import default_compute_delta_nfr
from tnfr.dynamics.remesh_history import append_remesh_epi_history_snapshot
from tnfr.operators import grammar
from tnfr.operators.coupling import Coupling
from tnfr.operators.dissonance import Dissonance
from tnfr.operators.grammar_types import StructuralGrammarError
from tnfr.operators.mutation import Mutation
from tnfr.operators.network_stage import (
    execute_coupling_stage,
    execute_dissonance_stage,
    execute_pointwise_stage,
    execute_recursivity_stage,
    execute_self_organization_stage,
)
from tnfr.operators.preconditions import OperatorPreconditionError
from tnfr.operators.recursivity import Recursivity
from tnfr.operators.remesh import apply_network_remesh
from tnfr.operators.self_organization import SelfOrganization
from tnfr.operators.transition import Transition
from tnfr.research.floor_emission import prepare_floor_units

BOOST = 0.5
REFRESH = {"compute_delta_nfr": default_compute_delta_nfr}


def _units(forms, related=True, sink_phase=math.pi):
    """Two units on sinks at zero form, with stored phases read from form."""
    support = nx.path_graph(2) if related else nx.empty_graph(2)
    graph = prepare_floor_units(
        support, coupling=0.3, sink=0.0, forms=forms, boost=BOOST
    )
    graph.graph["RANDOM_SEED"] = 3
    for unit, form in enumerate(forms):
        angle = math.log(1.0 / form) / math.log(2.0)
        set_attr(graph.nodes[unit], ALIAS_THETA, 2.0 * math.pi * (angle % 1.0))
        phase = sink_phase
        if phase is None:
            phase = get_attr(graph.nodes[unit], ALIAS_THETA, 0.0)
        set_attr(graph.nodes[("sink", unit)], ALIAS_THETA, phase)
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


def test_the_registered_grammar_asks_a_closure_of_every_emission():
    """A word of Emissions alone is open; Emission then Silence is closed."""
    for word in (["emission"], ["emission", "emission"], ["emission", "reception"]):
        outcome = grammar.validate_sequence(word)
        assert not outcome.passed and "U1b" in str(outcome.message)
    assert grammar.validate_sequence(["emission", "silence"]).passed


def test_dissonance_and_self_organization_need_a_context_the_set_does_not_give():
    graph = _units((0.5, 0.62))
    with pytest.raises(StructuralGrammarError, match="has no handler"):
        _quiet(
            execute_dissonance_stage,
            graph,
            Dissonance(),
            (1,),
            require_exact_operator=True,
            **REFRESH,
        )
    with pytest.raises(StructuralGrammarError, match="recent destabilizer"):
        _quiet(
            execute_self_organization_stage, graph, SelfOrganization(), (1,), **REFRESH
        )


def test_mutation_needs_a_history_of_form_that_the_law_does_not_keep():
    graph = _units((0.5, 0.62))
    with pytest.raises(OperatorPreconditionError, match="EPI history samples"):
        _quiet(
            execute_pointwise_stage,
            graph,
            Mutation(),
            (0,),
            require_exact_operator=True,
            **REFRESH,
        )


def test_transition_changes_the_capacity_and_the_stored_phase_of_a_unit():
    graph = _units((0.5, 0.62))
    form, capacity, phase = _state(graph, 1)
    _quiet(
        execute_pointwise_stage,
        graph,
        Transition(),
        (1,),
        require_exact_operator=True,
        **REFRESH,
    )
    moved, lowered, shifted = _state(graph, 1)
    assert moved == form
    assert lowered == pytest.approx(0.95 * capacity, rel=1e-9)
    assert shifted == pytest.approx(phase + 0.15, abs=1e-9)


def test_coupling_on_a_relation_reads_a_sink_whose_phase_is_compatible():
    """The related unit lies outside the gate and the sink inside it."""
    graph = _units((0.5, 0.62))
    _form, capacity, phase = _state(graph, 1)
    assert abs(phase - 2.0 * math.pi) > DELTA_PHI_MAX > abs(phase - math.pi)
    _quiet(execute_coupling_stage, graph, Coupling(), (1,), **REFRESH)
    _moved, lowered, shifted = _state(graph, 1)
    assert lowered == pytest.approx(capacity * (1.0 - 1.0 / (4.0 * math.pi)), rel=1e-9)
    assert math.pi < shifted < phase


def test_coupling_creates_a_relation_between_two_units_inside_a_quarter_turn():
    create = {"potential_partner": 1, "potential_scope": "disjoint_components"}

    graph = _units((0.95, 0.9), related=False, sink_phase=None)
    assert not graph.has_edge(0, 1)
    _quiet(execute_coupling_stage, graph, Coupling(), (0,), **create, **REFRESH)
    assert 0.0 < graph[0][1]["weight"] <= 1.0

    # Half a turn apart the gate refuses the pair.
    graph = _units((1.0, 0.71), related=False, sink_phase=None)
    with pytest.raises(OperatorPreconditionError, match="U3 phase gate"):
        _quiet(execute_coupling_stage, graph, Coupling(), (0,), **create, **REFRESH)
    assert not graph.has_edge(0, 1)

    # A sink kept apart from its unit also refuses it.
    graph = _units((0.95, 0.9), related=False)
    with pytest.raises(OperatorPreconditionError, match="U3 phase gate"):
        _quiet(execute_coupling_stage, graph, Coupling(), (0,), **create, **REFRESH)


def test_recursivity_is_an_advisory_and_its_network_action_needs_nine_samples():
    graph = _units((0.5, 0.62))
    before = [_state(graph, node) for node in (0, 1)]
    _quiet(execute_recursivity_stage, graph, Recursivity(), (1,), **REFRESH)
    assert [_state(graph, node) for node in (0, 1)] == before

    result = _quiet(apply_network_remesh, graph)
    assert not result.applied
    assert result.plan.status == "insufficient_history"
    assert (result.plan.tau_local, result.plan.tau_global) == (4, 8)
    assert result.plan.required_history_length == 9
    assert [_state(graph, node) for node in (0, 1)] == before


SINK, RAISED = -0.6, 0.4
FALL = math.log(2.0)


def _free_form(time):
    """Form of a unit alone on its sink, of unit rate, a time after it rose."""
    return SINK + (RAISED - SINK) * math.exp(-(time % FALL))


def _echo(spacing, last, kick=0.0):
    """Record nine samples of a free unit and execute the network action."""
    graph = prepare_floor_units(
        nx.empty_graph(1), coupling=0.0, sink=SINK, forms=(RAISED,), boost=BOOST
    )
    for back in range(8, -1, -1):
        set_attr(graph.nodes[0], ALIAS_EPI, _free_form(last - back * spacing))
        append_remesh_epi_history_snapshot(graph)
    set_attr(graph.nodes[0], ALIAS_EPI, _free_form(last) + kick)
    result = _quiet(apply_network_remesh, graph)
    assert result.applied and result.plan.alpha == 0.5
    return get_attr(graph.nodes[0], ALIAS_EPI, 0.0)


def test_the_echo_of_recursivity_keeps_a_rhythm_whose_period_its_delays_match():
    """Four samples a period: the delays are one and two periods."""
    last = 5.3 * FALL
    assert _echo(FALL / 4.0, last) == pytest.approx(_free_form(last), abs=1e-12)


def test_the_echo_shrinks_a_displacement_of_that_rhythm_to_a_quarter():
    last, kick = 5.3 * FALL, 0.08
    after = _echo(FALL / 4.0, last, kick=kick)
    assert after - _free_form(last) == pytest.approx(0.25 * kick, abs=1e-12)


def test_inside_one_fall_the_echo_is_a_dilation_about_the_sink():
    """Delays of a quarter and a half of the fall, with no emission between."""
    last = 5.9 * FALL
    after = _echo(FALL / 16.0, last)
    factor = 0.25 + 0.25 * 2.0**0.25 + 0.5 * 2.0**0.5
    assert (after - SINK) / (_free_form(last) - SINK) == pytest.approx(
        factor, rel=1e-12
    )
