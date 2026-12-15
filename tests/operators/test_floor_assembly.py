"""Relations created at emissions, on a declared medium of possible partners.

Units start without relations. When a unit emits, every possible partner
inside a quarter turn of it that no chain of relations yet joins to it
becomes related to it. This is the admission of the registered Coupling
(UM): a pair inside the bound of U3 in different components, whose own
relations all lie inside that bound. The exact model carries the runs, and
the last tests execute the registered stage.

The statements on a pair follow from earlier propositions and the model
checks them. The supports are finite observations at the stated starts.
"""

import math
import warnings

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_emission_model as model
from tests.operators._floor_assembly_model import AssemblyModel
from tnfr.alias import get_attr, set_attr
from tnfr.constants.aliases import ALIAS_EPI, ALIAS_THETA, ALIAS_VF
from tnfr.constants.canonical import DELTA_PHI_MAX, EN_MIX_FACTOR, VAL_SCALE_FACTOR
from tnfr.dynamics.dnfr import default_compute_delta_nfr
from tnfr.operators import grammar
from tnfr.operators.coupling import Coupling
from tnfr.operators.emission import Emission
from tnfr.operators.network_stage import (
    execute_coupling_stage,
    execute_neighbor_stage,
    execute_pointwise_stage,
)
from tnfr.operators.preconditions import OperatorPreconditionError
from tnfr.operators.reception import Reception
from tnfr.operators.silence import Silence
from tnfr.research.floor_emission import (
    prepare_floor_units,
    run_floor_emission,
    set_capacity_by_total_conductance,
)

QUARTER = DELTA_PHI_MAX / (2.0 * math.pi)
RELATION = 0.05
REFRESH = {"compute_delta_nfr": default_compute_delta_nfr}


def _start(size, seed):
    spread = np.random.default_rng(seed).uniform(0.02, 0.98, size)
    return model.FLOOR + model.BOOST * spread


def _at(angle):
    """Form of a unit of the model at ``angle`` of its free fall."""
    return model.SINK + (model.RAISED - model.SINK) * 0.5**angle


def _support(system):
    return nx.from_numpy_array((system.between > 0.0).astype(int))


def _shared(counts):
    return max(
        int(((counts >= low) & (counts <= low + 1)).sum())
        for low in set(counts.tolist())
    ) / len(counts)


def _tail_counts(record, size, share=4):
    """Emissions and resets of each unit over the last part of a record."""
    emits = np.zeros(size, dtype=int)
    resets = np.zeros(size, dtype=int)
    for _clock, targets, _created, takers in record[-len(record) // share :]:
        emits[list(targets)] += 1
        resets[list(targets + takers)] += 1
    return emits, resets


def test_a_relation_created_inside_the_quarter_turn_holds_the_pair():
    pair = AssemblyModel(nx.path_graph(2), relation=RELATION)
    record, state = pair.run((model.FLOOR, _at(0.84)), 6)
    assert record[0][1:] == ((0,), ((0, 1),), (1,))
    assert all(entry[1:] == ((0, 1), (), ()) for entry in record[1:])
    assert state[0] == pytest.approx(state[1], abs=1e-12)


def test_without_holding_a_created_relation_ends_as_an_alternation():
    """The flow of a relation moves two close units apart."""
    pair = AssemblyModel(nx.path_graph(2), relation=0.3, hold=False)
    record, _state = pair.run((model.FLOOR, _at(0.84)), 600)
    assert record[0][2] == ((0, 1),)
    tail = record[-40:]
    order = [targets for _clock, targets, _created, _takers in tail]
    assert all(left != right for left, right in zip(order, order[1:]))
    spans = np.diff([clock for clock, _targets, _created, _takers in tail])
    assert spans[1:] == pytest.approx(spans[:-1], rel=2e-2)


def test_two_units_outside_the_quarter_turn_stay_unrelated():
    pair = AssemblyModel(nx.path_graph(2), relation=RELATION)
    record, _state = pair.run((model.FLOOR, _at(0.5)), 40)
    assert not any(created for _clock, _targets, created, _takers in record)
    assert not pair.between.any()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_equal_units_on_a_complete_medium_assemble_into_two_or_three_stars(seed):
    """Every relation is created in the first cycle and each group then persists."""
    system = AssemblyModel(nx.complete_graph(12), relation=RELATION)
    record, _state = system.run(_start(12, seed), 1200)
    support = _support(system)
    groups = [sorted(group) for group in nx.connected_components(support)]
    assert nx.is_forest(support) and 2 <= len(groups) <= 3
    assert support.number_of_edges() == 12 - len(groups)
    for group in groups:
        degrees = sorted(support.degree[unit] for unit in group)
        assert (
            degrees == [1] * (len(group) - 1) + [max(len(group) - 1, 0)][: len(group)]
        )
    made = [clock for clock, _targets, created, _takers in record if created]
    assert max(made) < 1.0 < record[-1][0]
    assert {targets for _clock, targets, _created, _takers in record[-30:]} == {
        tuple(group) for group in groups
    }


def test_held_stars_do_not_carry_unequal_rates():
    """Rates spread by five percent: a star is held by its first emitter alone."""
    rates = 1.0 + 0.05 * np.random.default_rng(72).uniform(-1.0, 1.0, 12)
    system = AssemblyModel(nx.complete_graph(12), relation=RELATION, intrinsic=rates)
    record, _state = system.run(_start(12, 0), 3600)
    assert nx.is_forest(_support(system))
    _emits, resets = _tail_counts(record, 12)
    assert _shared(resets) <= 0.5


@pytest.mark.parametrize("spread", [0.05, 0.15])
def test_creation_with_the_exchange_assembles_a_tree_that_shares_a_rhythm(spread):
    """Twelve unequal units on a complete medium, without the holding event."""
    rates = 1.0 + spread * np.random.default_rng(72).uniform(-1.0, 1.0, 12)
    medium, start = nx.complete_graph(12), _start(12, 0)

    alone = AssemblyModel(medium, relation=RELATION, intrinsic=rates, hold=False)
    record, _state = alone.run(start, 4800)
    assert _shared(_tail_counts(record, 12)[0]) <= 0.4

    system = AssemblyModel(
        medium,
        relation=RELATION,
        intrinsic=rates,
        hold=False,
        exchange=VAL_SCALE_FACTOR,
    )
    product = float(np.log(system.intrinsic).sum())
    record, _state = system.run(start, 4800)
    support = _support(system)
    assert nx.is_tree(support)
    made = [clock for clock, _targets, created, _takers in record if created]
    assert max(made) < 5.0 < record[-1][0]
    assert _shared(_tail_counts(record, 12)[0]) == 1.0
    assert float(np.log(system.intrinsic).sum()) == pytest.approx(product, abs=1e-9)


def test_a_unit_with_a_relation_outside_the_quarter_turn_creates_no_other():
    """Unit 0 emits beside a close free unit while related to one half a turn away."""
    forms = (model.FLOOR, _at(0.5), _at(0.9))
    for two_way in (True, False):
        system = AssemblyModel(nx.complete_graph(3), relation=RELATION, two_way=two_way)
        system.between[0, 1] = system.between[1, 0] = RELATION
        system._prepare()
        system.event(np.array(forms))
        assert system.created == () and system.refused == 1

    # The partner with a far relation is refused only when both write phase.
    forms = (model.FLOOR, _at(0.9), _at(0.4))
    for two_way, made in ((True, ()), (False, ((0, 1),))):
        system = AssemblyModel(nx.path_graph(3), relation=RELATION, two_way=two_way)
        system.between[1, 2] = system.between[2, 1] = RELATION
        system._prepare()
        system.event(np.array(forms))
        assert system.created == made


@pytest.mark.slow
@pytest.mark.parametrize(
    "medium", [nx.cycle_graph(12), nx.random_regular_graph(3, 20, seed=5)]
)
def test_on_a_local_medium_the_registered_admission_leaves_the_support_in_pieces(
    medium,
):
    """Creation, Reception and the exchange: units that moved apart relate no more."""
    size = medium.number_of_nodes()
    for seed in (0, 1):
        system = AssemblyModel(
            medium,
            relation=RELATION,
            mix=EN_MIX_FACTOR,
            hold=False,
            exchange=VAL_SCALE_FACTOR,
        )
        record, _state = system.run(_start(size, seed), 400 * size)
        support = _support(system)
        assert nx.is_forest(support)
        assert nx.number_connected_components(support) >= 5
        assert system.refused > 100
        assert _shared(_tail_counts(record, size)[0]) <= 0.75


def _engine_units(forms, related=()):
    """Units on sinks at zero form, with Coupling's other channels off."""
    support = nx.empty_graph(len(forms))
    support.add_edges_from(related)
    graph = prepare_floor_units(
        support, coupling=RELATION, sink=0.0, forms=forms, boost=0.5
    )
    graph.graph.update(UM_SYNC_VF=False, UM_STABILIZE_DNFR=False)
    return graph


def _write_phases(graph, units):
    """Stored phase from the angle of the form; each sink follows its unit."""
    for unit in units:
        form = get_attr(graph.nodes[unit], ALIAS_EPI, 0.0)
        phase = 2.0 * math.pi * ((math.log(1.0 / form) / math.log(2.0)) % 1.0)
        set_attr(graph.nodes[unit], ALIAS_THETA, phase)
        set_attr(graph.nodes[("sink", unit)], ALIAS_THETA, phase)


def _create(graph, target, partner):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return execute_coupling_stage(
            graph,
            Coupling(),
            (target,),
            potential_partner=partner,
            potential_scope="disjoint_components",
            **REFRESH,
        )


def test_the_registered_coupling_never_closes_a_cycle():
    graph = _engine_units((0.95, 0.9, 0.86))
    for target, partner in ((0, 1), (1, 2)):
        _write_phases(graph, (0, 1, 2))
        _create(graph, target, partner)
        assert graph.has_edge(target, partner)
    _write_phases(graph, (0, 1, 2))
    with pytest.raises(OperatorPreconditionError, match="distinct components"):
        _create(graph, 0, 2)
    assert not graph.has_edge(0, 2)


def test_the_creation_needs_its_link_channel_and_leaves_capacity_when_asked():
    graph = _engine_units((0.95, 0.9))
    graph.graph["UM_FUNCTIONAL_LINKS"] = False
    _write_phases(graph, (0, 1))
    with pytest.raises(OperatorPreconditionError, match="UM_FUNCTIONAL_LINKS"):
        _create(graph, 0, 1)

    graph = _engine_units((0.95, 0.9))
    _write_phases(graph, (0, 1))
    _create(graph, 0, 1)
    assert 0.0 < graph[0][1]["weight"] <= 1.0
    assert [get_attr(graph.nodes[unit], ALIAS_VF, 0.0) for unit in (0, 1)] == [1.0, 1.0]


def test_one_event_of_the_assembly_through_registered_stages_and_then_the_law():
    """Emission, Coupling and a Reception at a mix of one, then a held pair."""
    forms = (0.5, 0.56)
    graph = _engine_units(forms)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        execute_pointwise_stage(
            graph, Emission(), (0,), require_exact_operator=True, **REFRESH
        )
        _write_phases(graph, (0, 1))
        _create(graph, 0, 1)
        # The conductance of a created relation is declared by the law.
        graph[0][1]["weight"] = RELATION
        set_capacity_by_total_conductance(graph, {0: 1.0, 1: 1.0})
        graph.graph["GLYPH_FACTORS"]["EN_mix"] = 1.0
        execute_neighbor_stage(
            graph,
            Reception(),
            (1,),
            source_nodes=(0,),
            require_exact_operator=True,
            **REFRESH,
        )
        del graph.graph["GLYPH_FACTORS"]["EN_mix"]
        result = run_floor_emission(
            graph, floor=0.5, boost=0.5, horizon=2.2, step=0.02, holding=QUARTER
        )

    pair = AssemblyModel(nx.path_graph(2), relation=RELATION)
    record, _state = pair.run(np.array(forms) + model.SINK, 4)
    assert record[0][1:] == ((0,), ((0, 1),), (1,))
    assert [event.targets for event in result.events] == [(0, 1)] * 3
    assert [event.time for event in result.events] == pytest.approx(
        [clock for clock, _targets, _created, _takers in record[1:]], abs=1e-7
    )


def test_the_live_grammar_admits_each_creation_and_silence_closes_the_word():
    """One emitter, four partners inside the quarter turn and one half a turn away."""
    graph = _engine_units((0.5, 0.56, 0.58, 0.9, 0.93, 0.7))
    assert graph.graph["GRAMMAR_REJECTION_MODE"] == "raise"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        execute_pointwise_stage(
            graph, Emission(), (0,), require_exact_operator=True, **REFRESH
        )
    for partner in (1, 2, 3, 4):
        _write_phases(graph, range(6))
        _create(graph, 0, partner)
        assert graph.has_edge(0, partner)
    _write_phases(graph, range(6))
    with pytest.raises(OperatorPreconditionError, match="U3 phase gate"):
        _create(graph, 0, 5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        execute_pointwise_stage(
            graph, Silence(), (0,), require_exact_operator=True, **REFRESH
        )

    # The emitter alone records its Couplings; a partner executes nothing.
    words = ["".join(graph.nodes[unit].get("glyph_history", ())) for unit in range(6)]
    assert words == ["ALUMUMUMUMSHA", "", "", "", "", ""]
    closed = ["emission"] + ["coupling"] * 4 + ["silence"]
    assert grammar.validate_sequence(closed).passed
    opened = grammar.validate_sequence(closed[:-1])
    assert not opened.passed and "U1b" in str(opened.message)


@pytest.mark.parametrize(
    "forms, related, partner, two_way, one_way",
    [
        # The emitter is related to a unit half a turn away.
        ((1.0, 0.71, 0.93), [(0, 1)], 2, False, False),
        # The partner is related to a unit half a turn away.
        ((1.0, 0.93, 0.66), [(1, 2)], 1, False, True),
        # A close unit already related to the emitter has a far relation.
        ((1.0, 0.95, 0.71, 0.93), [(0, 1), (1, 2)], 3, False, True),
        # The emitter is related to a close unit only.
        ((1.0, 0.95, 0.93), [(0, 1)], 2, True, True),
    ],
)
def test_the_registered_coupling_asks_existing_relations_inside_the_quarter_turn(
    forms, related, partner, two_way, one_way
):
    """With two-way phase writes, the registered default, and with one-way ones."""
    for flags, admitted in (({}, two_way), ({"UM_BIDIRECTIONAL": False}, one_way)):
        graph = _engine_units(forms, related)
        graph.graph.update(flags)
        _write_phases(graph, range(len(forms)))
        if admitted:
            _create(graph, 0, partner)
            assert graph.has_edge(0, partner)
        else:
            with pytest.raises(OperatorPreconditionError, match="U3 phase gate"):
                _create(graph, 0, partner)
            assert not graph.has_edge(0, partner)
