"""The remesh of a medium of floor units into the medium of its domains.

``remesh_floor_domains`` replaces a graph of units by the graph of its
domains, on which ``run_floor_resonance`` runs with one floor for every unit
and one full conductance for every pair. The expected sums, levels, instants
and memories come from the exact models, which run no engine code.

Research evidence for the floor rule set; the set is not canonical. The
remesh is a rule of a research law: the registered Recursivity (REMESH) and
the registered topological remesh are not executed.
"""

import math

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_domain_remesh as cases
from tests.operators import _floor_domain_units as units
from tests.operators import _floor_emission_model as model
from tests.operators import _floor_stage_units as stage
from tests.operators._floor_pressure_sweep import EVENTS_RATIO as RATIO
from tests.operators._floor_resonant_relation_model import set_at_rest
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_EPI, ALIAS_VF
from tnfr.research.floor_domains import domain_at_rest, remesh_floor_domains
from tnfr.research.floor_resonance import run_floor_resonance

SINK, LEVEL, GATE = units.SINK, units.LEVEL, cases.GATE


def _at(angle):
    """Form of a unit at ``angle`` of its free fall, whose turn is one."""
    return SINK + units.SPAN * math.exp(-angle)


def _medium(size):
    return list(nx.complete_graph(size).edges)


def _remesh(graph, parts, full=0.1, **options):
    return remesh_floor_domains(
        graph,
        parts,
        medium=_medium(sum(len(part) for part in parts)),
        full=full,
        floor=model.FLOOR,
        boost=model.BOOST,
        **options,
    )


def _form(graph, node):
    return float(get_attr(graph.nodes[node], ALIAS_EPI, 0.0))


RATES = np.array([1.0, 0.95, 0.8, 0.77, 0.74])
PARTS = ((0, 1), (2, 3, 4))


def _five(angles=(0.0, 0.1, 0.35, 0.4, 0.5)):
    between = np.zeros((5, 5))
    for (left, right), value in {(0, 1): 0.07, (0, 2): 0.02, (1, 4): 0.03}.items():
        between[left, right] = between[right, left] = value
    return cases.engine_units(RATES, [_at(angle) for angle in angles], between)


@pytest.mark.parametrize(
    "size, stepping, full", [(5, 0.2, 0.1), (12, 0.24, 0.3), (3, 0.1, 0.05)]
)
def test_the_rest_of_a_domain_is_that_of_the_exact_solver(size, stepping, full):
    rates = np.linspace(1.0, 1.0 - stepping, size)
    between = full * (np.ones((size, size)) - np.eye(size))
    period, heights, _angles, opens = set_at_rest(rates, between, RATIO)
    found = domain_at_rest([1.0] * size, rates, [LEVEL] * size, between, model.BOOST)
    if not opens:
        assert found is None
        return
    assert found[0] == pytest.approx(period, rel=1e-10)
    assert found[1] == pytest.approx(heights, abs=1e-10)


def test_equal_units_rest_with_the_period_of_one_alone():
    """Three units of one rate and sink conductance, at any relation."""
    between = 0.3 * (np.ones((3, 3)) - np.eye(3))
    period, heights = domain_at_rest([2.0] * 3, [0.8] * 3, [0.5] * 3, between, 0.4)
    assert period == pytest.approx(math.log(1.0 + 0.4 / 0.5) / (0.8 * 2.0), rel=1e-10)
    assert heights == pytest.approx([0.5] * 3, abs=1e-10)


def test_the_rest_of_a_domain_admits_its_values_before_any_arithmetic():
    def rest(**changes):
        values = {
            "sinks": (1.0, 1.0),
            "rates": (1.0, 0.95),
            "levels": (LEVEL, LEVEL),
            "between": [[0.0, 0.1], [0.1, 0.0]],
            "boost": model.BOOST,
        }
        values.update(changes)
        return domain_at_rest(**values)

    assert rest() is not None
    with pytest.raises(TypeError, match="not a Boolean"):
        rest(rates=(True, 0.9))
    with pytest.raises(ValueError, match="level must be finite"):
        rest(levels=(LEVEL, math.inf))
    with pytest.raises(ValueError, match="sink conductance must be finite"):
        rest(sinks=(1.0, math.nan))
    with pytest.raises(ValueError, match="rate must be positive"):
        rest(rates=(1.0, 0.0))
    with pytest.raises(ValueError, match="relation must be finite"):
        rest(between=[[0.0, math.inf], [math.inf, 0.0]])
    for changes in ({"rates": (1.0,)}, {"between": [[0.0, 0.1]]}, {"sinks": ()}):
        with pytest.raises(ValueError, match="one sink, rate and level"):
            rest(**changes)
    for related in ([[0.0, 0.1], [0.2, 0.0]], [[0.0, -0.1], [-0.1, 0.0]]):
        with pytest.raises(ValueError, match="nonnegative and symmetric"):
            rest(between=related)


def test_a_remesh_holds_the_sums_and_the_levels_of_its_parts():
    graph = _five()
    graph.graph["_t"] = 3.5
    before = {node: _form(graph, node) for node in graph}
    edges = sorted(map(repr, graph.edges(data="weight")))
    memory = {0: (3.3, 1.0), 1: (3.3, 1.0), 2: (3.0, 1.3), 3: (3.0, 1.3), 4: (3.0, 1.3)}
    medium = _remesh(graph, PARTS, memory=memory)

    assert medium.members == PARTS
    assert medium.medium == ((0, 1),) and medium.full == {(0, 1): pytest.approx(0.6)}
    assert medium.memory == {0: (3.3, 1.0), 1: (3.0, 1.3)}
    assert medium.graph.graph["_t"] == 3.5
    forms = np.array([before[unit] for unit in range(5)])
    for index, part in enumerate(PARTS):
        inverse = 1.0 / RATES[list(part)]
        rate = 1.0 / inverse.sum()
        held = float(len(part))
        assert medium.graph[index][("sink", index)]["weight"] == held
        assert medium.graph[index][1 - index]["weight"] == pytest.approx(0.05)
        capacity = float(get_attr(medium.graph.nodes[index], ALIAS_VF, 0.0))
        assert capacity == pytest.approx(rate * (held + 0.05), rel=1e-12)
        content = rate * float(inverse @ forms[list(part)])
        assert _form(medium.graph, index) == pytest.approx(content, rel=1e-12)
        assert medium.graph.nodes[index]["members"] == part
        # The level and the period are those of the exact solver of a part.
        level = stage.level_of(RATES[list(part)], 0.1)
        period = stage.rest_with_full_relations(RATES[list(part)], 0.1)[0]
        assert medium.floors[index] - SINK == pytest.approx(level, rel=1e-9)
        assert medium.periods[index] == pytest.approx(period, rel=1e-9)
        # A unit of that level has alone the period of the part.
        alone = math.log1p(model.BOOST / level) / (rate * held)
        assert alone == pytest.approx(period, rel=1e-9)
    assert medium.floors[0] - SINK > 1.02 * LEVEL
    # The graph of the units is as it was.
    assert {node: _form(graph, node) for node in graph} == before
    assert sorted(map(repr, graph.edges(data="weight"))) == edges


def test_the_remesh_by_single_units_returns_the_medium():
    graph = _five()
    same = _remesh(graph, [(unit,) for unit in range(5)])
    assert same.floors == pytest.approx(dict.fromkeys(range(5), model.FLOOR))
    assert same.periods == pytest.approx(1.0 / RATES)
    assert same.full == pytest.approx(dict.fromkeys(_medium(5), 0.1))
    for unit in range(5):
        assert _form(same.graph, unit) == pytest.approx(_form(graph, unit))
    for left, right in _medium(5):
        mine = same.graph.get_edge_data(left, right, default={}).get("weight", 0.0)
        theirs = graph.get_edge_data(left, right, default={}).get("weight", 0.0)
        assert mine == pytest.approx(theirs)
    # And a medium of domains is returned by its single domains.
    first = _remesh(graph, PARTS)
    again = remesh_floor_domains(
        first.graph,
        [(0,), (1,)],
        medium=first.medium,
        full=first.full,
        floor=first.floors,
        boost=model.BOOST,
    )
    assert cases._same_medium(first, again) < 1e-12


@pytest.mark.parametrize(
    "rates, equal",
    [
        ((1.0, 1.0, 0.9, 0.9, 0.8, 0.8), True),
        ((1.0, 0.96, 0.9, 0.87, 0.8, 0.8), False),
    ],
)
def test_two_remeshes_are_the_remesh_by_the_unions(rates, equal):
    angles = (0.0, 0.0, 0.2, 0.2, 0.5, 0.5)
    between = np.zeros((6, 6))
    for left, right in ((0, 2), (1, 3), (0, 3), (1, 2)):
        between[left, right] = between[right, left] = 0.04
    between[2, 4] = between[4, 2] = 0.01
    graph = cases.engine_units(rates, [_at(angle) for angle in angles], between)
    first = _remesh(graph, ((0, 1), (2, 3), (4, 5)))
    twice = remesh_floor_domains(
        first.graph,
        ((0, 1), (2,)),
        medium=first.medium,
        full=first.full,
        floor=first.floors,
        boost=model.BOOST,
    )
    once = _remesh(graph, ((0, 1, 2, 3), (4, 5)))

    assert twice.full == pytest.approx(once.full) == {(0, 1): pytest.approx(0.8)}
    for index in range(2):
        for other in (("sink", index), 1 - index):
            assert twice.graph[index][other]["weight"] == pytest.approx(
                once.graph[index][other]["weight"], rel=1e-12
            )
        assert float(get_attr(twice.graph.nodes[index], ALIAS_VF, 0.0)) == (
            pytest.approx(float(get_attr(once.graph.nodes[index], ALIAS_VF, 0.0)))
        )
        assert _form(twice.graph, index) == pytest.approx(_form(once.graph, index))
    # A part alone in its union keeps its level by both.
    assert twice.floors[1] == pytest.approx(once.floors[1], abs=1e-12)
    apart = abs(twice.floors[0] - once.floors[0]) / LEVEL
    if equal:
        # Parts of equal units: the rest of the parts is that of their units.
        assert apart < 1e-12
    else:
        # Otherwise the level by two steps is that of the parts as units.
        assert 1e-6 < apart < 0.02


def test_a_remesh_is_refused_without_a_split_a_memory_or_a_rest():
    graph = _five()
    for parts in (((0, 1), (2, 3)), ((0, 1), (1, 2, 3, 4)), ((0, 1), (2, 3, 4), ())):
        with pytest.raises(ValueError, match="parts must split the units"):
            _remesh(graph, parts)
    memory = {unit: (-0.2, 1.0) for unit in range(5)}
    memory[4] = (-0.2, 1.1)
    with pytest.raises(ValueError, match="hold different memories"):
        _remesh(graph, PARTS, memory=memory)
    del memory[4]
    with pytest.raises(ValueError, match="memory needs one value for every unit"):
        _remesh(graph, PARTS, memory=memory)
    with pytest.raises(TypeError, match="not a Boolean"):
        _remesh(graph, PARTS, memory={unit: (-0.2, True) for unit in range(5)})
    with pytest.raises(ValueError, match="last emission must be finite"):
        _remesh(graph, PARTS, memory={unit: (math.nan, 1.0) for unit in range(5)})
    with pytest.raises(ValueError, match="gate must lie"):
        _remesh(graph, PARTS, gate=0.75)
    with pytest.raises(TypeError, match="simple undirected"):
        _remesh(nx.DiGraph(graph), PARTS)
    with pytest.raises(ValueError, match="full needs exactly one value per pair"):
        remesh_floor_domains(
            graph,
            PARTS,
            medium=_medium(5),
            full={(0, 1): 0.1},
            floor=model.FLOOR,
            boost=model.BOOST,
        )
    # Two units too far apart for their relation do not rest as one.
    far = cases.engine_units((1.0, 0.5), [_at(0.0), _at(0.0)], np.zeros((2, 2)))
    with pytest.raises(ValueError, match="no state in which it rests alone"):
        _remesh(far, ((0, 1),), full=0.05)
    # Under the gate the slower of two has to take the period of their rest.
    pair = cases.engine_units((1.0, 0.6), [_at(0.0), _at(0.0)], np.zeros((2, 2)))
    period = _remesh(pair, ((0, 1),), full=0.9).periods[0]
    assert period < 0.75 / 0.6
    with pytest.raises(ValueError, match="no state in which it rests alone"):
        _remesh(pair, ((0, 1),), full=0.9, gate=GATE)


def test_the_law_takes_a_floor_per_unit_a_conductance_per_pair_and_a_memory():
    def pair():
        between = np.array([[0.0, 0.05], [0.05, 0.0]])
        return cases.engine_units((1.0, 0.93), [_at(0.0), _at(0.05)], between)

    medium = [(0, 1)]
    memory = {0: (-0.4, 1.0), 1: (-0.45, 1.0 / 0.93)}
    plain = cases.law(pair(), medium, 0.3, 1.0, model.FLOOR, 3.0, memory)
    mapped = cases.law(
        pair(),
        medium,
        {(1, 0): 0.3},
        1.0,
        {0: model.FLOOR, 1: model.FLOOR},
        3.0,
        memory,
    )
    assert cases.instants(mapped) == cases.instants(plain)
    assert mapped.relations == plain.relations and mapped.memory == plain.memory
    # The memory at the start is read: without it the first weights differ,
    # and with them the instants that follow.
    bare = cases.law(pair(), medium, 0.3, 1.0, model.FLOOR, 3.0)
    assert bare.memory != plain.memory
    assert cases.instants(bare)[0] == cases.instants(plain)[0]
    assert cases.instants(bare)[-1] != cases.instants(plain)[-1]

    def refused(match, error=ValueError, **changes):
        options = {
            "medium": medium,
            "full": 0.3,
            "share": 1.0,
            "floor": model.FLOOR,
            "boost": model.BOOST,
            "horizon": 1.0,
            "step": 0.02,
            "stage": True,
        }
        options.update(changes)
        with pytest.raises(error, match=match):
            run_floor_resonance(pair(), **options)

    refused("floor needs exactly one value per unit", floor={0: model.FLOOR})
    refused("full needs exactly one value per pair", full={(0, 1): 0.3, (1, 0): 0.3})
    refused("full needs exactly one value per pair", full={})
    refused("memory needs the memory of emissions", stage=False, memory=memory)
    refused("cannot lie after the start", memory={0: (0.5, 1.0)})
    refused("memory names a node that is no unit", memory={("sink", 0): (-0.1, 1.0)})


def test_bands_of_equal_units_run_as_their_domains():
    """Third statement of Proposition 41, in the engine, with no memory."""
    rates = (1.0, 1.0, 0.9, 0.9, 0.9)
    forms = [_at(0.0)] * 2 + [_at(0.2)] * 3
    graph = cases.engine_units(rates, forms, np.zeros((5, 5)))
    medium = _remesh(graph, PARTS)
    assert medium.floors == pytest.approx({0: model.FLOOR, 1: model.FLOOR})
    assert medium.periods == pytest.approx((1.0, 1.0 / 0.9))

    whole = cases.law(graph, _medium(5), 0.1, 0.3, model.FLOOR, 4.0)
    small = cases.law(medium.graph, medium.medium, medium.full, 0.3, medium.floors, 4.0)
    of_units, of_domains = cases.instants(whole), cases.instants(small)
    assert len(of_units) == len(of_domains) >= 6
    for (clock, units_), (other, domains) in zip(of_units, of_domains):
        assert other == pytest.approx(clock, abs=1e-9)
        assert units_ == tuple(u for place in domains for u in PARTS[place])
    summed = sum(
        value for left, right, value in whole.relations if (left < 2) != (right < 2)
    )
    assert summed > 0.01
    assert small.relations[0][2] == pytest.approx(summed, abs=1e-9)
    assert small.memory[0] == pytest.approx(whole.memory[0], abs=1e-9)
    assert small.memory[1] == pytest.approx(whole.memory[4], abs=1e-9)


def test_the_law_on_a_remesh_follows_the_exact_shaped_law():
    """Parts of unequal units with a memory: levels, instants and memory."""
    forms = [_at(0.0), _at(0.0), _at(0.35), _at(0.35), _at(0.35)]
    graph = cases.engine_units(RATES, forms, np.zeros((5, 5)))
    since = (-0.3, -0.6)
    periods = _remesh(graph, PARTS).periods
    memory = {
        unit: (since[place], periods[place])
        for place in range(2)
        for unit in PARTS[place]
    }
    medium = _remesh(graph, PARTS, memory=memory, gate=GATE)
    levels = [stage.level_of(RATES[list(part)], 0.1, GATE) for part in PARTS]
    exact = stage.StageUnitsModel(
        PARTS,
        RATES,
        full=0.1,
        step=0.3,
        relations=np.zeros((2, 2)),
        levels=levels,
        band=GATE,
        rhythm=True,
        last=since,
        period=periods,
    )
    small = cases.law(
        medium.graph,
        medium.medium,
        medium.full,
        0.3,
        medium.floors,
        12.0,
        medium.memory,
    )
    found = cases.instants(small)
    content = units.reduce(PARTS, RATES, np.array(forms), np.zeros((5, 5)))[2]
    record, _state = exact.run(content, len(found))
    assert len(found) == len(record) >= 18
    for (clock, domains), (other, parts) in zip(found, record):
        assert clock == pytest.approx(other, abs=1e-7)
        assert domains == tuple(parts)
    assert small.relations[0][2] == pytest.approx(float(exact.between[0, 1]), abs=5e-6)
    for place, (last, period) in enumerate(small.memory):
        assert last == pytest.approx(exact.last[place], abs=1e-7)
        assert period == pytest.approx(exact.period[place], abs=1e-6)
    assert (small.refusals, small.breaks) == (exact.refusals, exact.breaks)


@pytest.mark.slow
@pytest.mark.parametrize(
    "size, stepping, full, share, seed, events, horizon, sizes",
    [
        (7, 0.6, 0.3, 1.0, 3, 300, 8.0, [3, 2, 1, 1]),
        (8, 0.3, 0.1, 0.1, 5, 400, 10.0, [3, 2, 2, 1]),
    ],
)
def test_the_law_on_the_domains_of_a_run_gives_the_rhythms_of_its_units(
    size, stepping, full, share, seed, events, horizon, sizes
):
    rates = np.linspace(1.0, 1.0 - stepping, size)
    found = cases.settle(rates, full, share, seed, events)
    assert [len(part) for part in found["parts"]] == sizes
    read = cases.readings(found, full, share, horizon)
    assert read["whole"]
    assert max(read["apart"]) < 2e-3
    assert read["model_units"]["same"] and read["model_units"]["apart"] < 1e-6
    assert read["model_parts"]["same"] and read["model_parts"]["apart"] < 1e-6
    assert read["grouped"] == [] and read["again"] < 1e-12
    assert read["refusals"] == [0, 0]


@pytest.mark.slow
def test_first_parts_group_into_the_last_parts_of_the_units():
    """A formation outside the declared grid: a third level, and its rhythms."""
    read = cases.formation("complete12", 0.2, 0.03, ("step", 0.45), ("none", 2))
    assert read["window"] == 1 and read["nested"] and read["merged"]
    assert [len(part) for part in read["early"]] == [6, 3, 1, 1, 1]
    assert [len(part) for part in read["final"]] == [6, 4, 2]
    assert read["same"] and read["grouped"] == 2
    assert max(read["rhythm"]) < 2e-3


@pytest.mark.slow
def test_a_declared_case_in_the_engine():
    """Case D: two settled parts of five and seven units, at a share of 0.1."""
    read = cases.declared(cases.CASES[3])
    assert sorted(len(part) for part in read["parts"]) == [5, 7]
    assert read["whole"] and read["refusals"] == [0, 0]
    # R1: the rhythm of each domain is that of its part within one percent.
    assert max(read["apart"]) < 1e-3
    # R2, and the run on the units against the exact model of the units.
    assert read["model_parts"]["same"] and read["model_parts"]["apart"] < 1e-6
    assert read["model_units"]["same"] and read["model_units"]["apart"] < 1e-6
    # R3: no two domains group, and a second remesh returns the first.
    assert read["grouped"] == [] and read["again"] < 1e-12


@pytest.mark.slow
@pytest.mark.parametrize(
    "task, first, last, given",
    [
        # The units group twice after their first part, and so do the domains.
        (
            ("complete12", 0.1, 0.01, ("step", 0.3), ("none", 0)),
            [6, 1, 1, 1, 1, 1, 1],
            [8, 3, 1],
            [8, 3, 1],
        ),
        # The units form a second pair, which the law on the domains does not.
        (
            ("complete12", 0.1, 0.1, ("step", 0.6), ("none", 1)),
            [2] + [1] * 10,
            [2, 2] + [1] * 8,
            [2] + [1] * 10,
        ),
    ],
)
def test_two_cells_of_the_declared_formations(task, first, last, given):
    read = cases.formation(*task)
    assert read["window"] == 1 and read["nested"] and read["merged"]
    assert [len(part) for part in read["early"]] == first
    assert [len(part) for part in read["final"]] == last
    assert [len(part) for part in read["given"]] == given
    assert read["same"] == (last == given)
