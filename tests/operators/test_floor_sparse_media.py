"""The law of the floor rule set on media that are not complete.

On a ring or a regular medium of few pairs a unit can relate only to its
neighbors. What a unit can be opened by is then set by its pairs and not by
the size of its domain, a part is joined by pairs of the medium, the row of
a part holds terms of its boundary, and a part of equal units is a unit of
the same law exactly where the split is equitable outward.

Research evidence for the floor rule set; the set is not canonical. The
exact models run no engine code. The last tests run the research law of
the engine on a ring and set it against them.
"""

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_domain_units as units
from tests.operators import _floor_emission_model as model
from tests.operators import _floor_gated_words as gate
from tests.operators import _floor_grammar_cases as cases
from tests.operators import _floor_sparse_media as sparse
from tests.operators import _floor_stage_units as stage
from tests.operators._floor_pressure_sweep import EVENTS_RATIO, MEDIA, start
from tests.operators._floor_resonant_relation_model import set_at_rest
from tests.operators._floor_resonant_relation_sweep import rates_of

GATE = sparse.GATE


def _cube():
    return nx.convert_node_labels_to_integers(nx.hypercube_graph(3), ordering="sorted")


SPLITS = {
    "a ring of four in arcs of two": (lambda: nx.cycle_graph(4), ((0, 1), (2, 3))),
    "a ring of six by turns": (lambda: nx.cycle_graph(6), ((0, 2, 4), (1, 3, 5))),
    "a cube in two faces": (_cube, ((0, 1, 2, 3), (4, 5, 6, 7))),
    "two sides with no pair inside": (
        lambda: nx.complete_bipartite_graph(3, 3),
        ((0, 1, 2), (3, 4, 5)),
    ),
    "a ring of six in arcs of three": (
        lambda: nx.cycle_graph(6),
        ((0, 1, 2), (3, 4, 5)),
    ),
    "a path of six in halves": (lambda: nx.path_graph(6), ((0, 1, 2), (3, 4, 5))),
}
EQUITABLE = tuple(list(SPLITS)[:4])
UNEQUAL = tuple(list(SPLITS)[4:])


def _units(graph, rates, full, step, relation=0.0, **memory):
    support = graph.copy()
    nx.set_edge_attributes(support, relation, "weight")
    return stage.StageRelationModel(
        support,
        full=full,
        step=step,
        intrinsic=np.asarray(rates, float),
        ratio=EVENTS_RATIO,
        record=False,
        band=GATE,
        rhythm=True,
        **memory,
    )


def _both_laws(name, full, step, events):
    """The law on the units and on the parts of a split, from one form a part."""
    build, parts = SPLITS[name]
    graph = build()
    size, heights = graph.number_of_nodes(), (0.9, 0.4)
    owner = {unit: place for place, part in enumerate(parts) for unit in part}
    rates = np.array([(1.0, 0.9)[owner[unit]] for unit in range(size)])
    forms = np.array([model.FLOOR + model.BOOST * height for height in heights])
    state = np.array([forms[owner[unit]] for unit in range(size)])
    below = _units(graph, rates, full, step)
    above = stage.StageUnitsModel(
        parts,
        rates,
        full=full,
        step=step,
        relations=np.zeros((len(parts), len(parts))),
        pairs=sparse.pairs_between(parts, sparse.adjacency(graph)),
        band=GATE,
        rhythm=True,
    )
    first, second, clock, content = [], [], 0.0, forms.copy()
    for _ in range(events):
        elapsed, targets, state = below.event(state)
        clock += elapsed
        fired = tuple(
            place for place, part in enumerate(parts) if set(part) <= set(targets)
        )
        first.append((clock, fired))
    clock = 0.0
    for _ in range(events):
        elapsed, targets, content = above.event(content)
        clock += elapsed
        second.append((clock, tuple(targets)))
    spread = max(float(np.ptp(state[list(part)])) for part in parts)
    return first, second, spread


def test_the_grid_is_the_declared_one():
    found = sparse.tasks()
    assert len(found) == 288
    assert {task[0] for task in found} == {"ring12", "ring24", "random20", "random40"}
    assert {task[1] for task in found} == {0.1, 0.3}
    assert {task[2] for task in found} == {1.0, 0.1, 0.01}
    assert {task[3] for task in found} == set(units.KINDS)
    assert {task[4] for task in found} == {("none", 0), ("none", 1)}
    for name in sparse.NAMES:
        graph = MEDIA[name]()
        assert {degree for _unit, degree in graph.degree} == {
            2 if "ring" in name else 3
        }


@pytest.mark.parametrize("name", list(SPLITS))
def test_a_split_is_equitable_outward_or_not(name):
    build, parts = SPLITS[name]
    assert sparse.equitable_outward(parts, sparse.adjacency(build())) == (
        name in EQUITABLE
    )


def test_every_split_of_a_complete_medium_is_equitable_outward():
    medium = sparse.adjacency(nx.complete_graph(7))
    assert sparse.equitable_outward(((0, 3), (1, 2, 6), (4,), (5,)), medium)
    count = sparse.pairs_between(((0, 3), (1, 2, 6), (4,)), medium)
    assert count.tolist() == [[0, 6, 2], [6, 0, 3], [2, 3, 0]]


@pytest.mark.parametrize("name", EQUITABLE)
@pytest.mark.parametrize("step", [1.0, 0.1])
def test_parts_of_equal_units_are_units_where_the_split_is_equitable_outward(
    name, step
):
    first, second, spread = _both_laws(name, 0.3, step, 200)
    assert [fired for _clock, fired in first] == [fired for _clock, fired in second]
    assert max(abs(mine[0] - theirs[0]) for mine, theirs in zip(first, second)) < 1e-9
    assert spread < 1e-9


@pytest.mark.parametrize("name", UNEQUAL)
def test_arcs_of_equal_units_are_not_units_of_the_same_law(name):
    """The units at the ends of an arc hold a pair outside it."""
    first, second, spread = _both_laws(name, 0.3, 1.0, 200)
    assert spread > 1e-3
    same = [mine[1] == theirs[1] for mine, theirs in zip(first, second)]
    until = same.index(False) if False in same else len(same)
    apart = max(abs(mine[0] - theirs[0]) for mine, theirs in zip(first, second))
    assert until < len(same) or apart > 1e-2


def test_the_row_of_a_part_holds_the_terms_of_its_boundary():
    graph = MEDIA["ring12"]()
    medium = sparse.adjacency(graph)
    parts = ((0, 1, 2, 3), (4, 5, 6), (7,), (8, 9, 10, 11))
    random = np.random.default_rng(11)
    rates = random.uniform(0.6, 1.0, 12)
    state = model.FLOOR + model.BOOST * random.uniform(0.1, 0.9, 12)
    between = np.triu(random.uniform(0.0, 0.3, (12, 12)) * medium, 1)
    between = between + between.T
    direct, terms = sparse.boundary(parts, rates, state, between)
    assert np.abs(direct).max() > 1e-3
    assert np.allclose(direct, terms, atol=1e-12)

    alone = between.copy()
    for left in range(12):
        for right in range(12):
            if not any(left in part and right in part for part in parts):
                alone[left, right] = 0.0
    direct, _terms = sparse.boundary(parts, rates, state, alone)
    forms = units.reduce(parts, rates, state, alone)[2]
    expected = [
        float((state[list(part)] - forms[at]).sum()) for at, part in enumerate(parts)
    ]
    assert np.allclose(direct, expected, atol=1e-12)

    owner = {unit: place for place, part in enumerate(parts) for unit in part}
    level = np.array([state[part[0]] for part in parts])
    one = np.array([level[owner[unit]] for unit in range(12)])
    direct, terms = sparse.boundary(parts, rates, one, between)
    assert np.allclose(direct, 0.0, atol=1e-12) and np.allclose(terms, 0.0, atol=1e-12)


@pytest.mark.parametrize("full", [0.05, 0.1])
def test_a_path_holds_a_stepping_near_the_full_conductance_at_any_length(full):
    short = sparse.largest_stepping(sparse.adjacency(nx.path_graph(12)), full)
    long = sparse.largest_stepping(sparse.adjacency(nx.path_graph(24)), full)
    assert short == pytest.approx(long, abs=2e-3)
    assert 0.9 * full < short < 1.1 * full
    whole = sparse.largest_stepping(sparse.adjacency(nx.complete_graph(12)), full)
    assert whole > 0.25 > 2.0 * short


@pytest.mark.parametrize(
    "name, full, holds",
    [
        ("ring12", 0.1, 0.108),
        ("ring24", 0.1, 0.102),
        ("random20", 0.1, 0.192),
        ("random40", 0.1, 0.178),
        ("ring12", 0.3, 0.255),
        ("random40", 0.3, 0.258),
    ],
)
def test_the_stepping_that_one_domain_holds_on_the_declared_media(name, full, holds):
    medium = sparse.adjacency(MEDIA[name]())
    assert sparse.largest_stepping(medium, full) == pytest.approx(holds, abs=1e-3)
    size = len(medium)
    inside = np.linspace(1.0, 1.0 - holds + 0.004, size)
    beyond = np.linspace(1.0, 1.0 - holds - 0.004, size)
    assert stage.rest_with_full_relations(inside, full, GATE, medium) is not None
    assert stage.rest_with_full_relations(beyond, full, GATE, medium) is None


@pytest.mark.parametrize(
    "build", [lambda: nx.path_graph(12), lambda: MEDIA["random20"]()]
)
def test_a_unit_that_another_opens_stood_below_the_rises_of_its_pairs(build):
    """On the solved rest of one domain, wave by wave."""
    graph, full = build(), 0.1
    medium = sparse.adjacency(graph)
    size = len(medium)
    stepping = 0.9 * sparse.largest_stepping(medium, full)
    rates = np.linspace(1.0, 1.0 - stepping, size)
    between = full * medium
    _period, heights, _angles, opens = set_at_rest(rates, between, EVENTS_RATIO)
    assert opens
    margin = heights + between.sum(axis=1) * heights - between @ heights - units.LEVEL
    waves, fired = [], []
    while len(fired) < size:
        opened = [
            unit
            for unit in range(size)
            if unit not in fired
            and margin[unit] - model.BOOST * between[unit, fired].sum() <= 1e-9
        ]
        assert opened
        for unit in opened if fired else []:
            risen = between[unit, fired].sum()
            assert 0.0 < margin[unit] <= model.BOOST * risen + 1e-9
            assert risen <= full * graph.degree[unit] + 1e-12
        waves.append(opened)
        fired += opened
    assert len(waves[0]) == 1 and len(waves) > 2


def test_the_level_of_a_part_reads_where_its_rates_sit():
    rates, turned = np.array([1.0, 0.97, 0.94, 0.91]), np.array([1.0, 0.91, 0.97, 0.94])
    path = sparse.adjacency(nx.path_graph(4))
    whole = sparse.adjacency(nx.complete_graph(4))
    ordered = stage.level_of(rates, 0.1, GATE, path)
    moved = stage.level_of(turned, 0.1, GATE, path)
    assert abs(ordered - moved) > 5e-4 * units.LEVEL
    assert stage.level_of(rates, 0.1, GATE, whole) == pytest.approx(
        stage.level_of(turned, 0.1, GATE, whole), rel=1e-12
    )
    assert stage.level_of(rates, 0.1, GATE, whole) == stage.level_of(rates, 0.1, GATE)
    apart = np.array([[0.0, 0.0], [0.0, 0.0]])
    assert stage.level_of(np.array([1.0, 0.99]), 0.1, GATE, apart) is None


@pytest.mark.parametrize("stepping, holds", [(0.08, True), (0.2, False)])
def test_a_path_keeps_or_loses_its_units_by_the_solved_stepping(stepping, holds):
    """Started as one with full relations, at a share of one."""
    graph = nx.path_graph(8)
    rates = np.linspace(1.0, 1.0 - stepping, 8)
    medium = sparse.adjacency(graph)
    assert sparse.rests_as_one(rates, medium, 0.1) == holds
    system = _units(graph, rates, 0.1, 1.0, relation=0.1)
    state, record, clock = np.full(8, model.FLOOR + 0.5 * model.BOOST), [], 0.0
    for place in range(8 * 240):
        elapsed, targets, state = system.event(state)
        if place >= 8 * 160:
            clock += elapsed
            units._note(record, clock, elapsed, targets)
    parts = units.together(record, 8)
    assert (len(parts) == 1) == holds
    assert sparse.joined(parts, graph)
    for part in parts:
        inside = medium[np.ix_(list(part), list(part))]
        assert len(part) == 1 or sparse.rests_as_one(rates[list(part)], inside, 0.1)


@pytest.mark.parametrize(
    "build, kind",
    [
        (lambda: nx.cycle_graph(8), ("step", 0.3)),
        (lambda: nx.random_regular_graph(3, 10, seed=3), ("draw", 0.3, 71)),
    ],
)
def test_every_part_of_a_run_is_joined_by_pairs_of_the_medium(build, kind):
    graph = build()
    size = graph.number_of_nodes()
    rates = rates_of(size, kind)
    system = _units(graph, rates, 0.3, 1.0)
    state, record, clock = start(size, 0), [], 0.0
    for place in range(size * 240):
        elapsed, targets, state = system.event(state)
        if place >= size * 160:
            clock += elapsed
            units._note(record, clock, elapsed, targets)
    parts = units.together(record, size)
    assert any(len(part) > 1 for part in parts) and len(parts) > 1
    assert sparse.joined(parts, graph)
    times, _whole = units.emissions(record, parts)
    for place, part in enumerate(parts):
        if len(part) > 1:
            assert rates[list(part)].min() / units.rhythm(times[place]) >= 1.0 - GATE


@pytest.mark.slow
def test_a_cell_of_the_declared_grid_where_two_arcs_are_two_units():
    """Two arcs of disparate rhythm keep no relation, and the shaped law holds."""
    task = ("ring12", 0.3, 1.0, ("step", 0.3), ("none", 0))
    outcome = stage.run(*task, band=GATE, rhythm=True)
    assert outcome["parts"] == [list(range(9)), [9, 10, 11]]
    assert outcome["joined"] and outcome["scope"] and outcome["refusals"] == [0, 0]
    assert outcome["slowest"] == pytest.approx(0.782, abs=2e-3)
    assert max(max(row) for row in outcome["exact"]["relation"]) < 0.01
    error, ratios, relation = units.judged(outcome, "shaped")
    assert error < 1e-3 and ratios and relation < 1e-3
    under = gate.run(*task, free=outcome["parts"], rest=True)
    assert under["same"] and under["gated"]["unhandled"] == 0
    assert under["gated"]["refusals"][-1] == 0 and under["gated"]["breaks"] == 0


@pytest.mark.slow
def test_a_cell_of_the_declared_grid_where_related_neighbors_are_not_units():
    """Neighbors of close rhythm stay related, and the shaped law misses."""
    task = ("ring12", 0.1, 1.0, ("step", 0.6), ("none", 0))
    outcome = stage.run(*task, band=GATE, rhythm=True)
    assert sorted(len(part) for part in outcome["parts"]) == [1] * 8 + [2, 2]
    assert outcome["joined"] and outcome["scope"] and outcome["refusals"] == [0, 0]
    # The wave binds before the gate of Mutation does.
    assert outcome["slowest"] > 0.92
    assert max(max(row) for row in outcome["exact"]["relation"]) > 0.9
    error, _ratios, _relation = units.judged(outcome, "shaped")
    assert 0.02 < error < 0.08
    under = gate.run(*task, free=outcome["parts"], rest=True)
    assert not under["same"] and under["gated"]["unhandled"] == 0
    assert sorted(len(part) for part in under["gated"]["parts"]) == [1] * 10 + [2]
    assert under["gated"]["refusals"][-1] == 0
    assert sparse.joined(under["gated"]["parts"], MEDIA["ring12"]())


@pytest.mark.parametrize("gated", [False, True])
def test_the_engine_runs_the_law_on_a_ring(gated):
    graph = nx.cycle_graph(5)
    found = cases.formation(
        rates_of(5, ("step", 0.3)),
        start(5, 0),
        0.3,
        1.0,
        horizon=5.0,
        gated=gated,
        rest=gated,
        medium=list(graph.edges),
    )
    assert found["instants"] >= 8
    assert found["same_instants"] and found["same_decisions"] and found["same_words"]
    assert found["relations"] < 1e-6
    assert found["writes"][0] == found["writes"][1]
    assert found["breaks"][0] == found["breaks"][1]


@pytest.mark.slow
def test_a_declared_formation_on_a_ring_under_the_gate():
    found = cases.declared(("rest", cases.FORMATIONS[0], "ring12"))
    assert found["instants"] == 94 and found["decisions"] == 345
    assert found["same_instants"] and found["same_decisions"] and found["same_words"]
    assert found["relations"] < 1e-6
    assert found["writes"] == [[50, 9, 21], [50, 9, 21]]
    assert found["breaks"] == [1, 1] and found["taken"] == [0, 0]
    assert not [entry for entry in found["tally"] if entry[0] == "OZ" and not entry[2]]


@pytest.mark.slow
def test_the_declared_remesh_of_a_settled_ring():
    found = cases.declared(("remesh", cases.FORMATIONS[0], "ring12"))
    assert [len(part) for part in found["parts"]] == [5, 4, 2, 1]
    assert found["whole"] and max(found["apart"]) < 2e-3
    assert found["model_parts"]["same"] and found["model_parts"]["apart"] < 1e-6
    assert found["model_units"]["same"] and found["model_units"]["apart"] < 1e-6
    assert found["grouped"] == [] and found["again"] < 1e-12
    levels = [level / units.LEVEL for level in found["levels"]]
    assert levels == pytest.approx([1.207, 1.215, 1.091, 1.0], abs=2e-3)
