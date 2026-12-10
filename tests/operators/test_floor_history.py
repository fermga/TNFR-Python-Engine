"""The history of a medium: what the units made at its Expansions write.

Under the exchange a unit executes Expansion when one of its pairs emits and
it does not. In a history it then makes a unit, a copy of itself with a pair
to it. A birth that shares no pair of its maker writes no cycle: the rule of
the mother adds a tree to every unit of the first medium, and an insertion
lengthens the cycles that the first medium has. A copy of every pair keeps
the units within the steps of the first medium. A medium that emits as one
makes nothing, and a history ends there.

Research evidence for the floor rule set; the set is not canonical. The
statements are derived or observed on exact models at stated parameters. The
[module](_floor_history.py) owns the counts, the model that grows and the
declared reading, and no engine code runs here.
"""

import json
import math

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_history as hist

RISE = hist.RISE


def _grown(rule, medium, *, full=0.1, share=1.0, order="post", units=None):
    if medium[0] == "pair":
        pairs, forms = hist.pair_start(medium[1])
    elif medium[0] == "ring":
        pairs, forms = hist.ring_start(hist.RING, medium[1])
    else:
        pairs, forms = hist.torus_start(*hist.TORUS, medium[1])
    history = hist.History(pairs, forms, full=full, share=share, rule=rule, order=order)
    return history, hist.grow(history, units=units)


def _born(graph, maker, rule, emitters, name):
    """One birth on a graph, with no law: the pairs that the rule gives."""
    beside = list(graph[maker])
    graph.add_edge(maker, name)
    if rule == "copy":
        graph.add_edges_from((name, other) for other in beside)
    elif rule == "insert":
        for emitter in emitters:
            graph.remove_edge(maker, emitter)
            graph.add_edge(name, emitter)


def _count(graph):
    return hist.cycles(
        graph.number_of_nodes(),
        graph.number_of_edges(),
        nx.number_connected_components(graph),
    )


def test_a_birth_adds_as_many_cycles_as_the_pairs_that_it_shares():
    assert hist.cycles(12, 12) == 1 and hist.cycles(12, 24) == 13
    assert hist.cycles(7, 6) == 0 and hist.cycles(4, 2, pieces=2) == 0
    draws = np.random.default_rng(3)
    for rule in hist.RULES:
        graph = nx.cycle_graph(6)
        first = _count(graph)
        for name in range(6, 40):
            maker = int(draws.integers(graph.number_of_nodes()))
            shared = len(graph[maker]) if rule == "copy" else 0
            before = _count(graph)
            _born(graph, maker, rule, [next(iter(graph[maker]))], name)
            assert _count(graph) == before + shared
        if rule != "copy":
            assert _count(graph) == first == 1


def test_under_the_rule_of_the_mother_the_steps_are_those_of_the_generations():
    draws = np.random.default_rng(5)
    for makers in ("any", "last", "first"):
        graph, generation = nx.path_graph(2), {0: 0, 1: 0}
        for name in range(2, 200):
            maker = {
                "any": int(draws.integers(name)),
                "last": name - 1,
                "first": 0,
            }[makers]
            _born(graph, maker, "mother", [], name)
            generation[name] = generation[maker] + 1
        assert nx.is_tree(graph)
        deepest, farthest = max(generation.values()), nx.diameter(graph)
        # Two units stand apart by their generations and the first steps.
        assert farthest <= 1 + 2 * deepest
        most = max(degree for _unit, degree in graph.degree)
        assert nx.radius(graph) >= hist.least_farthest(200, most) - 1e-9
        if makers == "first":
            # One unit that makes them all: a star, and two steps.
            assert (deepest, farthest, most) == (1, 2, 199)
        if makers == "last":
            # The newest unit makes: a chain, and a step for each unit.
            assert (deepest, farthest, most) == (198, 199, 2)
        if makers == "any":
            assert deepest <= hist.LOG * math.log(200)
    assert hist.least_farthest(200, 2) == pytest.approx(99.5)
    assert hist.least_farthest(513, 14) == pytest.approx(math.log(171) / math.log(13))


def test_a_copy_of_every_pair_keeps_the_units_within_the_first_steps():
    draws = np.random.default_rng(7)
    for first in (nx.path_graph(2), nx.cycle_graph(12), nx.path_graph(9)):
        graph = first.copy()
        bound = max(nx.diameter(first), 2)
        for name in range(graph.number_of_nodes(), 60):
            # Several units make at one instant, each a copy of its maker.
            makers = draws.choice(graph.number_of_nodes(), size=2, replace=False)
            snapshot = graph.copy()
            for place, maker in enumerate(makers):
                child = graph.number_of_nodes()
                graph.add_edge(int(maker), child)
                graph.add_edges_from((child, other) for other in snapshot[int(maker)])
            assert nx.diameter(graph) <= bound


def test_an_insertion_lengthens_the_cycles_of_the_first_medium():
    draws = np.random.default_rng(9)
    for first in (nx.cycle_graph(12), nx.path_graph(2), nx.complete_graph(4)):
        graph = first.copy()
        units, pairs = first.number_of_nodes(), first.number_of_edges()
        for name in range(units, 300):
            maker = int(draws.integers(graph.number_of_nodes()))
            emitter = list(graph[maker])[int(draws.integers(len(graph[maker])))]
            _born(graph, maker, "insert", [emitter], name)
        assert _count(graph) == _count(first)
        # No unit gathers pairs: a unit of a chain has two.
        assert max(degree for _unit, degree in graph.degree) == max(
            2, max(degree for _unit, degree in first.degree)
        )
        assert nx.radius(graph) >= hist.chain_farthest(300, units, pairs)
    assert hist.chain_farthest(512, 12, 24) == pytest.approx(500 / 48)
    assert hist.chain_farthest(512, 2, 1) == 255.0


def test_a_medium_that_emits_as_one_makes_nothing():
    history, read = _grown("mother", ("pair", 0.0))
    assert read["kind"] == "ended" and read["births"] == 0
    assert read["after"] == {"made": 0, "instants apart": 0}
    assert read["end"]["units"] == 2 and read["end"]["relations"] == 1
    assert history.births == [] and history.mother == {}


def test_two_units_half_a_turn_apart_end_as_two_stars_that_emit_as_one():
    history, read = _grown("mother", ("pair", 0.5))
    assert read["kind"] == "ended" and read["births"] == 12
    # Every unit is made by one of the first two, in turn.
    assert read["makers"] == {"0": 12}
    assert [maker for _clock, maker, _emitters, _child in history.births] == [0, 1] * 6
    assert [emitters for _c, _m, emitters, _child in history.births] == [(1,), (0,)] * 6
    end = read["end"]
    assert (end["units"], end["pairs"], end["cycles"]) == (14, 13, 0)
    assert (end["farthest"], end["degree"], end["deepest"]) == (3, 7, 1)
    # Each pair of a maker and its unit holds a relation, and so does the first.
    assert end["born pairs"] == [12, 12] and end["relations"] == 13
    assert read["last birth"] == pytest.approx(5.595, abs=1e-3)
    assert read["after"] == {"made": 0, "instants apart": 0}
    # A new unit has the rate of its maker after the rise.
    rates = sorted(set(np.round(history.system.intrinsic, 9)))
    assert rates == pytest.approx([1.0, RISE])
    # The first birth falls at the first emission, half a turn on.
    assert history.births[0][0] == pytest.approx(0.5)


def test_the_order_of_the_rate_changes_the_count_and_not_the_shape():
    _history, read = _grown("mother", ("pair", 0.5), order="pre")
    assert read["kind"] == "ended" and read["births"] == 18
    end = read["end"]
    assert (end["units"], end["farthest"], end["deepest"]) == (20, 3, 1)
    assert end["degree"] == 10 and end["cycles"] == 0


def test_an_insertion_writes_a_chain_from_two_units():
    history, read = _grown("insert", ("pair", 0.5))
    assert read["kind"] == "ended" and read["births"] == 12
    end = read["end"]
    assert (end["units"], end["pairs"], end["cycles"]) == (14, 13, 0)
    # A path: every unit has two pairs at the most, and the steps are the units.
    assert (end["farthest"], end["degree"]) == (13, 2)
    assert nx.is_isomorphic(history.medium(), nx.path_graph(14))
    assert read["makers"] == {str(depth): 2 for depth in range(6)}
    assert end["deepest"] == 6


def test_a_copy_of_every_pair_writes_cycles_and_no_distance():
    _history, read = _grown("copy", ("pair", 0.5), units=64)
    assert read["kind"] == "units"
    assert [shape["farthest"] for _count_, shape in read["marks"]] == [2, 2, 2]
    end = read["end"]
    assert (end["units"], end["degree"]) == (64, 63)
    assert end["cycles"] == 1383 and end["deepest"] == 5


def test_at_a_slow_share_a_new_unit_leaves_the_phase_of_its_maker_and_makes():
    history, read = _grown("mother", ("pair", 0.5), share=0.1, units=64)
    assert read["kind"] == "units" and read["end"]["units"] == 64
    # Units of three generations make, and the medium stays a tree.
    assert read["makers"] == {"0": 22, "1": 24, "2": 14, "3": 2}
    marks = dict(read["marks"])
    assert [marks[count]["deepest"] for count in (16, 32, 64)] == [2, 3, 4]
    assert [marks[count]["farthest"] for count in (16, 32, 64)] == [5, 6, 8]
    for shape in marks.values():
        assert shape["cycles"] == 0
        assert shape["farthest"] <= 1 + 2 * shape["deepest"]
        assert shape["deepest"] <= hist.LOG * math.log(shape["units"])
    assert nx.is_tree(history.medium())
    assert marks[64]["generation"] == pytest.approx(1.875)


def test_an_insertion_lengthens_a_ring_by_half_a_step_for_each_unit():
    history, read = _grown("insert", ("ring", 0), share=0.1, units=64)
    marks = dict(read["marks"])
    assert [marks[count]["farthest"] for count in (16, 32, 64)] == [8, 16, 32]
    assert all(
        shape["cycles"] == 1 and shape["degree"] == 2 for shape in marks.values()
    )
    assert nx.is_isomorphic(history.medium(), nx.cycle_graph(64))


def test_on_a_torus_the_rule_of_the_mother_adds_trees_and_an_insertion_chains():
    _history, read = _grown("mother", ("torus", 0), units=64)
    assert read["start"]["cycles"] == 13 and read["start"]["farthest"] == 3
    assert all(shape["cycles"] == 13 for _count_, shape in read["marks"])
    assert read["end"]["farthest"] <= 3 + 2 * read["end"]["deepest"]
    _history, read = _grown("insert", ("torus", 0), share=0.1, units=64)
    marks = dict(read["marks"])
    assert [marks[count]["farthest"] for count in (16, 32, 64)] == [4, 7, 11]
    assert all(
        shape["cycles"] == 13 and shape["degree"] == 4 for shape in marks.values()
    )


def test_a_history_is_built_from_declared_rules_and_orders():
    pairs, forms = hist.pair_start(0.5)
    with pytest.raises(ValueError, match="unknown rule"):
        hist.History(pairs, forms, full=0.1, share=1.0, rule="graft")
    with pytest.raises(ValueError, match="unknown order"):
        hist.History(pairs, forms, full=0.1, share=1.0, rule="mother", order="mid")
    history = hist.History(pairs, forms, full=0.1, share=1.0, rule="mother")
    assert history.beside(0) == [1] and history.depth(1) == 0
    elapsed, fired, made = history.event(births=False)
    assert fired == (1,) and made == () and elapsed == pytest.approx(0.5)
    assert len(history.system.nodes) == 2
    # The next emission, of the first unit, makes the second unit expand.
    elapsed, fired, made = history.event()
    assert fired == (0,) and made == (2,)
    assert history.mother == {2: 1} and history.depth(2) == 1
    assert history.pairs == {(0, 1), (1, 2)}
    assert history.state[2] == history.state[1]
    # It has the rate of its maker after the rise: one step above the rate
    # to which that maker had lowered at its own emission.
    assert history.system.intrinsic[2] == history.system.intrinsic[1]
    assert history.system.intrinsic[1] == pytest.approx(1.0, abs=1e-12)
    assert history.system.intrinsic[0] == pytest.approx(1.0, abs=1e-12)
    pairs, forms = hist.torus_start(3, 4, 0)
    assert len(pairs) == 24 and len(forms) == 12
    assert sorted(degree for _unit, degree in nx.Graph(pairs).degree) == [4] * 12


def _history(**changes):
    """One synthetic history of the reading, with what a test changes."""
    start = {"units": 2, "pairs": 1, "cycles": 0, "farthest": 1, "degree": 1}
    start.update(deepest=0, generation=0.0)
    end = dict(start, units=14, pairs=13, farthest=3, degree=7, deepest=1)
    end.update({"born pairs": [12, 12], "generation": 0.86})
    read = {
        "start": start,
        "marks": [],
        "kind": "ended",
        "end": end,
        "makers": {"0": 12},
        "births": 12,
        "last birth": 5.6,
        "after": {"made": 0, "instants apart": 0},
    }
    read.update(changes)
    return read


def _tree(units, deepest, generation):
    return {
        "units": units,
        "pairs": units - 1,
        "cycles": 0,
        "farthest": 1 + 2 * deepest,
        "degree": 9,
        "deepest": deepest,
        "generation": generation,
        "born pairs": [units // 2, units - 2],
    }


def test_the_regularities_of_a_reading_follow_its_criteria():
    marks = [
        [32, _tree(32, 3, 1.6)],
        [128, _tree(128, 5, 2.4)],
        [512, _tree(512, 7, 3.1)],
    ]
    grown = _history(kind="units", marks=marks, end=_tree(512, 7, 3.1), births=510)
    del grown["after"]
    chain = dict(_history()["end"], farthest=13, degree=2, deepest=6)
    copied = dict(_history()["end"], units=64, pairs=1446, cycles=1383, farthest=2)
    results = [
        (("mother", 0.1, 1.0, "post", ("pair", 0.4)), _history()),
        (("mother", 0.1, 0.1, "post", ("pair", 0.4)), grown),
        (("insert", 0.1, 1.0, "post", ("pair", 0.4)), _history(end=chain)),
        (("copy", 0.1, 1.0, "post", ("pair", 0.4)), _history(end=copied, kind="units")),
        (("copy", 0.3, 1.0, "post", ("pair", 0.4)), {"error": "broken"}),
    ]
    found = hist.regularities(results)
    assert (found["histories"], found["broken"]) == (5, 1)
    for name in (
        "H1 no cycle is written",
        "H2 an ended history stays ended",
        "H3 the steps of a forest",
        "H4 no chain under the rule of the mother",
        "H5 inserted: in proportion",
        "H6 copied: within the first steps",
    ):
        assert found[name][2], name
    assert found["H1 no cycle is written"][:2] == [3, 3]
    assert found["H3 the steps of a forest"][:2] == [5, 5]
    assert found["ended"] == 2 and found["units of the ended"] == [14, 14]
    assert found["histories of the mother that reach their units"] == 1
    assert found["deepest generation at 32, 128 and 512 units"] == [[3, 5, 7]]
    assert found["mean generation from 32 units on"] == [[1.6, 2.4, 3.1]]
    assert found["deepest generation at a share of one"] == {1: 1}
    assert found["pairs of a maker and its unit that hold a relation"] == [268, 522]

    def one(rule, read, share=1.0):
        return hist.regularities([((rule, 0.1, share, "post", ("pair", 0.4)), read)])

    # A cycle that a history of the mother writes.
    wound = _history(end=dict(_history()["end"], cycles=1))
    assert not one("mother", wound)["H1 no cycle is written"][2]
    # An ended history that makes a unit afterwards.
    again = _history(after={"made": 3, "instants apart": 2})
    assert not one("mother", again)["H2 an ended history stays ended"][2]
    # Steps beyond the generations.
    far = _history(end=dict(_history()["end"], farthest=4))
    assert not one("mother", far)["H3 the steps of a forest"][2]
    # A chain under the rule of the mother.
    deep = _history(end=dict(_history()["end"], deepest=12, farthest=25))
    assert not one("mother", deep)["H4 no chain under the rule of the mother"][2]
    # An insertion that falls short of its steps, and one that gathers pairs.
    short = _history(end=dict(chain, units=514, pairs=513, farthest=200))
    assert not one("insert", short)["H5 inserted: in proportion"][2]
    hub = _history(end=dict(chain, degree=3))
    assert not one("insert", hub)["H5 inserted: in proportion"][2]
    # A copy that leaves the first steps.
    loose = _history(end=dict(copied, farthest=3), kind="units")
    assert not one("copy", loose)["H6 copied: within the first steps"][2]


def test_the_table_is_made_of_three_rules_on_three_first_media(tmp_path):
    jobs = hist.tasks()
    assert len(jobs) == 144 and len(set(map(str, jobs))) == 144
    assert {job[0] for job in jobs} == set(hist.RULES)
    assert {job[4] for job in jobs} == {
        ("pair", 0.4),
        ("pair", 0.6),
        ("ring", 2),
        ("ring", 3),
        ("torus", 2),
        ("torus", 3),
    }
    assert hist.UNITS == {"mother": 512, "copy": 128, "insert": 512}
    assert (hist.TURNS, hist.ENDED, hist.AFTER, hist.LOG) == (60.0, 12, 40, 4.0)
    assert hist.MARKS == (16, 32, 64, 128, 256, 512)
    task, outcome = hist._cell(("graft", 0.1, 1.0, "post", ("pair", 0.4)))
    assert task[0] == "graft" and "error" in outcome
    path = tmp_path / "runs.jsonl"
    path.write_text(json.dumps([list(jobs[0]), {"kind": "ended"}]) + "\n")
    assert hist.load(str(path)) == [
        [["mother", 0.1, 1.0, "post", ["pair", 0.4]], {"kind": "ended"}]
    ]


# Declared histories of the reading, with what the reading stored of each:
# how it stops, its units, farthest steps, deepest generation, most pairs of
# a unit, births and the turns of the last one.
DECLARED = (
    (("mother", 0.1, 1.0, "post", ("pair", 0.4)), "ended", 12, 3, 1, 6, 10, 4.674681),
    (("mother", 0.3, 1.0, "pre", ("pair", 0.6)), "ended", 18, 3, 1, 9, 16, 7.630502),
    (("insert", 0.3, 1.0, "post", ("pair", 0.4)), "ended", 10, 9, 4, 2, 8, 3.714946),
    (("mother", 0.3, 1.0, "post", ("ring", 3)), "ended", 78, 8, 1, 10, 66, 4.161269),
    (("copy", 0.3, 0.1, "pre", ("ring", 3)), "units", 133, 6, 5, 81, 121, 0.736763),
)


@pytest.mark.parametrize(
    "task, kind, units, farthest, deepest, degree, births, last", DECLARED
)
def test_declared_histories_are_solved_again(
    task, kind, units, farthest, deepest, degree, births, last
):
    found = hist.run(*task)
    end = found["end"]
    assert found["kind"] == kind
    assert (end["units"], end["farthest"], end["deepest"], end["degree"]) == (
        units,
        farthest,
        deepest,
        degree,
    )
    assert found["births"] == births == units - found["start"]["units"]
    assert found["last birth"] == pytest.approx(last, abs=1e-6)
    if kind == "ended":
        # Every pair of a maker and its unit holds a relation, and over the
        # instants that follow nothing is made and the medium emits as one.
        assert end["born pairs"] == [births, births]
        assert found["after"] == {"made": 0, "instants apart": 0}
    if task[0] != "copy":
        assert end["cycles"] == found["start"]["cycles"]


@pytest.mark.slow
def test_a_declared_history_of_the_mother_is_a_tree_of_fifteen_generations():
    found = hist.run("mother", 0.1, 0.1, "pre", ("pair", 0.4))
    end = found["end"]
    assert (found["kind"], end["units"], end["pairs"], end["cycles"]) == (
        "units",
        513,
        512,
        0,
    )
    assert (end["farthest"], end["deepest"], end["degree"]) == (29, 15, 14)
    makers = {int(key): value for key, value in found["makers"].items()}
    assert [makers[key] for key in sorted(makers)] == [
        20,
        35,
        47,
        57,
        64,
        67,
        63,
        51,
        39,
        27,
        18,
        12,
        7,
        3,
        1,
    ]
    assert end["generation"] == pytest.approx(6.122807, abs=1e-6)
    assert end["born pairs"] == [286, 511]
    # At every count read the steps are within those of the first medium
    # plus twice the deepest generation, which stays within four times the
    # logarithm of the units, and the mean generation under that logarithm.
    shapes = [shape for _count, shape in found["marks"]]
    assert [shape["units"] for shape in shapes] == [16, 33, 65, 129, 256, 513]
    assert [shape["farthest"] for shape in shapes] == [9, 15, 17, 23, 27, 29]
    assert [shape["deepest"] for shape in shapes] == [6, 7, 9, 13, 13, 15]
    for shape in shapes:
        assert shape["farthest"] <= 1 + 2 * shape["deepest"]
        assert shape["deepest"] <= hist.LOG * math.log(shape["units"])
        assert shape["generation"] < math.log(shape["units"])
