"""The parts of a medium as units: the law on counted pairs.

A part is a set of units that emits as one. Under the exchange a unit of a
part rises, at an emission of another part, one step for each of its pairs
with that part. Where every unit of a part has as many, the cut is even,
and the part takes those steps as one. Parts of alike units are then units
of the same law on pairs that are counted, parts of unlike units that hold
no relation with each other are such units with a level of their own, and
a cut that is not even gives no unit.

Research evidence for the floor rule set; the set is not canonical. The
statements are derived or observed on exact models at stated parameters. The
[module](_floor_part_units.py) owns the counts, the model of counted pairs,
the remesh and the declared reading, and no engine code runs here.
"""

import copy
import json

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_part_units as pu
from tests.operators._floor_emission_model import BOOST, FLOOR
from tests.operators._floor_pressure_sweep import EVENTS_RATIO
from tests.operators._floor_proportions import ProportionExchangeModel
from tests.operators._floor_resonant_relation_model import set_at_rest

RISE, GATE, LEVEL = pu.RISE, pu.GATE, pu.LEVEL
THREE = [tuple(range(0, 3)), tuple(range(3, 7)), tuple(range(7, 12))]


def _units(graph, intrinsic, full=0.1, share=1.0):
    support = graph.copy()
    nx.set_edge_attributes(support, 0.0, "weight")
    return ProportionExchangeModel(
        support,
        full=full,
        step=share,
        intrinsic=np.asarray(intrinsic, float),
        ratio=EVENTS_RATIO,
        record=False,
        band=GATE,
        rhythm=True,
        reading="pairs",
    )


def _alike(parts, seed, size=12):
    """Rates and forms that are one inside each part, drawn for the parts."""
    draw = np.random.default_rng(seed)
    rate = draw.uniform(0.8, 1.2, len(parts))
    form = FLOOR + BOOST * draw.uniform(0.1, 0.9, len(parts))
    intrinsic, state = np.empty(size), np.empty(size)
    for index, part in enumerate(parts):
        intrinsic[list(part)], state[list(part)] = rate[index], form[index]
    return intrinsic, state


@pytest.fixture(scope="module")
def two_fours():
    """A complete medium of eight unlike units that settles in two parts of four."""
    system, state, found = pu.settle_on(
        nx.complete_graph(8), 0.1, 0.1, ("step", 0.3), 0, windows=1, after=1
    )
    assert found["kind"] == "settled"
    return system, state, [tuple(part) for part in found["order"]]


def test_the_counts_of_a_cut():
    arcs = THREE
    _place, between, each = pu.counted(list(nx.cycle_graph(12).edges), arcs, 12)
    # A ring cut into three arcs: one pair between every two of them. The
    # units inside an arc have no pair outside it and its two ends have one.
    assert between.tolist() == [[0, 1, 1], [1, 0, 1], [1, 1, 0]]
    assert each[1].tolist() == [2, 0, 0]
    assert each[0].tolist() == [1, 0, 1] and each[2].tolist() == [1, 1, 0]
    assert pu.uneven(arcs, each) == 1.0
    # Where every pair can relate every cut is even, and a part takes at an
    # emission of another as many steps as the other has units.
    _place, between, each = pu.counted(list(nx.complete_graph(12).edges), arcs, 12)
    assert pu.uneven(arcs, each) == 0.0
    assert between.tolist() == [[0, 12, 15], [12, 0, 20], [15, 20, 0]]
    assert pu.steps([3, 4, 5], between).tolist() == [[0, 4, 5], [3, 0, 5], [3, 4, 0]]
    # A torus of six by six: its columns are an even cut with one step to
    # each neighbour, and so are the columns taken three apart. Two columns
    # side by side are not: each sees another set.
    torus = list(pu.MEDIA["torus36"]().edges)
    columns = [tuple(6 * row + column for row in range(6)) for column in range(6)]
    _place, between, each = pu.counted(torus, columns, 36)
    assert pu.uneven(columns, each) == 0.0
    assert pu.steps([6] * 6, between)[0].tolist() == [0, 1, 0, 0, 0, 1]
    apart = pu.composed(columns, [(0, 3), (1, 4), (2, 5)])
    _place, between, each = pu.counted(torus, apart, 36)
    assert pu.uneven(apart, each) == 0.0
    assert pu.steps([12] * 3, between).tolist() == [[0, 1, 1], [1, 0, 1], [1, 1, 0]]
    beside = pu.composed(columns, [(0, 1), (2, 3), (4, 5)])
    _place, _between, each = pu.counted(torus, beside, 36)
    assert pu.uneven(beside, each) == 1.0


def test_the_rest_of_a_set_alone_is_that_of_the_exact_models():
    rates = np.array([1.0, 0.95, 0.9, 0.97])
    between = 0.1 * (np.ones((4, 4)) - np.eye(4))
    period, heights, _angles, opens = set_at_rest(rates, between, EVENTS_RATIO)
    found = pu.rest_alone(np.ones(4), rates, np.full(4, LEVEL), between)
    assert opens and found[0] == pytest.approx(period, rel=1e-12)
    assert found[1] == pytest.approx(heights, abs=1e-12)
    # Unlike units rest above the level of a unit, and alike ones at it.
    own = pu.level_alone(np.ones(4), rates, np.full(4, LEVEL), between)
    assert own == pytest.approx(0.3127746538, abs=1e-9) and own > LEVEL
    alike = pu.level_alone(
        np.ones(3), np.full(3, 0.9), np.full(3, LEVEL), between[:3, :3]
    )
    assert alike == pytest.approx(LEVEL, rel=1e-12)
    # Two units too far apart for their relation do not open each other.
    weak = np.array([[0.0, 0.01], [0.01, 0.0]])
    assert pu.rest_alone(np.ones(2), [1.0, 0.5], np.full(2, LEVEL), weak) is None
    # A set alone stands at its level after the time that its flow gives.
    left = pu.time_to_level(np.ones(4), rates, np.full(4, LEVEL), between, found[1])
    assert left == pytest.approx(0.0, abs=1e-12)
    later = pu.time_to_level(
        np.ones(4), rates, np.full(4, LEVEL), between, found[1] + BOOST
    )
    assert later == pytest.approx(period, rel=1e-9)


def test_units_of_size_one_follow_the_law_of_the_units():
    graph = nx.cycle_graph(7)
    graph.add_edges_from([(0, 3), (2, 5)])
    draw = np.random.default_rng(9)
    intrinsic = draw.uniform(0.8, 1.2, 7)
    state = FLOOR + BOOST * draw.uniform(0.05, 0.95, 7)
    whole = _units(graph, intrinsic, full=0.3, share=0.1)
    alone = [(unit,) for unit in range(7)]
    same, forms, without = pu.remesh(whole, state, alone)
    assert without == [] and forms == pytest.approx(state, abs=1e-12)
    assert same.sizes.tolist() == [1.0] * 7 and set(same.levels) == {LEVEL}
    first, _state, _most = pu.follow(whole, state.copy(), 300)
    second, _state, _most = pu.follow(same, forms.copy(), 300)
    far, parted = pu.beside(pu.in_parts(first, alone), second, 1.0)
    assert parted is None and far < 1e-10


@pytest.mark.parametrize("seed, share", [(0, 1.0), (1, 0.1), (3, 1.0)])
def test_parts_of_alike_units_follow_the_same_law_on_counted_pairs(seed, share):
    intrinsic, state = _alike(THREE, seed)
    whole = _units(nx.complete_graph(12), intrinsic, share=share)
    reduced, forms, _without = pu.remesh(whole, state, THREE, "unit", "mean")
    assert reduced.sizes.tolist() == [3.0, 4.0, 5.0]
    assert reduced.joined.tolist() == [[0, 12, 15], [12, 0, 20], [15, 20, 0]]
    # A part has the rate at which the inverse rates of its units add.
    assert reduced.intrinsic * reduced.sizes == pytest.approx(
        [intrinsic[part[0]] for part in THREE]
    )
    record, _state, most = pu.follow(whole, state.copy(), 300, THREE)
    other, _state, _most = pu.follow(reduced, forms.copy(), 300)
    far, parted = pu.beside(pu.in_parts(record, THREE), other, 1.0)
    # The same emitters at the same instants, through relations between the
    # parts that come to the full one and through instants at which two
    # parts emit as one.
    assert parted is None and far < 1e-10
    assert most == pytest.approx(1.0) and any(len(fired) > 1 for _c, fired in other)
    rate = [1.0 / (1.0 / whole.intrinsic[list(part)]).sum() for part in THREE]
    assert reduced.intrinsic == pytest.approx(rate, rel=1e-10)
    # The exchange keeps the product of the rates of the parts, each to the
    # power of its size.
    kept = float(np.sum(reduced.sizes * np.log(reduced.intrinsic)))
    start = float(np.sum(reduced.sizes * np.log(intrinsic[[0, 3, 7]] / reduced.sizes)))
    assert kept == pytest.approx(start, abs=1e-9)


def test_the_step_taken_again_is_the_step_on_the_sets():
    pairs = [(2 * place, 2 * place + 1) for place in range(6)]
    sets = [(0, 3), (1, 4), (2, 5)]
    whole_cut = pu.composed(pairs, sets)
    assert whole_cut == [(0, 1, 6, 7), (2, 3, 8, 9), (4, 5, 10, 11)]
    intrinsic, state = _alike(whole_cut, 5)
    whole = _units(nx.complete_graph(12), intrinsic)
    two, forms_two, _without = pu.remesh(whole, state, pairs, "unit", "mean")
    three, forms_three, _without = pu.remesh(two, forms_two, sets, "unit", "mean")
    direct, forms, _without = pu.remesh(whole, state, whole_cut, "unit", "mean")
    # Sizes add, counts add and inverse rates add: the sets of the parts are
    # the parts of the cut into sets.
    assert three.sizes.tolist() == direct.sizes.tolist() == [4.0, 4.0, 4.0]
    assert three.joined.tolist() == direct.joined.tolist()
    assert three.joined[0].tolist() == [0.0, 16.0, 16.0]
    assert three.intrinsic == pytest.approx(direct.intrinsic, rel=1e-12)
    assert forms_three == pytest.approx(forms, abs=1e-12)
    first, _state, most = pu.follow(whole, state.copy(), 200, whole_cut)
    second, _state, _most = pu.follow(two, forms_two.copy(), 200)
    third, _state, _most = pu.follow(three, forms_three.copy(), 200)
    assert most > 0.5
    for record, cut in ((first, whole_cut), (second, sets)):
        far, parted = pu.beside(pu.in_parts(record, cut), third, 1.0)
        assert parted is None and far < 1e-10


@pytest.mark.parametrize("seed, share, full", [(0, 1.0, 0.1), (1, 0.1, 0.3)])
def test_the_columns_of_a_torus_are_a_ring_of_units(seed, share, full):
    # Each unit of a column has one pair with each neighbour column, so a
    # column of alike units takes one step, as a unit does, and holds with
    # a neighbour one full conductance for each of its units: the medium of
    # the columns has the numbers of a ring of six units.
    columns = [tuple(6 * row + column for row in range(6)) for column in range(6)]
    intrinsic, state = _alike(columns, seed, size=36)
    first = [column[0] for column in columns]
    torus = _units(pu.MEDIA["torus36"](), intrinsic, full=full, share=share)
    ring = _units(nx.cycle_graph(6), intrinsic[first], full=full, share=share)
    reduced, _forms, _without = pu.remesh(torus, state, columns, "unit", "mean")
    assert pu.steps(reduced.sizes, reduced.joined)[0].tolist() == [0, 1, 0, 0, 0, 1]
    assert reduced.intrinsic * reduced.sizes == pytest.approx(intrinsic[first])
    whole, _state, most = pu.follow(torus, state.copy(), 300, columns)
    units_, _state, _most = pu.follow(ring, state[first].copy(), 300)
    far, parted = pu.beside(pu.in_parts(whole, columns), units_, 1.0)
    assert parted is None and far < 1e-10
    assert most == pytest.approx(1.0) and any(len(fired) > 1 for _c, fired in units_)


def test_parts_of_unlike_units_are_units_with_a_level_of_their_own(two_fours):
    system, state, parts = two_fours
    cut = pu.cut_of(system, parts)
    assert cut["sizes"] == [4.0, 4.0] and cut["uneven"] == 0.0
    assert cut["steps"] == [[0.0, 4.0], [4.0, 0.0]]
    assert cut["related pairs across"] == 0 and cut["pairs across"] == 16
    assert min(cut["spread of rates in a part"]) > 1.1
    read = pu.against(system, state, parts, cycles=40)
    period, lags = read["rest"]
    assert period == pytest.approx(1.0902073859, abs=1e-9)
    assert lags[1] == pytest.approx(0.6935731695, abs=1e-9)
    # With its own level a part emits at the instants of its units.
    own = read["own"]
    assert own["without a rest alone"] == 0 and own["parted at"] is None
    assert own["instants apart"] < 1e-10
    assert abs(own["period apart"]) < 1e-10 and own["lag apart"] < 1e-10
    # With the level of a unit it misses the period by eight in a hundred.
    unit = read["unit"]
    assert unit["period apart"] == pytest.approx(0.0770, abs=1e-3)
    # The level of a part stands above that of a unit.
    reduced, _forms, _without = pu.remesh(system, state, parts)
    assert np.all(reduced.levels > LEVEL + 0.01)


def test_a_part_pushed_as_one_answers_as_its_unit(two_fours):
    system, state, parts = two_fours
    found = pu.pushed(system, state, parts, counts=(-1.0, -0.25, 1.0))
    before = pu.against(system, state, parts, cycles=40)["rest"]
    by = {(read["part"], read["steps"]): read for read in found}
    for steps in (-1.0, -0.25):
        read = by[(0, steps)]
        # No relation is written between the parts and no unit refuses: the
        # instants of the parts are those of the medium, to its new rest.
        assert read["whole"] and read["relation between parts"] <= pu.NONE
        assert read["refusals"] == 0 and read["refusals of the parts"] == 0
        assert read["parted at"] is None and read["instants apart"] < 1e-10
        moved = pu.apart(read["rest"], before)
        assert abs(moved[0]) > 3e-3 and moved[1] > 1e-2
        same = pu.apart(read["rest of the parts"], read["rest"])
        assert abs(same[0]) < 1e-10 and same[1] < 1e-10
    # A whole step up brings the two parts within a quarter of a period: a
    # relation is written between them, and the fourth statement is silent.
    read = by[(0, 1.0)]
    assert read["relation between parts"] > 0.9 and read["parted at"] is not None


def test_related_parts_of_unlike_units_are_units_with_an_error():
    system, state, found = pu.settle_on(
        nx.complete_graph(8), 0.1, 1.0, ("step", 0.6), 1, windows=1, after=1
    )
    parts = [tuple(part) for part in found["order"]]
    cut = pu.cut_of(system, parts)
    assert sorted(cut["sizes"]) == [2.0, 3.0, 3.0] and cut["uneven"] == 0.0
    assert cut["related pairs across"] == 6
    own = pu.against(system, state, parts, cycles=60)["own"]
    assert own["rest"] is not None and own["without a rest alone"] == 0
    assert 1e-4 < abs(own["period apart"]) < 2e-3
    assert 1e-3 < own["lag apart"] < 1e-2


def test_an_arc_of_a_ring_is_no_unit():
    system, state, found = pu.settle_on(
        nx.cycle_graph(12), 0.1, 1.0, ("step", 0.3), 0, windows=2, after=1
    )
    assert found["kind"] == "settled"
    parts = [tuple(part) for part in found["order"]]
    cut = pu.cut_of(system, parts)
    assert sorted(cut["sizes"]) == [2.0, 3.0, 7.0] and cut["uneven"] == 1.0
    assert cut["interior units"] == 6
    # A unit with no pair outside its arc keeps its rate, and an end unit
    # moves by whole steps of the rise.
    place, _between, each = pu.counted(list(system.pairs), parts, 12)
    inside = [unit for unit in range(12) if each[unit].sum() == each[unit, place[unit]]]
    rate = system.intrinsic.copy()
    later = copy.deepcopy(system)
    _record, _state, _most = pu.follow(later, state.copy(), 2)
    moved = np.log(later.intrinsic / rate) / np.log(RISE)
    assert len(inside) == 6 and np.all(moved[inside] == 0.0)
    assert np.abs(moved).max() == pytest.approx(1.0)
    assert moved == pytest.approx(np.round(moved), abs=1e-9)
    # No arc of several units rests alone at its rates, and the arcs taken
    # as units miss the period of the ring and its lags.
    own = pu.against(system, state, parts, cycles=60)["own"]
    assert own["without a rest alone"] == 3
    assert own["rest"] is None or abs(own["period apart"]) > 1e-2


def _run(name, uneven=0.0, related=0, spread=1.2, own=None, unit=None, **more):
    exact = {
        "rest": [1.0, [0.0, 0.5]],
        "period apart": 0.0,
        "lag apart": 0.0,
        "instants apart": 0.0,
        "parted at": None,
        "without a rest alone": 0,
    }
    lost = {"rest": None, "instants apart": 0.3, "parted at": 5}
    lost["without a rest alone"] = 0
    found = {
        "kind": "settled",
        "parts": 2,
        "refusals": 0,
        "cut": {
            "uneven": uneven,
            "related pairs across": related,
            "spread of rates in a part": [spread, 1.0],
            "steps": [[0.0, 4.0], [4.0, 0.0]],
        },
        "against": {
            "rest": [1.0, [0.0, 0.5]],
            "own": exact if own is None else own,
            "unit": lost if unit is None else unit,
        },
    }
    found.update(more)
    return [(name, 0.1, 1.0, ["step", 0.3], 2), found]


def test_the_regularities_of_a_reading_follow_its_criteria():
    near = {"rest": [1.004, [0.0, 0.51]], "period apart": 4e-3, "lag apart": 1e-2}
    near.update({"instants apart": 0.02, "parted at": None})
    near["without a rest alone"] = 0
    clean = {"whole": True, "relation between parts": 0.0, "refusals": 0}
    clean.update({"refusals of the parts": 0, "without a rest alone": 0})
    together = dict(clean, **{"instants apart": 1e-13, "parted at": None})
    joined = dict(clean, **{"relation between parts": 0.9, "instants apart": 0.1})
    joined["parted at"] = 12
    taken = {
        "kind": "settled",
        "sets": [[0, 1], [2]],
        "cut": {"related pairs across": 0},
        "against": {"rest": [1.0, [0.0, 0.5]], "own": _run("x")[1]["against"]["own"]},
    }
    results = [
        _run("complete8", pushed=[together, joined], again=[taken]),
        _run("complete8", related=3, own=near),
        _run("ring24", uneven=1.0, own={"rest": None, "without a rest alone": 2}),
        [("complete6", 0.1, 1.0, ["step", 0.3], 2), {"kind": "one", "parts": 1}],
        [("complete6", 0.1, 1.0, ["step", 0.3], 3), {"error": "broken"}],
    ]
    found = pu.regularities(results)
    assert found["runs"] == 5 and found["broken"] == 1
    assert found["L1 a part with its own level, at rest"] == [1, 1, True]
    assert found["L2 its instants"] == [1, 1, True]
    assert found["L3 the level of a unit misses"] == [1, 1, True]
    assert found["L4 related parts: near"] == [1, 1, True]
    assert found["L5 few pairs: no even cut"] == [1, 1, True]
    assert found["L6 no unit on an uneven cut"] == [1, 1, True]
    # Only the push that writes no relation between the parts is read.
    assert found["L7 a part pushed as one"] == [1, 1, True]
    assert found["L8 the step taken again"] == [1, 1, True]
    assert found["by medium"]["complete6"] == {"one": 1}
    assert found["even cuts"] == 2 and found["uneven cuts"] == 1
    # A part that misses its instants, a part with the level of a unit that
    # does not miss, and a part of an uneven cut that is a unit.
    off = dict(_run("x")[1]["against"]["own"], **{"instants apart": 1e-3})
    off.update({"period apart": 1e-4})
    fine = _run("x")[1]["against"]["own"]
    found = pu.regularities(
        [
            _run("complete8", own=off, unit=fine),
            _run("ring24", uneven=1.0, own=fine),
        ]
    )
    assert found["L1 a part with its own level, at rest"] == [0, 1, False]
    assert found["L2 its instants"] == [0, 1, False]
    assert found["L3 the level of a unit misses"] == [0, 1, False]
    assert found["L6 no unit on an uneven cut"] == [0, 1, False]
    assert found["L7 a part pushed as one"] == [0, 0, False]


def test_the_table_is_made_of_media_of_two_kinds(tmp_path):
    jobs = pu.tasks()
    assert len(jobs) == 240 and len(set(map(str, jobs))) == 240
    even = [job for job in jobs if job[0] in pu.EVEN_MEDIA]
    few = [job for job in jobs if job[0] in pu.FEW_PAIRS]
    assert len(even) == 192 and len(few) == 48
    assert {job[4] for job in jobs} == {2, 3}
    assert pu.EVEN_MEDIA == ("complete6", "complete8", "complete12", "complete16")
    assert pu.FEW_PAIRS == ("ring24", "torus36", "random20")
    assert (pu.CYCLES, pu.BESIDE, pu.PUSHED) == (150, 20, 30)
    assert pu.PUSHES == (-1.0, -0.25, 0.25, 1.0) and pu.AGAIN == (4, 5)
    assert (pu.EXACT, pu.TOGETHER, pu.MISSED, pu.FAR) == (1e-9, 1e-6, 1e-6, 1e-3)
    assert (pu.NEAR_PERIOD, pu.NEAR_LAG, pu.MOST) == (1e-2, 3e-2, 0.9)
    assert len(pu.tasks(starts=(0,))) == 120
    task, outcome = pu._cell(("no medium", 0.1, 1.0, ["step", 0.3], 2))
    assert task[0] == "no medium" and "error" in outcome
    path = tmp_path / "runs.jsonl"
    path.write_text(json.dumps([list(jobs[0]), {"kind": "one"}]) + "\n")
    assert pu.load(str(path)) == [
        [["complete6", 0.1, 1.0, ["step", 0.3], 2], {"kind": "one"}]
    ]


def _read(found):
    """The pushes of a run after which the parts stay apart with no refusal."""
    return [
        push
        for push in found["pushed"]
        if push["whole"]
        and push["relation between parts"] <= pu.NONE
        and push["refusals"] == 0
        and push["refusals of the parts"] == 0
    ]


@pytest.mark.slow
def test_a_declared_run_of_six_units_is_solved_again():
    found = pu.run("complete6", 0.1, 1.0, ["step", 0.3], 2)
    assert found["kind"] == "settled" and found["refusals"] == 0
    cut = found["cut"]
    assert cut["sizes"] == [2.0, 2.0, 2.0] and cut["uneven"] == 0.0
    assert cut["steps"][0] == [0.0, 2.0, 2.0] and cut["related pairs across"] == 0
    period, lags = found["against"]["rest"]
    assert period == pytest.approx(1.1353528849, abs=1e-9)
    assert lags == pytest.approx([0.0, 0.4037095201, 0.6837716224], abs=1e-9)
    own, unit = found["against"]["own"], found["against"]["unit"]
    assert own["parted at"] is None and own["instants apart"] < pu.EXACT
    assert abs(own["period apart"]) < pu.EXACT and own["lag apart"] < pu.EXACT
    assert unit["period apart"] == pytest.approx(0.03648, abs=1e-4)
    # Twelve pushes, four of which leave the parts apart with no refusal.
    assert len(found["pushed"]) == 12 and len(_read(found)) == 4
    assert all(push["instants apart"] < pu.EXACT for push in _read(found))
    # The step taken again: from the start 5 two parts come to emit as one.
    # The set of four units takes two steps at an emission of the part of
    # two, which takes four, and it gives the instants of the medium of
    # parts.
    first, second = found["again"]
    assert first["sets"] == [[1], [2], [0]] and second["sets"] == [[1, 2], [0]]
    assert second["cut"]["sizes"] == [4.0, 2.0]
    assert second["cut"]["steps"] == [[0.0, 2.0], [4.0, 0.0]]
    taken = second["against"]["own"]
    assert abs(taken["period apart"]) < pu.EXACT and taken["lag apart"] < pu.EXACT


@pytest.mark.slow
def test_a_declared_run_of_a_ring_is_solved_again():
    found = pu.run("ring24", 0.1, 0.1, ["step", 0.3], 3)
    cut = found["cut"]
    assert cut["sizes"] == [23.0, 1.0] and cut["uneven"] == 1.0
    assert cut["interior units"] == 21 and cut["related pairs across"] == 2
    # An arc of 23 units takes two steps over its units at an emission of
    # the unit that stands alone, which takes two.
    assert cut["steps"] == [[0.0, pytest.approx(2.0 / 23.0)], [2.0, 0.0]]
    own = found["against"]["own"]
    assert own["period apart"] == pytest.approx(0.0020459, abs=1e-6)
    assert own["lag apart"] == pytest.approx(0.019699, abs=1e-5)
    assert "pushed" not in found and "again" not in found
