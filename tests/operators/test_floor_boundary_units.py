"""A domain as one unit that keeps the forms of its units.

A set that emits as one at a period holds forms that are a function of its
memory. The rows of its units are those of its content and of the offsets
of those forms, the relations with the outside move the offsets where the
split is not equitable outward, and a unit of the boundary answers a rise
outside by its own form. The unit that keeps its forms is the law on the
units where that answer is absent, and the free boundary keeps it.

Research evidence for the floor rule set; the set is not canonical. The
exact models run no engine code.
"""

import math

import networkx as nx
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.linalg import expm

from tests.operators import _floor_boundary_units as boundary
from tests.operators import _floor_domain_units as units
from tests.operators import _floor_sparse_media as sparse
from tests.operators import _floor_stage_units as stage
from tests.operators._floor_pressure_sweep import EVENTS_RATIO, MEDIA, start, weighted
from tests.operators._floor_resonant_relation_model import set_at_rest

GATE = boundary.GATE
RISE, LEVEL = boundary.BOOST, boundary.LEVEL

SETS = {
    "an arc of two": (nx.path_graph(2), [1.0, 0.97], 0.1),
    "an arc of three": (nx.path_graph(3), [1.0, 0.9727, 0.9455], 0.1),
    "an arc of five": (nx.path_graph(5), 1.0 - 0.0273 * np.arange(5), 0.3),
    "an arc of eight": (nx.path_graph(8), 1.0 - 0.0273 * np.arange(8), 0.3),
    "a triangle": (nx.complete_graph(3), [1.0, 0.9, 0.85], 0.3),
    "a star": (nx.star_graph(3), [0.9, 1.0, 0.95, 0.85], 0.3),
}


def _set(name):
    graph, rates, full = SETS[name]
    return np.asarray(rates, float), full * sparse.adjacency(graph)


def _outflow(heights, between):
    return heights + between.sum(axis=1) * heights - between @ heights


def _content(rates, heights):
    slow = 1.0 / np.asarray(rates, float)
    return float(slow @ heights / slow.sum())


def _pieces(medium, pieces, rates, relations, full=0.3, **options):
    """A model of ``pieces`` with arbitrary contents and memories."""
    count = len(pieces)
    spread = np.linspace(0.0, 1.0, count)
    options.setdefault("contents", LEVEL + RISE * (0.3 + 0.5 * spread))
    options.setdefault("last", -0.2 - 0.3 * spread)
    options.setdefault("period", 1.0 + 0.2 * spread)
    return boundary.KeptFormsModel(
        pieces,
        rates,
        medium,
        full=full,
        step=0.1,
        relations=np.asarray(relations, float),
        **options,
    )


def _ring_in_three():
    """A ring of six units in an arc of three, a unit and an arc of two."""
    medium = sparse.adjacency(nx.cycle_graph(6))
    pieces = ((0, 1, 2), (3,), (4, 5))
    rates = np.array([1.0, 0.97, 0.94, 0.8, 0.7, 0.68])
    relations = np.array([[0.0, 0.2, 0.05], [0.2, 0.0, 0.1], [0.05, 0.1, 0.0]])
    return medium, pieces, rates, relations


def test_the_declared_reading_is_the_grid_of_media_that_are_not_complete():
    assert boundary.tasks() == sparse.tasks()
    assert len(boundary.tasks()) == 288
    assert boundary.LAWS == ("shaped", "kept", "free", "units")
    assert (boundary.RHYTHM, boundary.SENSITIVE) == (0.01, 0.001)


@pytest.mark.parametrize("name", SETS)
def test_the_forms_of_a_set_at_its_period_alone_are_those_of_its_rest(name):
    rates, between = _set(name)
    period, heights, _angles, _opens = set_at_rest(rates, between, EVENTS_RATIO)
    before = boundary.forms_of(rates, between, period, period)
    assert before == pytest.approx(heights, abs=1e-12)
    # The fastest row is at the level of a unit, and the emission adds a rise.
    assert _outflow(before, between).min() == pytest.approx(LEVEL, abs=1e-9)
    after = boundary.forms_of(rates, between, period, 0.0)
    assert after == pytest.approx(heights + RISE, abs=1e-12)


@pytest.mark.parametrize("name", SETS)
@pytest.mark.parametrize("period", (0.8, 1.0, 1.3))
def test_the_forms_are_the_fixed_point_of_the_flow_and_the_rise(name, period):
    rates, between = _set(name)
    stiff = np.eye(len(rates)) + np.diag(between.sum(axis=1)) - between
    over = expm(-rates[:, None] * stiff * period)
    raised = boundary.forms_of(rates, between, period, 0.0)
    assert over @ raised + RISE == pytest.approx(raised, abs=1e-12)
    half = expm(-rates[:, None] * stiff * 0.5 * period) @ raised
    assert boundary.forms_of(rates, between, period, 0.5 * period) == pytest.approx(
        half, abs=1e-12
    )


@pytest.mark.parametrize("name", SETS)
def test_a_set_comes_nearer_to_its_forms_at_every_emission(name):
    rates, between = _set(name)
    period = 0.9
    stiff = np.eye(len(rates)) + np.diag(between.sum(axis=1)) - between
    over = expm(-rates[:, None] * stiff * period)
    rest = boundary.forms_of(rates, between, period, 0.0)
    state = rest + np.linspace(-0.2, 0.3, len(rates))
    bound = math.exp(-rates.min() * period)
    for _ in range(6):
        apart = np.linalg.norm((state - rest) / np.sqrt(rates))
        state = over @ state + RISE
        nearer = np.linalg.norm((state - rest) / np.sqrt(rates))
        assert nearer <= bound * apart + 1e-13


def test_units_of_one_rate_hold_one_form():
    between = 0.3 * sparse.adjacency(nx.path_graph(5))
    forms = boundary.forms_of(np.full(5, 0.8), between, 1.1, 0.4)
    alone = RISE * math.exp(-0.8 * 0.4) / -math.expm1(-0.8 * 1.1)
    assert forms == pytest.approx(np.full(5, alone), abs=1e-12)


def test_the_fastest_unit_of_an_arc_stands_lowest():
    rates, between = _set("an arc of five")
    period = set_at_rest(rates, between, EVENTS_RATIO)[0]
    forms = boundary.forms_of(rates, between, period, period)
    offsets = (forms - _content(rates, forms)) / RISE
    assert np.all(np.diff(offsets) > 0.0)
    assert offsets[[0, -1]] == pytest.approx([-0.050, 0.049], abs=1e-3)
    # The content stands above the level of a unit: the level of the part.
    assert _content(rates, forms) / LEVEL == pytest.approx(1.096, abs=1e-3)


def test_the_offsets_relax_at_the_rate_at_which_the_content_falls():
    for size, full, slowest, fastest in ((2, 0.1, 1.2, 1.2), (12, 0.3, 1.02, 2.18)):
        between = full * sparse.adjacency(nx.path_graph(size))
        decay = np.sort(-boundary.modes(np.ones(size), between)[0])
        assert decay[0] == pytest.approx(1.0, abs=1e-12)
        assert decay[[1, -1]] == pytest.approx([slowest, fastest], abs=5e-3)


def test_the_rows_of_the_model_are_those_of_the_units():
    medium, pieces, rates, relations = _ring_in_three()
    system = _pieces(medium, pieces, rates, relations)
    system._settle()
    owner = system.owner
    heights = system.state[owner] + system.offsets @ system._start
    # The offsets are those of each piece at its own memory.
    for place, piece in enumerate(pieces):
        inside = list(piece)
        forms = boundary.forms_of(
            rates[inside],
            0.3 * medium[np.ix_(inside, inside)],
            system.period[place],
            -system.last[place],
        )
        assert heights[inside] - system.state[place] == pytest.approx(
            forms - _content(rates[inside], forms), abs=1e-12
        )
    # One relation on every pair between two pieces, the full one inside.
    between = np.zeros((6, 6))
    for left in range(6):
        for right in range(6):
            if medium[left, right]:
                same = owner[left] == owner[right]
                between[left, right] = (
                    0.3 if same else relations[owner[left]][owner[right]]
                )
    rows = _outflow(heights, between)
    assert system.rows(system.state, system._start) == pytest.approx(rows, abs=1e-12)
    # The content of a piece falls at its rate times the sum of its rows.
    moved, _grown = system.flow(1e-7)
    slope = (moved - system.state) / 1e-7
    falls = [
        -system.rate[place] * rows[list(piece)].sum()
        for place, piece in enumerate(pieces)
    ]
    assert slope == pytest.approx(falls, abs=1e-5)


@pytest.mark.parametrize("plain", (True, False))
def test_the_flow_of_the_contents_is_that_of_their_rows(plain):
    medium, pieces, rates, relations = _ring_in_three()
    system = _pieces(medium, pieces, rates, relations)
    system._settle()
    system._plain = system._plain and plain

    def fall(time, contents):
        grown = system._start * np.exp(system._speed * time)
        rows = system.rows(contents, grown)
        return [
            -system.rate[at] * rows[list(piece)].sum()
            for at, piece in enumerate(pieces)
        ]

    solved = solve_ivp(fall, (0.0, 0.7), system.state, rtol=1e-11, atol=1e-13)
    assert system.flow(0.7)[0] == pytest.approx(solved.y[:, -1], abs=1e-8)


@pytest.mark.parametrize(
    "parts, even",
    (
        (((0, 2, 4), (1, 3, 5)), True),
        (((0, 1, 2), (3, 4, 5)), False),
    ),
)
def test_the_outside_moves_the_offsets_where_the_split_is_not_equitable(parts, even):
    medium = sparse.adjacency(nx.cycle_graph(6))
    assert sparse.equitable_outward(parts, medium) is even
    rate, inner, outer = 0.9, 0.3, 0.12
    inside, outside = list(parts[0]), list(parts[1])
    between = np.where(medium > 0, outer, 0.0)
    between[np.ix_(inside, inside)] = inner * medium[np.ix_(inside, inside)]
    between[np.ix_(outside, outside)] = inner * medium[np.ix_(outside, outside)]
    heights = np.empty(6)
    offsets = np.array([0.02, -0.03, 0.01])
    heights[inside] = 0.5 + offsets
    heights[outside] = 0.7
    fall = -rate * _outflow(heights, between)
    mean = np.eye(3) - np.full((3, 3), 1.0 / 3.0)
    held = between[np.ix_(inside, inside)]
    laplacian = np.diag(held.sum(axis=1)) - held
    outward = np.diag(between[np.ix_(inside, outside)].sum(axis=1))
    content = heights[inside].mean()
    forcing = between[np.ix_(inside, outside)] @ (content - heights[outside])
    moved = (
        -rate * (np.eye(3) + laplacian + mean @ outward) @ (offsets - offsets.mean())
    )
    moved -= rate * mean @ forcing
    assert mean @ fall[inside] == pytest.approx(moved, abs=1e-14)
    assert bool(np.abs(mean @ forcing).max() < 1e-15) is even


def test_a_unit_answers_a_rise_outside_by_its_own_form():
    rate, relation = 1.0, 1e-4
    flow = -rate * np.array([[1 + relation, -relation], [-relation, 1 + relation]])
    for time, answer in (
        (0.0, -1.0),
        (0.25, -0.584),
        (0.5, -0.303),
        (1.0, 0.0),
        (1.5, 0.112),
    ):
        moved = expm(flow * time) @ np.array([0.0, RISE])
        row = (1 + relation) * moved[0] - relation * moved[1]
        assert row / (relation * RISE) == pytest.approx(answer, abs=1e-3)
        assert answer == pytest.approx(-math.exp(-time) * (1 - time), abs=1e-3)


@pytest.mark.parametrize("size", (1, 3, 5))
def test_the_kept_unit_gives_the_fall_and_not_the_answer(size):
    medium = sparse.adjacency(nx.path_graph(size + 1))
    pieces = (tuple(range(size)), (size,))
    relation = 1e-4
    relations = np.array([[0.0, relation], [relation, 0.0]])
    rows = []
    for raised in (0.0, RISE):
        system = _pieces(
            medium,
            pieces,
            np.ones(size + 1),
            relations,
            full=1e-9,
            contents=np.array([0.5, 0.6 + raised]),
            last=np.array([-0.2, -0.2]),
            period=np.array([1.0, 1.0]),
        )
        system._settle()
        rows.append(
            [system.rows(*system.flow(time))[size - 1] for time in (0.0, 0.5, 1.0)]
        )
    moved = (np.array(rows[1]) - np.array(rows[0])) / (relation * RISE)
    expected = [-math.exp(-time) * (1 - time / size) for time in (0.0, 0.5, 1.0)]
    assert moved == pytest.approx(expected, abs=1e-3)


def _stretch(graph, rates, full, step, before, after):
    """An exact run, its state and memory after ``before`` events, and the rest."""
    size = graph.number_of_nodes()
    system = stage.StageRelationModel(
        weighted(graph, 0.0),
        full=full,
        step=step,
        intrinsic=np.asarray(rates, float),
        ratio=EVENTS_RATIO,
        record=False,
        band=GATE,
        rhythm=True,
    )
    state = start(size, 0)
    for _ in range(before):
        _elapsed, _targets, state = system.event(state)
    opening = (state.copy(), system.between.copy())
    memory = (system.last - system.clock, system.period.copy())
    record, clock = [], 0.0
    for _ in range(after):
        elapsed, targets, state = system.event(state)
        clock += elapsed
        units._note(record, clock, elapsed, targets)
    return opening, memory, record, clock


def _same(record, exact, pieces):
    """Whether the events of ``pieces`` are those of the units of ``exact``."""
    assert len(record) >= len(exact) - 1
    for (mine, fired), (theirs, units_) in zip(record, exact):
        assert mine == pytest.approx(theirs, abs=1e-8)
        assert sorted(unit for place in fired for unit in pieces[place]) == list(units_)


def test_on_single_units_the_model_is_the_law():
    graph = nx.cycle_graph(6)
    rates = np.linspace(1.0, 0.7, 6)
    opening, memory, exact, horizon = _stretch(graph, rates, 0.3, 0.1, 360, 240)
    single = tuple((unit,) for unit in range(6))
    record, _relations, system = boundary.reduced(
        single,
        rates,
        sparse.adjacency(graph),
        opening,
        memory,
        full=0.3,
        step=0.1,
        horizon=horizon,
        band=GATE,
        rhythm=True,
    )
    _same(record, exact, single)
    assert system.unopened == 0


@pytest.mark.parametrize(
    "graph, parts",
    (
        (nx.cycle_graph(4), ((0, 1), (2, 3))),
        (nx.cycle_graph(6), ((0, 2, 4), (1, 3, 5))),
        (nx.complete_bipartite_graph(3, 3), ((0, 1, 2), (3, 4, 5))),
    ),
)
@pytest.mark.parametrize("law", ("kept", "free"))
def test_on_an_equitable_split_of_equal_units_the_laws_are_the_law(graph, parts, law):
    medium = sparse.adjacency(graph)
    assert sparse.equitable_outward(parts, medium)
    size = len(medium)
    rates = np.empty(size)
    rates[list(parts[0])], rates[list(parts[1])] = 1.0, 0.9
    system = stage.StageRelationModel(
        weighted(graph, 0.0),
        full=0.3,
        step=0.1,
        intrinsic=rates,
        ratio=EVENTS_RATIO,
        record=False,
        band=GATE,
        rhythm=True,
    )
    # Every part opens at one form, with one memory and its relations inside full.
    state = np.empty(size)
    state[list(parts[0])], state[list(parts[1])] = units.SINK + 0.6, units.SINK + 0.45
    system.last[:], system.clock = -0.3, 0.0
    for left, right in graph.edges:
        if (left in parts[0]) == (right in parts[0]):
            system.between[left, right] = system.between[right, left] = 0.3
    system._rewire()
    opening = (state.copy(), system.between.copy())
    memory = (system.last.copy(), system.period.copy())
    exact, clock = [], 0.0
    for _ in range(120):
        elapsed, targets, state = system.event(state)
        clock += elapsed
        units._note(exact, clock, elapsed, targets)
    pieces, homes = (
        (parts, None) if law == "kept" else boundary.boundary_split(parts, medium)
    )
    record, _relations, reduced = boundary.reduced(
        pieces,
        rates,
        medium,
        opening,
        memory,
        full=0.3,
        step=0.1,
        horizon=clock,
        parents=homes,
        band=GATE,
        rhythm=True,
    )
    joined = [
        (clock, tuple(sorted(unit for place in fired for unit in pieces[place])))
        for clock, fired in record
    ]
    assert len(joined) >= len(exact) - 1
    for (mine, fired), (theirs, units_) in zip(joined, exact):
        assert mine == pytest.approx(theirs, abs=1e-8)
        assert fired == tuple(units_)
    assert np.abs(reduced.offsets @ reduced.amplitudes()).max() < 1e-12


@pytest.mark.parametrize("law", ("kept", "free"))
def test_a_part_with_no_relation_outside_keeps_the_period_of_its_rest(law):
    # An arc of four on a ring of six. The two other units are too slow to relate.
    medium = sparse.adjacency(nx.cycle_graph(6))
    rates = np.array([1.0, 0.97, 0.94, 0.91, 0.4, 0.42])
    arc = [0, 1, 2, 3]
    held = 0.3 * medium[np.ix_(arc, arc)]
    period, heights, _angles, opens = set_at_rest(rates[arc], held, EVENTS_RATIO)
    assert opens
    parts = ((0, 1, 2, 3), (4,), (5,))
    pieces, homes = (
        (parts, None) if law == "kept" else boundary.boundary_split(parts, medium)
    )
    assert len(pieces) == (3 if law == "kept" else 5)
    state = np.full(6, units.SINK + 0.5)
    state[arc] = units.SINK + heights + RISE
    between = np.zeros((6, 6))
    between[np.ix_(arc, arc)] = held
    last, held_period = np.zeros(6), np.full(6, period)
    last[4:], held_period[4:] = -0.7, 1.0 / rates[4:]
    record, relations, system = boundary.reduced(
        pieces,
        rates,
        medium,
        (state, between),
        (last, held_period),
        full=0.3,
        step=1.0,
        horizon=6.5 * period,
        band=GATE,
        rhythm=True,
        parents=homes,
    )
    place = {unit: at for at, piece in enumerate(pieces) for unit in piece}
    group = tuple(sorted({place[unit] for unit in arc}))
    times, whole = units.emissions(record, (group,))
    assert whole == [True]
    assert times[0] == pytest.approx(period * np.arange(1, 7), abs=1e-8)
    assert system.unopened == 0 and system.refusals == 0
    # The slow units never relate to the arc.
    outside = [place[4], place[5]]
    assert np.abs(relations[np.ix_(list(group), outside)]).max() == 0.0


def test_the_split_leaves_the_units_of_a_boundary_as_units():
    ring = sparse.adjacency(nx.cycle_graph(12))
    parts = ((0, 1, 2, 3, 4, 5), (6, 7), (8, 9, 10, 11))
    pieces, homes = boundary.boundary_split(parts, ring)
    assert pieces == ((0,), (1, 2, 3, 4), (5,), (6,), (7,), (8,), (9, 10), (11,))
    assert homes[1] == parts[0] and homes[6] == parts[2] and homes[3] == parts[1]
    # A unit with every pair inside its part is not of its boundary.
    whole = boundary.boundary_split((tuple(range(12)),), ring)
    assert whole == ((tuple(range(12)),), (tuple(range(12)),))
    # On a complete medium every unit of a part among others is of its boundary.
    complete = sparse.adjacency(nx.complete_graph(6))
    assert boundary.boundary_split(((0, 1, 2), (3, 4, 5)), complete)[0] == tuple(
        (unit,) for unit in range(6)
    )
    # What is left of a part that its boundary cuts in two is two pieces.
    path = sparse.adjacency(nx.path_graph(7))
    medium = path.copy()
    medium[3, 6] = medium[6, 3] = 1.0
    medium[5, 6] = medium[6, 5] = 0.0
    cut = boundary.boundary_split(((0, 1, 2, 3, 4, 5), (6,)), medium)[0]
    assert cut == ((0, 1, 2), (3,), (4, 5), (6,))


def test_a_part_whose_pieces_emit_apart_has_no_rhythm():
    pieces, parts = ((0,), (1,), (2,)), ((0, 1), (2,))
    record = [(1.0, (0, 1)), (2.0, (0,)), (2.1, (1, 2)), (3.0, (0, 1)), (3.4, (2,))]
    found = boundary.read(
        record, np.zeros((3, 3)), pieces, parts, 0.3, [[0, 1], [1, 0]]
    )
    assert found["whole"] is False
    assert found["rhythm"] == [None, pytest.approx(1.0 / 1.3)]
    outcome = {
        "parts": [[0, 1], [2]],
        "exact": dict(found, rhythm=[1.0, 0.77]),
        "law": found,
    }
    assert boundary.worst(outcome, "law") == math.inf
    assert boundary.worst(outcome, "absent") == math.inf


def _outcome(errors, pieces=((0,), (1,), (2,))):
    """An outcome in scope whose laws miss the rhythm of its first part."""
    reading = {"rhythm": [1.0, 0.8], "relation": [[0.0, 0.1], [0.1, 0.0]], "ratio": []}
    outcome = {"parts": [[0, 1], [2]], "scope": True, "exact": reading}
    outcome["pieces"] = [list(piece) for piece in pieces]
    for law, error in errors.items():
        rhythm = [None if error is None else 1.0 + error, 0.8]
        outcome[law] = dict(reading, rhythm=rhythm, units=3, unopened=1, whole=True)
    return outcome


def test_the_reading_counts_what_it_declares():
    def task(medium, full, step):
        return [medium, full, step, ["step", 0.3], ["none", 0]]

    results = [
        (
            task("ring12", 0.1, 1.0),
            _outcome({"shaped": 0.02, "kept": 0.005, "free": 0.0, "units": 0.0}),
        ),
        (
            task("ring12", 0.3, 0.1),
            _outcome({"shaped": 0.004, "kept": 0.03, "free": 0.0001, "units": 0.0}),
        ),
        (
            task("ring24", 0.1, 1.0),
            _outcome({"shaped": 0.03, "kept": 0.02, "free": 0.004, "units": 0.004}),
        ),
        (
            task("ring24", 0.3, 1.0),
            _outcome({"shaped": 0.001, "kept": 0.001, "free": None, "units": None}),
        ),
        (task("random20", 0.3, 1.0), {"parts": [[0], [1]], "scope": False}),
        (
            task("random20", 0.1, 1.0),
            _outcome({"kept": 0.0, "free": 0.0, "units": 0.0}),
        ),
        (task("random40", 0.1, 1.0), {"error": "broken"}),
    ]
    read = boundary.regularities(results)
    assert (read["runs"], read["broken"], read["in scope"]) == (7, 1, 5)
    # A run counts when the remesh with one level has a run on it.
    assert read["with a remesh of one level"] == 4
    assert read["sensitive runs"] == 2
    assert read["shaped"]["every rhythm within one percent"] == [2, 4, False]
    assert read["kept"]["every rhythm within one percent"] == [2, 4, False]
    assert read["free"]["every rhythm within one percent"] == [3, 4, False]
    assert read["free"]["in the runs that are not sensitive"] == [2, 2, True]
    assert read["kept"]["in the runs that are not sensitive"] == [1, 2, False]
    assert read["units"]["no run, or a part that does not emit as one"] == 1
    assert read["kept"]["by medium"]["ring12"] == [1, 2, False]
    assert read["kept"]["by full conductance"]["0.3"] == [1, 2, False]
    assert read["kept nearer than the remesh of one level, farther, equal"] == [2, 1, 1]
    assert read["kept: units of the law over units of the medium"] == [12, 12]
    assert read["free: emissions that its units at their level do not open"] == 4


def test_the_stretch_is_set_against_the_first_reading():
    def task(medium):
        return [medium, 0.1, 1.0, ["step", 0.3], ["none", 0]]

    exact = {"shaped": 0.004, "kept": 0.0, "free": 0.0, "units": 0.0}
    moved = _outcome(exact)
    moved["exact"] = dict(moved["exact"], rhythm=[1.0 + 1e-6, 0.8])
    results = [
        (task("ring12"), _outcome(exact)),
        (task("ring24"), moved),
        (task("random20"), _outcome(dict(exact, shaped=0.02))),
        (task("random40"), {"parts": [[0], [1, 2]], "scope": False}),
    ]
    first = [(found, _outcome({"shaped": 0.004})) for found, _outcome_ in results]
    read = boundary.same_stretch(results, first)
    assert read == {
        "runs": 4,
        "same parts": 3,
        "in scope in both": 3,
        "same rhythms": 2,
        "same verdict of the remesh with one level": 2,
    }


@pytest.mark.slow
def test_a_cell_of_the_declared_reading_where_the_kept_forms_give_the_rhythms():
    """Three arcs: the level alone joins two of them, the kept forms do not."""
    task = ("ring12", 0.3, 1.0, ("draw", 0.15, 72), ("none", 0))
    outcome = boundary.run(*task)
    assert outcome["parts"] == [[0, 8, 9, 10, 11], [1, 2, 3], [4, 5, 6, 7]]
    assert outcome["scope"] and outcome["refusals"][1] == 0
    # The units with a pair outside stay units, and what is left is a piece.
    assert sorted(len(piece) for piece in outcome["pieces"]) == [1] * 7 + [2, 3]
    assert outcome["kept"]["units"] == 3 and outcome["free"]["units"] == 9
    exact, level = outcome["exact"]["relation"], outcome["shaped"]["relation"]
    assert exact[0][2] == pytest.approx(0.193, abs=5e-3) and level[0][2] > 0.9
    assert outcome["kept"]["relation"][0][2] == pytest.approx(exact[0][2], abs=5e-3)
    assert 0.04 < boundary.worst(outcome, "shaped") < 0.07
    assert boundary.worst(outcome, "kept") < 0.004
    assert boundary.worst(outcome, "free") < 1e-4
    assert boundary.worst(outcome, "units") < 1e-9
    assert outcome["kept"]["ratio"] == outcome["exact"]["ratio"] != []
    assert outcome["shaped"]["ratio"] == []


@pytest.mark.slow
def test_a_cell_of_the_declared_reading_where_one_unit_for_a_domain_misses():
    """A unit that a neighbor carries is lost by both laws of one unit."""
    task = ("ring12", 0.3, 0.1, ("draw", 0.15, 72), ("none", 1))
    outcome = boundary.run(*task)
    parts = [[0], [1, 2, 3], [4, 5, 6], [7, 8], [9, 10], [11]]
    assert outcome["parts"] == parts
    assert outcome["scope"] and outcome["refusals"] == [0, 0]
    # On this ring every unit of a part has a pair outside it.
    assert all(len(piece) == 1 for piece in outcome["pieces"])
    exact = outcome["exact"]
    # The last unit runs a tenth above its rate and keeps most of one relation.
    assert exact["rhythm"][5] == pytest.approx(1.059, abs=2e-3)
    assert exact["relation"][0][5] > 0.6
    for law in ("shaped", "kept"):
        assert outcome[law]["relation"][0][5] < 0.2
        assert outcome[law]["rhythm"][5] == pytest.approx(0.984, abs=3e-3)
        assert 0.05 < boundary.worst(outcome, law) < 0.09
    assert boundary.worst(outcome, "free") < 1e-9


def _instants_apart(task):
    """How far the law on single units departs from the exact stretch."""
    medium, full, step, kind, begin = task
    found = stage.exact(medium, full, step, kind, begin, band=GATE, rhythm=True)
    single = tuple((unit,) for unit in range(len(found["intrinsic"])))
    record, _relations, _system = boundary.reduced(
        single,
        found["intrinsic"],
        sparse.adjacency(MEDIA[medium]()),
        found["opening"],
        found["memory"],
        full=full,
        step=step,
        horizon=found["elapsed"],
        band=GATE,
        rhythm=True,
    )
    shared = min(len(record), len(found["record"]))
    return [
        abs(mine[0] - theirs[0])
        for mine, theirs in zip(record[:shared], found["record"][:shared])
    ]


@pytest.mark.slow
def test_a_sensitive_run_departs_from_the_same_law_in_another_arithmetic():
    """A difference of rounding grows in one cell and not in another."""
    gaps = _instants_apart(("ring12", 0.1, 1.0, ("step", 0.3), ("none", 0)))
    assert gaps[0] < 1e-12
    assert gaps[len(gaps) // 2] > 1e-9
    assert max(gaps) > 1e-3
    gaps = _instants_apart(("ring12", 0.1, 0.1, ("draw", 0.3, 72), ("none", 0)))
    assert len(gaps) == 3600 and max(gaps) < 1e-9
