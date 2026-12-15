"""What a medium fixes whatever its start: the edges, the reach, the reading.

The chapter derives the two edges of a unit beside a faster set and, from
them, the units that every organization of a medium shares. Each test sets
a statement of that derivation against the exact model or against a state
of rest solved without a run: no engine code runs.
"""

import copy
import math

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_domain_units as units
from tests.operators import _floor_emission_model as model
from tests.operators import _floor_medium_identity as identity
from tests.operators import _floor_stage_units as stage
from tests.operators._floor_pressure_sweep import EVENTS_RATIO, start, weighted

BOOST, LEVEL = model.BOOST, units.LEVEL


def _system(rates, pairs, *, full, step):
    graph = nx.Graph()
    graph.add_nodes_from(range(len(rates)))
    graph.add_edges_from(pairs)
    return stage.StageRelationModel(
        weighted(graph, 0.0),
        full=full,
        step=step,
        intrinsic=np.asarray(rates, float),
        ratio=EVENTS_RATIO,
        record=False,
        band=identity.GATE,
        rhythm=True,
    )


def _rows(between, state):
    """The rows of the units for the relations ``between``."""
    forms = np.asarray(state, float) - units.SINK
    return forms + between.sum(axis=1) * forms - between @ forms


def _ring(size, fall, **options):
    pairs = [(unit, (unit + 1) % size) for unit in range(size)]
    return _system(np.linspace(1.0, 1.0 - fall, size), pairs, **options)


def test_the_row_of_a_unit_falls_by_its_outflow_and_those_of_its_relations():
    system = _ring(6, 0.3, full=0.3, step=0.1)
    state = start(6, 3)
    for _ in range(400):
        _elapsed, _fired, state = system.event(state)
    between, rates = system.between, system.intrinsic
    rows = system.margin(state) + LEVEL
    outflow = rates * rows
    slope = -outflow - (between.sum(axis=1) * outflow - between @ outflow)
    short = 1e-6
    moved = system.margin(system.flow(state, short)) + LEVEL
    assert between.max() > 0.1
    assert (moved - rows) / short == pytest.approx(slope, rel=1e-4)


@pytest.mark.parametrize("full, step, fall", [(0.1, 1.0, 0.2), (0.3, 0.1, 0.4)])
def test_a_wave_opens_no_unit_sooner_than_its_relations_allow(full, step, fall):
    """The row rises by one boost with its relations, and the bound holds."""
    size = 6
    system = _ring(size, fall, full=full, step=step)
    state, clock = start(size, 3), 0.0
    last, clean = [None] * size, [False] * size
    slack, checked, rose = math.inf, 0, 0
    for place in range(1500):
        held = copy.deepcopy(system)
        between = held.between
        elapsed, fired, after = system.event(state)
        clock += elapsed
        # The flow and the rises of the instant, before its write.
        rows = _rows(between, held.flow(state, elapsed))
        risen = _rows(between, after)
        for unit in fired:
            related = np.nonzero(between[unit] > 1e-12)[0]
            if len(related) and all(other in fired for other in related):
                assert risen[unit] - rows[unit] == pytest.approx(BOOST, abs=1e-12)
                rose += 1
            opened = rows[unit] - LEVEL > 1e-9
            if place > 600 and last[unit] is not None and clean[unit] and opened:
                by = sum(between[unit, other] for other in fired if other != unit)
                waited = (1.0 + between[unit].sum()) * system.intrinsic[unit]
                waited *= clock - last[unit]
                slack = min(slack, waited - 1.0 + math.log1p((math.e - 1.0) * by))
                checked += 1
        for unit in range(size):
            if unit in fired:
                last[unit], clean[unit] = clock, True
            elif any(
                between[unit, other] > 1e-12 or system.between[unit, other] > 1e-12
                for other in fired
            ):
                clean[unit] = False
        state = after
    assert checked > 100
    assert slack > 0.0
    assert rose > 100


@pytest.mark.parametrize("full", [0.03, 0.05, 0.1, 0.3])
def test_the_closed_form_of_the_hold_edge_is_that_of_the_state_of_rest(full):
    for count in (1, 2, 3):
        rest, period = identity.rest_edge(full, count, band=None)
        closed = identity.wave_edge(full * count)
        near = 0.0085 if full * count <= 0.3 else 0.016
        assert closed == pytest.approx(rest, abs=near)
        # The closed form reads the ratio, the rate times the period of the set.
        assert closed == pytest.approx(rest * period, abs=0.011)
    assert identity.wave_edge(0.0) == pytest.approx(1.0)


def test_the_hold_edge_is_that_of_the_wave_or_of_the_gate_of_mutation():
    assert identity.hold_edge(0.1, 1) == pytest.approx(0.9027, abs=1e-4)
    assert identity.hold_edge(0.1, 2) == pytest.approx(0.8237, abs=1e-4)
    # At the larger conductance two rises open below the band, which binds.
    assert identity.hold_edge(0.3, 1) == pytest.approx(0.7579, abs=1e-4)
    assert identity.hold_edge(0.3, 2) == identity.BAND == 0.75
    assert identity.hold_edge(0.3, 2, band=None) == pytest.approx(0.613, abs=1e-3)
    rest, period = identity.rest_edge(0.3, 2)
    assert rest * period == pytest.approx(0.75, abs=1e-6)
    # One less the stepping that a path holds at four conductances.
    edges = [1.0 - identity.rest_edge(full, 1)[0] for full in (0.03, 0.05, 0.1)]
    assert edges == pytest.approx([0.03, 0.05, 0.10], abs=0.003)


@pytest.mark.parametrize("full, ratio", [(0.1, 0.85), (0.3, 0.8)])
def test_apart_a_pair_is_written_below_the_weight_of_its_periods(full, ratio):
    system = _system([1.0, ratio], [(0, 1)], full=full, step=1.0)
    top = units.SINK + units.SPAN
    state, largest = np.array([top, units.SINK + 0.6 * units.SPAN]), 0.0
    for place in range(1500):
        _elapsed, _fired, state = system.event(state)
        if place > 100:
            largest = max(largest, float(system.between[0, 1]))
    assert 0.5 * full * (4.0 * ratio - 3.0) < largest
    assert largest <= full * (4.0 * ratio - 3.0) + 1e-3


def _path(size):
    return [
        [other for other in (unit - 1, unit + 1) if 0 <= other < size]
        for unit in range(size)
    ]


def test_the_reach_of_a_leader_grows_one_unit_at_a_time():
    rates = np.array([1.0, 0.95, 0.9, 0.85, 0.8])
    weak = identity.closure(
        rates, _path(5), 0, lambda count: identity.hold_edge(0.1, count)
    )
    strong = identity.closure(
        rates, _path(5), 0, lambda count: identity.hold_edge(0.3, count)
    )
    assert weak == {0, 1}
    assert strong == {0, 1, 2, 3, 4}
    # A unit between two units of the set joins at the edge of two rises.
    rates = np.array([1.0, 0.95, 0.83, 0.95])
    ring = [[1, 3], [0, 2], [1, 3], [2, 0]]
    edge = {1: 0.9027, 2: 0.8237}
    assert identity.closure(rates, ring, 0, lambda count: edge[count]) == {0, 1, 2, 3}
    assert identity.closure(rates[:3], _path(3), 0, lambda count: edge[count]) == {0, 1}
    # No unit faster than the leader joins.
    assert identity.closure(rates, ring, 2, lambda count: 0.0) == {2}


def test_a_unit_that_no_faster_unit_reaches_leads_and_fixes_what_it_captures():
    # At the weaker conductance the second unit is too slow for the first.
    rates = np.array([1.0, 0.8, 0.95, 0.94])
    fastest, fixed = identity.derived(rates, _path(4), 0.1, 1.0)
    assert fastest == pytest.approx([1.0, 0.8, 0.95, 0.95])
    assert fixed == {0: 0, 1: 1, 2: 2, 3: 2}
    # Inside the reach and below the capture edge a unit is free.
    rates = np.array([1.0, 0.87, 0.93, 0.85])
    fastest, fixed = identity.derived(rates, _path(4), 0.3, 1.0)
    assert fastest == pytest.approx([1.0, 1.0, 1.0, 1.0])
    assert fixed == {0: 0, 1: 0, 2: 0}
    # A slower share raises the capture edge and frees one more.
    _fastest, fixed = identity.derived(rates, _path(4), 0.3, 0.1)
    assert fixed == {0: 0}


def test_what_the_derivation_fixes_on_a_ring_of_stepped_rates():
    rates, _neighbors, fastest, fixed = identity.of_cell(
        "ring12", 0.3, 0.1, ("step", 0.3)
    )
    assert fixed == {0: 0, 1: 0, 2: 0, 3: 0}
    assert fastest[:10] == pytest.approx(1.0)
    assert fastest[10:] == pytest.approx(rates[[2, 3]])
    # At a share of one the capture edge falls and two more units follow.
    assert set(identity.of_cell("ring12", 0.3, 1.0, ("step", 0.3))[3]) == set(range(6))


def test_the_declared_reading_is_six_new_starts_of_every_cell():
    tasks = identity.tasks()
    assert len(tasks) == 1296
    assert {task[4] for task in tasks} == {2, 3, 4, 5, 6, 7}
    assert len({task[:4] for task in tasks}) == 216
    assert {task[0] for task in tasks} == {
        "complete12",
        "complete24",
        "ring12",
        "ring24",
        "random20",
        "random40",
    }
    assert set(identity.CAPTURE) == {
        (full, step) for full in (0.1, 0.3) for step in (1.0, 0.1, 0.01)
    }


def test_the_reading_counts_what_it_declares():
    cell = ["ring12", 0.3, 0.1, ["step", 0.3]]
    rates = np.linspace(1.0, 0.7, 12)
    first = np.where(np.arange(12) < 6, 1.0, np.where(np.arange(12) < 11, 0.836, 0.7))
    second = np.where(np.arange(12) < 9, 1.0, 0.755)
    results = []
    for seed in range(2, 8):
        rhythm = first if seed < 6 else second
        relations = [0.3] * 12 if seed < 6 else [0.3] * 11 + [0.0]
        results.append(
            ([*cell, seed], {"rhythm": rhythm.tolist(), "relations": relations})
        )
    results.append((["ring12", 0.1, 1.0, ["step", 0.3], 2], {"error": "broken"}))
    read = identity.regularities(results)
    assert (read["runs"], read["broken"], read["cells"]) == (7, 1, 1)
    assert read["cells with one organization"] == [0, 1, False]
    assert read["organizations of a cell"] == {2: 1}
    modal = "share of the starts in the most frequent organization, median"
    assert read[modal] == pytest.approx(4 / 6)
    # The first four units are fixed, and the six units that move are free.
    assert read["M2 the units called fixed keep one rhythm"] == [4, 4, True]
    assert read["M3 the units that move are called free"] == [6, 6, True]
    assert read["units called free that move"] == [6, 8]
    assert read["units that keep one rhythm"] == [6, 12]
    assert read["M1 the reach bounds every rhythm"] == [72, 72, True]
    assert read["largest rhythm over the reach"] == pytest.approx(1.0)
    assert read["lowest rhythm over the own rate"] == pytest.approx(1.0, abs=1e-3)
    assert read["fixed units at the rate of their leader"] == [24, 24]
    assert read["relations of the medium within 0.05 across the starts"] == [11, 12]
    assert read["by"]["ring12"]["units called fixed"] == 4
    # A rhythm above the reach counts against the first regularity.
    results[0][1]["rhythm"][11] = 1.05 * rates[3]
    again = identity.regularities(results)
    assert again["M1 the reach bounds every rhythm"] == [71, 72, False]


def test_two_runs_are_one_organization_within_one_percent():
    rhythms = [[1.0, 0.8], [1.005, 0.8], [1.0, 0.83], [1.004, 0.829]]
    assert identity.organizations(rhythms) == [[0, 1], [2, 3]]
    assert identity.spread(rhythms) == pytest.approx([0.005, 0.0375])


@pytest.mark.slow
def test_a_pair_between_its_two_edges_ends_where_it_starts():
    """At a share of 0.1 and a ratio of 0.93 both states are held."""
    together, rhythm = identity.pair(0.1, 0.1, 0.93)
    assert together
    assert rhythm[1] == pytest.approx(rhythm[0], rel=1e-6)
    apart, rhythm = identity.pair(0.1, 0.1, 0.93, lag=0.4)
    assert not apart
    # Apart, the slower unit emits a little above its own rate.
    assert 0.935 < rhythm[1] < 0.95
    # Above the capture edge the same start ends as one.
    captured, rhythm = identity.pair(0.1, 0.1, 0.96, lag=0.4)
    assert captured


@pytest.mark.slow
def test_at_a_share_of_one_a_pair_of_weak_conductance_has_one_organization():
    for ratio, expected in ((0.89, False), (0.92, True)):
        ends = [identity.pair(0.1, 1.0, ratio)[0]]
        ends += [identity.pair(0.1, 1.0, ratio, lag=lag)[0] for lag in (0.15, 0.6)]
        assert ends == [expected] * 3


@pytest.mark.slow
def test_two_starts_of_a_declared_cell_share_what_the_derivation_fixes():
    """On a ring of stepped rates the start decides where the set is cut."""
    cell = ("ring12", 0.3, 1.0, ("step", 0.3))
    rates, _neighbors, fastest, fixed = identity.of_cell(*cell)
    runs = [identity.run(*cell, seed) for seed in (2, 6)]
    rhythms = np.array([found["rhythm"] for found in runs])
    # One start cuts the set after its ninth unit and the other after its eighth.
    assert [found["parts"] for found in runs] == [
        [list(range(9)), [9, 10, 11]],
        [list(range(8)), [8, 9, 10, 11]],
    ]
    assert all(found["whole"] for found in runs)
    moved = identity.spread(rhythms) > identity.SAME
    assert np.nonzero(moved)[0].tolist() == [8, 9, 10, 11]
    # The six units that the derivation fixes keep the rhythm of their leader.
    assert fixed == dict.fromkeys(range(6), 0)
    assert np.abs(rhythms[:, :6] / rates[0] - 1.0).max() < 5e-3
    # No rhythm stands above the reach, and below the cut the units follow
    # the unit that leads there.
    assert (rhythms <= (1.0 + identity.ABOVE) * fastest).all()
    assert np.abs(rhythms[0, 9:] / rates[9] - 1.0).max() < 2e-3
    assert np.abs(rhythms[1, 8:] / rates[8] - 1.0).max() < 2e-3
    # The unit at the cut stands between the hold edge and the capture edge.
    assert identity.hold_edge(0.3, 1) < rates[8] / rates[0] < identity.CAPTURE[0.3, 1.0]
