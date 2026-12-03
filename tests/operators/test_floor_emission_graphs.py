"""Emission at a local floor on small graphs: clusters, rotation and loss.

The exact arithmetic model carries the long runs. One test ties it to the
mirrored threshold model of a pair, one checks the derived growth of a small
lead between two clusters, and one runs the research law on a triangle. The
remaining tests record finite observations at the stated couplings and
starts: equally spaced firing on complete graphs, rotation with an integer
winding on rings, return after a kick and the end of the common rhythm when
a relation is lost.
"""

import math

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_emission_model as model
from tests.operators._floor_emission_setup import build_units
from tests.operators.test_threshold_rule_pair import Pair
from tnfr.research.floor_emission import run_floor_emission


def _random_start(size, seed):
    spread = np.random.default_rng(seed).uniform(0.02, 1.0, size)
    return model.FLOOR + model.BOOST * spread


def _settled(graph, coupling, start, events):
    system = model.FloorEmissionModel(graph, coupling)
    assert system.admissible
    record, state = system.run(start, events)
    return system, record, state


def _settled_counts(record, size):
    """Firings of each unit over the second half of the record."""
    tail = record[len(record) // 2 :]
    return [
        sum(1 for _clock, targets in tail if unit in targets) for unit in range(size)
    ]


def _neighbor_steps(lags):
    size = len(lags)
    return [(lags[(unit + 1) % size] - lags[unit]) % 1.0 for unit in range(size)]


def _wave(size, winding, coupling):
    """Forms of an approximate rotation: unit i fired winding * i / size ago."""
    rate = 1.0 / (1.0 + 2.0 * coupling)
    period = math.log(1.0 / (1.0 - model.RATIO)) / rate
    span = model.RAISED - model.SINK
    return np.array(
        [
            model.SINK
            + span * math.exp(-rate * period * ((winding * unit / size) % 1.0))
            for unit in range(size)
        ]
    )


def growth(to_leader, to_follower, ratio=model.RATIO):
    """Derived factor of a small lead of one cluster over the other, per cycle.

    ``to_leader`` is the coupling times the number of follower neighbors of
    a leading unit, and ``to_follower`` the same for a following unit.
    """
    return (
        (1.0 + to_leader * ratio)
        * (1.0 - ratio) ** (1.0 + to_leader + to_follower)
        / (1.0 - ratio - to_follower * ratio)
    )


def test_the_pair_agrees_with_the_mirrored_threshold_model():
    """Falling to a floor and rising to a threshold are one law mirrored."""
    lead, coupling = 0.3, 0.5
    falling = model.FloorEmissionModel(nx.path_graph(2), coupling)
    record, _state = falling.run((model.RAISED - lead, model.RAISED), 6)
    rising = Pair(coupling, (model.RAISED - model.SINK) / model.BOOST)
    mirrored = rising.run((lead / model.BOOST, 0.0), 6)

    assert [targets for _clock, targets in record] == [
        (unit,) for _clock, unit, _state in mirrored
    ]
    assert [clock for clock, _targets in record] == pytest.approx(
        [clock for clock, _unit, _state in mirrored], abs=1e-9
    )


@pytest.mark.parametrize(
    "graph, leaders",
    [
        (nx.complete_graph(3), (0,)),
        (nx.complete_graph(3), (0, 1)),
        (nx.complete_graph(4), (0,)),
        (nx.complete_graph(4), (0, 1)),
        (nx.complete_graph(4), (0, 1, 2)),
        (nx.cycle_graph(4), (0, 2)),
        (nx.cycle_graph(6), (0, 2, 4)),
        (nx.cycle_graph(4), (0, 1)),
    ],
)
def test_a_small_lead_of_one_cluster_grows_by_the_derived_factor(graph, leaders):
    coupling, lead = 0.2, 1e-7
    size = graph.number_of_nodes()
    followers = tuple(unit for unit in range(size) if unit not in leaders)
    to_leader = coupling * sum(1 for other in graph[leaders[0]] if other in followers)
    to_follower = coupling * sum(1 for other in graph[followers[0]] if other in leaders)

    system = model.FloorEmissionModel(graph, coupling)
    assert system.admissible
    start = np.full(size, model.RAISED)
    start[list(leaders)] -= lead
    record, after = system.run(start, 2)

    assert [targets for _clock, targets in record] == [leaders, followers]
    measured = (model.RAISED - after[leaders[0]]) / lead
    assert measured == pytest.approx(growth(to_leader, to_follower), rel=1e-5)


def test_groups_with_equal_forms_are_units_of_the_same_law():
    """Two groups of two in a complete graph of four move as one pair."""
    coupling = 0.2
    start = (model.RAISED - 0.3, model.RAISED)
    four = model.FloorEmissionModel(nx.complete_graph(4), coupling, intrinsic=1.0)
    record, state = four.run((start[0], start[0], start[1], start[1]), 8)
    pair = model.FloorEmissionModel(nx.path_graph(2), 2.0 * coupling, intrinsic=1.0)
    expected, quotient = pair.run(start, 8)

    assert [targets for _clock, targets in record] == [
        (0, 1) if targets == (0,) else (2, 3) for _clock, targets in expected
    ]
    assert [clock for clock, _targets in record] == pytest.approx(
        [clock for clock, _targets in expected], abs=1e-9
    )
    assert state[0] == pytest.approx(state[1], abs=1e-12)
    assert state[2] == pytest.approx(state[3], abs=1e-12)
    assert (state[0], state[2]) == pytest.approx(tuple(quotient), abs=1e-9)


def test_firing_together_is_unstable_in_one_order_at_least():
    """The two orders of a cluster pair multiply to more than one."""
    for ratio in np.linspace(0.05, 0.9, 18):
        limit = (1.0 - ratio) / ratio
        for one in np.linspace(0.02, 0.98, 13) * limit:
            for other in np.linspace(0.02, 0.98, 13) * limit:
                product = growth(one, other, ratio) * growth(other, one, ratio)
                assert product > 1.0
    # On a triangle the single leader is pulled back and the single laggard
    # falls further behind.
    assert growth(0.4, 0.2) < 1.0 < growth(0.2, 0.4)


@pytest.mark.parametrize("size, coupling", [(3, 0.4), (4, 0.3)])
def test_complete_graphs_settle_into_equally_spaced_firing(size, coupling):
    for seed in (1, 2):
        _system, record, _state = _settled(
            nx.complete_graph(size), coupling, _random_start(size, seed), 1500
        )
        _period, jitter, lags, _counts = model.firing_phases(record, size)
        counts = _settled_counts(record, size)
        assert max(counts) - min(counts) <= 1
        assert jitter < 1e-8
        assert sorted(lags) == pytest.approx(
            [unit / size for unit in range(size)], abs=1e-6
        )


@pytest.mark.parametrize(
    "size, windings",
    [(4, {1, 2, 3}), (5, {2, 3}), (6, {2, 3, 4}), (7, {2, 3, 4, 5})],
)
def test_rings_settle_into_rotation_with_an_integer_winding(size, windings):
    _system, record, _state = _settled(
        nx.cycle_graph(size), 0.4, _random_start(size, 4 + size), 3000
    )
    lags = model.firing_phases(record, size)[2]
    counts = _settled_counts(record, size)
    steps = _neighbor_steps(lags)
    winding = sum(steps)
    assert max(counts) - min(counts) <= 1
    assert winding == pytest.approx(round(winding), abs=1e-9)
    assert round(winding) in windings
    assert max(steps) - min(steps) < 5e-3


def test_a_slow_rotation_gives_way_and_a_middle_one_persists():
    """On five units a lag of one fifth is lost and two fifths is kept."""
    final = {}
    for winding in (1, 2):
        _system, record, _state = _settled(
            nx.cycle_graph(5), 0.4, _wave(5, winding, 0.4), 3000
        )
        steps = _neighbor_steps(model.firing_phases(record, 5)[2])
        assert max(steps) - min(steps) < 1e-6
        final[winding] = round(sum(steps))
    assert final == {1: 3, 2: 2}


def test_a_triangle_returns_to_its_rotation_after_a_kick():
    system, record, state = _settled(
        nx.complete_graph(3),
        0.4,
        model.FLOOR + model.BOOST * np.array([0.9, 0.5, 0.2]),
        900,
    )
    before = model.firing_phases(record, 3)[2]
    kicked = state.copy()
    kicked[1] = min(model.RAISED, kicked[1] + 0.2)
    disturbed, _state = system.run(kicked, 30)
    recovered, _state = system.run(kicked, 600)

    early = model.firing_phases(disturbed, 3)[2]
    assert max(abs(a - b) for a, b in zip(early, before)) > 0.05
    assert model.firing_phases(recovered, 3)[2] == pytest.approx(before, abs=1e-6)


def test_the_loss_of_one_relation_ends_the_common_rhythm():
    _ring, record, state = _settled(nx.cycle_graph(5), 0.4, _random_start(5, 6), 2000)
    settled = _settled_counts(record, 5)
    assert max(settled) - min(settled) <= 1

    path = model.FloorEmissionModel(nx.path_graph(5), 0.4)
    after, _state = path.run(state, 2000)
    counts = [
        sum(1 for _clock, targets in after[1000:] if unit in targets)
        for unit in range(5)
    ]
    assert counts[0] == pytest.approx(counts[4], abs=1)
    assert max(counts[1:4]) - min(counts[1:4]) <= 1
    assert counts[0] > 1.2 * counts[2]


def test_a_path_has_no_common_rhythm_because_degrees_differ():
    system = model.FloorEmissionModel(nx.path_graph(4), 0.3)
    assert system.admissible
    record, _state = system.run(_random_start(4, 9), 1600)
    counts = _settled_counts(record, 4)
    assert min(counts[0], counts[3]) > 1.1 * max(counts[1], counts[2])


def test_the_research_law_follows_the_exact_model_on_a_triangle():
    triangle = nx.complete_graph(3)
    start = model.FLOOR + model.BOOST * np.array([0.9, 0.5, 0.2])
    expected, _state = model.FloorEmissionModel(triangle, 0.4).run(start, 5)

    graph = build_units(triangle, 0.4, forms=[float(value) for value in start])
    result = run_floor_emission(
        graph,
        floor=model.FLOOR,
        boost=model.BOOST,
        horizon=expected[-1][0] + 0.01,
        step=0.02,
    )

    assert [event.targets for event in result.events] == [
        targets for _clock, targets in expected
    ]
    assert [event.time for event in result.events] == pytest.approx(
        [clock for clock, _targets in expected], abs=1e-7
    )
