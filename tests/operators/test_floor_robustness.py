"""The floor rule regularities over the sink ratio, the coupling and the size.

Earlier checks ran at one sink ratio and on supports of at most nine units.
These repeat them on a grid of ratios and couplings and on larger supports,
with the capacity of the set. They are finite observations on the exact
model, apart from the pair, whose alternation is the derived state.

One of them records a regularity that did not hold: Reception does not give
a random tree a common rhythm.
"""

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_conductance_model as law
from tests.operators import _floor_emission_model as model

RATIOS = (0.2, 0.35, 0.5, 0.65, 0.8)
SHARES = (0.1, 0.5, 0.9)


def _system(graph, share, ratio, mix=0.0):
    """Coupling as a share of the admissible one at the largest degree."""
    degree = max(count for _node, count in graph.degree)
    coupling = share * (1.0 - ratio) / ratio / degree
    system = model.FloorEmissionModel(
        graph, coupling, mix=mix, ratio=ratio, intrinsic=1.0
    )
    assert system.admissible
    return system, coupling


def _start(size, seed):
    spread = np.random.default_rng(seed).uniform(0.02, 0.98, size)
    return model.FLOOR + model.BOOST * spread


def _tail_counts(record, size, tail):
    return [
        sum(1 for entry in record[-tail:] if unit in entry[1]) for unit in range(size)
    ]


def _folded_neighbor_lags(graph, lags):
    nodes = list(graph)
    folded = []
    for left, right in graph.edges:
        lag = (lags[nodes.index(left)] - lags[nodes.index(right)]) % 1.0
        folded.append(min(lag, 1.0 - lag))
    return folded


@pytest.mark.parametrize("ratio", RATIOS)
@pytest.mark.parametrize("share", SHARES)
def test_alternation_of_a_pair_attracts_over_the_whole_grid(share, ratio):
    pair, coupling = _system(nx.path_graph(2), share, ratio)
    lead = law.alternation(coupling, ratio)[1] * model.BOOST

    def cycle(value):
        record, state = pair.run((model.RAISED - value, model.RAISED), 2)
        assert [targets for _clock, targets in record] == [(0,), (1,)]
        return float(state[1] - state[0])

    assert cycle(lead) == pytest.approx(lead, abs=1e-9)
    step = 1e-6
    slope = (cycle(lead + step) - cycle(lead - step)) / (2.0 * step)
    assert 0.0 < slope < 1.0


@pytest.mark.parametrize("ratio", [0.3, 0.7])
@pytest.mark.parametrize("size", [3, 4])
def test_complete_graphs_fire_equally_spaced_at_other_ratios(size, ratio):
    system, _coupling = _system(nx.complete_graph(size), 0.8, ratio)
    record, _state = system.run(_start(size, 20 + size), 400 * size)
    _period, _jitter, lags, _counts = model.firing_phases(record, size)
    counts = _tail_counts(record, size, 12 * size)
    assert max(counts) - min(counts) <= 1
    assert sorted(lags) == pytest.approx(
        [unit / size for unit in range(size)], abs=1e-4
    )


@pytest.mark.parametrize("ratio", [0.3, 0.7])
@pytest.mark.parametrize("size", [5, 8])
def test_rings_rotate_inside_the_band_at_other_ratios(size, ratio):
    system, _coupling = _system(nx.cycle_graph(size), 0.8, ratio)
    record, _state = system.run(_start(size, 30 + size), 500 * size)
    lags = model.firing_phases(record, size)[2]
    steps = [(lags[(unit + 1) % size] - lags[unit]) % 1.0 for unit in range(size)]
    winding = round(sum(steps))
    assert max(steps) - min(steps) < 5e-3
    assert 0.25 <= winding / size <= 0.75


@pytest.mark.slow
@pytest.mark.parametrize(
    "graph, events, apart",
    [
        (nx.random_regular_graph(3, 30, seed=5), 600, 0.25),
        (nx.grid_2d_graph(6, 6, periodic=True), 600, 0.49),
        (nx.cycle_graph(12), 3000, 0.25),
    ],
)
def test_larger_regular_supports_share_a_rhythm_with_neighbors_apart(
    graph, events, apart
):
    size = graph.number_of_nodes()
    system, _coupling = _system(graph, 0.8, 0.5)
    record, _state = system.run(_start(size, 40), events * size)
    counts = _tail_counts(record, size, 40 * size)
    lags = model.firing_phases(record, size)[2]
    assert max(counts) - min(counts) <= 1
    assert min(_folded_neighbor_lags(graph, lags)) > apart


@pytest.mark.slow
def test_a_complete_graph_of_eight_fires_equally_spaced_after_a_long_run():
    system, _coupling = _system(nx.complete_graph(8), 0.8, 0.5)
    record, _state = system.run(_start(8, 50), 3000 * 8)
    lags = model.firing_phases(record, 8)[2]
    assert sorted(lags) == pytest.approx([unit / 8 for unit in range(8)], abs=1e-6)


@pytest.mark.slow
def test_reception_spreads_the_rates_of_a_random_tree_and_spares_its_leaves():
    """The common rhythm seen on a path and a star does not extend here."""
    tree = nx.random_labeled_tree(20, seed=3)
    leaves = [place for place, node in enumerate(tree) if tree.degree[node] == 1]
    spread = {}
    for mix in (0.0, 0.1, 0.5):
        system, _coupling = _system(tree, 0.8, 0.5, mix=mix)
        record, _state = system.run(_start(20, 60), 500 * 20)
        counts = _tail_counts(record, 20, 60 * 20)
        spread[mix] = min(counts) / max(counts)
        assert all(counts[leaf] > 0 for leaf in leaves)

    assert spread[0.0] > 0.9
    assert spread[0.1] < spread[0.0]
    assert spread[0.5] < 0.5


@pytest.mark.slow
def test_a_spread_of_rates_breaks_the_common_rhythm_of_a_ring():
    """Thirty units share a rhythm with equal rates and lose it at five percent."""
    ring = nx.cycle_graph(30)
    coupling = 0.8 * 0.5
    shares = {}
    for spread in (0.0, 0.05):
        draw = np.random.default_rng(70).uniform(-1.0, 1.0, 30)
        system = model.FloorEmissionModel(ring, coupling, intrinsic=1.0 + spread * draw)
        record, _state = system.run(_start(30, 71), 400 * 30)
        counts = np.array(_tail_counts(record, 30, 100 * 30))
        shares[spread] = (
            max(
                int(((counts >= low) & (counts <= low + 1)).sum())
                for low in set(counts.tolist())
            )
            / 30
        )

    assert shares[0.0] >= 0.9
    assert shares[0.05] <= 0.6
