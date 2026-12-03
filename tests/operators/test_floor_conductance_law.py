"""A conductance law that reads the two forms of a relation.

Each conductance of a declared potential support relaxes toward a gain times
the form difference of its two units. The tests check the derived
alternation of a pair, the slow fixed point of the law, the identity that
ties the sum row to the default pressure, and finite observations on rings
and on a complete support. The numerical model runs no engine code; one
test reads the default pressure of the engine.
"""

import math

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_conductance_model as law
from tests.operators import _floor_emission_model as model
from tests.operators._floor_emission_setup import build_units
from tnfr.alias import get_attr, set_attr
from tnfr.constants import inject_defaults
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_EPI, ALIAS_THETA, ALIAS_VF
from tnfr.constants.canonical import DELTA_PHI_MAX, EN_MIX_FACTOR
from tnfr.dynamics.dnfr import default_compute_delta_nfr
from tnfr.research.floor_emission import run_floor_emission

GAIN = 0.8


def _ring_conductances(conductance):
    size = conductance.shape[0]
    return [float(conductance[unit, (unit + 1) % size]) for unit in range(size)]


def _steps(lags):
    size = len(lags)
    return [(lags[(unit + 1) % size] - lags[unit]) % 1.0 for unit in range(size)]


def _derived_phase_gap(lag):
    """Wrapped angle between two units from their firing lag: not a primitive phase."""
    return 2.0 * math.pi * min(lag % 1.0, 1.0 - lag % 1.0)


@pytest.mark.parametrize("coupling", [0.2, 0.5, 0.9])
def test_alternation_of_a_pair_follows_the_derived_equation(coupling):
    tau, lead, _mean = law.alternation(coupling)
    period = 2.0 * tau * (1.0 + coupling)

    pair = model.FloorEmissionModel(nx.path_graph(2), coupling)
    # Unit 1 has just emitted; unit 0 lies the complement of the lead above its floor.
    start = (model.FLOOR + model.BOOST * (1.0 - lead), model.RAISED)
    record, state = pair.run(start, 6)

    assert [units for _clock, units in record] == [(0,), (1,)] * 3
    assert [clock for clock, _units in record] == pytest.approx(
        [period * (half + 1) / 2.0 for half in range(6)], abs=1e-9
    )
    assert state == pytest.approx(start, abs=1e-9)


@pytest.mark.parametrize("row", ["mean", "sum"])
def test_a_pair_grows_its_relation_from_zero_to_the_slow_fixed_point(row):
    pair = law.ConductanceModel(law.ring(2), rate=0.2, gain=GAIN, row=row)
    start = model.FLOOR + model.BOOST * np.array([0.9, 0.35])
    record, _forms, conductance = pair.run(start, np.zeros((2, 2)), 150.0)

    counts, lags = law.settled(record, 2, 100.0)
    assert abs(counts[0] - counts[1]) <= 1
    assert lags[1] == pytest.approx(0.5, abs=5e-3)
    assert conductance[0, 1] == pytest.approx(law.slow_fixed_point(GAIN), abs=2e-3)
    assert _derived_phase_gap(lags[1]) > DELTA_PHI_MAX


def test_the_sum_row_is_the_default_pressure_times_total_conductance():
    """Capacity times total conductance turns the mean row into the sum row."""
    rng = np.random.default_rng(2)
    graph = nx.Graph()
    graph.add_nodes_from(range(5))
    weights = {}
    for left, right in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 2)):
        weights[left, right] = float(rng.uniform(0.2, 1.5))
        graph.add_edge(left, right, weight=weights[left, right])
    inject_defaults(graph)
    graph.graph["DNFR_WEIGHTS"] = {"phase": 0.0, "epi": 1.0, "vf": 0.0, "topo": 0.0}
    forms = rng.uniform(-0.5, 0.5, 5)
    for node in graph:
        set_attr(graph.nodes[node], ALIAS_EPI, float(forms[node]))
        set_attr(graph.nodes[node], ALIAS_VF, 1.0)
        set_attr(graph.nodes[node], ALIAS_THETA, 0.0)
    default_compute_delta_nfr(graph)

    for node in graph:
        total = sum(data["weight"] for _other, data in graph[node].items())
        flow = sum(
            data["weight"] * (forms[other] - forms[node])
            for other, data in graph[node].items()
        )
        pressure = get_attr(graph.nodes[node], ALIAS_DNFR, 0.0)
        assert total * pressure == pytest.approx(flow, abs=1e-12)


def test_the_research_law_runs_the_sum_row_when_capacity_is_total_conductance():
    """On a path the units differ in total conductance, so the rows differ."""
    path, coupling = nx.path_graph(3), 0.2
    start = model.FLOOR + model.BOOST * np.array([0.9, 0.5, 0.2])
    support = nx.to_numpy_array(path)
    held = law.ConductanceModel(support, rate=0.0, gain=0.0, row="sum")
    expected, _forms, _conductance = held.run(start, coupling * support, 2.0)

    capacity = [1.0 + coupling * path.degree[unit] for unit in path]
    graph = build_units(
        path, coupling, forms=[float(value) for value in start], capacity=capacity
    )
    result = run_floor_emission(
        graph, floor=model.FLOOR, boost=model.BOOST, horizon=2.0, step=0.02
    )

    assert len(expected) >= 5
    assert [event.targets for event in result.events] == [
        units for _clock, units in expected
    ]
    assert [event.time for event in result.events] == pytest.approx(
        [clock for clock, _units in expected], abs=1e-6
    )
    unscaled = build_units(path, coupling, forms=[float(value) for value in start])
    mean_row = run_floor_emission(
        unscaled, floor=model.FLOOR, boost=model.BOOST, horizon=2.0, step=0.02
    )
    assert mean_row.events[0].time > 1.1 * result.events[0].time


@pytest.mark.parametrize("row", ["mean", "sum"])
def test_alternation_on_an_even_ring_keeps_equal_conductances(row):
    ring = law.ConductanceModel(law.ring(4), rate=0.2, gain=GAIN, row=row)
    record, _forms, conductance = ring.run(
        law.rotation(4, 2, 0.3), 0.3 * law.ring(4), 150.0
    )
    kept = _ring_conductances(conductance)
    counts, lags = law.settled(record, 4, 100.0)

    assert max(kept) - min(kept) < 1e-6
    assert kept[0] == pytest.approx(law.slow_fixed_point(GAIN, degree=2), abs=2e-3)
    assert max(counts) - min(counts) <= 1
    assert _steps(lags) == pytest.approx([0.5] * 4, abs=5e-3)


@pytest.mark.slow
def test_rotation_on_an_odd_ring_survives_the_law_only_in_the_sum_row():
    start, held = law.rotation(5, 2, 0.2), 0.2 * law.ring(5)
    outcome = {}
    for row in ("mean", "sum"):
        ring = law.ConductanceModel(
            law.ring(5), rate=0.2, gain=GAIN, row=row, step=0.04
        )
        record, _forms, conductance = ring.run(start, held, 300.0)
        kept = _ring_conductances(conductance)
        counts, lags = law.settled(record, 5, 200.0)
        outcome[row] = (max(kept) - min(kept), max(counts) - min(counts), lags)

    spread, slips, _lags = outcome["mean"]
    assert spread > 0.02
    assert slips >= 3

    spread, slips, lags = outcome["sum"]
    assert spread < 5e-3
    assert slips <= 1
    steps = _steps(lags)
    assert steps == pytest.approx([0.4] * 5, abs=0.02)
    assert all(_derived_phase_gap(step) > DELTA_PHI_MAX for step in steps)


@pytest.mark.slow
def test_a_lost_relation_returns_with_the_common_rhythm_in_the_sum_row():
    for size, winding, windings in ((6, 3, {3}), (5, 2, {2, 3})):
        ring = law.ConductanceModel(law.ring(size), rate=0.2, gain=GAIN, row="sum")
        _record, forms, conductance = ring.run(
            law.rotation(size, winding, 0.2), 0.2 * law.ring(size), 150.0
        )
        record, _forms, conductance = ring.run(
            forms, conductance, 400.0, cut=(5.0, size - 1, 0)
        )
        kept = _ring_conductances(conductance)
        counts, lags = law.settled(record, size, 300.0)

        assert min(kept) > 0.15
        assert max(kept) - min(kept) < 0.02
        assert max(counts) - min(counts) <= 1
        assert round(sum(_steps(lags))) in windings


@pytest.mark.slow
def test_a_complete_support_of_four_prunes_itself_to_a_ring():
    """Relations between units that fire together vanish; the others stay."""
    start = model.FLOOR + model.BOOST * np.array([0.95, 0.6, 0.35, 0.1])
    four = law.ConductanceModel(law.complete(4), rate=0.2, gain=0.5, row="sum")
    record, _forms, conductance = four.run(start, 0.05 * law.complete(4), 400.0)
    counts, lags = law.settled(record, 4, 300.0)

    assert max(counts) - min(counts) <= 1
    kept, lost = [], []
    for left in range(4):
        for right in range(left + 1, 4):
            gap = _derived_phase_gap(lags[left] - lags[right])
            (kept if conductance[left, right] > 0.05 else lost).append(
                (conductance[left, right], gap)
            )
    assert len(kept) == 4 and len(lost) == 2
    assert all(value < 0.01 and gap < DELTA_PHI_MAX for value, gap in lost)
    assert all(gap > DELTA_PHI_MAX for _value, gap in kept)
    assert (
        max(value for value, _gap in kept) - min(value for value, _gap in kept) < 5e-3
    )


def _emissions(record, size, since):
    return law.settled(record, size, since)[0]


def test_reception_weakens_the_relation_of_a_pair_without_removing_it():
    """Closer forms leave a smaller conductance; the pair keeps alternating."""
    start = model.FLOOR + model.BOOST * np.array([0.9, 0.35])
    kept = []
    for mix in (0.0, 0.8):
        pair = law.ConductanceModel(
            law.ring(2), rate=0.2, gain=GAIN, row="sum", mix=mix
        )
        record, _forms, conductance = pair.run(start, 0.05 * law.ring(2), 200.0)
        counts, lags = law.settled(record, 2, 150.0)
        assert abs(counts[0] - counts[1]) <= 1
        assert lags[1] == pytest.approx(0.5, abs=5e-3)
        kept.append(float(conductance[0, 1]))

    assert kept[0] == pytest.approx(law.slow_fixed_point(GAIN), abs=2e-3)
    assert kept[0] > kept[1] > 0.03


@pytest.mark.slow
def test_with_reception_a_complete_support_of_four_keeps_every_relation():
    """Reception keeps the forms apart, so no relation between units vanishes."""
    start = model.FLOOR + model.BOOST * np.array([0.95, 0.6, 0.35, 0.1])
    four = law.ConductanceModel(
        law.complete(4), rate=0.2, gain=0.5, row="sum", mix=EN_MIX_FACTOR
    )
    record, _forms, conductance = four.run(start, 0.05 * law.complete(4), 400.0)
    counts = _emissions(record, 4, 300.0)
    kept = [conductance[left, right] for left in range(4) for right in range(left)]

    assert max(counts) - min(counts) <= 1
    assert min(kept) > 0.05


@pytest.mark.slow
def test_the_law_lowers_the_coupling_of_a_star_until_its_hub_emits_again():
    """Held at 0.3 the hub is silent at the default mix; under the law it is not."""
    star = np.zeros((4, 4))
    star[0, 1:] = star[1:, 0] = 1.0
    start = model.FLOOR + model.BOOST * np.array([0.5, 0.9, 0.6, 0.3])
    emissions = {}
    for rate in (0.0, 0.2):
        system = law.ConductanceModel(
            star, rate=rate, gain=GAIN, row="sum", mix=EN_MIX_FACTOR
        )
        record, _forms, conductance = system.run(start, 0.3 * star, 300.0)
        emissions[rate] = _emissions(record, 4, 200.0)
        held = float(conductance[0, 1])

    assert emissions[0.0][0] == 0 and min(emissions[0.0][1:]) > 50
    assert max(emissions[0.2]) - min(emissions[0.2]) <= 1
    assert held < 0.2
