"""Under a floor on pressure the events of a held support do not accumulate.

A rise of a unit adds its boost times its total conductance to its own
outflow and takes its boost times the conductance of a relation from each
unit related to it. So a unit that has emitted stands above its level by at
least its boost times its sink conductance, and it emits once at an
instant. The forms stay inside derived bounds, and the number of emissions
in a time is bounded. The exact model checks the three statements, and the
research law runs one support.
"""

import math
import warnings

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_emission_model as model
from tests.operators._floor_pressure_model import PressureFloorModel
from tnfr.research.floor_emission import prepare_floor_units, run_floor_emission

SUPPORTS = [
    (nx.star_graph(8), 0.05, None),
    (nx.star_graph(8), 0.9, None),
    # A relation stronger than the sink of each of its units.
    (nx.star_graph(8), 2.0, None),
    (nx.complete_graph(8), 2.0, None),
    (nx.random_regular_graph(3, 20, seed=5), 0.3, 0.3),
    (nx.path_graph(8), 0.9, 0.5),
]


def _weighted(support, coupling):
    weighted = support.copy()
    nx.set_edge_attributes(weighted, coupling, "weight")
    return weighted


def _start(size, seed):
    spread = np.random.default_rng(seed).uniform(0.02, 0.98, size)
    return model.FLOOR + model.BOOST * spread


@pytest.mark.parametrize("support, coupling, spread", SUPPORTS)
def test_a_unit_emits_once_at_an_instant_and_the_forms_stay_bounded(
    support, coupling, spread
):
    size = support.number_of_nodes()
    rates = None
    if spread is not None:
        rates = 1.0 + spread * np.random.default_rng(72).uniform(-1.0, 1.0, size)
    system = PressureFloorModel(_weighted(support, coupling), intrinsic=rates)
    state = _start(size, 0)
    # The statement starts from a state with no unit below its level: a
    # drawn start reaches one after its first events.
    for _ in range(50):
        if system.margin(state).min() >= 0.0:
            break
        _elapsed, _targets, state = system.event(state)
    assert system.margin(state).min() >= 0.0
    related = system.between.sum(axis=1)
    ceiling = max(
        float(state.max()),
        model.FLOOR + model.BOOST * float((1.0 + related / system.sinks).max()),
    )
    clock, emissions = 0.0, 0
    stock = float(((state - system.sink) / system.intrinsic).sum())
    for _ in range(300):
        elapsed, targets, state = system.event(state)
        clock += elapsed
        emissions += len(targets)
        margin = system.margin(state)
        emitted = list(targets)
        # No unit stands at its level after the event: none emits twice.
        assert margin.min() > 1e-9
        assert (margin[emitted] >= model.BOOST * system.sinks[emitted] - 1e-9).all()
        assert state.min() > model.FLOOR and state.max() <= ceiling + 1e-9
        assert elapsed > 0.0

    # The emissions of a time are bounded by the fall of a weighted sum.
    fastest = float(system.intrinsic.max())
    decay = float((system.intrinsic * system.sinks).max())
    full = float(((ceiling - system.sink) / system.intrinsic).sum())
    bound = fastest * (full * math.exp(decay * clock) - stock) / model.BOOST
    assert emissions <= bound


def test_the_weighted_sum_of_forms_falls_by_its_sinks_alone():
    """Relations cancel in the sum of forms over rates, between two events."""
    support = _weighted(nx.random_regular_graph(3, 12, seed=4), 0.7)
    rates = 1.0 + 0.3 * np.random.default_rng(72).uniform(-1.0, 1.0, 12)
    system = PressureFloorModel(support, intrinsic=rates)
    state = _start(12, 1)

    def stock(forms):
        return float(((forms - system.sink) / system.intrinsic).sum())

    slope = float((system.slope(state) / system.intrinsic).sum())
    assert slope == pytest.approx(-float((system.sinks * (state - system.sink)).sum()))
    decay = float((system.intrinsic * system.sinks).max())
    later = system.flow(state, 0.01)
    assert stock(later) >= stock(state) * math.exp(-decay * 0.01)


def test_the_research_law_runs_one_emission_of_each_unit_at_an_instant():
    """A star of six, from a drawn start."""
    star, coupling = nx.star_graph(5), 0.3
    forms = _start(6, 3).tolist()
    graph = prepare_floor_units(
        star, coupling=coupling, sink=model.SINK, forms=forms, boost=model.BOOST
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = run_floor_emission(
            graph,
            floor=model.FLOOR,
            boost=model.BOOST,
            horizon=3.0,
            step=0.02,
            pressure=1.0,
        )
    assert len(result.events) >= 4
    times = [event.time for event in result.events]
    assert all(later > earlier for earlier, later in zip(times, times[1:]))
    for event in result.events:
        assert len(set(event.targets)) == len(event.targets)
        assert min(event.forms_after) > model.FLOOR
    exact = PressureFloorModel(_weighted(star, coupling))
    state, clock = np.array(forms), 0.0
    for event in result.events:
        elapsed, targets, state = exact.event(state)
        clock += elapsed
        assert event.time == pytest.approx(clock, abs=1e-7)
        assert event.targets == targets
