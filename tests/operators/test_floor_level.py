"""The level of the floor of a unit alone.

The form row is linear and reads differences of form, so the set commutes
with a common translation and with a common dilation of forms, sinks,
floors and boosts. It fixes no level by itself. A unit alone emits at its
capacity, counted in events per unit time, exactly when its sink ratio is
``1 - 1/e``, and at its capacity as an angular rate in radians exactly at
``1 - exp(-2 pi)``. The research law runs the symmetry and the two ratios.
"""

import math
import warnings

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_emission_model as model
from tests.operators import _floor_pressure_sweep as sweep
from tests.operators._floor_pressure_model import PressureFloorModel
from tests.operators._floor_pressure_sweep import EVENTS_RATIO, RADIANS_RATIO
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_VF
from tnfr.research.floor_emission import prepare_floor_units, run_floor_emission

RING = nx.cycle_graph(4)
SHARES = (0.9, 0.35, 0.6, 0.15)


def _run(sink, floor, boost, forms, horizon, support=RING, coupling=0.3, share=1.0):
    graph = prepare_floor_units(
        support, coupling=coupling, sink=sink, forms=list(forms), boost=boost
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = run_floor_emission(
            graph, floor=floor, boost=boost, horizon=horizon, step=0.02, pressure=share
        )
    return graph, result


@pytest.mark.parametrize("share", [None, 1.0])
def test_the_set_commutes_with_a_translation_and_a_dilation_of_form(share):
    """Under the floor on form and under the floor on pressure, on a ring."""
    sink, floor, boost = -0.6, -0.1, 0.5
    forms = [floor + boost * part for part in SHARES]
    _graph, base = _run(sink, floor, boost, forms, 2.5, share=share)
    assert len(base.events) >= 6

    def moved(value, shift, scale, point=-0.2):
        return point + scale * (value - point) + shift

    for shift, scale in ((0.15, 1.0), (0.0, 0.5), (-0.1, 0.8)):
        _graph, other = _run(
            moved(sink, shift, scale),
            moved(floor, shift, scale),
            boost * scale,
            [moved(form, shift, scale) for form in forms],
            2.5,
            share=share,
        )
        assert [event.targets for event in other.events] == [
            event.targets for event in base.events
        ]
        for mapped, event in zip(other.events, base.events):
            assert mapped.time == pytest.approx(event.time, abs=1e-9)
            assert mapped.forms_after == pytest.approx(
                [moved(form, shift, scale) for form in event.forms_after], abs=1e-9
            )


@pytest.mark.parametrize(
    "ratio, period", [(EVENTS_RATIO, 1.0), (RADIANS_RATIO, 2.0 * math.pi)]
)
def test_a_unit_alone_emits_at_its_capacity_at_two_sink_ratios(ratio, period):
    """In events per unit time at the first, in radians at the second."""
    alone = PressureFloorModel(nx.empty_graph(1), ratio=ratio)
    record, _state = alone.run([model.RAISED], 5)
    spans = np.diff([0.0] + [clock for clock, _targets in record])
    assert spans == pytest.approx(period, abs=1e-9)
    # The floor stands at the boost over the growth of that time, less one.
    assert model.FLOOR - alone.sink == pytest.approx(
        model.BOOST / (math.exp(period) - 1.0), rel=1e-12
    )
    raised = model.RAISED - alone.sink
    assert (model.FLOOR - alone.sink) / raised == pytest.approx(math.exp(-period))


@pytest.mark.parametrize("ratio", [0.35, 0.5, 0.8])
def test_at_another_ratio_the_rhythm_is_not_the_capacity(ratio):
    alone = PressureFloorModel(nx.empty_graph(1), ratio=ratio)
    record, _state = alone.run([model.RAISED], 3)
    spans = np.diff([clock for clock, _targets in record])
    assert spans == pytest.approx(math.log(1.0 / (1.0 - ratio)), abs=1e-9)
    assert abs(spans[0] - 1.0) > 0.3


def test_the_research_law_gives_a_unit_alone_the_period_of_its_capacity():
    """The registered Emission at the level that the identity fixes."""
    boost, floor = 0.3, 0.1
    sink = floor - boost / (math.e - 1.0)
    graph, result = _run(
        sink, floor, boost, [floor + boost], 4.2, support=nx.empty_graph(1)
    )
    capacity = get_attr(graph.nodes[0], ALIAS_VF, 0.0)
    assert capacity == 1.0
    times = [event.time for event in result.events]
    assert len(times) == 4
    assert np.diff([0.0] + times) == pytest.approx(1.0 / capacity, abs=1e-7)


def test_a_related_unit_in_a_common_emission_emits_at_its_sink_rate():
    """Its capacity counts its relations; the identity is one of a unit alone."""
    boost, floor, coupling = 0.3, 0.1, 0.5
    sink = floor - boost / (math.e - 1.0)
    graph, result = _run(
        sink,
        floor,
        boost,
        [floor + boost] * 2,
        3.2,
        support=nx.path_graph(2),
        coupling=coupling,
    )
    capacity = get_attr(graph.nodes[0], ALIAS_VF, 0.0)
    assert capacity == pytest.approx(1.0 + coupling)
    assert [event.targets for event in result.events] == [(0, 1)] * 3
    spans = np.diff([0.0] + [event.time for event in result.events])
    # The share of the sink in the total conductance times the capacity.
    assert spans == pytest.approx(1.0 / (capacity / (1.0 + coupling)), abs=1e-7)


@pytest.mark.slow
@pytest.mark.parametrize(
    "ratio, coupling, support, cycle, events",
    [
        # At the first ratio the star of nine fails at a weak coupling, and
        # the cycle of Emission, Coherence and Dissonance gains that cell.
        (EVENTS_RATIO, 0.05, "star9", False, (1583, None, None)),
        (EVENTS_RATIO, 0.1, "star9", False, (197, 194, None)),
        (EVENTS_RATIO, 0.1, "star9", True, (23, 33, 38)),
        (EVENTS_RATIO, 0.3, "tree20", False, (31, 26, 28)),
        (EVENTS_RATIO, 0.05, "ring30", True, (None, None, None)),
        # At the second ratio every start emits as one from its first events.
        (RADIANS_RATIO, 0.05, "star9", False, (10, 10, 10)),
        (RADIANS_RATIO, 0.1, "tree20", False, (11, 10, 10)),
    ],
)
def test_equal_units_at_the_two_ratios_of_the_identity(
    ratio, coupling, support, cycle, events
):
    """Cells of the grid of the sweep, run at the two derived sink ratios."""
    found = tuple(
        sweep.one_emission(ratio, coupling, support, seed, cycle)
        for seed in sweep.SEEDS
    )
    assert found == events


@pytest.mark.slow
def test_only_the_first_ratio_keeps_unequal_units_in_domains():
    """At the second a pair holds every slowdown tried and supports emit as one."""
    slowdown, share = sweep.tolerance(EVENTS_RATIO, 0.3)
    assert slowdown == pytest.approx(0.2500, abs=2e-4)
    assert share == pytest.approx(1.0, abs=2e-3)
    assert sweep.estimate(EVENTS_RATIO, 0.3) / slowdown - 1.0 == pytest.approx(
        0.028, abs=2e-3
    )
    period, domains = sweep.locked_support(EVENTS_RATIO, 0.3, "ring12")
    assert period == 2
    assert [(len(units), count) for units, count in domains] == [(6, 2), (6, 1)]

    # The bisection stops at its largest slowdown, 0.95, with room to spare.
    slowdown, share = sweep.tolerance(RADIANS_RATIO, 0.3)
    assert slowdown > 0.949 and share < 0.6
    for coupling, name, size in ((0.3, "ring12", 12), (0.1, "path8", 8)):
        period, domains = sweep.locked_support(RADIANS_RATIO, coupling, name)
        assert period == 1
        assert [(len(units), count) for units, count in domains] == [(size, 1)]
