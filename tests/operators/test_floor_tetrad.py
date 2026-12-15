"""The four structural fields of the tetrad, read on states of the floor rule set.

The registered fields are executed on the support of units, without the
sinks, which have no rhythm. The stored phase of a unit is written from the
angle of its form, the stored pressure is the one that the flow computes
and every relation has unit length. The states come from the exact model.

The statements on the phase gradient follow from its definition. The
readings are finite observations at the stated states and instants.
"""

import math
import warnings

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_emission_model as model
from tests.operators._floor_assembly_model import AssemblyModel
from tnfr.alias import set_attr
from tnfr.constants.aliases import ALIAS_THETA
from tnfr.constants.canonical import DELTA_PHI_MAX
from tnfr.dynamics.dnfr import default_compute_delta_nfr
from tnfr.operators.grammar_u6 import validate_structural_potential_confinement
from tnfr.physics.canonical import (
    compute_phase_curvature,
    compute_phase_gradient,
    compute_structural_potential,
    estimate_coherence_length_with_provenance,
)
from tnfr.research.floor_emission import (
    prepare_floor_units,
    set_capacity_by_total_conductance,
)

SPAN = model.RAISED - model.SINK
TURN = math.log(SPAN / (model.FLOOR - model.SINK))


def _angle(form):
    return math.log(SPAN / (float(form) - model.SINK)) / TURN


def _unit_view(support, coupling, forms, rates=None):
    """The support of units with phase from form and the pressure of the flow."""
    graph = prepare_floor_units(
        support,
        coupling=coupling,
        sink=model.SINK,
        forms=[float(form) for form in forms],
        boost=model.BOOST,
    )
    if rates is not None:
        set_capacity_by_total_conductance(graph, dict(zip(support, rates)))
    for unit, form in zip(support, forms):
        set_attr(graph.nodes[unit], ALIAS_THETA, 2.0 * math.pi * (_angle(form) % 1.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        default_compute_delta_nfr(graph)
    view = graph.subgraph(list(support)).copy()
    for left, right in view.edges:
        view[left][right]["length"] = 1.0
    return view


def _turns_apart(support, forms):
    """Share of a turn between the angles of the two units of each relation."""
    units = list(support)
    angles = [_angle(form) for form in forms]
    gaps = []
    for left, right in support.edges:
        gap = abs(angles[units.index(left)] - angles[units.index(right)]) % 1.0
        gaps.append(min(gap, 1.0 - gap))
    return gaps


def _start(size, seed):
    spread = np.random.default_rng(seed).uniform(0.02, 0.98, size)
    return model.FLOOR + model.BOOST * spread


def _readings(support, coupling, start, settle, samples, **options):
    """Gradients, shares of relations inside U3, potential spreads and U6 drifts."""
    options.setdefault("intrinsic", 1.0)
    system = model.FloorEmissionModel(support, coupling, **options)
    _record, state = system.run(start, settle)
    gradients, inside, spreads, drifts, previous = [], [], [], [], None
    for _ in range(samples):
        _elapsed, _targets, state = system.event(state)
        view = _unit_view(support, coupling, state)
        gradient = compute_phase_gradient(view)
        gradients.append([gradient[unit] for unit in support])
        gaps = _turns_apart(support, state)
        inside.append(sum(gap <= 0.25 for gap in gaps) / len(gaps))
        potential = compute_structural_potential(view)
        spreads.append(float(np.ptp([potential[unit] for unit in support])))
        if previous is not None:
            _passed, drift, _text = validate_structural_potential_confinement(
                view, previous, potential, strict=False
            )
            drifts.append(drift)
        previous = potential
    return np.array(gradients), np.array(inside), np.array(spreads), np.array(drifts)


def test_the_phase_gradient_of_a_unit_is_the_mean_phase_difference_of_its_relations():
    support = nx.random_regular_graph(3, 12, seed=4)
    forms = _start(12, 9)
    gradient = compute_phase_gradient(_unit_view(support, 0.2, forms))
    units = list(support)
    for unit in units:
        apart = []
        for other in support[unit]:
            gap = abs(
                _angle(forms[units.index(unit)]) - _angle(forms[units.index(other)])
            )
            gap %= 1.0
            apart.append(2.0 * math.pi * min(gap, 1.0 - gap))
        assert gradient[unit] == pytest.approx(float(np.mean(apart)), abs=1e-9)


def test_a_gradient_above_the_bound_of_u3_refuses_the_unit_any_creation():
    """Some relation of the unit then lies outside the quarter turn."""
    forms = (model.FLOOR, model.SINK + SPAN * 0.5**0.5, model.SINK + SPAN * 0.5**0.9)
    system = AssemblyModel(nx.complete_graph(3), relation=0.05)
    system.between[0, 1] = system.between[1, 0] = 0.05
    support = nx.Graph([(0, 1)])
    support.add_node(2)
    gradient = compute_phase_gradient(_unit_view(support, 0.05, forms))
    assert gradient[0] > DELTA_PHI_MAX
    assert not system.bounded(0, np.array(forms))
    assert not system.admits(0, 2, np.array(forms))


def test_the_gradient_reads_together_apart_and_unlocked():
    pair = nx.path_graph(2)
    held = (model.FLOOR + 0.02 * model.BOOST, model.RAISED)
    gradients, inside, spreads, _drifts = _readings(
        pair, 0.5, held, 40, 30, window=0.25
    )
    assert gradients.max() < 1e-9 and inside.min() == 1.0 and spreads.max() < 1e-9

    apart = (model.FLOOR + 0.2, model.RAISED)
    for support, coupling, start, settle in (
        (pair, 0.5, apart, 400),
        (nx.cycle_graph(5), 0.4, _start(5, 3), 3000),
        (nx.cycle_graph(6), 0.4, _start(6, 3), 3000),
    ):
        gradients, inside, _spreads, _drifts = _readings(
            support, coupling, start, settle, 40
        )
        assert gradients.min() > DELTA_PHI_MAX and inside.max() == 0.0


@pytest.mark.slow
def test_on_a_ring_the_gradient_separates_a_common_rhythm_from_none():
    """Twelve units, equal and with rates spread by twenty percent."""
    ring, start = nx.cycle_graph(12), _start(12, 1)
    gradients, inside, common, _drifts = _readings(ring, 0.4, start, 6000, 120)
    assert gradients.min() > DELTA_PHI_MAX and inside.max() == 0.0

    rates = 1.0 + 0.2 * np.random.default_rng(70).uniform(-1.0, 1.0, 12)
    gradients, inside, unlocked, _drifts = _readings(
        ring, 0.4, start, 6000, 120, intrinsic=rates
    )
    above = float((gradients > DELTA_PHI_MAX).mean())
    assert 0.3 < above < 0.7 and 0.3 < inside.mean() < 0.7
    # The spread of the structural potential does not tell the two apart.
    assert abs(common.mean() - unlocked.mean()) < 0.2


def test_the_curvature_of_a_symmetric_neighborhood_turns_at_the_bound_of_u3():
    """A unit whose two relations lie the same share of a turn on either side."""
    path = nx.path_graph(3)
    for apart, expected in ((0.2, 0.0), (0.3, math.pi)):
        view = _unit_view(path, 0.1, (model.RAISED,) * 3)
        for unit, turn in zip(path, (-apart, 0.0, apart)):
            set_attr(view.nodes[unit], ALIAS_THETA, 2.0 * math.pi * (turn % 1.0))
        curvature = compute_phase_curvature(view)
        assert abs(curvature[1]) == pytest.approx(expected, abs=1e-9)


def test_the_policy_of_u6_holds_between_consecutive_events_of_the_set():
    """Mean change of the structural potential from one event to the next."""
    for support, coupling, start, settle in (
        (nx.path_graph(2), 0.5, (model.FLOOR + 0.2, model.RAISED), 400),
        (nx.cycle_graph(6), 0.4, _start(6, 3), 3000),
        (nx.complete_graph(4), 0.8 / 3, _start(4, 0), 1600),
    ):
        _gradients, _inside, _spreads, drifts = _readings(
            support, coupling, start, settle, 40
        )
        assert 0.0 < drifts.max() < 0.9 < DELTA_PHI_MAX


def test_the_tetrad_does_not_read_the_capacity_of_a_unit():
    """Equal forms and support with different rates give the same four fields."""
    support, forms = nx.cycle_graph(6), _start(6, 5)
    views = [
        _unit_view(support, 0.2, forms, rates)
        for rates in ((1.0,) * 6, (0.7, 1.3, 1.0, 0.9, 1.1, 1.6))
    ]
    for field in (
        compute_phase_gradient,
        compute_phase_curvature,
        compute_structural_potential,
    ):
        first, second = (field(view) for view in views)
        assert first == second
    lengths = [estimate_coherence_length_with_provenance(view) for view in views]
    assert lengths[0] == lengths[1]
