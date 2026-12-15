"""Units that only receive under Emission with Reception.

A unit that its neighbors raise often enough never reaches its floor. The
tests check the derived mix above which that happens for a unit driven by
equally spaced emitters, against a star of the exact model at weak coupling.
They then record finite observations: stronger coupling lowers that mix, a
split depends on the start, survives a kick and ends when a relation is lost.

Every unit has the capacity of the set, its intrinsic rate times its total
conductance.
"""

import math

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_emission_model as model
from tnfr.constants.canonical import EN_MIX_FACTOR


def silencing_mix(emitters, ratio):
    """Derived mix above which a unit with that many spaced emitters is silent."""
    return (1.0 - ratio) / ratio * ((1.0 - ratio) ** (-1.0 / emitters) - 1.0)


def _star(leaves, share, ratio, mix):
    coupling = share * (1.0 - ratio) / ratio / leaves
    system = model.FloorEmissionModel(
        nx.star_graph(leaves), coupling, mix=mix, ratio=ratio, intrinsic=1.0
    )
    assert system.admissible
    return system


def _spaced(system, leaves, ratio):
    """Hub raised; leaf ``l`` emitted ``l / leaves`` of a free period ago."""
    period = math.log(1.0 / (1.0 - ratio))
    span = model.RAISED - system.sink
    fallen = [
        system.sink + span * math.exp(-period * leaf / leaves) for leaf in range(leaves)
    ]
    return [model.RAISED, *fallen]


def _emissions(system, start, events):
    tail = system.trace(start, events)[events // 2 :]
    return [
        sum(1 for _clock, targets, _receivers, _forms in tail if unit in targets)
        for unit in range(len(system.nodes))
    ]


def _hub_emissions(leaves, share, ratio, mix, cycles=150):
    system = _star(leaves, share, ratio, mix)
    return _emissions(system, _spaced(system, leaves, ratio), cycles * leaves)[0]


@pytest.mark.parametrize("ratio", [0.2, 0.5, 0.8])
@pytest.mark.parametrize("emitters", [1, 2, 3, 8])
def test_the_driven_form_rests_at_its_floor_exactly_at_the_derived_mix(emitters, ratio):
    """Fall for one spacing, then rise by the mix toward the raised form."""
    mix = min(silencing_mix(emitters, ratio), 1.0)
    decay = (1.0 - ratio) ** (1.0 / emitters)
    height = 0.3
    for _ in range(4000):
        height = ((1.0 - mix) * height + mix) * decay
    # Heights are measured from the sink, in units of the fall to the sink.
    assert height == pytest.approx(1.0 - ratio, abs=1e-9)
    assert height == pytest.approx(mix * decay / (1.0 - (1.0 - mix) * decay), abs=1e-9)
    if emitters == 1:
        assert silencing_mix(emitters, ratio) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "leaves, ratio", [(3, 0.5), (5, 0.3), (2, 0.5), (8, 0.7), (2, 0.3), (8, 0.5)]
)
def test_a_weakly_coupled_hub_stops_emitting_at_the_derived_mix(leaves, ratio):
    derived = silencing_mix(leaves, ratio)
    assert _hub_emissions(leaves, 0.02, ratio, 0.97 * derived) > 20
    assert _hub_emissions(leaves, 0.02, ratio, 1.03 * derived) == 0


def test_a_stronger_coupling_silences_the_hub_at_a_lower_mix():
    derived = silencing_mix(3, 0.5)
    assert 0.2 < derived
    assert _hub_emissions(3, 0.8, 0.5, 0.2) == 0
    assert _hub_emissions(3, 0.8, 0.5, 0.15) > 20
    assert _hub_emissions(3, 0.02, 0.5, 0.2) > 20


def _ring_of_six(seed):
    coupling = 0.8 * 0.5
    system = model.FloorEmissionModel(
        nx.cycle_graph(6), coupling, mix=0.5, intrinsic=1.0
    )
    assert system.admissible
    start = model.FLOOR + model.BOOST * np.random.default_rng(seed).uniform(
        0.02, 0.98, 6
    )
    trace = system.trace(start, 1800)
    counts = [
        sum(1 for _clock, targets, _receivers, _forms in trace[900:] if unit in targets)
        for unit in range(6)
    ]
    return system, trace[-1][3], counts


def test_a_split_of_a_ring_depends_on_the_start_and_survives_a_kick():
    system, forms, counts = _ring_of_six(5)
    silent = [unit for unit, count in enumerate(counts) if count == 0]
    assert silent == [1, 3, 5]
    assert min(counts[0], counts[2], counts[4]) > 100

    _system, _forms, shared = _ring_of_six(0)
    assert min(shared) > 100

    kicked = forms.copy()
    kicked[0] = min(model.RAISED, kicked[0] + 0.2)
    again = _emissions(system, kicked, 1200)
    assert [unit for unit, count in enumerate(again) if count == 0] == silent


def test_a_silenced_hub_emits_again_when_it_loses_a_relation():
    coupling, start = 0.3, (0.5, 0.9, 0.6, 0.3)
    star = model.FloorEmissionModel(
        nx.star_graph(3), coupling, mix=EN_MIX_FACTOR, intrinsic=1.0
    )
    forms = model.FLOOR + model.BOOST * np.asarray(start)
    trace = star.trace(forms, 1200)
    assert not any(0 in targets for _clock, targets, _r, _f in trace[600:])

    path = model.FloorEmissionModel(
        nx.star_graph(2), coupling, mix=EN_MIX_FACTOR, intrinsic=1.0
    )
    after = _emissions(path, trace[-1][3][:3], 1200)
    assert max(after) - min(after) <= 1 and after[0] > 100
