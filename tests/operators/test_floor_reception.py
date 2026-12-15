"""Reception of the emitted form by the neighbors of an emitting unit.

After a unit emits at its floor, every unit related to it that did not emit
executes Reception with the emitter as its explicit source: it moves by the
mix toward the raised form. The exact model carries the long runs and the
research law executes the registered Emission and Reception stages.

Every unit has the capacity of its intrinsic rate times its total
conductance, so the pull of its sink does not depend on its relations. The
checks are finite observations at the stated parameters, apart from the
comparison of the engine with the model.
"""

import math

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_conductance_model as law
from tests.operators import _floor_emission_model as model
from tests.operators._floor_emission_setup import build_units
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_VF
from tnfr.constants.canonical import DELTA_PHI_MAX, EN_MIX_FACTOR
from tnfr.research.floor_emission import (
    run_floor_emission,
    set_capacity_by_total_conductance,
)

COUPLING = 0.5


def _capacity(graph, coupling):
    """Unit rate times total conductance: one sink of unit conductance each."""
    return [1.0 + coupling * graph.degree[unit] for unit in graph]


def _history(graph, node):
    return "".join(graph.nodes[node].get("glyph_history", ()))


def _settled_gap(mix, events=400):
    """Form difference over the boost after the last event of a long run."""
    pair = model.FloorEmissionModel(nx.path_graph(2), COUPLING, mix=mix)
    trace = pair.trace((model.RAISED - 0.3, model.RAISED), events)
    order = [targets for _clock, targets, _receivers, _forms in trace[-40:]]
    interval = trace[-1][0] - trace[-2][0]
    first, second = trace[-1][3]
    return abs(first - second) / model.BOOST, order, interval


def _form_angle(gap):
    """Angle of a form ``gap`` boosts below the raised form on an isolated fall.

    A derived angle and no primitive phase: the share of the fall time of one
    unit on its sink, times a full turn.
    """
    span = model.RAISED - model.SINK
    fall = math.log(span / (span - gap * model.BOOST))
    return 2.0 * math.pi * fall / math.log(1.0 / (1.0 - model.RATIO))


def _emissions(graph, coupling, mix, start, events=1200):
    system = model.FloorEmissionModel(
        graph, coupling, capacity=_capacity(graph, coupling), mix=mix
    )
    assert system.admissible
    forms = model.FLOOR + model.BOOST * np.asarray(start)
    tail = system.trace(forms, events)[events // 2 :]
    return [
        sum(1 for _clock, targets, _receivers, _forms in tail if unit in targets)
        for unit in range(graph.number_of_nodes())
    ]


def test_capacity_by_total_conductance_scales_each_listed_node():
    star = build_units(nx.star_graph(3), 0.3)
    written = set_capacity_by_total_conductance(star, {0: 2.0, 1: 0.5})
    assert written == pytest.approx({0: 2.0 * 1.9, 1: 0.5 * 1.3})
    assert get_attr(star.nodes[0], ALIAS_VF, 0.0) == pytest.approx(3.8)
    assert get_attr(star.nodes[2], ALIAS_VF, 0.0) == 1.0
    assert get_attr(star.nodes[("sink", 0)], ALIAS_VF, 0.0) == 0.0

    for bad in ({"absent": 1.0}, {0: 0.0}, {0: True}):
        with pytest.raises((TypeError, ValueError)):
            set_capacity_by_total_conductance(star, bad)
    lone = nx.Graph()
    lone.add_node("unit")
    with pytest.raises(ValueError, match="total conductance"):
        set_capacity_by_total_conductance(lone, {"unit": 1.0})


@pytest.mark.parametrize(
    "graph, start",
    [
        (nx.path_graph(2), (0.2, 1.0)),
        (nx.star_graph(3), (0.5, 0.9, 0.6, 0.3)),
    ],
)
def test_the_research_law_with_reception_follows_the_exact_model(graph, start):
    forms = [model.FLOOR + model.BOOST * share for share in start]
    exact = model.FloorEmissionModel(
        graph, 0.3, capacity=_capacity(graph, 0.3), mix=EN_MIX_FACTOR
    )
    trace = exact.trace(forms, 6)

    engine = build_units(graph, 0.3, forms=forms, intrinsic=1.0)
    engine.graph["GLYPH_FACTORS"] = {"AL_boost": model.BOOST, "EN_mix": EN_MIX_FACTOR}
    with pytest.warns(UserWarning, match="no emission sources detected"):
        result = run_floor_emission(
            engine,
            floor=model.FLOOR,
            boost=model.BOOST,
            horizon=trace[-1][0] + 0.005,
            step=0.02,
            reception=EN_MIX_FACTOR,
        )

    assert result.reception == EN_MIX_FACTOR
    assert len(result.events) == len(trace)
    for event, (clock, targets, receivers, after) in zip(result.events, trace):
        assert event.time == pytest.approx(clock, abs=1e-7)
        assert event.targets == targets
        assert event.receivers == receivers
        assert len(event.receptions) == 1
        assert event.forms_after == pytest.approx(after, abs=1e-7)
    emitted = sum(len(event.targets) for event in result.events)
    received = sum(len(event.receivers) for event in result.events)
    words = "".join(_history(engine, node) for node in graph)
    assert words.count("AL") == emitted and words.count("EN") == received


def test_a_declared_mix_other_than_the_executed_one_restores_the_graph():
    forms = [model.RAISED - 0.3, model.RAISED]
    engine = build_units(nx.path_graph(2), 0.3, forms=forms)
    engine.graph["GLYPH_FACTORS"] = {"AL_boost": model.BOOST, "EN_mix": 0.5}
    with pytest.warns(UserWarning), pytest.raises(RuntimeError, match="declared mix"):
        run_floor_emission(
            engine,
            floor=model.FLOOR,
            boost=model.BOOST,
            horizon=2.0,
            step=0.02,
            reception=0.25,
        )
    assert _history(engine, 0) == _history(engine, 1) == ""
    assert "_t" not in engine.graph
    for bad in (0.0, 1.5, True):
        with pytest.raises((TypeError, ValueError)):
            run_floor_emission(
                engine,
                floor=model.FLOOR,
                boost=model.BOOST,
                horizon=2.0,
                step=0.02,
                reception=bad,
            )


def test_a_pair_alternates_emission_and_its_forms_close_with_the_mix():
    mixes = (0.0, 0.1, EN_MIX_FACTOR, 0.5, 0.8, 0.95)
    gaps, intervals = [], []
    for mix in mixes:
        gap, order, interval = _settled_gap(mix)
        assert order == [(0,), (1,)] * 20 or order == [(1,), (0,)] * 20
        gaps.append(gap)
        intervals.append(interval)

    assert gaps[0] == pytest.approx(law.alternation(COUPLING)[1], abs=1e-6)
    assert all(later < earlier for earlier, later in zip(gaps, gaps[1:]))
    assert gaps[-1] < 0.06
    together = (1.0 + COUPLING) * math.log(1.0 / (1.0 - model.RATIO))
    assert all(later > earlier for earlier, later in zip(intervals, intervals[1:]))
    assert intervals[-1] < together


def test_two_units_emit_together_only_from_equal_forms():
    pair = model.FloorEmissionModel(nx.path_graph(2), COUPLING, mix=EN_MIX_FACTOR)
    equal = pair.trace((model.RAISED, model.RAISED), 6)
    assert all(targets == (0, 1) for _clock, targets, _receivers, _forms in equal)
    assert all(receivers == () for _clock, _targets, receivers, _forms in equal)

    # A lead far above the tie tolerance of the model, and still small.
    led = pair.trace((model.RAISED - 1e-4, model.RAISED), 40)
    assert [targets for _clock, targets, _receivers, _forms in led] == [(0,), (1,)] * 20


def test_the_form_angle_of_a_pair_enters_the_u3_domain_only_at_a_large_mix():
    angles = [
        _form_angle(_settled_gap(mix)[0]) for mix in (0.0, EN_MIX_FACTOR, 0.5, 0.8)
    ]
    assert all(later < earlier for earlier, later in zip(angles, angles[1:]))
    assert angles[1] > DELTA_PHI_MAX
    assert angles[2] > DELTA_PHI_MAX
    assert angles[3] < DELTA_PHI_MAX


def test_three_joined_units_share_the_emission_in_rotation():
    counts = _emissions(nx.complete_graph(3), 0.3, EN_MIX_FACTOR, (0.9, 0.5, 0.2))
    assert max(counts) - min(counts) <= 1 and min(counts) > 100


def test_reception_gives_a_path_a_common_rhythm_and_then_splits_it():
    start = (0.9, 0.5, 0.2, 0.7)
    alone = _emissions(nx.path_graph(4), 0.3, 0.0, start)
    shared = _emissions(nx.path_graph(4), 0.3, EN_MIX_FACTOR, start)
    split = _emissions(nx.path_graph(4), 0.3, 0.6, start)

    assert max(alone) - min(alone) >= 3
    assert max(shared) - min(shared) <= 1
    assert split[0] == pytest.approx(2 * split[1], abs=2)
    assert split[3] == pytest.approx(2 * split[2], abs=2)


def test_the_hub_of_a_star_shares_the_rhythm_and_then_only_receives():
    start = (0.5, 0.9, 0.6, 0.3)
    alone = _emissions(nx.star_graph(3), 0.3, 0.0, start)
    shared = _emissions(nx.star_graph(3), 0.3, 0.1, start)
    hub = _emissions(nx.star_graph(3), 0.3, EN_MIX_FACTOR, start)

    assert max(alone) - min(alone) >= 3
    assert max(shared) - min(shared) <= 1
    assert hub[0] == 0
    assert max(hub[1:]) - min(hub[1:]) <= 1 and min(hub[1:]) > 100


def test_the_middle_of_a_path_stops_emitting_above_a_mix():
    start = (0.9, 0.5, 0.2)
    low = _emissions(nx.path_graph(3), 0.3, EN_MIX_FACTOR, start)
    high = _emissions(nx.path_graph(3), 0.3, 0.6, start)
    assert max(low) - min(low) <= 1 and min(low) > 100
    assert high[1] == 0 and min(high[0], high[2]) > 100


def test_at_a_mix_of_one_a_pair_emits_together_and_a_path_does_not():
    """The receiver takes the emitted form; an inner unit keeps its own."""
    pair = model.FloorEmissionModel(nx.path_graph(2), 0.3, mix=1.0, intrinsic=1.0)
    trace = pair.trace((model.RAISED - 0.3, model.RAISED), 6)
    assert trace[0][1] == (0,) and trace[0][2] == (1,)
    assert trace[0][3][0] == trace[0][3][1]
    assert trace[0][3][0] == pytest.approx(model.RAISED, abs=1e-8)
    assert all(targets == (0, 1) for _clock, targets, _receivers, _forms in trace[1:])

    path = model.FloorEmissionModel(nx.path_graph(4), 0.2, mix=1.0, intrinsic=1.0)
    start = model.FLOOR + model.BOOST * np.array([0.3, 0.8, 0.6, 0.45])
    later = path.trace(start, 40)[20:]
    assert all(len(targets) == 1 for _clock, targets, _receivers, _forms in later)
