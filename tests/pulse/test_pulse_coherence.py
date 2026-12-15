"""Coherence read on the relations of a medium, and the cut of a run.

The coherence of a medium is the share of its full relations that it
holds. The expectations here do not come from the reader: sums made by
hand, the medium that the remesh returns for a cut, the closed form of two
units that emit as one, and the registered read-out of the engine on the
same state in two charts.
"""

import networkx as nx
import pytest

import tnfr.pulse as pulse
from tests.operators import _floor_emission_model as model
from tests.operators._floor_pressure_sweep import EVENTS_RATIO as RATIO
from tnfr.metrics.common import compute_coherence
from tnfr.pulse import readers

FULL = 0.1
NUMBERS = pulse.PulseNumbers(full=FULL, share=1.0)
MODEL_SINK = model.RAISED - model.BOOST / RATIO


def _two_parts():
    """Four units cut in two parts: full relations inside, three between."""
    pairs = list(nx.complete_graph(4).edges)
    held = {(0, 1): 0.1, (2, 3): 0.1, (0, 2): 0.03, (1, 3): 0.05, (1, 2): 0.02}
    stages = {0: 0.2, 1: 0.2, 2: 0.6, 3: 0.6}
    medium = pulse.prepare_medium(
        dict.fromkeys(range(4), 1.0),
        {unit: pulse.form_at_stage(stage) for unit, stage in stages.items()},
        pairs,
        NUMBERS,
        relations=held,
    )
    return medium, pairs, held


def test_the_coherence_of_a_medium_is_the_share_of_its_full_relations():
    medium, pairs, _held = _two_parts()
    whole = readers.relational_coherence(medium.graph, pairs, FULL)
    assert whole.held == pytest.approx(0.3, rel=1e-15)
    assert whole.full == pytest.approx(0.6, rel=1e-15)
    assert whole.value == pytest.approx(0.5, rel=1e-15)
    assert (whole.inside, whole.between) == ((), None)
    # Each unit has three pairs: one full, two between the parts.
    assert dict(whole.by_unit) == {
        0: pytest.approx(0.13 / 0.3, rel=1e-14),
        1: pytest.approx(0.17 / 0.3, rel=1e-14),
        2: pytest.approx(0.15 / 0.3, rel=1e-14),
        3: pytest.approx(0.15 / 0.3, rel=1e-14),
    }

    cut = readers.relational_coherence(
        medium.graph, pairs, FULL, parts=[(0, 1), (2, 3)]
    )
    assert cut.inside == (pytest.approx(1.0), pytest.approx(1.0))
    assert cut.between == pytest.approx(0.1 / 0.4, rel=1e-14)
    # The whole is the mean of the inside and of what lies between, each
    # counted by its full conductance.
    assert cut.value == pytest.approx((0.2 * 1.0 + 0.4 * cut.between) / 0.6, rel=1e-14)
    # A cut into single units has nothing inside a part.
    alone = readers.relational_coherence(
        medium.graph, pairs, FULL, parts=[(0,), (1,), (2,), (3,)]
    )
    assert alone.inside == (None, None, None, None)
    assert alone.between == pytest.approx(0.5, rel=1e-15)


def test_the_coherence_between_parts_is_that_of_the_medium_of_the_parts():
    """The remesh adds relations and full conductances, so the share stays."""
    medium, pairs, _held = _two_parts()
    remeshed = pulse.remesh_floor_domains(
        medium.graph,
        [(0, 1), (2, 3)],
        medium=pairs,
        full=FULL,
        floor=pulse.FLOOR,
        boost=pulse.BOOST,
    )
    assert remeshed.medium == ((0, 1),)
    assert remeshed.full == {(0, 1): pytest.approx(0.4, rel=1e-15)}
    above = readers.relational_coherence(remeshed.graph, remeshed.medium, remeshed.full)
    below = readers.relational_coherence(
        medium.graph, pairs, FULL, parts=[(0, 1), (2, 3)]
    )
    assert above.value == pytest.approx(below.between, rel=1e-14)
    assert above.held == pytest.approx(0.1, rel=1e-14)


def test_units_that_emit_as_one_hold_their_whole_relation():
    rate, stage = 0.8, 0.25
    forms = dict.fromkeys((0, 1), pulse.form_at_stage(stage))
    # They start with a tenth of their full conductance, and the write of
    # their first common emission gives them all of it.
    medium = pulse.prepare_medium(
        {0: rate, 1: rate}, forms, [(0, 1)], NUMBERS, relations={(0, 1): 0.01}
    )
    before = readers.relational_coherence(medium.graph, medium.pairs, FULL)
    assert before.value == pytest.approx(0.1, rel=1e-14)
    result = pulse.run_pulse(medium, horizon=1.2 / rate, step=0.02)
    assert [event.targets for event in result.events] == [(0, 1)]
    parts = readers.parts_of(result)
    assert parts == ((0, 1),)
    after = readers.relational_coherence(medium.graph, medium.pairs, FULL, parts=parts)
    assert after.value == pytest.approx(1.0, rel=1e-12)
    assert after.inside == (pytest.approx(1.0, rel=1e-12),) and after.between is None


def test_the_coherence_of_a_run_is_what_its_writes_left(apart):
    medium, result = apart.medium, apart.result
    found = readers.relational_coherence(medium.graph, medium.pairs, FULL)
    # The record of the run gives the same sum, by its own account.
    assert found.held == pytest.approx(
        sum(value for _left, _right, value in result.relations), rel=1e-12
    )
    assert 0.0 < found.value < 0.5
    # Units that never share an emission are a part each.
    parts = readers.parts_of(result)
    times = readers.emission_times(result)
    assert len({times[unit] for unit in result.units}) == 3
    assert parts == ((0,), (1,), (2,))
    cut = readers.relational_coherence(medium.graph, medium.pairs, FULL, parts=parts)
    assert cut.inside == (None, None, None) and cut.between == found.value
    # Read from the last emission on, no unit has emitted but one.
    last = max(found[-1] for found in times.values())
    assert sorted(len(part) for part in readers.parts_of(result, since=last)) == [
        1,
        1,
        1,
    ]


def test_the_share_does_not_read_the_chart_and_the_registered_read_out_does():
    """Two charts of one state: forms moved and halved, conductances kept."""
    pairs = [(0, 1), (1, 2)]
    held = {(0, 1): 0.07, (1, 2): 0.1}
    rates = {0: 1.0, 1: 0.8, 2: 1.3}
    stages = {0: 0.1, 1: 0.4, 2: 0.7}
    canonical = pulse.prepare_medium(
        rates,
        {unit: pulse.form_at_stage(stage) for unit, stage in stages.items()},
        pairs,
        NUMBERS,
        relations=held,
    )
    other = pulse.prepare_floor_units(
        nx.path_graph(3),
        coupling=FULL,
        sink=MODEL_SINK,
        forms=[
            MODEL_SINK + model.BOOST * pulse.form_at_stage(stages[unit])
            for unit in rates
        ],
        boost=model.BOOST,
    )
    other[0][1]["weight"] = 0.07
    pulse.set_capacity_by_total_conductance(other, rates)
    first = readers.relational_coherence(canonical.graph, pairs, FULL)
    second = readers.relational_coherence(other, pairs, FULL)
    assert first.value == second.value == pytest.approx(0.17 / 0.2, rel=1e-14)

    # The same state in the two charts: equal capacities, pressures halved.
    here, there = readers.flow_chart(canonical.graph), readers.flow_chart(other)
    for unit in rates:
        assert here[unit].capacity == pytest.approx(there[unit].capacity, rel=1e-14)
        assert there[unit].pressure == pytest.approx(
            model.BOOST * here[unit].pressure, rel=1e-12
        )
    # The registered read-out is one over one plus mean magnitudes of
    # pressure and rate, so it moves with the unit of form.
    assert compute_coherence(other) > compute_coherence(canonical.graph) + 0.05


def test_the_reader_refuses_what_is_no_medium():
    medium, pairs, _held = _two_parts()
    graph = medium.graph
    with pytest.raises(ValueError, match="two different units"):
        readers.relational_coherence(graph, [(0, 0)], FULL)
    with pytest.raises(ValueError, match="given twice"):
        readers.relational_coherence(graph, [(0, 1), (1, 0)], FULL)
    with pytest.raises(ValueError, match="does not hold"):
        readers.relational_coherence(graph, [(0, 9)], FULL)
    with pytest.raises(ValueError, match="full conductance"):
        readers.relational_coherence(graph, pairs, 0.05)
    with pytest.raises(ValueError, match="every unit once"):
        readers.relational_coherence(graph, pairs, FULL, parts=[(0, 1), (1, 2, 3)])
    with pytest.raises(ValueError, match="every unit of the pairs"):
        readers.relational_coherence(graph, pairs, FULL, parts=[(0, 1), (2,)])
    assert readers.relational_coherence(graph, [], FULL).value is None


def test_the_full_conductance_of_every_pair_is_asked_once():
    medium, pairs, _held = _two_parts()
    graph = medium.graph
    whole = readers.relational_coherence(graph, pairs, FULL)
    # One value for each pair, in either order of its two units.
    turned = {(right, left): FULL for left, right in pairs}
    assert readers.relational_coherence(graph, pairs, turned).value == whole.value
    both = {**turned, **{pair: FULL for pair in pairs}}
    assert readers.relational_coherence(graph, pairs, both).value == whole.value
    with pytest.raises(ValueError, match="one value for every pair"):
        readers.relational_coherence(graph, pairs, {(0, 1): FULL})
    with pytest.raises(ValueError, match="two values in its two orders"):
        readers.relational_coherence(graph, pairs, {**turned, (0, 1): 0.2})
