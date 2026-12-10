"""What is read from the pulse law: the flow chart, the balance, the rhythm.

The readers of ``tnfr.pulse.readers`` change nothing. Each is held here to
an expectation that it does not compute: the outflow of a unit added by
hand from forms and conductances, the first statement of Proposition 19 on
a set of units, the boost of every emission in the record of a run, and the
closed forms of two equal units that emit as one.
"""

import numpy as np
import pytest

import tnfr.pulse as pulse
from tnfr.pulse import readers

FULL = 0.1
NUMBERS = pulse.PulseNumbers(full=FULL, share=1.0)
PAIRS = [(0, 1), (1, 2), (0, 2)]


def _related():
    """Three units of unequal rates, two of whose pairs hold a relation."""
    rates = {0: 1.0, 1: 0.8, 2: 1.3}
    forms = {
        0: pulse.form_at_stage(0.1),
        1: pulse.form_at_stage(0.4),
        2: pulse.form_at_stage(0.7),
    }
    held = {(0, 1): 0.07, (1, 2): 0.1}
    medium = pulse.prepare_medium(rates, forms, PAIRS, NUMBERS, relations=held)
    return medium, rates, forms, held


def _outflow(unit, forms, held):
    """Outflow of ``unit`` by hand: to its sink and along its relations."""
    total = forms[unit] - pulse.SINK_FORM
    for (left, right), value in held.items():
        if unit in (left, right):
            other = right if unit == left else left
            total += value * (forms[unit] - forms[other])
    return total


def test_the_flow_of_the_engine_is_the_outflow_over_the_inverse_rate():
    medium, rates, forms, held = _related()
    chart = readers.flow_chart(medium.graph)
    assert set(chart) == set(rates)
    relations = {0: 0.07, 1: 0.17, 2: 0.1}
    for unit, rate in rates.items():
        one = chart[unit]
        outflow = _outflow(unit, forms, held)
        assert one.form == forms[unit]
        assert one.total == pytest.approx(1.0 + relations[unit], rel=1e-15)
        # The capacity of the engine is the rate times the total conductance.
        assert one.capacity == pytest.approx(rate * one.total, rel=1e-15)
        assert one.inverse_rate == pytest.approx(1.0 / rate, rel=1e-14)
        assert one.outflow == pytest.approx(outflow, rel=1e-12)
        # The nodal row of the engine: capacity times pressure.
        assert one.form_rate == pytest.approx(-rate * outflow, rel=1e-12)
    # The pressure of a unit is positive exactly where form flows into it.
    assert chart[0].pressure < 0.0 and chart[2].outflow > 0.0


def test_a_set_of_units_adds_its_inverse_rates_and_drops_its_inside():
    """The first statement of Proposition 19, on the state of the engine."""
    medium, rates, forms, held = _related()
    group = readers.as_one_unit(medium.graph, (0, 1))
    assert group.members == (0, 1)
    assert group.inverse_rate == pytest.approx(1.0 / 1.0 + 1.0 / 0.8, rel=1e-14)
    assert group.sink_conductance == 2.0
    assert dict(group.relations) == {2: 0.1}
    assert group.form == pytest.approx(
        (forms[0] / 1.0 + forms[1] / 0.8) / (1.0 / 1.0 + 1.0 / 0.8), rel=1e-14
    )
    # To the two sinks and to the unit outside: the relation inside, 0.07,
    # does not enter.
    expected = (
        (pulse.SINK_FORM - forms[0])
        + (pulse.SINK_FORM - forms[1])
        + 0.1 * (forms[2] - forms[1])
    )
    assert group.flow == pytest.approx(expected, rel=1e-12)
    # The capacity does not add: that of the set is not the sum of theirs.
    chart = readers.flow_chart(medium.graph)
    capacity = (group.sink_conductance + 0.1) / group.inverse_rate
    assert capacity < chart[0].capacity + chart[1].capacity - 0.5

    # With equal forms the flow of the set is the form row of one unit.
    equal = dict(forms)
    equal[1] = equal[0]
    again = pulse.prepare_medium(rates, equal, PAIRS, NUMBERS, relations=held)
    one = readers.as_one_unit(again.graph, (0, 1))
    assert one.form == pytest.approx(equal[0], rel=1e-15)
    assert one.flow == pytest.approx(
        one.sink_conductance * (pulse.SINK_FORM - one.form)
        + 0.1 * (equal[2] - one.form),
        rel=1e-12,
    )
    with pytest.raises(ValueError, match="each of its members once"):
        readers.as_one_unit(medium.graph, (0, 0))
    with pytest.raises(ValueError, match="unit of the graph"):
        readers.as_one_unit(medium.graph, (0, ("sink", 0)))


def test_a_form_jumps_at_the_emissions_of_its_unit_alone_and_by_the_boost(apart):
    """What the nodal balance takes from the law, read on the record."""
    result = apart.result
    assert result.exchanges and result.relations
    emissions = 0
    for event in result.events:
        for place, unit in enumerate(result.units):
            jump = event.forms_after[place] - event.forms_before[place]
            if unit in event.targets:
                emissions += 1
                assert jump == pytest.approx(pulse.BOOST, abs=1e-12)
            else:
                assert jump == 0.0
    assert emissions >= 9


def test_the_nodal_balance_of_a_run(apart):
    forms, result = apart.forms, apart.result
    balance = readers.nodal_balance(result, forms, 0.0)
    times = readers.emission_times(result)
    for place, unit in enumerate(result.units):
        one = balance[unit]
        assert one.emissions == len(times[unit]) >= 3
        assert one.duration == 4.0
        assert one.change == result.forms[place] - forms[unit]
        # Events per unit time times the change of one event, minus what
        # flowed out, is the change of the form.
        assert one.by_events == pytest.approx(one.emissions * pulse.BOOST, abs=1e-12)
        assert abs(one.residual) < 1e-12
        assert one.frequency * pulse.BOOST - one.outflow_rate == pytest.approx(
            one.change / one.duration, abs=1e-12
        )
        assert one.outflow_rate > 0.0
    with pytest.raises(ValueError, match="one value per unit"):
        readers.nodal_balance(result, {0: 1.0}, 0.0)
    with pytest.raises(ValueError, match="after its start"):
        readers.nodal_balance(result, forms, 4.0)
    with pytest.raises(TypeError, match="record of a run"):
        readers.nodal_balance(None, forms, 0.0)


def test_units_that_keep_a_rhythm_emit_what_flows_out_of_them():
    """Two equal units that hold a full relation emit as one, at their rate."""
    rate, stage = 0.8, 0.25
    forms = dict.fromkeys((0, 1), pulse.form_at_stage(stage))
    medium = pulse.prepare_medium(
        {0: rate, 1: rate}, forms, [(0, 1)], NUMBERS, relations={(0, 1): FULL}
    )
    # Three periods: the run returns each unit to the form of its start.
    result = pulse.run_pulse(medium, horizon=3.0 / rate, step=0.02)
    expected = [(1.0 - stage + count) / rate for count in range(3)]
    for unit, times in readers.emission_times(result).items():
        assert times == pytest.approx(expected, abs=1e-7), unit
    assert all(event.targets == (0, 1) for event in result.events)
    assert result.exchanges == ()
    assert result.relations == ((0, 1, pytest.approx(FULL, rel=1e-12)),)

    for one in readers.nodal_balance(result, forms, 0.0).values():
        assert one.emissions == 3
        assert one.change == pytest.approx(0.0, abs=1e-6)
        assert one.frequency == pytest.approx(rate, rel=1e-12)
        assert one.outflow_rate == pytest.approx(rate * pulse.BOOST, abs=1e-6)
    frequencies = readers.structural_frequencies(result)
    assert frequencies == {
        0: pytest.approx(rate, abs=1e-7),
        1: pytest.approx(rate, abs=1e-7),
    }
    # One emission after the second one: no rate to read.
    assert readers.structural_frequencies(result, since=expected[2] - 0.1) == {
        0: None,
        1: None,
    }
    assert readers.stages(result) == {
        0: pytest.approx(stage, abs=1e-6),
        1: pytest.approx(stage, abs=1e-6),
    }
    last = readers.emission_times(result)[0][-1]
    assert readers.stages(result, at=last) == {0: 0.0, 1: 0.0}


def test_a_unit_that_has_not_emitted_has_no_stage():
    medium = pulse.prepare_medium(
        {"a": 1.0}, {"a": pulse.form_at_stage(0.0)}, [], NUMBERS
    )
    result = pulse.run_pulse(medium, horizon=0.5, step=0.02)
    assert result.events == ()
    assert readers.stages(result) == {"a": None}
    assert readers.structural_frequencies(result) == {"a": None}
    one = readers.nodal_balance(result, {"a": pulse.RAISED}, 0.0)["a"]
    assert (one.emissions, one.by_events) == (0, 0.0)
    # Half a cycle of free fall, in closed form.
    assert one.change == pytest.approx(
        pulse.form_at_stage(0.5) - pulse.RAISED, abs=1e-9
    )
    assert one.residual == 0.0


def _flowed(forms, rates, relations, elapsed):
    """The nodal row integrated apart from the law, over ``elapsed``.

    ``h dx/dt = (s - x) + sum_j k_ij (x_j - x)`` with the sink at zero and a
    sink conductance of one, solved through the eigenvectors of its
    symmetric form. No code of the law takes part.
    """
    size = len(forms)
    stiff = np.eye(size)
    for (left, right), value in relations.items():
        stiff[left, left] += value
        stiff[right, right] += value
        stiff[left, right] -= value
        stiff[right, left] -= value
    root = np.sqrt(np.asarray(rates, dtype=float))
    values, vectors = np.linalg.eigh(root[:, None] * stiff * root[None, :])
    decay = vectors @ np.diag(np.exp(-values * elapsed)) @ vectors.T
    return root * (decay @ (np.asarray(forms, dtype=float) / root))


def test_between_two_events_every_form_follows_the_nodal_row(apart):
    """The flow term of the balance, against the row integrated by hand.

    The reader of the balance takes the change of a form between two events
    from the record, and cannot tell a flow from any other change. Here the
    forms after each event are carried to the next event by an integration
    of the row that owes nothing to the law, with the rates and the
    relations that the record gives for that stretch.
    """
    result = apart.result
    rise = apart.medium.numbers.rise
    first = [apart.rates[unit] for unit in result.units]
    rates = list(first)
    relations = {}
    exchanged = dict(result.exchanges)
    forms, clock = [apart.forms[unit] for unit in result.units], 0.0
    stretches = missed = 0
    for place, event in enumerate(result.events):
        if event.time > clock:
            carried = _flowed(forms, rates, relations, event.time - clock)
            assert carried == pytest.approx(event.forms_before, abs=1e-7)
            stretches += 1
            # The same stretch at the rates of the start, where the exchange
            # has moved them, does not reach the forms of the record.
            still = _flowed(forms, first, relations, event.time - clock)
            missed += still != pytest.approx(event.forms_before, abs=1e-4)
        else:
            assert tuple(forms) == event.forms_before
        for left, right, _weight, value in result.rewrites[place]:
            relations[(left, right)] = value
        forms, clock = list(event.forms_after), event.time
        last = place + 1 == len(result.events)
        if last or result.instants[place + 1] != result.instants[place]:
            # The instant has closed: its exchange acts before any flow.
            for unit, steps in exchanged.get(result.instants[place], ()):
                rates[result.units.index(unit)] *= rise**steps
    carried = _flowed(forms, rates, relations, result.end_time - clock)
    assert carried == pytest.approx(result.forms, abs=1e-7)
    assert stretches >= 6 and missed >= 3 and len(relations) >= 2
    assert rates == pytest.approx(result.rates, rel=1e-12)


def test_a_unit_can_emit_twice_at_one_time_and_each_is_an_instant():
    """Strong relations to higher units keep a unit at its level after it rises."""
    numbers = pulse.PulseNumbers(full=4.0, share=1.0)
    pairs = [(0, 1), (1, 2), (0, 2)]
    forms = {0: 0.1, 1: 0.3, 2: 1.0}
    medium = pulse.prepare_medium(
        dict.fromkeys(range(3), 1.0),
        forms,
        pairs,
        numbers,
        relations=dict.fromkeys(pairs, 4.0),
    )
    result = pulse.run_pulse(medium, horizon=1.0, step=0.02)
    # Two units start below the floor, and the three emit at once.
    assert [event.targets for event in result.events] == [(0, 1, 2)] * 3
    assert result.events[0].time == 0.0
    assert result.events[1].time == result.events[2].time > 0.5
    # An instant holds a unit once: the second emission opens another.
    assert result.instants == (0, 1, 2)
    times = readers.emission_times(result)
    assert all(found[1] == found[2] for found in times.values())
    assert readers.words_of(result) == dict.fromkeys(range(3), ("AL", "AL", "AL"))
    assert readers.parts_of(result) == ((0, 1, 2),)
    for one in readers.nodal_balance(result, forms, 0.0).values():
        assert one.emissions == 3
        assert one.by_events == pytest.approx(3 * pulse.BOOST, abs=1e-12)
    # The bounds of Proposition P2: no form above the ceiling, and none
    # below the floor once the units that started under it have emitted.
    seen = [form for event in result.events for form in event.forms_after]
    assert max(seen) <= pulse.form_ceiling(2 * 4.0) and min(seen) >= pulse.FLOOR
    assert min(forms.values()) < pulse.FLOOR


def test_a_stage_is_not_read_before_the_last_emission_of_its_unit(apart):
    result = apart.result
    last = max(found[-1] for found in readers.emission_times(result).values())
    assert all(stage >= 0.0 for stage in readers.stages(result, at=last).values())
    with pytest.raises(ValueError, match="before the last emission"):
        readers.stages(result, at=last - 1e-6)
    with pytest.raises(ValueError, match="before the last emission"):
        readers.stages(result, at=0.5)
