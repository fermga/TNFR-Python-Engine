"""The pulse law in its canonical chart.

``tnfr.pulse`` owns the reference law of the canon, the floor rule set as
it stands. Its entry runs that set in the chart in which the sink stands at
zero and the boost is the unit of form. The expectations here are
independent of that entry: the period of a unit alone from its rate, the
exact model of the set, which runs no engine code and another chart, and
the bound of form that the rules of the law give.

The earlier import paths under ``tnfr.research`` are the canonical modules
themselves.
"""

import math
import warnings

import networkx as nx
import numpy as np
import pytest

import tnfr.pulse as pulse
from tests.operators import _floor_emission_model as model
from tests.operators import _floor_proportions as prop
from tests.operators import _floor_rate_exchange as rates
from tests.operators._floor_pressure_sweep import EVENTS_RATIO as RATIO
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_EPI, ALIAS_VF
from tnfr.constants.canonical import DELTA_PHI_MAX, VAL_SCALE_FACTOR

FULL = 0.1
NUMBERS = pulse.PulseNumbers(full=FULL, share=1.0)
# The chart of the exact models: their sink, with a turn of one.
MODEL_SINK = model.RAISED - model.BOOST / RATIO


def _in_model_chart(form):
    """The form of the exact models that stands for ``form`` of the chart."""
    return MODEL_SINK + model.BOOST * form


def _instants(result):
    """Time and emitters of every instant of a run, in order."""
    found = {}
    for event, instant in zip(result.events, result.instants):
        clock, emitters = found.setdefault(instant, (event.time, set()))
        assert event.time == pytest.approx(clock, abs=1e-9)
        emitters.update(event.targets)
    return [
        (found[place][0], tuple(sorted(found[place][1]))) for place in sorted(found)
    ]


def test_the_earlier_import_paths_are_the_canonical_modules():
    import tnfr.pulse.domains
    import tnfr.pulse.emission
    import tnfr.pulse.resonance
    import tnfr.research.floor_domains
    import tnfr.research.floor_emission
    import tnfr.research.floor_resonance
    from tnfr.research import floor_resonance
    from tnfr.research.floor_emission import _free_falls, prepare_floor_units

    assert tnfr.research.floor_emission is tnfr.pulse.emission
    assert tnfr.research.floor_resonance is tnfr.pulse.resonance
    assert tnfr.research.floor_domains is tnfr.pulse.domains
    assert floor_resonance is tnfr.pulse.resonance
    assert prepare_floor_units is pulse.prepare_floor_units
    assert _free_falls is tnfr.pulse.emission._free_falls
    assert pulse.run_floor_resonance.__module__ == "tnfr.pulse.resonance"


def test_the_chart_takes_its_numbers_from_the_engine_and_the_sink_ratio():
    assert pulse.SINK_RATIO == 1.0 - 1.0 / math.e
    assert pulse.QUARTER_TURN == DELTA_PHI_MAX / math.tau == 0.25
    assert pulse.REGISTERED_RISE == VAL_SCALE_FACTOR == rates.RISE
    assert pulse.PulseNumbers(full=0.3, share=0.5).rise == VAL_SCALE_FACTOR
    # The boost over the height of the raised form above the sink is the
    # sink ratio, and a unit alone falls by the factor e in one cycle.
    assert pulse.BOOST / (pulse.RAISED - pulse.SINK_FORM) == pytest.approx(
        pulse.SINK_RATIO, rel=1e-15
    )
    assert pulse.RAISED / pulse.FLOOR == pytest.approx(math.e, rel=1e-15)
    assert pulse.form_at_stage(0.0) == pulse.RAISED
    assert pulse.form_at_stage(1.0) == pytest.approx(pulse.FLOOR, rel=1e-15)
    # The chart of the exact models is this one, moved and scaled.
    assert _in_model_chart(pulse.FLOOR) == pytest.approx(model.FLOOR, abs=1e-15)
    assert _in_model_chart(pulse.RAISED) == pytest.approx(model.RAISED, abs=1e-15)


@pytest.mark.parametrize("rate, stage", [(0.8, 0.0), (1.25, 0.4)])
def test_a_unit_alone_emits_at_its_rate(rate, stage):
    """Its structural frequency is its rate, which is its capacity."""
    medium = pulse.prepare_medium(
        {"a": rate}, {"a": pulse.form_at_stage(stage)}, [], NUMBERS
    )
    assert get_attr(medium.graph.nodes["a"], ALIAS_VF, None) == rate
    result = pulse.run_pulse(medium, horizon=3.4 / rate, step=0.02)
    times = [event.time for event in result.events]
    assert times == pytest.approx(
        [(1.0 - stage + count) / rate for count in range(3)], abs=1e-7
    )
    assert result.rates == (pytest.approx(rate, rel=1e-12),)
    assert result.relations == () and result.exchanges == ()
    # The memory holds the last emission and the period of the unit alone.
    since, period = pulse.memory_of(result)["a"]
    assert since == pytest.approx(times[-1], abs=1e-12)
    assert period == pytest.approx(1.0 / rate, abs=1e-7)


@pytest.mark.parametrize(
    "support, stages, periods, events",
    [
        (nx.path_graph(2), (0.0, 0.1), (1.0, 2.05), 14),
        pytest.param(
            nx.complete_graph(3),
            (0.0, 0.1, 0.2),
            (1.0, 2.05, 4.2),
            30,
            marks=pytest.mark.slow,
        ),
    ],
)
def test_the_canonical_entry_follows_the_exact_model_of_the_set(
    support, stages, periods, events
):
    size = support.number_of_nodes()
    speeds = [1.0 / period for period in periods]
    forms = [pulse.form_at_stage(stage) for stage in stages]
    medium = support.copy()
    nx.set_edge_attributes(medium, 0.0, "weight")
    exact = prop.ProportionExchangeModel(
        medium,
        full=FULL,
        step=1.0,
        intrinsic=speeds,
        ratio=RATIO,
        band=pulse.QUARTER_TURN,
        rhythm=True,
        reading="pairs",
    )
    record, _state = exact.run([_in_model_chart(form) for form in forms], events)
    # Both rules act in the stretch: the write and the exchange.
    assert max(relation.max() for relation in exact.relations) > 0.2 * FULL
    assert exact.steps >= events

    prepared = pulse.prepare_medium(
        dict(enumerate(speeds)), dict(enumerate(forms)), list(support.edges), NUMBERS
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = pulse.run_pulse(prepared, horizon=record[-1][0] + 0.003, step=0.02)
    found = _instants(result)
    assert len(found) == len(record)
    for (clock, emitters), (expected, targets) in zip(found, record):
        assert clock == pytest.approx(expected, abs=1e-6)
        assert emitters == targets
    between = np.zeros((size, size))
    for left, right, value in result.relations:
        between[left, right] = between[right, left] = value
    assert between == pytest.approx(exact.relations[-1], abs=5e-6)
    for unit, (since, period) in enumerate(result.memory):
        assert since == pytest.approx(exact.last[unit], abs=1e-6)
        assert period == pytest.approx(exact.period[unit], abs=1e-6)
    assert result.rates == pytest.approx(exact.intrinsic.tolist(), rel=1e-7)
    assert (result.refusals, result.breaks) == (exact.refusals, exact.breaks)


def test_the_law_does_not_read_the_chart():
    """A common shift and a common dilation of the forms change no event."""
    speeds = {0: 1.0, 1: 0.9, 2: 1.15}
    stages = {0: 0.0, 1: 0.3, 2: 0.55}
    pairs = [(0, 1), (1, 2), (0, 2)]
    prepared = pulse.prepare_medium(
        speeds,
        {unit: pulse.form_at_stage(stages[unit]) for unit in speeds},
        pairs,
        NUMBERS,
    )
    canonical = pulse.run_pulse(prepared, horizon=4.0, step=0.02)

    graph = pulse.prepare_floor_units(
        nx.empty_graph(3),
        coupling=0.0,
        sink=MODEL_SINK,
        forms=[_in_model_chart(pulse.form_at_stage(stages[unit])) for unit in speeds],
        boost=model.BOOST,
    )
    pulse.set_capacity_by_total_conductance(graph, speeds)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        other = pulse.run_floor_resonance(
            graph,
            medium=pairs,
            full=FULL,
            share=1.0,
            floor=model.FLOOR,
            boost=model.BOOST,
            horizon=4.0,
            step=0.02,
            stage=True,
            gate=0.25,
            rhythm=True,
            proportion=True,
            exchange=VAL_SCALE_FACTOR,
        )
    assert len(canonical.events) == len(other.events) >= 9
    for event, twin in zip(canonical.events, other.events):
        assert event.time == pytest.approx(twin.time, abs=1e-9)
        assert event.targets == twin.targets
    assert canonical.exchanges == other.exchanges and canonical.exchanges
    assert canonical.rates == pytest.approx(other.rates, rel=1e-12)
    held = {(left, right): value for left, right, value in canonical.relations}
    twin_held = {(left, right): value for left, right, value in other.relations}
    assert held and held == pytest.approx(twin_held, rel=1e-9)
    assert [_in_model_chart(form) for form in canonical.forms] == pytest.approx(
        other.forms, abs=1e-9
    )


def test_a_run_continues_from_its_memory():
    speeds = {0: 1.0, 1: 0.9}
    forms = {0: pulse.form_at_stage(0.0), 1: pulse.form_at_stage(0.3)}

    def prepared():
        return pulse.prepare_medium(speeds, forms, [(0, 1)], NUMBERS)

    whole = pulse.run_pulse(prepared(), horizon=5.0, step=0.02)
    medium = prepared()
    first = pulse.run_pulse(medium, horizon=2.5, step=0.02)
    second = pulse.run_pulse(
        medium, horizon=2.5, step=0.02, memory=pulse.memory_of(first)
    )
    joined = _instants(first) + _instants(second)
    assert len(joined) == len(_instants(whole)) >= 4
    for (clock, emitters), (expected, targets) in zip(joined, _instants(whole)):
        assert clock == pytest.approx(expected, abs=1e-7)
        assert emitters == targets
    assert second.end_time == pytest.approx(whole.end_time, abs=1e-12)
    assert second.rates == pytest.approx(whole.rates, rel=1e-9)
    assert second.forms == pytest.approx(whole.forms, abs=1e-6)


def test_no_form_leaves_the_bounds_that_the_preparation_declares():
    """Four units that hold full relations: forms rise above the raised form."""
    size, full = 4, 0.3
    numbers = pulse.PulseNumbers(full=full, share=1.0)
    pairs = list(nx.complete_graph(size).edges)
    stages = (0.0, 0.05, 0.5, 0.55)
    medium = pulse.prepare_medium(
        dict.fromkeys(range(size), 1.0),
        {unit: pulse.form_at_stage(stages[unit]) for unit in range(size)},
        pairs,
        numbers,
        relations=dict.fromkeys(pairs, full),
    )
    ceiling = pulse.form_ceiling((size - 1) * full)
    assert ceiling == pytest.approx(pulse.FLOOR + pulse.BOOST * (1.0 + 0.9), rel=1e-15)
    assert medium.graph.graph["EPI_MIN"] == pulse.SINK_FORM
    assert medium.graph.graph["EPI_MAX"] == ceiling + pulse.BOOST
    # The capacity of a unit is its rate times its total conductance.
    assert get_attr(medium.graph.nodes[0], ALIAS_VF, None) == pytest.approx(
        1.9, rel=1e-15
    )
    result = pulse.run_pulse(medium, horizon=2.5, step=0.02)
    seen = [form for event in result.events for form in event.forms_after]
    assert sum(len(event.targets) for event in result.events) == 10
    assert max(seen) <= ceiling
    # No unit emits below the floor of a unit alone, and none started there.
    emitted_at = [
        event.forms_before[unit] for event in result.events for unit in event.targets
    ]
    assert min(emitted_at) >= pulse.FLOOR - 1e-9 and min(seen) >= pulse.FLOOR
    # A unit with relations emits above the floor of a unit alone, so a form
    # rises above the raised form of a unit alone, the bound of the default chart.
    assert max(seen) > pulse.RAISED + 0.05
    assert all(
        pulse.SINK_FORM < get_attr(medium.graph.nodes[unit], ALIAS_EPI, None) <= ceiling
        for unit in range(size)
    )


def test_the_preparation_refuses_what_is_no_medium():
    rates_ = {0: 1.0, 1: 1.0}
    forms = dict.fromkeys(rates_, pulse.RAISED)
    with pytest.raises(TypeError, match="PulseNumbers"):
        pulse.prepare_medium(rates_, forms, [(0, 1)], {"full": 0.1, "share": 1.0})
    with pytest.raises(ValueError, match="needs a unit"):
        pulse.prepare_medium({}, {}, [], NUMBERS)
    with pytest.raises(ValueError, match="one value per unit"):
        pulse.prepare_medium(rates_, {0: pulse.RAISED}, [(0, 1)], NUMBERS)
    with pytest.raises(ValueError, match="above the sink"):
        pulse.prepare_medium(rates_, {0: pulse.RAISED, 1: 0.0}, [(0, 1)], NUMBERS)
    with pytest.raises(ValueError, match="rate"):
        pulse.prepare_medium({0: 1.0, 1: 0.0}, forms, [(0, 1)], NUMBERS)
    with pytest.raises(ValueError, match="no unit"):
        pulse.prepare_medium(rates_, forms, [(0, 2)], NUMBERS)
    with pytest.raises(ValueError, match="two different units"):
        pulse.prepare_medium(rates_, forms, [(0, 0)], NUMBERS)
    with pytest.raises(ValueError, match="given twice"):
        pulse.prepare_medium(rates_, forms, [(0, 1), (1, 0)], NUMBERS)
    with pytest.raises(ValueError, match="pair of the medium"):
        pulse.prepare_medium(rates_, forms, [], NUMBERS, relations={(0, 1): 0.05})
    with pytest.raises(ValueError, match="full conductance"):
        pulse.prepare_medium(rates_, forms, [(0, 1)], NUMBERS, relations={(0, 1): 0.2})


@pytest.mark.parametrize(
    "values, message",
    [
        ({"full": 0.0, "share": 1.0}, "full conductance"),
        ({"full": 0.1, "share": 0.0}, "share"),
        ({"full": 0.1, "share": 1.5}, r"\(0, 1\]"),
        ({"full": 0.1, "share": 1.0, "rise": 1.0}, "greater than one"),
        ({"full": math.inf, "share": 1.0}, "full conductance"),
    ],
)
def test_the_numbers_of_a_run_are_admitted(values, message):
    with pytest.raises(ValueError, match=message):
        pulse.PulseNumbers(**values)
    with pytest.raises(TypeError, match="Boolean"):
        pulse.PulseNumbers(full=True, share=1.0)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        pulse.form_at_stage(1.5)
