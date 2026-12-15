"""The exchange of capacity with the memory, executed by the research law.

``run_floor_resonance`` with ``exchange`` moves capacity once an instant has
closed: every pair of the medium with one emitter of the instant moves one
step. The unit that did not emit executes the registered Expansion (VAL) at
the registered rise, with its form part off, and then the registered
Coherence (IL), and the emitter executes the registered Silence (SHA) at the
reciprocal factor, all under live grammar. With ``exchange_on="relations"``
the step of a pair is the share of its full conductance that it held before
the instant. The exact model gives the expected events, conductances, memory
and rates, and runs no engine code. Two units that hold no relation take
turns in the law at the lag that the ratio of their rates fixes, and a delay
of one of them passes to the other at its next emission. Three units on a
triangle hold one turn of their lags in the sense in which they start.

Research evidence for the floor rule set; the set is not canonical. The
exchange is a rule of the research law, and the factor of Silence is the
reciprocal of the registered rise and not the registered one.
"""

import math
import warnings

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_emission_model as model
from tests.operators import _floor_rate_exchange as rates
from tests.operators import _floor_settled_passage as passing
from tests.operators import _floor_unit_times as times
from tests.operators import _floor_winding_moves as moves
from tests.operators import _floor_windings as winds
from tests.operators._floor_pressure_sweep import EVENTS_RATIO as RATIO
from tnfr.research.floor_emission import (
    prepare_floor_units,
    set_capacity_by_total_conductance,
)
from tnfr.research.floor_resonance import run_floor_resonance

SINK = model.RAISED - model.BOOST / RATIO
SPAN = model.RAISED - SINK
GATE = rates.GATE


def _at(angle):
    """Form of a unit at ``angle`` of its free fall, whose turn is one."""
    return SINK + SPAN * math.exp(-angle)


def _units(medium, forms, speeds):
    graph = prepare_floor_units(
        nx.empty_graph(medium.number_of_nodes()),
        coupling=0.0,
        sink=SINK,
        forms=forms,
        boost=model.BOOST,
    )
    set_capacity_by_total_conductance(graph, dict(enumerate(speeds)))
    return graph


def _run(graph, medium, horizon, full, share, **options):
    options.setdefault("exchange", rates.RISE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return run_floor_resonance(
            graph,
            medium=list(medium.edges),
            full=full,
            share=share,
            floor=model.FLOOR,
            boost=model.BOOST,
            horizon=horizon,
            step=0.02,
            stage=True,
            gate=GATE,
            rhythm=True,
            **options,
        )


def _history(graph, node):
    return list(graph.nodes[node].get("glyph_history", ()))


RING = (nx.cycle_graph(4), (0.0, 0.2, 0.45, 0.7), (1.0, 0.9, 0.8, 0.7))
CASES = [
    # medium, angles, rates, full, share, events and the reading of the exchange
    (nx.path_graph(2), (0.0, 0.3), (1.0, 0.8), 0.3, 1.0, 12, "pairs"),
    (nx.path_graph(2), (0.0, 0.3), (1.0, 0.8), 0.3, 1.0, 12, "relations"),
    (nx.path_graph(2), (0.0, 0.3), (1.0, 0.55), 0.3, 1.0, 14, "pairs"),
    (nx.path_graph(2), (0.0, 0.3), (1.0, 0.93), 0.1, 0.1, 14, "pairs"),
    pytest.param(*RING, 0.3, 0.3, 24, "pairs", marks=pytest.mark.slow),
    pytest.param(*RING, 0.3, 0.3, 24, "relations", marks=pytest.mark.slow),
    pytest.param(*RING, 0.1, 1.0, 24, "pairs", marks=pytest.mark.slow),
    # A medium in which every pair can relate: two couples half a period apart.
    pytest.param(
        nx.complete_graph(4),
        (0.0, 0.05, 0.5, 0.55),
        (1.0, 1.0, 1.0, 1.0),
        0.1,
        1.0,
        12,
        "pairs",
        marks=pytest.mark.slow,
    ),
]


@pytest.mark.parametrize("medium, angles, speeds, full, share, events, reading", CASES)
def test_the_exchange_in_the_research_law_follows_the_exact_model(
    medium, angles, speeds, full, share, events, reading
):
    size = medium.number_of_nodes()
    forms = [_at(angle) for angle in angles]
    support = medium.copy()
    nx.set_edge_attributes(support, 0.0, "weight")
    exact = rates.RateExchangeModel(
        support,
        full=full,
        step=share,
        intrinsic=speeds,
        ratio=RATIO,
        band=GATE,
        rhythm=True,
        reading=reading,
    )
    record, _state = exact.run(forms, events)
    assert exact.steps > 0.0

    graph = _units(medium, forms, speeds)
    assert graph.graph["GRAMMAR_REJECTION_MODE"] == "raise"
    horizon = record[-1][0] + 0.003
    result = _run(graph, medium, horizon, full, share, exchange_on=reading)

    assert result.instants[-1] == len(record) - 1
    between = np.zeros((size, size))
    for place, (clock, targets) in enumerate(record):
        emitted = set()
        for event, instant, rewritten in zip(
            result.events, result.instants, result.rewrites
        ):
            if instant != place:
                continue
            assert event.time == pytest.approx(clock, abs=1e-7)
            emitted.update(event.targets)
            for left, right, _weight, value in rewritten:
                between[left, right] = between[right, left] = value
        assert tuple(sorted(emitted)) == targets
        assert between == pytest.approx(exact.relations[place], abs=5e-6)
    for unit, (since, period) in enumerate(result.memory):
        assert since == pytest.approx(exact.last[unit], abs=1e-7)
        assert period == pytest.approx(exact.period[unit], abs=1e-6)
    assert (result.refusals, result.breaks) == (exact.refusals, exact.breaks)
    # The rates and the steps of every unit are those of the exact model.
    assert result.rates == pytest.approx(exact.intrinsic.tolist(), rel=1e-7)
    assert np.prod(result.rates) == pytest.approx(np.prod(speeds), rel=1e-9)
    moved = np.zeros(size)
    for _instant, steps in result.exchanges:
        assert sum(step for _unit, step in steps) == pytest.approx(0.0, abs=1e-12)
        for unit, step in steps:
            moved[unit] += step
    # On the relations a step is a share of a conductance, which the flow
    # of the engine gives to its own tolerance.
    assert moved == pytest.approx(exact.moved, abs=1e-6)
    taken = sum(
        step
        for _instant, steps in result.exchanges
        for _unit, step in steps
        if step > 0.0
    )
    assert taken == pytest.approx(exact.steps, abs=1e-6)


def test_the_exchange_executes_the_registered_expansion_coherence_and_silence():
    """Two units apart: the first emits alone and pays one step to the second."""
    medium = nx.path_graph(2)
    graph = _units(medium, [_at(0.0), _at(0.3)], (1.0, 0.8))
    result = _run(graph, medium, 0.9, 0.3, 1.0)
    assert [event.targets for event in result.events] == [(1,)]
    assert result.exchanges == ((0, ((0, 1.0), (1, -1.0))),)
    assert result.rates == pytest.approx([rates.RISE, 0.8 / rates.RISE])
    # The emitter spoke its Emission and then Silence, and the other unit
    # Expansion and then Coherence.
    assert _history(graph, 1)[-2:] == ["AL", "SHA"]
    assert _history(graph, 0)[-2:] == ["VAL", "IL"]
    # The second unit held the period that it has alone, and holds it still.
    assert result.memory[0][1] == pytest.approx(1.0 / rates.RISE)
    assert result.memory[1][1] == pytest.approx(rates.RISE / 0.8)


def test_units_that_emit_at_one_instant_exchange_nothing_in_the_research_law():
    medium = nx.path_graph(2)
    graph = _units(medium, [_at(0.0), _at(0.0)], (1.0, 1.0))
    result = _run(graph, medium, 3.2, 0.3, 1.0)
    emitters = {instant: set() for instant in result.instants}
    for event, instant in zip(result.events, result.instants):
        emitters[instant].update(event.targets)
    assert list(emitters.values()) == [{0, 1}] * 3
    assert result.exchanges == ()
    assert result.rates == pytest.approx([1.0, 1.0])
    assert "VAL" not in _history(graph, 0) and "SHA" not in _history(graph, 0)


def test_on_relations_two_units_with_no_relation_exchange_nothing():
    medium = nx.path_graph(2)
    graph = _units(medium, [_at(0.0), _at(0.3)], (1.0, 0.6))
    result = _run(graph, medium, 4.0, 0.3, 1.0, exchange_on="relations")
    assert len(result.events) > 4
    assert result.exchanges == ()
    assert result.rates == pytest.approx([1.0, 0.6])
    assert result.relations == ()


def test_the_exchange_needs_the_memory_and_a_rise():
    medium = nx.path_graph(2)
    graph = _units(medium, [_at(0.0), _at(0.3)], (1.0, 0.8))
    with pytest.raises(ValueError, match="exchange must be greater than one"):
        _run(graph, medium, 1.0, 0.3, 1.0, exchange=1.0)
    with pytest.raises(ValueError, match="exchange_on must be"):
        _run(graph, medium, 1.0, 0.3, 1.0, exchange_on="medium")
    with pytest.raises(ValueError, match="not run with the words"):
        _run(graph, medium, 1.0, 0.3, 1.0, words=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with pytest.raises(ValueError, match="exchange needs the memory"):
            run_floor_resonance(
                graph,
                medium=list(medium.edges),
                full=0.3,
                share=1.0,
                floor=model.FLOOR,
                boost=model.BOOST,
                horizon=1.0,
                step=0.02,
                exchange=rates.RISE,
            )


def test_without_an_exchange_the_law_records_its_rates_and_no_step():
    medium = nx.path_graph(2)
    graph = _units(medium, [_at(0.0), _at(0.3)], (1.0, 0.8))
    result = _run(graph, medium, 2.5, 0.3, 1.0, exchange=None)
    assert result.exchanges == ()
    assert result.rates == pytest.approx([1.0, 0.8])
    assert "VAL" not in _history(graph, 0) and "SHA" not in _history(graph, 1)


@pytest.mark.parametrize("ratio", [0.98, pytest.param(1.0, marks=pytest.mark.slow)])
def test_two_units_with_no_relation_take_turns_at_the_lag_of_their_ratio(ratio):
    """The research law holds two units at the lag that their rates fix.

    The first unit has just emitted, at ``ratio`` times the rate of the
    second after its own emission, and the second stands where its turn
    puts it: a share ``1 - lag`` of a period after its emission, one step
    above its rate. The two hold no relation, so each is alone between two
    instants and pays one step at each of its emissions.
    """
    lag, rhythm = times.alternating(ratio)
    period = 1.0 / (ratio * (lag + rates.RISE * (1.0 - lag)))
    medium = nx.path_graph(2)
    graph = _units(medium, [_at(0.0), _at((1.0 - lag) * period)], (ratio, rates.RISE))
    result = _run(graph, medium, 5.2 * period, 0.1, 0.1)
    assert [event.targets for event in result.events] == [(1,), (0,)] * 5
    for place, event in enumerate(result.events):
        turn = place // 2 + (lag if place % 2 == 0 else 1.0)
        assert event.time == pytest.approx(turn * period, abs=1e-6)
    assert result.relations == ()
    assert (result.refusals, result.breaks) == (0, 0)
    # Ten emissions, each alone, and the rates back where they began.
    assert len(result.exchanges) == 10
    assert result.rates == pytest.approx([ratio, rates.RISE], rel=1e-9)
    mean = math.sqrt(ratio * rates.RISE)
    assert 1.0 / (period * mean) == pytest.approx(rhythm, rel=1e-12)
    # Every step ran the registered stages under the live grammar.
    assert _history(graph, 0)[-2:] == ["AL", "SHA"]
    assert _history(graph, 1)[-2:] == ["VAL", "IL"]


def test_a_delay_of_one_of_two_units_passes_at_its_next_emission():
    """Two units that hold no relation, run twice in the research law.

    In the second run the first unit starts a share of its turn down its
    fall, so that it emits sooner. The emission that the second unit makes
    before it stays where it was. Every later emission moves as the gaps of
    two units alone do: each gap answers the one before it by the
    reciprocal of the rise, with the other sign.
    """
    ratio, ahead = 0.98, 0.03
    lag, _rhythm = times.alternating(ratio)
    period = 1.0 / (ratio * (lag + rates.RISE * (1.0 - lag)))
    medium = nx.path_graph(2)
    runs = []
    for angle in (0.0, ahead):
        graph = _units(
            medium, [_at(angle), _at((1.0 - lag) * period)], (ratio, rates.RISE)
        )
        result = _run(graph, medium, 3.2 * period, 0.1, 0.1)
        assert result.relations == ()
        runs.append([(event.targets, event.time) for event in result.events])
    first, second = runs
    emitters = [targets for targets, _time in first]
    assert emitters == [targets for targets, _time in second] == [(1,), (0,)] * 3
    moves = [later - sooner for (_a, sooner), (_b, later) in zip(first, second)]
    # The first unit emits at one step above its rate after its emission.
    sooner = -ahead / (rates.RISE * ratio)
    assert moves[0] == pytest.approx(0.0, abs=1e-7)
    assert moves[1:] == pytest.approx(sooner * passing.delays(5), abs=1e-6)
    # The second unit moves by 0.074 of that, a lag after the first.
    assert moves[2] / moves[1] == pytest.approx(1.0 - 1.0 / rates.RISE, abs=1e-4)


@pytest.mark.parametrize("sense", [1, pytest.param(-1, marks=pytest.mark.slow)])
def test_three_units_on_a_triangle_hold_a_turn_in_the_sense_of_their_start(sense):
    """Three units of one rate, a third of a period apart, in the research law.

    They hold no relation, so each is alone and emits when its own time
    makes one turn, one step faster after each emission of another. The
    unit 0 has just emitted. The next one to emit has seen the two others
    emit since its own emission, and the last one has seen one. Their lags
    make one turn around the triangle, in the sense of that start.

    The law starts with no memory. In its second period, while a unit still
    holds the period that it has alone, the write gives one pair a relation
    of three hundredths of its full conductance, which falls at the next
    write of that pair. The instants move by less than three thousandths of
    a gap, and the order of emission stays.
    """
    gap = 1.0 / (1.0 + rates.RISE + rates.RISE**2)
    assert times.in_turn([1.0, 1.0, 1.0]) == pytest.approx([gap] * 3)
    order = (0, 1, 2) if sense == 1 else (0, 2, 1)
    angles, speeds = [0.0] * 3, [1.0] * 3
    angles[order[1]], speeds[order[1]] = gap * (1.0 + rates.RISE), rates.RISE**2
    angles[order[2]], speeds[order[2]] = gap, rates.RISE
    medium = nx.cycle_graph(3)
    graph = _units(medium, [_at(angle) for angle in angles], speeds)
    result = _run(graph, medium, 9.2 * gap, 0.1, 1.0)
    turn = [(order[1],), (order[2],), (order[0],)]
    assert [event.targets for event in result.events] == turn * 3
    for place, event in enumerate(result.events):
        within = 1e-6 if place < 5 else 3e-3 * gap
        assert event.time == pytest.approx((place + 1) * gap, abs=within)
    written = [
        (place, value)
        for place, rewritten in enumerate(result.rewrites)
        for _left, _right, _weight, value in rewritten
        if value > 0.0
    ]
    assert [place for place, _value in written] == [3]
    assert written[0][1] == pytest.approx(0.0033, abs=2e-4)
    assert result.relations == ()
    assert (result.refusals, result.breaks) == (0, 0)
    lags = [0.0] * 3
    for event in result.events[-3:]:
        lags[event.targets[0]] = (event.time / (3.0 * gap)) % 1.0
    assert winds.winding(lags, [0, 1, 2]) == (sense, pytest.approx(1.0 / 3.0, abs=2e-3))
    # The stages wind as the lags do at the four instants at which every unit
    # holds an interval: the time since its last emission over that interval.
    last, kept, read = [None] * 3, [None] * 3, 0
    for event in result.events:
        (unit,) = event.targets
        if last[unit] is not None:
            kept[unit] = event.time - last[unit]
        last[unit] = event.time
        if None not in kept:
            stages = [(event.time - last[one]) / kept[one] for one in range(3)]
            assert moves.face_windings(stages, [[0, 1, 2]]) == [sense]
            read += 1
    assert read == 4
    # Nine steps of the exchange, and every rate back where it began.
    assert result.rates == pytest.approx(speeds, rel=1e-9)


def test_two_units_of_two_rhythms_are_crossed_as_often_as_their_emissions_differ():
    """Two units of rates one and 0.55 on a pair, with no exchange.

    Their periods differ by more than a quarter, so the law writes them no
    relation and each emits at its own period. The count clock of the
    faster one gains on the other without falling back: the whole number
    nearest their difference only rises, by the difference of their
    emissions within a turn.
    """
    speeds = (1.0, 0.55)
    medium = nx.path_graph(2)
    graph = _units(medium, [_at(0.0), _at(0.3)], speeds)
    result = _run(graph, medium, 14.5, 0.3, 1.0, exchange=None)
    assert result.relations == ()
    last, count, wholes = [None, None], [0, 0], []
    for event in result.events:
        for unit in event.targets:
            if last[unit] is not None:
                assert event.time - last[unit] == pytest.approx(
                    1.0 / speeds[unit], abs=1e-6
                )
            last[unit] = event.time
            count[unit] += 1
        if None in last:
            continue
        held = [
            count[unit] + (event.time - last[unit]) * speeds[unit] for unit in range(2)
        ]
        wholes.append((math.floor(held[0] - held[1] + 0.5), tuple(count)))
    steps = [later[0] - sooner[0] for sooner, later in zip(wholes, wholes[1:])]
    assert min(steps) >= 0 and sum(steps) >= 5
    (first, began), (final, ended) = wholes[0], wholes[-1]
    apart = (ended[0] - began[0]) - (ended[1] - began[1])
    assert abs((final - first) - apart) <= 1


def test_a_slower_unit_between_two_takes_its_push_back_in_one_turn():
    """Three units on a path, the middle one at 0.7 of the rate of the others.

    With the exchange on the pairs the middle unit emits once less than
    each of its two neighbours. Its rate takes two steps, one for each of
    its pairs, each neighbour gives one, and the three then emit as one.
    """
    speeds = (1.0, 0.7, 1.0)
    medium = nx.path_graph(3)
    graph = _units(medium, [_at(0.0)] * 3, speeds)
    result = _run(graph, medium, 9.9, 0.3, 1.0)
    emitted = [
        sum(unit in event.targets for event in result.events) for unit in range(3)
    ]
    assert emitted == [9, 8, 9]
    assert [event.targets for event in result.events[-5:]] == [(0, 1, 2)] * 5
    taken = [1.0 / rates.RISE, 0.7 * rates.RISE**2, 1.0 / rates.RISE]
    assert result.rates == pytest.approx(taken, rel=1e-9)


@pytest.mark.parametrize("angle", [0.3, pytest.param(0.6, marks=pytest.mark.slow)])
def test_a_slower_unit_between_two_takes_one_turn_whenever_it_is_slowed(angle):
    """The same three units, the middle one slowed at an instant of the period.

    The three stand at one angle of their free fall, as units that emit as
    one do, when the middle one holds 0.7 of the rate of the others. It
    emits once less than each neighbour, takes its two steps and the three
    then emit as one, as when it is slowed just after an emission.
    """
    speeds = (1.0, 0.7, 1.0)
    medium = nx.path_graph(3)
    graph = _units(medium, [_at(angle)] * 3, speeds)
    result = _run(graph, medium, 12.9, 0.3, 1.0)
    emitted = [
        sum(unit in event.targets for event in result.events) for unit in range(3)
    ]
    assert emitted == [12, 11, 12]
    assert [event.targets for event in result.events[-5:]] == [(0, 1, 2)] * 5
    taken = [1.0 / rates.RISE, 0.7 * rates.RISE**2, 1.0 / rates.RISE]
    assert result.rates == pytest.approx(taken, rel=1e-9)
