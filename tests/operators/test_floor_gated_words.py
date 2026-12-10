"""The floor rule set when the registered grammar gates its occurrences.

``run_floor_resonance`` with ``gated`` lets the live grammar decide. A
relation whose goal lies above it rises as before. A relation whose goal
lies below it falls only when one of its two units is admitted a
Self-organization (THOL), and a unit that is refused the Mutation (ZHIR) of
a break takes the period of its emission. The expected events, relations,
decisions and words come from the gated exact model, whose reading of the
rules runs no engine code.

Research evidence for the floor rule set; the set is not canonical. The
registered stages of Coupling, Mutation and Self-organization are not
executed.
"""

import math

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_domain_remesh as cases
from tests.operators import _floor_domain_units as units
from tests.operators import _floor_emission_model as model
from tests.operators import _floor_gated_words as gate
from tests.operators import _floor_grammar_cases as engine
from tests.operators import _floor_grammar_words as grammar
from tests.operators import _floor_stage_units as stage
from tests.operators._floor_pressure_sweep import EVENTS_RATIO as RATIO
from tests.operators._floor_pressure_sweep import start
from tnfr.research.floor_resonance import run_floor_resonance


def _at(angle):
    """Form of a unit at ``angle`` of its free fall, whose turn is one."""
    return units.SINK + units.SPAN * math.exp(-angle)


def _pair(kind, words, rates=(1.0, 0.6), full=0.9, begin=0.9, share=1.0, **memory):
    support = nx.path_graph(2)
    nx.set_edge_attributes(support, begin, "weight")
    return kind(
        support,
        full=full,
        step=share,
        intrinsic=rates,
        ratio=RATIO,
        record=False,
        band=grammar.GATE,
        rhythm=True,
        words=words,
        **memory,
    )


def _run(system, state, events):
    record, clock, state = [], 0.0, np.array(state, float)
    for _ in range(events):
        elapsed, targets, state = system.event(state)
        clock += elapsed
        record.append((clock, targets))
    return record


def test_the_gate_changes_nothing_where_no_relation_would_fall():
    """First statement of Proposition 43: four equal units at rest as one."""
    records, relations = [], []
    for kind in (stage.StageRelationModel, gate.GatedRelationModel):
        support = nx.complete_graph(4)
        nx.set_edge_attributes(support, 0.3, "weight")
        system = kind(
            support,
            full=0.3,
            step=1.0,
            intrinsic=(1.0,) * 4,
            ratio=RATIO,
            record=False,
            band=grammar.GATE,
            rhythm=True,
            words=grammar.Words(4),
        )
        records.append(_run(system, [_at(0.0)] * 4, 8))
        relations.append(system.between.copy())
    # The two laws take different routes through the same arithmetic, so
    # their clocks agree to rounding and not on every machine to the last bit.
    assert [targets for _clock, targets in records[0]] == [
        targets for _clock, targets in records[1]
    ]
    assert [clock for clock, _targets in records[0]] == pytest.approx(
        [clock for clock, _targets in records[1]], rel=1e-12, abs=1e-12
    )
    assert all(targets == (0, 1, 2, 3) for _clock, targets in records[1])
    assert np.allclose(relations[0], relations[1], rtol=0.0, atol=1e-12)
    assert (system.raised, system.lowered, system.kept, system.taken) == (0, 0, 0, 0)


def test_between_two_dissonances_a_relation_does_not_fall():
    """Second statement: two equal units inside the quarter turn, at a lag."""
    after = {}
    for name, kind in (
        ("free", stage.StageRelationModel),
        ("gated", gate.GatedRelationModel),
    ):
        system = _pair(kind, grammar.Words(2), rates=(1.0, 1.0), full=0.3, begin=0.3)
        _run(system, [_at(0.1), _at(0.0)], 1)
        after[name] = (float(system.between[0, 1]), system)
    assert 0.05 < after["free"][0] < 0.25
    assert after["gated"][0] == 0.3
    kept = after["gated"][1]
    assert (kept.raised, kept.lowered, kept.kept) == (0, 0, 1)
    # Neither unit holds a Dissonance: both are refused by U4b.
    assert [entry[2:5] for entry in kept.reading.decisions] == [
        ("THOL", False, ("U4b",))
    ] * 2


def test_a_reception_out_of_phase_lowers_its_relation_at_the_same_event():
    """Third statement, and the unit without a handler of the fourth."""
    for handler, expected in ((True, 0.21), (False, 0.3)):
        words = grammar.Words(2)
        if handler:
            words.say(1, "AL")
            words.say(1, "IL")
        system = _pair(
            gate.GatedRelationModel,
            words,
            rates=(1.0, 1.0),
            full=0.3,
            begin=0.3,
            share=0.3,
        )
        _run(system, [_at(0.5), _at(0.0)], 1)
        assert float(system.between[0, 1]) == pytest.approx(expected)
        assert words.debt == [0, 0]
        if handler:
            assert words.spoken[1] == ["AL", "IL", "OZ", "THOL"]
            assert (system.lowered, system.kept) == (1, 0)
        else:
            assert words.spoken[1] == []
            assert (system.lowered, system.kept) == (0, 1)
            refused = [entry[2:5] for entry in words.decisions if entry[1] == 1]
            assert refused == [("OZ", False, ("U4a",)), ("THOL", False, ("U4b",))]


def test_a_unit_that_has_never_taken_a_period_stays_captured():
    """Fourth statement: rates 1 and 0.6 that start as one at 0.9."""
    free = _pair(stage.StageRelationModel, grammar.Words(2))
    apart = _run(free, [_at(0.0), _at(0.0)], 12)
    assert float(free.between[0, 1]) == 0.0
    assert [targets for _clock, targets in apart[1:4]] == [(0,), (1,), (0,)]
    assert free.period == pytest.approx([1.0, 1.0 / 0.6])

    words = grammar.Words(2)
    held = _pair(gate.GatedRelationModel, words)
    together = _run(held, [_at(0.0), _at(0.0)], 12)
    assert all(targets == (0, 1) for _clock, targets in together)
    assert float(held.between[0, 1]) == 0.9
    assert (held.raised, held.lowered, held.kept) == (0, 0, 12)
    # The slow unit refuses at every emission after its first and never
    # stabilizes: its word holds Emissions alone, and no rule frees it.
    assert held.refusals == 11 and held.breaks == 0
    assert words.spoken[1] == ["AL"] * 12
    assert words.spoken[0][-4:] == ["AL", "IL", "AL", "IL"]
    period = together[-1][0] - together[-2][0]
    assert 1.0 < period < 0.75 / 0.6


@pytest.mark.parametrize("debt, taken", [(0, 0), (1, 1), (2, 1)])
def test_a_break_that_the_grammar_refuses_takes_the_period(debt, taken):
    """The slow unit holds the period of the fast one, and a debt."""
    words = grammar.Words(2)
    for code in ("AL", "IL") + ("OZ",) * debt:
        words.say(1, code)
    for code in ("AL", "IL"):
        words.say(0, code)
    system = _pair(gate.GatedRelationModel, words, last=(-1.0, -1.0), period=(1.0, 1.0))
    _run(system, [_at(0.999), _at(0.6)], 1)
    assert system.breaks == 1 and system.taken == taken
    assert system.period[1] == pytest.approx(1.0 if taken else 1.0 / 0.6)
    asked = [entry[2:5] for entry in words.decisions if entry[1] == 1]
    assert asked[-1] == ("ZHIR", not taken, ("U2",) if taken else ())
    assert asked[0] == ("OZ", debt < 2, ("U2",) if debt == 2 else ())


def _gated_case(read, writes, breaks):
    assert read["same_instants"] and read["same_decisions"] and read["same_words"]
    assert read["relations"] < 1e-6
    assert read["writes"] == [writes, writes]
    assert read["breaks"] == [breaks, breaks] and read["taken"] == [0, 0]


def test_the_engine_runs_the_gated_law_of_six_units():
    read = engine.formation(
        np.linspace(1.0, 0.7, 6), start(6, 2), 0.3, 1.0, 10.0, gated=True
    )
    _gated_case(read, [45, 10, 10], 2)
    assert read["instants"] == 17 and read["decisions"] == 77
    tally = {tuple(key[:3]) + (tuple(key[3]),): count for *key, count in read["tally"]}
    assert tally[("THOL", "lower", True, ())] == 5
    assert tally[("THOL", "lower", False, ("U4b",))] == 18
    assert tally[("ZHIR", "break", True, ())] == 2


def test_the_engine_holds_the_captured_unit_of_the_model():
    rates, forms = (1.0, 0.6), [_at(0.0), _at(0.0)]
    between = np.array([[0.0, 0.9], [0.9, 0.0]])
    kept = {}
    for gated in (False, True):
        graph = cases.engine_units(rates, forms, between)
        result = engine.law(graph, [(0, 1)], 0.9, 1.0, model.FLOOR, 6.0, gated=gated)
        words = grammar.Words(2)
        exact = engine._exact(rates, between, 0.9, 1.0, words, gated=gated)
        read = engine.against(result, exact, forms, words)
        assert read["same_instants"] and read["same_decisions"] and read["same_words"]
        assert read["relations"] < 1e-6
        kept[gated] = result
    assert kept[False].relations == () and kept[True].relations == ((0, 1, 0.9),)
    assert kept[True].writes == (0, 0, len(set(kept[True].instants)))
    assert all(event.targets == (0, 1) for event in kept[True].events)
    assert kept[True].words[1] == ("AL",) * len(kept[True].events)


def test_the_gate_needs_the_words():
    graph = cases.engine_units((1.0, 0.9), start(2, 0), np.zeros((2, 2)))
    options = {
        "medium": [(0, 1)],
        "full": 0.3,
        "share": 1.0,
        "floor": model.FLOOR,
        "boost": model.BOOST,
        "horizon": 1.0,
        "step": 0.02,
        "stage": True,
    }
    with pytest.raises(ValueError, match="need the words"):
        run_floor_resonance(graph, gated=True, **options)
    with pytest.raises(TypeError, match="must be Booleans"):
        run_floor_resonance(graph, words=True, gated=1, **options)


@pytest.mark.slow
def test_the_engine_runs_the_gated_law_of_eight_units():
    read = engine.formation(
        np.linspace(1.0, 0.55, 8), start(8, 2), 0.2, 1.0, 12.0, gated=True
    )
    _gated_case(read, [88, 33, 30], 1)
    assert read["instants"] == 39 and read["decisions"] == 184


@pytest.mark.slow
def test_a_cell_of_the_declared_grid_of_the_gate():
    """Twelve units of stepping 0.3 at a share of 0.01: it does not settle."""
    read = gate.run("complete12", 0.3, 0.01, ("step", 0.3), ("none", 0))
    gated, free = read["gated"], read["free"]
    assert [len(part) for part in gated["parts"]] == [10, 1, 1]
    assert [len(part) for part in free["parts"]] == [9, 3]
    assert not read["same"]
    # A unit at the edge of the part takes its period and breaks in turn.
    assert gated["refusals"][-1] == 343 and gated["breaks"] == 1980
    assert free["refusals"][-1] == 0
    assert gated["writes"] == [99212, 160606, 86931] and gated["taken"] == 0
    assert gated["whole"] and gated["slowest"] == pytest.approx(0.7689, abs=1e-4)
    # With the parts of the law without the gate given, that law is not run.
    again = gate.run(
        "complete12", 0.3, 0.01, ("step", 0.3), ("none", 0), free=free["parts"]
    )
    assert again["gated"] == gated and list(again["free"]) == ["parts"]


def test_with_coherence_at_each_emission_a_unit_holds_a_handler():
    """First and second statements of Proposition 44, on the reading."""
    words = grammar.Words(1, rest=True)
    for code in ("AL", "IL", "OZ", "OZ"):
        assert words.refused_by(0, code) == ()
        words.say(0, code)
    # Two Dissonances above its stabilizers: the debt refuses a third, and
    # the handler is still among the last four operations.
    assert words.refused_by(0, "OZ") == ("U2",)
    assert words.refused_by(0, "THOL") == ()
    for code in ("AL", "IL"):
        words.say(0, code)
    # The Coherence of the emission took the debt to one: the Dissonance of
    # an emission out of phase is admitted, and then a Self-organization.
    assert words.debt == [1] and words.refused_by(0, "OZ") == ()
    words.say(0, "OZ")
    assert words.refused_by(0, "THOL") == ()
    assert words.spoken[0][-4:] == ["OZ", "AL", "IL", "OZ"]


def test_with_coherence_at_each_emission_the_captured_unit_lets_go():
    """Third statement: the pair of rates 1 and 0.6 that starts as one."""
    words = grammar.Words(2, rest=True)
    system = _pair(gate.GatedRelationModel, words)
    record = _run(system, [_at(0.0), _at(0.0)], 8)
    assert [targets for _clock, targets in record[:4]] == [(0, 1), (0, 1), (0,), (1,)]
    assert float(system.between[0, 1]) == 0.0
    assert (system.lowered, system.kept, system.refusals) == (1, 1, 1)
    # Opened at its first emission, the slow unit is put to work at its second.
    assert words.spoken[1][:6] == ["AL", "IL", "AL", "IL", "OZ", "THOL"]
    assert system.period == pytest.approx([1.0, 1.0 / 0.6])


@pytest.mark.parametrize("debt, taken", [(0, 0), (1, 0), (2, 1)])
def test_under_that_reading_a_break_is_admitted_at_a_debt_of_one(debt, taken):
    """Fourth statement of Proposition 44."""
    words = grammar.Words(2, rest=True)
    for code in ("AL", "IL") + ("OZ",) * debt:
        words.say(1, code)
    for code in ("AL", "IL"):
        words.say(0, code)
    system = _pair(gate.GatedRelationModel, words, last=(-1.0, -1.0), period=(1.0, 1.0))
    _run(system, [_at(0.999), _at(0.6)], 1)
    assert system.breaks == 1 and system.taken == taken
    asked = [entry[2:5] for entry in words.decisions if entry[1] == 1]
    assert asked[:2] == [("IL", True, ()), ("OZ", True, ())]
    assert asked[2] == ("ZHIR", not taken, ("U2",) if taken else ())


def test_the_engine_runs_both_readings_of_coherence():
    """Six units, read and gated, with Coherence after each emission."""
    rates, forms = np.linspace(1.0, 0.7, 6), start(6, 2)
    read = engine.formation(rates, forms, 0.3, 1.0, 10.0, rest=True)
    assert read["same_instants"] and read["same_decisions"] and read["same_words"]
    assert read["instants"] == 16 and read["decisions"] == 122
    gated = engine.formation(rates, forms, 0.3, 1.0, 10.0, gated=True, rest=True)
    _gated_case(gated, [45, 10, 10], 2)
    assert gated["instants"] == 17 and gated["decisions"] == 86
    for outcome, count in ((read, 55), (gated, 56)):
        tally = {tuple(key[:3]): key[4] for key in outcome["tally"]}
        assert tally[("IL", "rest", True)] == count
        assert not any(key[0] == "IL" and key[1] == "take" for key in tally)
        # No Dissonance lacks a handler: U4a refuses none.
        assert not any("U4a" in key[3] for key in outcome["tally"])


def test_the_engine_lets_the_captured_unit_go_under_that_reading():
    rates, forms = (1.0, 0.6), [_at(0.0), _at(0.0)]
    between = np.array([[0.0, 0.9], [0.9, 0.0]])
    graph = cases.engine_units(rates, forms, between)
    result = engine.law(
        graph, [(0, 1)], 0.9, 1.0, model.FLOOR, 6.0, gated=True, rest=True
    )
    words = grammar.Words(2, rest=True)
    exact = engine._exact(rates, between, 0.9, 1.0, words, gated=True)
    read = engine.against(result, exact, forms, words)
    assert read["same_instants"] and read["same_decisions"] and read["same_words"]
    assert result.relations == () and result.writes == (0, 1, 1)
    assert [event.targets for event in result.events[:4]] == [
        (0, 1),
        (0, 1),
        (0,),
        (1,),
    ]
    assert result.words[1][:6] == ("AL", "IL", "AL", "IL", "OZ", "THOL")
    with pytest.raises(ValueError, match="need the words"):
        run_floor_resonance(
            graph,
            medium=[(0, 1)],
            full=0.9,
            share=1.0,
            floor=model.FLOOR,
            boost=model.BOOST,
            horizon=1.0,
            step=0.02,
            stage=True,
            rest=True,
        )


@pytest.mark.slow
def test_a_cell_of_the_declared_grid_with_coherence_at_each_emission():
    """The cell of the gate before: no unit is captured, and one still breaks."""
    free = [[0, 1, 2, 3, 4, 5, 6, 7, 8], [9, 10, 11]]
    read = gate.run(
        "complete12", 0.3, 0.01, ("step", 0.3), ("none", 0), free=free, rest=True
    )
    gated = read["gated"]
    assert sorted(len(part) for part in gated["parts"]) == [2, 10]
    assert not read["same"] and list(read["free"]) == ["parts"]
    # A unit at the edge of the part goes on taking its period and breaking.
    assert gated["refusals"][-1] == 400 and gated["breaks"] == 4632
    assert gated["taken"] == 0 and gated["unhandled"] == 0
    # No Dissonance lacks a handler: every refusal is one of the debt.
    refused = {
        tuple(rules) for _code, allowed, rules, _count in gated["tally"] if not allowed
    }
    assert refused <= {("U2",), ("U4b",)}
