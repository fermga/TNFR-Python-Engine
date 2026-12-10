"""The words of the floor rule set under the registered grammar.

``run_floor_resonance`` with ``words`` names the occurrences of its law as
operators. It executes the registered Coherence (IL) and Dissonance (OZ) as
context, with the pressure refresh, and puts the Mutation (ZHIR) and the
Self-organization (THOL) of its contracts to the live grammar. The expected
decisions come from an independent reading of the rules U2, U4a and U4b on
the exact model, which runs no engine code, and that reading is first set
against the grammar owner on histories written by hand.

Research evidence for the floor rule set; the set is not canonical. The
registered stages of Mutation and of Self-organization are not executed.
"""

import warnings

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_domain_remesh as cases
from tests.operators import _floor_emission_model as model
from tests.operators import _floor_grammar_cases as engine
from tests.operators import _floor_grammar_words as grammar
from tests.operators import _floor_stage_units as stage
from tests.operators._floor_pressure_sweep import EVENTS_RATIO as RATIO
from tests.operators._floor_pressure_sweep import start
from tnfr.operators.coherence import Coherence
from tnfr.operators.emission import Emission
from tnfr.operators.grammar import on_applied_glyph, validate_candidate
from tnfr.operators.grammar_core import GrammarValidator
from tnfr.operators.recursivity import Recursivity
from tnfr.research.floor_domains import remesh_floor_domains
from tnfr.research.floor_resonance import run_floor_resonance

HISTORIES = [
    (),
    ("AL",),
    ("AL", "AL", "AL"),
    ("AL", "IL"),
    ("AL", "IL", "OZ"),
    ("AL", "IL", "OZ", "AL"),
    ("AL", "IL", "OZ", "OZ"),
    ("AL", "IL", "OZ", "OZ", "AL"),
    ("AL", "IL", "OZ", "THOL"),
    ("AL", "IL", "OZ", "THOL", "AL", "IL"),
    ("AL", "IL", "AL", "OZ", "ZHIR"),
    ("AL", "IL", "AL", "OZ", "ZHIR", "THOL", "AL"),
    ("AL", "IL", "AL", "AL", "AL", "AL", "AL", "AL"),
    ("AL", "IL", "OZ", "AL", "AL", "AL"),
    ("REMESH",),
    ("REMESH", "AL", "IL"),
]


def _unit(history):
    """A unit of the set with ``history`` recorded by the engine's owner."""
    graph = cases.engine_units((1.0,), (0.2,), np.zeros((1, 1)))
    for code in history:
        on_applied_glyph(graph, 0, code)
    return graph


def _reading(history):
    words = grammar.Words(1)
    for code in history:
        words.say(0, code)
    return words


@pytest.mark.parametrize("history", HISTORIES)
def test_the_reading_is_that_of_the_grammar_owner(history):
    """The rules read from their statements against the incremental check."""
    graph, words = _unit(history), _reading(history)
    for code in ("OZ", "ZHIR", "THOL", "IL", "AL"):
        verdict = validate_candidate(graph, 0, code)
        rules = tuple(
            violation.rule
            for violation in verdict.violations
            if violation.severity == "error"
        )
        assert rules == words.refused_by(0, code), (history, code)
        assert verdict.allowed == (not rules)


def test_emission_alone_admits_no_mutation_and_no_self_organization():
    """First statement of Proposition 42, on the grammar owner."""
    graph = _unit(("AL",) * 9)
    assert not validate_candidate(graph, 0, "ZHIR").allowed
    assert not validate_candidate(graph, 0, "THOL").allowed
    words = _reading(("AL",) * 9)
    assert words.refused_by(0, "ZHIR") == ("U4a", "U4b")
    assert words.refused_by(0, "THOL") == ("U4b",)

    # The law as the four steps left it names no context: nothing is admitted.
    rates = np.linspace(1.0, 0.7, 6)
    support = nx.complete_graph(6)
    nx.set_edge_attributes(support, 0.0, "weight")
    bare = grammar.Words(6, context=False)
    exact = stage.StageRelationModel(
        support,
        full=0.3,
        step=1.0,
        intrinsic=rates,
        ratio=RATIO,
        record=False,
        band=grammar.GATE,
        rhythm=True,
        words=bare,
    )
    state, clock = start(6, 2), 0.0
    while clock < 10.0:
        elapsed, _targets, state = exact.event(state)
        clock += elapsed
    assert exact.breaks == 3
    asked = [key for key in bare.tally if key[0] in ("ZHIR", "THOL")]
    assert len(asked) > 3 and not any(key[3] for key in asked)
    assert {word for words_ in bare.spoken for word in words_} == {"AL"}


def test_a_break_is_admitted_exactly_without_debt():
    """Third statement: the Dissonance of the emission, then the Mutation."""
    for pending, dissonance, mutation in (
        (0, (), ()),
        (1, (), ("U2",)),
        (2, ("U2",), ("U2",)),
    ):
        words = _reading(("AL", "IL") + ("OZ",) * pending + ("AL",))
        assert words.debt[0] == pending
        assert words.refused_by(0, "OZ") == dissonance
        if not dissonance:
            words.say(0, "OZ")
        assert words.refused_by(0, "ZHIR") == mutation


def test_a_write_is_admitted_after_a_dissonance_and_refused_in_step():
    """Fourth and fifth statements, on the reading."""
    assert _reading(("AL", "IL")).refused_by(0, "THOL") == ("U4b",)
    assert _reading(("AL", "IL", "AL", "IL")).refused_by(0, "THOL") == ("U4b",)
    assert _reading(("AL", "IL", "OZ")).refused_by(0, "THOL") == ()
    assert _reading(("AL", "IL", "AL", "OZ", "ZHIR")).refused_by(0, "THOL") == ()
    # A unit that takes its period after a Dissonance that no write followed.
    assert _reading(("AL", "IL", "OZ", "AL", "IL")).refused_by(0, "THOL") == ()
    assert _reading(("AL", "IL", "OZ", "THOL", "AL", "IL")).refused_by(0, "THOL") == (
        "U4b",
    )
    # The debt: two Dissonances, and a third only after a stabilizer.
    words = _reading(("AL", "IL", "OZ", "OZ"))
    assert words.refused_by(0, "OZ") == ("U2",)
    words.say(0, "THOL")
    assert words.refused_by(0, "OZ") == ()
    # A unit that has not stabilized has no handler.
    assert _reading(("AL", "AL")).refused_by(0, "OZ") == ("U4a",)


def _law(graph, size, full, share, horizon, words):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return run_floor_resonance(
            graph,
            medium=list(nx.complete_graph(size).edges),
            full=full,
            share=share,
            floor=model.FLOOR,
            boost=model.BOOST,
            horizon=horizon,
            step=0.02,
            stage=True,
            gate=grammar.GATE,
            rhythm=True,
            words=words,
        )


def test_the_words_change_nothing_in_the_law():
    rates = np.linspace(1.0, 0.4, 5)
    runs = []
    for words in (False, True):
        graph = cases.engine_units(rates, start(5, 3), np.zeros((5, 5)))
        runs.append(_law(graph, 5, 0.3, 1.0, 6.0, words))
    plain, spoken = runs
    assert [event.time for event in spoken.events] == [e.time for e in plain.events]
    assert [event.targets for event in spoken.events] == [
        event.targets for event in plain.events
    ]
    assert spoken.relations == plain.relations and spoken.forms == plain.forms
    assert spoken.memory == plain.memory and spoken.instants == plain.instants
    assert plain.decisions == () and plain.words == ()
    assert len(spoken.decisions) > 20
    # The engine keeps the words: its bounded history ends as each word does.
    for unit, word in enumerate(spoken.words):
        kept = [
            str(getattr(code, "value", code))
            for code in graph.nodes[unit]["glyph_history"]
        ]
        assert kept == list(word)[-len(kept) :]
        assert word[0] == str(Emission.glyph.value)
    assert any(str(Coherence.glyph.value) in word for word in spoken.words)


def test_the_words_need_the_memory_and_a_boolean():
    graph = cases.engine_units((1.0, 0.9), start(2, 0), np.zeros((2, 2)))
    with pytest.raises(ValueError, match="words need the memory"):
        run_floor_resonance(
            graph,
            medium=[(0, 1)],
            full=0.3,
            share=1.0,
            floor=model.FLOOR,
            boost=model.BOOST,
            horizon=1.0,
            step=0.02,
            words=True,
        )
    with pytest.raises(TypeError, match="must be Booleans"):
        _law(graph, 2, 0.3, 1.0, 1.0, 1)


def test_the_engine_keeps_the_words_of_the_reading_through_three_breaks():
    """Six units of stepping 0.3, with no relation at the start."""
    read = engine.formation(np.linspace(1.0, 0.7, 6), start(6, 2), 0.3, 1.0, 10.0)
    assert read["same_instants"] and read["same_decisions"] and read["same_words"]
    assert read["instants"] == 16 and read["decisions"] == 112
    assert read["breaks"] == [3, 3]
    tally = {tuple(key[:3]) + (tuple(key[3]),): count for *key, count in read["tally"]}
    assert tally[("ZHIR", "break", True, ())] == 3
    assert tally[("OZ", "emission", True, ())] == 4
    assert tally[("IL", "take", True, ())] == 45
    admitted = sum(count for key, count in tally.items() if key[0] == "THOL" and key[2])
    refused = sum(
        count for key, count in tally.items() if key[0] == "THOL" and not key[2]
    )
    assert (admitted, refused) == (8, 48)
    assert all(key[3] == ("U4b",) for key in tally if key[0] == "THOL" and not key[2])


def test_recursivity_opens_the_history_of_a_domain_and_moves_nothing():
    """Sixth statement: the registered stage, and the word rule U5."""
    rates = (1.0, 0.95, 0.8, 0.77, 0.74)
    parts = ((0, 1), (2, 3, 4))
    graph = cases.engine_units(rates, start(5, 1), np.zeros((5, 5)))
    options = {
        "medium": list(nx.complete_graph(5).edges),
        "full": 0.1,
        "floor": model.FLOOR,
        "boost": model.BOOST,
    }
    plain = remesh_floor_domains(graph, parts, **options)
    opened = remesh_floor_domains(graph, parts, depth=2, **options)
    assert cases._same_medium(plain, opened) == 0.0
    for domain in range(2):
        assert "glyph_history" not in plain.graph.nodes[domain]
        kept = opened.graph.nodes[domain]["glyph_history"]
        assert [str(getattr(code, "value", code)) for code in kept] == ["REMESH"]
        # No rule of the incremental grammar reads a depth.
        assert validate_candidate(opened.graph, domain, "AL").allowed
    with pytest.raises(ValueError, match="depth must be a positive integer"):
        remesh_floor_domains(graph, parts, depth=0, **options)

    def u5(depth, *following):
        word = [
            Recursivity(depth=depth),
            *(engine.OPERATORS[code]() for code in following),
        ]
        return GrammarValidator.validate_multiscale_coherence(word)[0]

    assert u5(2, "AL", "IL") and u5(2, "AL", "OZ", "THOL") and u5(1, "AL", "AL")
    assert not u5(2, "AL", "AL", "AL") and not u5(2, "AL", "AL", "AL", "IL")
    assert grammar.near_a_recursivity(["REMESH", "AL", "IL"])
    assert grammar.near_a_recursivity(["REMESH", "AL", "OZ", "THOL"])
    assert not grammar.near_a_recursivity(["REMESH", "AL", "AL", "AL", "IL"])
    assert grammar.near_a_recursivity(["REMESH", "AL", "AL", "AL"], depth=1)


@pytest.mark.slow
@pytest.mark.parametrize(
    "size, stepping, full, share, seed, events, horizon",
    [(7, 0.6, 0.3, 1.0, 3, 300, 8.0), (8, 0.3, 0.1, 0.1, 5, 400, 10.0)],
)
def test_the_words_of_a_settled_medium_and_of_its_domains(
    size, stepping, full, share, seed, events, horizon
):
    rates = np.linspace(1.0, 1.0 - stepping, size)
    found = cases.settle(rates, full, share, seed, events)
    read = engine.settled(found, full, share, horizon)
    for level in ("units", "domains"):
        assert read[level]["same_instants"]
        assert read[level]["same_decisions"] and read[level]["same_words"]
        assert read[level]["decisions"] > 20
    assert read["opened"] == [["REMESH"]] * len(read["parts"])
    assert all(word[:2] == ["AL", "IL"] for word in read["first"])
    assert all(read["u5"]) and read["near"] == read["u5"]


@pytest.mark.slow
def test_a_cell_of_the_declared_grid_of_the_words():
    """Twelve units of stepping 0.6 at a share of one: parts of 5, 4 and 3."""
    read = grammar.run("complete12", 0.3, 1.0, ("step", 0.6), ("none", 0))
    assert [len(part) for part in read["parts"]] == [5, 4, 3]
    assert (read["breaks"], read["refusals"]) == (8, 13)
    totals = {}
    for code, _kind, role, allowed, rules, count in read["whole"]:
        entry = totals.setdefault(code, [0, 0])
        entry[0] += count * bool(allowed)
        entry[1] += count
        # A Self-organization is refused by U4b alone, and never after a break.
        assert code != "THOL" or allowed or rules == ["U4b"]
        assert not (code == "THOL" and role == "break") or allowed
    assert totals == {
        "IL": [60665, 60665],
        "OZ": [37, 39],
        "THOL": [47, 211],
        "ZHIR": [8, 8],
    }
    assert read["remesh"] == "admitted" and all(read["near"])
    assert read["domains"] == [["REMESH", "AL", "IL", "AL"]] * 3
