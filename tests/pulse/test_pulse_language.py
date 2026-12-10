"""The language of the pulse law: the words that its stages write.

In the set as it stands a unit executes Emission when it emits, Expansion
and then Coherence when the exchange raises it, and Silence when the
exchange lowers it. Its word is a sequence of the blocks ``AL``, ``AL SHA``
and ``VAL IL``. The registered grammar is read on that language here, with
its own incremental checks: it admits every such word, it would refuse the
third Expansion of a unit without the Coherence that follows each one, and
its rule of initiation reads whether a form is zero, which no chart of the
law tells apart.

Three rules of the set carry the function of an operator that does not
execute: the gate of a period, the write of relations and the condition
that an emission does not fit in phase. ``tnfr.pulse.language`` names those
occurrences on the record of a run and reads the grammar on the words that
result. The naming is held to the live grammar of the staged law where its
option of words runs, and what the grammar asks of the named words to three
rules written out here, on every word of up to three instants.
"""

import copy
import itertools
import re
import warnings
from collections import deque

import networkx as nx
import pytest

import tnfr.pulse as pulse
from tnfr.alias import set_attr
from tnfr.constants.aliases import ALIAS_EPI
from tnfr.operators.grammar import on_applied_glyph, validate_candidate
from tnfr.operators.grammar_debt import U2_DEBT_KEY
from tnfr.pulse import language, readers
from tnfr.pulse.kernel import PulseKernel
from tnfr.pulse.record import AGAIN, BREAK, FIRST, KEEP, TAKE

BLOCKS = (("AL",), ("AL", "SHA"), ("VAL", "IL"))
WORD = re.compile(r"(AL( SHA)?|VAL IL)( (AL( SHA)?|VAL IL))*")
# What a unit writes at one instant, with its named occurrences.
EMITTER = re.compile(r"AL( IL| OZ( ZHIR)?)?( THOL)?( SHA)?")
OTHER = re.compile(r"(OZ THOL|THOL)?( ?VAL IL)?")
# Five unequal units of which every pair can relate: three of them return
# from a period that they took, and from a time of forty all emit as one.
BREAKS = {
    "rates": (0.509, 0.595, 1.077, 0.806, 1.84),
    "stages": (0.627, 0.52, 0.798, 0.259, 0.82),
    "pairs": tuple(itertools.combinations(range(5), 2)),
    "full": 0.3,
}
# Four units on a path that come to rest in two parts.
# Seven units whose pairs hold five times their sink conductance: one of
# them emits three times at one time.
OFTEN = {
    "pairs": [
        (0, 1),
        (0, 2),
        (0, 4),
        (0, 5),
        (0, 6),
        (1, 2),
        (1, 3),
        (1, 4),
        (1, 5),
        (1, 6),
        (2, 3),
        (2, 4),
        (2, 5),
        (2, 6),
        (3, 5),
        (4, 6),
        (5, 6),
    ],
    "rates": [
        2.173602550141605,
        2.3117717370292885,
        2.044596317378513,
        0.7480402986323926,
        0.7865527995364572,
        1.2649180969608098,
        2.0141997375007263,
    ],
    "forms": [
        1.0111698086226513,
        1.0148201462114492,
        1.1767999804035432,
        1.4680833340094455,
        1.5834832867490911,
        0.9209933358591689,
        1.2023055020958753,
    ],
    "full": 5.0,
}
PARTS = {
    "rates": (1.02, 1.019, 0.975, 1.006),
    "stages": (0.873, 0.37, 0.167, 0.022),
    "pairs": ((0, 1), (1, 2), (2, 3)),
    "full": 0.1,
}


def _run(case, horizon):
    kernel = PulseKernel(
        forms=[pulse.form_at_stage(stage) for stage in case["stages"]],
        rates=case["rates"],
        pairs=case["pairs"],
        full=case["full"],
        share=1.0,
        rise=pulse.REGISTERED_RISE,
    )
    return kernel.run(horizon)


@pytest.fixture(scope="module")
def breaks():
    run = _run(BREAKS, 60.0)
    return run, language.occurrences_of(run, BREAKS["full"])


def _node(form=1.0):
    graph = nx.Graph()
    graph.add_node(0)
    set_attr(graph.nodes[0], ALIAS_EPI, form)
    return graph


def _apply(graph, code):
    """Ask the incremental grammar for ``code`` and record it when admitted."""
    decision = validate_candidate(graph, 0, code)
    if decision.allowed:
        on_applied_glyph(graph, 0, code)
    return decision


def test_the_word_of_a_run_is_the_one_that_the_engine_kept(apart):
    words = readers.words_of(apart.result)
    emitted = readers.emission_times(apart.result)
    for unit, word in words.items():
        node = apart.medium.graph.nodes[unit]
        kept = [str(getattr(code, "value", code)) for code in node["glyph_history"]]
        # The engine keeps the last operations of a node, and the reader the
        # whole word of the run.
        assert 4 <= len(kept) < len(word)
        assert list(word[-len(kept) :]) == kept
        assert WORD.fullmatch(" ".join(word))
        assert word.count("AL") == len(emitted[unit])
        assert word.count("VAL") == word.count("IL") >= 1
        assert word.count("SHA") >= 1
        # Every Expansion is followed by its Coherence: no debt is left.
        assert node[U2_DEBT_KEY] == 0
    with pytest.raises(TypeError, match="record of a run"):
        readers.words_of(None)


def test_the_grammar_admits_every_word_of_the_law():
    """Every word of up to seven blocks, through the incremental checks."""
    graph = _node()
    reached = {"words": 0, "tokens": 0}

    def extend(depth):
        if depth == 7:
            reached["words"] += 1
            return
        for block in BLOCKS:
            before = copy.deepcopy(dict(graph.nodes[0]))
            for code in block:
                decision = _apply(graph, code)
                assert decision.allowed, (code, decision.violations)
                reached["tokens"] += 1
            # No block leaves a debt behind it.
            assert graph.nodes[0][U2_DEBT_KEY] == 0
            extend(depth + 1)
            graph.nodes[0].clear()
            graph.nodes[0].update(before)

    extend(0)
    assert reached["words"] == 3**7


def test_without_its_coherence_the_third_expansion_of_a_unit_is_refused():
    graph = _node()
    # The debt of an Expansion does not expire: emissions and silences in
    # between do not pay it.
    for code in ("VAL", "AL", "SHA", "VAL", "AL"):
        assert _apply(graph, code).allowed
    refused = _apply(graph, "VAL")
    assert not refused.allowed
    assert [violation.rule for violation in refused.violations] == ["U2"]
    # One Coherence pays one Expansion.
    assert _apply(graph, "IL").allowed and _apply(graph, "VAL").allowed
    assert not _apply(graph, "VAL").allowed


def test_the_rule_of_initiation_reads_whether_a_form_is_zero():
    """A unit whose first operation is an Expansion: refused at a form of zero."""
    at_zero = _apply(_node(0.0), "VAL")
    assert not at_zero.allowed
    assert [violation.rule for violation in at_zero.violations] == ["U1a"]
    assert _apply(_node(0.0), "AL").allowed
    # The same unit in a chart moved by any amount is admitted.
    assert _apply(_node(1e-9), "VAL").allowed
    assert _apply(_node(-0.25), "VAL").allowed
    # After a first operation the rule reads nothing more.
    graph = _node(0.0)
    assert _apply(graph, "AL").allowed and _apply(graph, "VAL").allowed


# ---------------------------------------------------------------------------
# The named occurrences
# ---------------------------------------------------------------------------


def test_without_its_three_names_the_word_is_that_of_the_stages(apart, breaks):
    """On the record of the staged law and on that of the kernel."""
    full = apart.medium.numbers.full
    for result, limit in ((apart.result, full), (breaks[0], BREAKS["full"])):
        found = language.occurrences_of(result, limit)
        executed = {
            unit: tuple(one.code for one in listed if one.executed)
            for unit, listed in found.items()
        }
        assert executed == readers.words_of(result)
        assert language.named_words_of(result, limit) == {
            unit: tuple(one.code for one in listed) for unit, listed in found.items()
        }
        for listed in found.values():
            assert all(one.code == language.KINDS[one.kind] for one in listed)
            assert all(
                one.executed == (one.kind in language.EXECUTED) for one in listed
            )
    assert language.EXECUTED == {"emission", "rise", "settle", "fall"}
    assert set(language.KINDS.values()) == {
        "AL",
        "OZ",
        "IL",
        "ZHIR",
        "THOL",
        "VAL",
        "SHA",
    }


def test_the_blocks_of_a_unit_at_an_instant(breaks):
    """Proposition P5, first statement, with every kind of occurrence in the run."""
    run, found = breaks
    assert (run.refusals, run.breaks) == (3, 3) and len(run.record) == 76
    emitters = {one.number: set(one.emitters) for one in run.record}
    kinds = set()
    for unit, listed in found.items():
        blocks = {}
        for one in listed:
            blocks.setdefault(one.instant, []).append(one)
            kinds.add(one.kind)
        for number, block in blocks.items():
            text = " ".join(one.code for one in block)
            pattern = EMITTER if unit in emitters[number] else OTHER
            assert text and pattern.fullmatch(text), (unit, number, text)
            names = [one.kind for one in block]
            # An emission out of phase lowers a relation: its write follows.
            if "reception" in names:
                assert names[1] in ("lower", "both")
            # A unit rises with every emitter that it has a pair with, and
            # an emitter lowers with every unit that did not emit.
            if unit in emitters[number]:
                assert ("fall" in names) == (len(emitters[number]) < 5)
            else:
                assert names[-2:] == ["rise", "settle"]
    assert kinds == set(language.KINDS)
    # The three breaks: an early emission, then the return to the own period.
    words = language.named_words_of(run, BREAKS["full"])
    assert sum(" ".join(word).count("AL OZ ZHIR") for word in words.values()) == 3
    # From a time of forty the five emit as one and every emission is taken.
    late = [one for one in run.record if one.time > 40.0]
    assert {one.emitters for one in late} == {(0, 1, 2, 3, 4)}
    assert {outcome for one in late for outcome in one.outcomes} == {"take"}


@pytest.mark.parametrize(
    "rates, stages, pairs, horizon",
    [
        (
            (1.0, 0.7, 1.3, 0.85),
            (0.0, 0.35, 0.6, 0.8),
            ((0, 1), (1, 2), (2, 3), (0, 3), (0, 2), (1, 3)),
            5.0,
        ),
        pytest.param(
            (1.0, 0.6, 1.4),
            (0.0, 0.3, 0.55),
            ((0, 1), (1, 2), (0, 2)),
            6.0,
            marks=pytest.mark.slow,
        ),
    ],
)
def test_the_reading_is_that_of_the_live_grammar_of_the_staged_law(
    rates, stages, pairs, horizon
):
    """Where the option of words of the staged law runs, it decides the same.

    That option excludes the proportions and the exchange, and reads two
    units in phase on their stages alone, which is how the write of this run
    reads them. The stages of Coherence and Dissonance execute there on the
    graph, under its live grammar, and every decision is recorded.
    """
    full = 0.3
    forms = {unit: pulse.form_at_stage(stage) for unit, stage in enumerate(stages)}
    medium = pulse.prepare_medium(
        dict(enumerate(rates)), forms, pairs, pulse.PulseNumbers(full=full, share=1.0)
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = pulse.run_floor_resonance(
            medium.graph,
            medium=medium.pairs,
            full=full,
            share=1.0,
            floor=pulse.FLOOR,
            boost=pulse.BOOST,
            horizon=horizon,
            step=0.02,
            stage=True,
            gate=pulse.QUARTER_TURN,
            words=True,
        )
    reading = language.read_grammar(language.occurrences_of(result, full))
    mine = sorted(
        (one.instant, one.unit, one.code, one.kind, allowed, rules)
        for one, allowed, rules in reading.decisions
        if not one.executed
    )
    # The option names an early emission by the emission that it is.
    theirs = sorted(
        (
            decision.instant,
            decision.unit,
            decision.code,
            "early" if decision.kind == "emission" else decision.kind,
            decision.allowed,
            decision.rules,
        )
        for decision in result.decisions
    )
    assert mine == theirs and len(theirs) >= 50
    assert {row[3] for row in theirs} >= {"take", "reception", "lower", "raise"}
    assert {row[4] for row in theirs} == {True, False}
    assert dict(reading.words) == dict(zip(result.units, result.words))


# ---------------------------------------------------------------------------
# What the grammar asks of the named words
# ---------------------------------------------------------------------------


def _refusing(code, history, debt, cohered):
    """The rules that refuse ``code``: Proposition P5, third statement."""
    rules = []
    if code in ("OZ", "ZHIR") and not {"IL", "THOL"} & set(history[-6:]):
        rules.append("U4a")
    if code in ("ZHIR", "THOL") and (
        not {"OZ", "ZHIR", "VAL"} & set(history[-3:])
        or (code == "ZHIR" and not cohered)
    ):
        rules.append("U4b")
    if code in ("OZ", "ZHIR", "VAL") and debt == 2:
        rules.append("U2")
    return tuple(rules)


def _instant_blocks():
    """Every block that a unit can write at one instant."""
    emitter = [
        head + tail + fall
        for head in (("AL",), ("AL", "IL"), ("AL", "OZ"), ("AL", "OZ", "ZHIR"))
        for tail in ((), ("THOL",))
        for fall in ((), ("SHA",))
    ]
    other = [
        head + tail
        for head in ((), ("THOL",), ("OZ", "THOL"))
        for tail in ((), ("VAL", "IL"))
        if head + tail
    ]
    return emitter + other


def test_what_the_grammar_asks_of_the_named_words():
    """The engine's checks against three rules, on every word of three instants."""
    blocks = _instant_blocks()
    assert len(blocks) == 21
    graph = nx.Graph()
    graph.add_node(0, glyph_history=deque(maxlen=7))
    set_attr(graph.nodes[0], ALIAS_EPI, 1.0)
    reached = {"asked": 0, "refused": {}}

    def extend(depth, history, debt, cohered):
        if depth == 3:
            return
        for block in blocks:
            before = copy.deepcopy(dict(graph.nodes[0]))
            kept, owed, stable = list(history), debt, cohered
            for code in block:
                verdict = validate_candidate(graph, 0, code)
                rules = tuple(
                    violation.rule
                    for violation in verdict.violations
                    if violation.severity == "error"
                )
                assert rules == _refusing(code, kept, owed, stable), (kept, code)
                assert verdict.allowed == (not rules)
                reached["asked"] += 1
                for rule in rules:
                    key = (code, rule)
                    reached["refused"][key] = reached["refused"].get(key, 0) + 1
                if verdict.allowed:
                    on_applied_glyph(graph, 0, code)
                    kept.append(code)
                    if code in ("OZ", "ZHIR", "VAL"):
                        owed += 1
                    elif code in ("IL", "THOL"):
                        owed = max(0, owed - 1)
                    stable = stable or code == "IL"
                    assert graph.nodes[0][U2_DEBT_KEY] == owed <= 2
            extend(depth + 1, kept, owed, stable)
            graph.nodes[0].clear()
            graph.nodes[0].update(before)

    extend(0, [], 0, False)
    assert reached["asked"] > 20_000
    # No rule reads an Emission, a Silence or a Coherence, and each of the
    # three rules refuses some of the other four in these words.
    assert set(reached["refused"]) == {
        ("OZ", "U4a"),
        ("OZ", "U2"),
        ("ZHIR", "U4a"),
        ("ZHIR", "U4b"),
        ("ZHIR", "U2"),
        ("THOL", "U4b"),
        ("VAL", "U2"),
    }


def test_the_grammar_on_the_named_words_of_a_run(breaks):
    """Counts of one run, and the statements that they have to meet."""
    _run_record, found = breaks
    reading = language.read_grammar(found)
    for kind in ("emission", "take", "settle", "fall"):
        count = reading.count(kind)
        assert count.asked == count.admitted > 0 and count.refused == ()
    # With no debt before it a break is admitted, with its Dissonance.
    assert reading.count("early") == language.GrammarCount(3, 3, ())
    assert reading.count("break") == language.GrammarCount(3, 3, ())
    # A write is refused where no Dissonance, Mutation or Expansion lies
    # among the last three operations of its unit, and by no other rule.
    written = [reading.count(kind) for kind in ("raise", "lower", "both")]
    assert sum(count.asked for count in written) == 112
    assert sum(count.admitted for count in written) == 33
    assert {rule for count in written for rule, _number in count.refused} == {"U4b"}
    # Every decision is that of the three rules on the admitted history.
    state = {}
    for one, allowed, rules in reading.decisions:
        history, debt, cohered = state.get(one.unit, ([], 0, False))
        assert rules == _refusing(one.code, history, debt, cohered)
        assert allowed == (not rules)
        if allowed:
            history = history + [one.code]
            if one.code in ("OZ", "ZHIR", "VAL"):
                debt += 1
            elif one.code in ("IL", "THOL"):
                debt = max(0, debt - 1)
            cohered = cohered or one.code == "IL"
        state[one.unit] = (history, debt, cohered)
    assert dict(reading.words) == {
        unit: tuple(history) for unit, (history, _debt, _cohered) in state.items()
    }
    # Third statement. A reception whose Dissonance is admitted has its
    # write admitted, and a unit that takes its period is refused the write
    # of that instant unless a Dissonance or a Mutation stood before its
    # Emission.
    blocks = {}
    for one, allowed, _rules in reading.decisions:
        blocks.setdefault((one.unit, one.instant), []).append((one.kind, allowed))
    receptions = taken = 0
    last = {}
    for (unit, _instant), block in blocks.items():
        kinds = [kind for kind, _allowed in block]
        verdict = dict(block)
        if "reception" in kinds and verdict["reception"]:
            assert verdict[kinds[kinds.index("reception") + 1]]
            receptions += 1
        if "take" in kinds and {"raise", "lower", "both"} & set(kinds):
            written = next(k for k in kinds if k in ("raise", "lower", "both"))
            assert verdict[written] == (last.get(unit) in ("OZ", "ZHIR"))
            taken += 1
        for kind, allowed in block:
            if allowed:
                last[unit] = language.KINDS[kind]
    assert receptions == 12 and taken >= 20
    lean = language.read_grammar(found, decisions=False)
    assert lean.decisions == () and lean.counts == reading.counts
    assert lean.count("fall").asked == 46
    # A reading in two stretches is the reading of the whole.
    histories = {}
    halves = [
        language.read_grammar(
            {unit: listed[part] for unit, listed in found.items()},
            histories=histories,
        )
        for part in (slice(0, 40), slice(40, None))
    ]
    assert halves[0].decisions + halves[1].decisions != reading.decisions
    assert sorted(
        halves[0].decisions + halves[1].decisions,
        key=lambda row: (str(row[0].unit), row[0].instant),
    ) == sorted(reading.decisions, key=lambda row: (str(row[0].unit), row[0].instant))
    with pytest.raises(ValueError, match="kind must be one of"):
        reading.count("coupling")


def test_the_grammar_admits_the_whole_word_of_a_settled_medium(breaks):
    """Proposition P5, fourth statement: as one, and in parts."""
    run, found = breaks
    first = next(one.number for one in run.record if one.time > 40.0)
    late = {
        unit: tuple(one for one in listed if one.instant >= first)
        for unit, listed in found.items()
    }
    reading = language.read_grammar(late)
    # As one: every unit emits at every instant and takes its period.
    assert [kind for kind, _count in reading.counts] == ["emission", "take"]
    assert all(allowed for _one, allowed, _rules in reading.decisions)

    run = _run(PARTS, 400.0)
    parts = readers.parts_of(run, since=300.0)
    assert len(parts) == 2 and sorted(map(len, parts)) == [2, 2]
    first = next(one.number for one in run.record if one.time >= 300.0)
    late = {
        unit: tuple(one for one in listed if one.instant >= first)
        for unit, listed in language.occurrences_of(run, PARTS["full"]).items()
    }
    reading = language.read_grammar(late)
    # In parts: the exchange acts at every instant, and the write moves nothing.
    assert [kind for kind, _count in reading.counts] == [
        "emission",
        "take",
        "rise",
        "settle",
        "fall",
    ]
    assert all(allowed for _one, allowed, _rules in reading.decisions)
    for word in dict(reading.words).values():
        assert re.fullmatch(r"((AL IL( SHA)?|VAL IL) ?)+", " ".join(word) + " ")


def test_a_return_is_met_by_the_coherence_of_its_period_up_to_one_emission_again():
    """Proposition P5, statement 3(c), with its premise, on the checks of the engine."""

    def returned(*kinds):
        word = tuple(
            language.Occurrence(
                instant=number,
                unit=0,
                kind=kind,
                code=language.KINDS[kind],
                executed=kind in language.EXECUTED,
            )
            for number, kind in enumerate(kinds)
        )
        reading = language.read_grammar({0: word})
        return [
            (one.kind, allowed, rules) for one, allowed, rules in reading.decisions[-2:]
        ]

    take = ("emission", "take", "fall")
    again = ("emission", "fall")
    back = ("emission", "early", "break")
    admitted = [("early", True, ()), ("break", True, ())]
    assert returned(*take, *back) == admitted
    assert returned(*take, *again, *back) == admitted
    # Two emissions more at the time of the period: six operations with no
    # Coherence stand before the Dissonance of the return.
    assert returned(*take, *again, *again, *back) == [
        ("early", False, ("U4a",)),
        ("break", False, ("U4a", "U4b")),
    ]
    # With no fall of the exchange between them the Dissonance still has it
    # among its last six, and the Mutation that follows it has not.
    alone = ("emission", "take") + ("emission",) * 4
    assert returned(*alone, *back) == [
        ("early", True, ()),
        ("break", False, ("U4a",)),
    ]
    # A word that begins after the period was taken holds no Coherence of it.
    assert returned(*back) == [
        ("early", False, ("U4a",)),
        ("break", False, ("U4a", "U4b")),
    ]


def test_a_unit_that_emits_three_times_at_one_time_is_refused_its_return():
    """The premise of statement 3(c) on a run: both of its sides."""
    kernel = PulseKernel(
        forms=OFTEN["forms"],
        rates=OFTEN["rates"],
        pairs=OFTEN["pairs"],
        full=OFTEN["full"],
        share=1.0,
        rise=pulse.REGISTERED_RISE,
    )
    run = kernel.run(12.0, max_instants=14)
    # Unit 5 takes its period at a time at which it then emits twice more,
    # returns from it, takes another at one emission and returns again.
    assert [
        (one.number, one.outcomes[one.emitters.index(5)])
        for one in run.record
        if 5 in one.emitters
    ] == [
        (1, FIRST),
        (2, KEEP),
        (6, TAKE),
        (7, AGAIN),
        (8, AGAIN),
        (10, BREAK),
        (12, TAKE),
        (13, BREAK),
    ]
    assert run.record[6].time == run.record[7].time == run.record[8].time
    reading = language.read_grammar(language.occurrences_of(run, OFTEN["full"]))
    returns = [
        (one.instant, one.kind, allowed, rules)
        for one, allowed, rules in reading.decisions
        if one.unit == 5 and one.kind in ("early", "break")
    ]
    assert returns == [
        (2, "early", True, ()),
        (10, "early", True, ()),
        (10, "break", False, ("U4a",)),
        (13, "early", True, ()),
        (13, "break", True, ()),
    ]


def test_the_reader_admits_its_arguments(apart):
    with pytest.raises(TypeError, match="record of a run"):
        language.occurrences_of(None, 0.1)
    with pytest.raises(ValueError, match="positive"):
        language.occurrences_of(apart.result, 0.0)
    with pytest.raises(ValueError, match="one value for every pair"):
        language.occurrences_of(apart.result, {(0, 1): 0.1})
    pairs = {pair: 0.1 for pair in apart.medium.pairs}
    assert language.occurrences_of(apart.result, pairs) == language.occurrences_of(
        apart.result, 0.1
    )
    with pytest.raises(TypeError, match="those of occurrences_of"):
        language.read_grammar({0: ("AL",)})
