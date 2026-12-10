"""The language of the pulse law: the words that its stages write.

In the set as it stands a unit executes Emission when it emits, Expansion
and then Coherence when the exchange raises it, and Silence when the
exchange lowers it. Its word is a sequence of the blocks ``AL``, ``AL SHA``
and ``VAL IL``. The registered grammar is read on that language here, with
its own incremental checks: it admits every such word, it would refuse the
third Expansion of a unit without the Coherence that follows each one, and
its rule of initiation reads whether a form is zero, which no chart of the
law tells apart.
"""

import copy
import re

import networkx as nx
import pytest

from tnfr.alias import set_attr
from tnfr.constants.aliases import ALIAS_EPI
from tnfr.operators.grammar import on_applied_glyph, validate_candidate
from tnfr.operators.grammar_debt import U2_DEBT_KEY
from tnfr.pulse import readers

BLOCKS = (("AL",), ("AL", "SHA"), ("VAL", "IL"))
WORD = re.compile(r"(AL( SHA)?|VAL IL)( (AL( SHA)?|VAL IL))*")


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
