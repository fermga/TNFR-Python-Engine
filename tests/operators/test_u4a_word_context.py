"""U4a is one rule for a word and for its execution step by step.

A bifurcation trigger needs a handler among the operations the node retains
before it, or later in the same validated word. The word validator used to
accept a handler anywhere, so it admitted words whose trigger the incremental
check then refused half way. These controls compare the two validators.
"""

from __future__ import annotations

import random

import networkx as nx
import pytest

from tnfr.config.operator_names import BIFURCATION_WINDOW, HANDLER_CONTEXT_WINDOW
from tnfr.errors import TNFRValueError
from tnfr.glyph_history import push_glyph
from tnfr.operators import grammar_dynamics
from tnfr.operators.grammar import validate_sequence
from tnfr.operators.grammar_canon import GRAMMAR_BASES
from tnfr.operators.grammar_core import GrammarValidator
from tnfr.operators.grammar_execution import ValidatedSequence
from tnfr.operators.grammar_types import BIFURCATION_HANDLERS, GLYPH_TO_FUNCTION
from tnfr.operators.registry import OPERATORS, _ensure_loaded

NAMES = sorted(GLYPH_TO_FUNCTION.values())
CODE = {name: glyph.value for glyph, name in GLYPH_TO_FUNCTION.items()}
# Operators that neither trigger nor handle a bifurcation.
FILLER = (
    "reception",
    "resonance",
    "coupling",
    "resonance",
    "coupling",
    "resonance",
    "reception",
)


@pytest.fixture(scope="module")
def instances():
    """One instance of each registered operator; the validators read names."""
    _ensure_loaded()
    return {name: OPERATORS[name]() for name in NAMES}


def _word(gap: int) -> list[str]:
    """Coherence, ``gap`` fillers, Dissonance and a closure."""
    return ["emission", "coherence", *FILLER[:gap], "dissonance", "silence"]


def _by_word(instances, word: list[str]) -> tuple[bool, str]:
    return GrammarValidator.validate_bifurcation_triggers(
        [instances[name] for name in word]
    )


def _stepwise_u4a(word: list[str]) -> bool:
    """Fold the incremental U4a check over a word from an empty history."""
    codes = [CODE[name] for name in word]
    for index, code in enumerate(codes):
        history = codes[max(0, index - HANDLER_CONTEXT_WINDOW) : index]
        later = any(name in BIFURCATION_HANDLERS for name in word[index + 1 :])
        violation = grammar_dynamics._check_u4a(code, history, future_handler=later)
        if violation is not None:
            return False
    return True


def test_the_context_is_declared_once_and_is_not_the_calibrated_window():
    assert grammar_dynamics._DEFAULT_WINDOW == HANDLER_CONTEXT_WINDOW == 6
    assert HANDLER_CONTEXT_WINDOW != BIFURCATION_WINDOW
    (policy,) = (
        basis for basis in GRAMMAR_BASES["U4a"] if basis.kind.value == "policy"
    )
    choices = dict(policy.configured_choices)
    assert choices["handler_context_window"] == "HANDLER_CONTEXT_WINDOW"


@pytest.mark.parametrize("gap", range(8))
def test_a_handler_counts_only_inside_the_context(instances, gap):
    word = _word(gap)
    distance = gap + 1
    admitted, message = _by_word(instances, word)

    assert admitted is (distance <= HANDLER_CONTEXT_WINDOW)
    assert admitted is _stepwise_u4a(word)
    assert validate_sequence(word).passed is admitted
    if not admitted:
        assert f"dissonance at position {gap + 2}" in message
        assert f"previous {HANDLER_CONTEXT_WINDOW} operations" in message


@pytest.mark.parametrize(
    "word",
    (
        ["emission", "dissonance", "coherence", "silence"],
        ["emission", "dissonance", *FILLER, "self_organization", "silence"],
        ["emission", "coherence", "dissonance", *FILLER, "mutation", "coherence"],
    ),
)
def test_a_later_handler_of_the_word_covers_the_trigger(instances, word):
    assert _by_word(instances, word)[0] is True
    assert _stepwise_u4a(word) is True


@pytest.mark.parametrize(
    "word",
    (
        ["emission", "dissonance", "silence"],
        ["emission", "coherence", *FILLER, "mutation", "silence"],
        ["emission", "coherence", "dissonance", *FILLER, "dissonance", "silence"],
    ),
)
def test_a_trigger_without_handler_in_its_context_is_refused(instances, word):
    admitted, message = _by_word(instances, word)

    assert admitted is False and "U4a violated" in message
    assert _stepwise_u4a(word) is False


def test_the_word_rule_is_the_fold_of_the_incremental_rule(instances):
    rng = random.Random(20261202)
    verdicts = {True: 0, False: 0}
    disagreements = []
    for _ in range(4000):
        word = [rng.choice(NAMES) for _ in range(rng.randint(1, 16))]
        if not {"dissonance", "mutation"} & set(word):
            continue
        by_word = _by_word(instances, word)[0]
        verdicts[by_word] += 1
        if by_word is not _stepwise_u4a(word):
            disagreements.append(word)

    assert disagreements == []
    # Both verdicts occur, so the comparison is not vacuous.
    assert verdicts[True] > 200 and verdicts[False] > 200


def test_a_word_refused_by_u4a_cannot_become_an_executable_word(instances):
    refused = [instances[name] for name in _word(6)]

    with pytest.raises(TNFRValueError, match="U4a violated"):
        ValidatedSequence(refused, context={"initial_epi_nonzero": True})


def test_an_admitted_word_is_not_stopped_by_u4a_at_any_step(instances):
    word = _word(HANDLER_CONTEXT_WINDOW - 1)
    validated = ValidatedSequence(
        [instances[name] for name in word], context={"initial_epi_nonzero": True}
    )
    graph = nx.Graph()
    graph.add_node(0, EPI=0.5, nu_f=1.0, theta=0.0, DeltaNFR=0.0)
    graph.add_node(1, EPI=0.4, nu_f=1.0, theta=0.1, DeltaNFR=0.0)
    graph.add_edge(0, 1)

    for index, name in enumerate(word):
        result = grammar_dynamics.validate_candidate(
            graph, 0, CODE[name], sequence_context=validated.step(index)
        )
        assert not [v for v in result.violations if v.rule == "U4a"], (index, name)
        push_glyph(graph.nodes[0], CODE[name], 50)
