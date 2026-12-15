"""U1 and U4b are one rule for a word and for its execution step by step.

The engine states U4b in the word validator and in the incremental step
check, and U1 in the word validator and in the cached static preflight. These
controls fold one statement against the other, as the U4a control does, so a
change to either implementation that breaks the common rule is caught.
"""

from __future__ import annotations

import random

import pytest

from tnfr.config.operator_names import BIFURCATION_WINDOW
from tnfr.operators import grammar_dynamics
from tnfr.operators.grammar_core import GrammarValidator
from tnfr.operators.grammar_memoization import (
    _validate_sequence_static,
    create_sequence_signature,
)
from tnfr.operators.grammar_types import (
    CLOSURES,
    DESTABILIZERS,
    GENERATORS,
    GLYPH_TO_FUNCTION,
    TRANSFORMERS,
)
from tnfr.operators.registry import OPERATORS, _ensure_loaded

NAMES = sorted(GLYPH_TO_FUNCTION.values())
CODE = {name: glyph.value for glyph, name in GLYPH_TO_FUNCTION.items()}
# Operators that are neither destabilizers nor transformers nor Coherence.
FILLER = ("reception", "resonance", "coupling", "reception", "resonance")


@pytest.fixture(scope="module")
def instances():
    """One instance of each registered operator; the validators read names."""
    _ensure_loaded()
    return {name: OPERATORS[name]() for name in NAMES}


def _by_word(instances, word: list[str]) -> bool:
    return GrammarValidator.validate_transformer_context(
        [instances[name] for name in word]
    )[0]


def _stepwise_u4b(word: list[str]) -> bool:
    """Fold the incremental U4b check over a word from an empty history."""
    codes = [CODE[name] for name in word]
    return all(
        grammar_dynamics._check_u4b(code, codes[:index]) is None
        for index, code in enumerate(codes)
    )


def test_fillers_carry_no_u4b_role():
    assert not set(FILLER) & (DESTABILIZERS | TRANSFORMERS | {"coherence"})


@pytest.mark.parametrize("transformer", sorted(TRANSFORMERS))
@pytest.mark.parametrize("gap", range(BIFURCATION_WINDOW + 2))
def test_a_destabilizer_counts_only_inside_the_window(instances, transformer, gap):
    word = ["emission", "coherence", "dissonance", *FILLER[:gap], transformer]
    admitted = _by_word(instances, word)

    # The destabilizer sits gap + 1 positions before the transformer.
    assert admitted is (gap + 1 <= BIFURCATION_WINDOW)
    assert admitted is _stepwise_u4b(word)


def test_mutation_needs_a_prior_coherence_and_self_organization_does_not(instances):
    without_base = ["emission", "dissonance"]
    assert _by_word(instances, [*without_base, "mutation"]) is False
    assert _stepwise_u4b([*without_base, "mutation"]) is False
    assert _by_word(instances, [*without_base, "self_organization"]) is True
    assert _stepwise_u4b([*without_base, "self_organization"]) is True
    # A Coherence after the transformer is not a prior base.
    late = ["emission", "dissonance", "mutation", "coherence"]
    assert _by_word(instances, late) is False
    assert _stepwise_u4b(late) is False
    # The base does not expire: only the destabilizer has a window.
    early = ["coherence", *FILLER, "dissonance", "mutation"]
    assert _by_word(instances, early) is True
    assert _stepwise_u4b(early) is True


def test_the_u4b_word_rule_is_the_fold_of_the_incremental_rule(instances):
    rng = random.Random(20261202)
    verdicts = {True: 0, False: 0}
    disagreements = []
    for _ in range(4000):
        word = [rng.choice(NAMES) for _ in range(rng.randint(1, 14))]
        if not TRANSFORMERS & set(word):
            continue
        by_word = _by_word(instances, word)
        verdicts[by_word] += 1
        if by_word is not _stepwise_u4b(word):
            disagreements.append(word)

    assert disagreements == []
    # Both verdicts occur, so the comparison is not vacuous.
    assert verdicts[True] > 200 and verdicts[False] > 200


def test_the_cached_preflight_states_the_u1_rules_of_the_validator(instances):
    rng = random.Random(20261203)
    verdicts = {"initiation": {True: 0, False: 0}, "closure": {True: 0, False: 0}}
    disagreements = []
    for _ in range(3000):
        word = [rng.choice(NAMES) for _ in range(rng.randint(1, 12))]
        operators = [instances[name] for name in word]
        for initial in (0.0, 0.25, -0.5):
            static = _validate_sequence_static(
                create_sequence_signature(operators, initial)
            )
            initiation = GrammarValidator.validate_initiation(operators, initial)[0]
            verdicts["initiation"][initiation] += 1
            # U1a binds only at the zero scalar coordinate.
            assert initiation is (initial != 0.0 or word[0] in GENERATORS)
            if initiation is not static.u1a_compliant:
                disagreements.append(("U1a", initial, word))
            closure = GrammarValidator.validate_closure(operators)[0]
            verdicts["closure"][closure] += 1
            assert closure is (word[-1] in CLOSURES)
            if closure is not static.u1b_compliant:
                disagreements.append(("U1b", initial, word))

    assert disagreements == []
    for rule in verdicts.values():
        assert rule[True] > 200 and rule[False] > 200
