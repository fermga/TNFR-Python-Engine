"""Named words have one registry, and a word says what it needs to run.

``list_sequences``, the study runner, the fluent SDK and the recipe metadata
read the same table. A word that contains Mutation declares the evidence that
a freshly built network cannot have; the declaration is derived from the word
and is checked here against the study runner itself.
"""

from __future__ import annotations

import warnings

import pytest

from tnfr.errors import TNFRValueError
from tnfr.operators.canonical_patterns import CANONICAL_SEQUENCES
from tnfr.operators.grammar_patterns import validate_sequence
from tnfr.operators.grammar_types import FUNCTION_TO_GLYPH
from tnfr.operators.named_words import (
    MUTATION_EVIDENCE,
    NAMED_WORDS,
    live_prerequisites,
)
from tnfr.operators.operator_contracts import iter_contracts
from tnfr.sdk import StudySpec, list_sequences, run_study
from tnfr.sdk.fluent import NAMED_SEQUENCES

WORDS = sorted(NAMED_WORDS)


def test_every_reader_uses_the_one_registry():
    assert NAMED_SEQUENCES is NAMED_WORDS
    catalog = {entry["name"]: entry for entry in list_sequences()}
    assert list(catalog) == WORDS
    for name, entry in catalog.items():
        assert entry["operators"] == NAMED_WORDS[name]
        assert entry == list_sequences(name)


def test_recipes_add_metadata_to_registered_words_and_hold_no_word_of_their_own():
    assert set(CANONICAL_SEQUENCES) < set(NAMED_WORDS)
    for name, recipe in CANONICAL_SEQUENCES.items():
        assert recipe.name == name
        assert recipe.glyphs == [FUNCTION_TO_GLYPH[t] for t in NAMED_WORDS[name]]


def test_the_registry_reaches_all_thirteen_operators():
    used = {token for word in NAMED_WORDS.values() for token in word}
    assert used == {contract.name for contract in iter_contracts()}
    assert len(used) == 13


@pytest.mark.parametrize("name", WORDS)
def test_every_named_word_passes_complete_word_grammar(name):
    result = validate_sequence(NAMED_WORDS[name])
    assert result.passed, result.message


def test_the_live_prerequisite_is_derived_from_the_word():
    assert live_prerequisites(["emission", "coherence", "silence"]) == ()
    assert live_prerequisites(("emission", "mutation")) == (MUTATION_EVIDENCE,)
    declared = {
        entry["name"] for entry in list_sequences() if entry["live_prerequisites"]
    }
    assert declared == {n for n, word in NAMED_WORDS.items() if "mutation" in word}
    assert declared  # the registry does hold words that need evidence
    for entry in list_sequences():
        assert entry["live_prerequisites"] == list(
            live_prerequisites(entry["operators"])
        )


@pytest.mark.parametrize("name", WORDS)
def test_a_fresh_study_runs_exactly_the_words_that_declare_no_prerequisite(name):
    spec = StudySpec(nodes=6, topology="ring", seed=1, sequence=name, cycles=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if list_sequences(name)["live_prerequisites"]:
            # Refused before any operator runs: no word is left half applied.
            with pytest.raises(TNFRValueError, match="Mutation"):
                run_study(spec)
        else:
            result = run_study(spec)
            assert result.to_dict()["execution"]["sequence"]["operators"] == (
                NAMED_WORDS[name]
            )
