"""The installed cookbook consumes the public SDK word registry."""

import sys

import pytest

from tnfr.operators.grammar import validate_sequence_with_health
from tnfr.recipes import TNFRCookbook
from tnfr.sdk import list_sequences
from tnfr.sdk.fluent import NAMED_SEQUENCES


def test_cookbook_uses_registered_words_without_importing_external_examples(
    monkeypatch,
):
    # This sentinel detects a silent return to application modules via sys.path.
    monkeypatch.setitem(sys.modules, "examples.domain_applications", None)
    monkeypatch.setitem(
        NAMED_SEQUENCES, "custom_word", ["emission", "coherence", "silence"]
    )
    original_path = sys.path.copy()
    book = TNFRCookbook()
    assert sys.path == original_path
    assert book.get_all_domains() == ["structural"]
    for entry in list_sequences():
        recipe = book.get_recipe("structural", entry["name"])
        assert recipe.sequence == entry["operators"]
        assert (
            recipe.health_metrics
            == validate_sequence_with_health(recipe.sequence).health_metrics
        )

    assert book.search_recipes("custom_word")[0] is book.get_recipe(
        "structural", "custom_word"
    )
    assert book.list_recipes(max_length=0) == []
    assert book.recommend_recipe(
        "custom word", {"max_length": 3, "min_health": 0}
    ) is book.get_recipe("structural", "custom_word")
    assert book.get_domain_summary("structural")["recipe_count"] == len(
        list_sequences()
    )
    book.get_recipe("structural", "custom_word").sequence.clear()
    assert list_sequences("custom_word")["operators"] == [
        "emission",
        "coherence",
        "silence",
    ]
    with pytest.raises(KeyError, match="Available: structural"):
        book.get_recipe("therapeutic", "crisis_intervention")


def test_cookbook_only_offers_words_with_grammar_scores(monkeypatch):
    monkeypatch.setitem(NAMED_SEQUENCES, "unfinished_word", ["emission", "dissonance"])
    assert list_sequences("unfinished_word")["operators"] == ["emission", "dissonance"]
    book = TNFRCookbook()
    with pytest.raises(KeyError, match="Use case 'unfinished_word' not found"):
        book.get_recipe("structural", "unfinished_word")
    assert (
        book.get_domain_summary("structural")["recipe_count"]
        == len(list_sequences()) - 1
    )
