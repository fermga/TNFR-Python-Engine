"""Tests for heuristic pattern-prior naming and compatibility."""

from __future__ import annotations

import pytest

import tnfr.operators.patterns as patterns_module
from tnfr.operators.grammar import StructuralPattern, validate_sequence_with_health
from tnfr.operators.pattern_detection import analyze_sequence
from tnfr.operators.patterns import AdvancedPatternDetector


@pytest.mark.parametrize(
    "tokens,valid",
    [
        (["emission", "coherence", "silence"], True),
        (["AL", "IL", "SHA"], False),
        (["emission", "dissonance"], False),
        ([], False),
    ],
)
def test_word_health_supports_one_pass_iterators(tokens, valid):
    reference = validate_sequence_with_health(tokens)
    once = validate_sequence_with_health(iter(tokens))
    assert once.passed is reference.passed is valid
    assert once.tokens == reference.tokens == tuple(tokens)
    assert once.canonical_tokens == reference.canonical_tokens
    assert once.message == reference.message
    assert once.health_metrics == reference.health_metrics
    assert (once.health_metrics is not None) is valid


def _therapeutic_sequence() -> list[str]:
    return [
        "reception",
        "emission",
        "dissonance",
        "self_organization",
        "coherence",
        "silence",
    ]


def test_pattern_weights_are_labeled_as_scoring_priors() -> None:
    detector = AdvancedPatternDetector()

    analysis = detector.analyze_sequence_composition(_therapeutic_sequence())

    canonical = analysis["pattern_scoring_weights"]
    compatibility = analysis["coherence_weights"]
    assert canonical == compatibility
    assert canonical is compatibility
    assert analysis["weight_semantics"] == ("heuristic_pattern_prior_not_canonical_C_t")
    assert canonical["therapeutic"] > 1.0
    assert analysis["weighted_scores"]["therapeutic"] > 1.0


def test_public_analysis_preserves_the_scoped_compatibility_key() -> None:
    analysis = analyze_sequence(_therapeutic_sequence())

    assert analysis["pattern_scoring_weights"] is analysis["coherence_weights"]
    assert analysis["weight_semantics"] == ("heuristic_pattern_prior_not_canonical_C_t")


def test_historical_private_weight_method_delegates_to_canonical_name() -> None:
    detector = AdvancedPatternDetector()

    assert detector._coherence_weights() == detector._pattern_scoring_weights()


@pytest.mark.parametrize(
    "invalid_weight", [True, -0.1, float("nan"), float("inf"), 10**400]
)
def test_pattern_weight_validation_rejects_invalid_priors(
    monkeypatch: pytest.MonkeyPatch,
    invalid_weight,
) -> None:
    monkeypatch.setitem(
        patterns_module._PATTERN_SCORING_WEIGHTS,
        StructuralPattern.THERAPEUTIC,
        invalid_weight,
    )

    with pytest.raises(ValueError, match="pattern-scoring weight"):
        AdvancedPatternDetector().analyze_sequence_composition(_therapeutic_sequence())
