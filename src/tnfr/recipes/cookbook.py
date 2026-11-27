"""Search structural operator words published by the TNFR SDK."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..operators.grammar import validate_sequence_with_health
from ..operators.health_analyzer import SequenceHealthMetrics

__all__ = ["CookbookRecipe", "RecipeVariation", "TNFRCookbook"]

_DOMAIN = "structural"


@dataclass
class RecipeVariation:
    """Named variation of an operator word with a stated score change."""

    name: str
    description: str
    sequence: list[str]
    health_impact: float
    context: str


@dataclass
class CookbookRecipe:
    """Operator word, its grammar diagnostics and optional descriptive metadata."""

    name: str
    domain: str
    sequence: list[str]
    health_metrics: SequenceHealthMetrics
    use_cases: list[str]
    when_to_use: str
    structural_flow: list[str]
    key_insights: list[str]
    variations: list[RecipeVariation]
    pattern_type: str


class TNFRCookbook:
    """A searchable snapshot of registered words with available grammar scores.

    Constructing a cookbook validates and scores each word. Execution on a
    particular graph depends on live operator admission and history.

    Examples
    --------
    >>> book = TNFRCookbook()
    >>> book.get_all_domains()
    ['structural']
    >>> book.get_recipe("structural", "basic_activation").sequence[:2]
    ['emission', 'reception']
    """

    def __init__(self) -> None:
        from ..sdk.study import list_sequences

        self._recipes: dict[str, CookbookRecipe] = {}
        for entry in list_sequences():
            sequence = entry["operators"]
            result = validate_sequence_with_health(sequence)
            if result.passed and result.health_metrics is not None:
                name = entry["name"]
                self._recipes[name] = CookbookRecipe(
                    name=name.replace("_", " ").title(),
                    domain=_DOMAIN,
                    sequence=sequence,
                    health_metrics=result.health_metrics,
                    use_cases=[],
                    when_to_use=entry["scope"],
                    structural_flow=[],
                    key_insights=[],
                    variations=[],
                    pattern_type=result.health_metrics.dominant_pattern,
                )

    def _check_domain(self, domain: str) -> None:
        if domain != _DOMAIN:
            raise KeyError(f"Domain {domain!r} not found. Available: {_DOMAIN}")

    def get_recipe(self, domain: str, use_case: str) -> CookbookRecipe:
        """Look up a registered word by its SDK name in the structural domain."""
        self._check_domain(domain)
        try:
            return self._recipes[use_case]
        except KeyError:
            raise KeyError(
                f"Use case {use_case!r} not found in {domain!r}. "
                f"Available: {list(self._recipes)}"
            ) from None

    def list_recipes(
        self,
        domain: str | None = None,
        min_health: float = 0.0,
        max_length: int | None = None,
        pattern_type: str | None = None,
    ) -> list[CookbookRecipe]:
        """Return matching words in descending order of structural score."""
        if domain is not None and domain != _DOMAIN:
            return []
        matches = [
            recipe
            for recipe in self._recipes.values()
            if recipe.health_metrics.overall_health >= min_health
            and (max_length is None or len(recipe.sequence) <= max_length)
            and (pattern_type is None or recipe.pattern_type == pattern_type)
        ]
        return sorted(
            matches, key=lambda r: r.health_metrics.overall_health, reverse=True
        )

    def search_recipes(self, query: str) -> list[CookbookRecipe]:
        """Search names, operators, use cases and context in order of relevance."""
        query = query.replace("_", " ").lower()
        matches = []
        for recipe in self._recipes.values():
            if query in recipe.name.lower():
                relevance = 3
            elif any(
                query in term.replace("_", " ").lower()
                for term in (*recipe.sequence, *recipe.use_cases)
            ):
                relevance = 2
            elif query in recipe.when_to_use.lower():
                relevance = 1
            else:
                continue
            matches.append((relevance, recipe.health_metrics.overall_health, recipe))
        matches.sort(key=lambda item: item[:2], reverse=True)
        return [recipe for _, _, recipe in matches]

    def recommend_recipe(
        self,
        context: str,
        constraints: dict[str, Any] | None = None,
    ) -> CookbookRecipe | None:
        """Rank candidate words by matching vocabulary and structural score.

        Constraints support domain, min_health, max_length and prefer_pattern.
        """
        constraints = constraints or {}
        candidates = self.list_recipes(
            domain=constraints.get("domain"),
            min_health=constraints.get("min_health", 0.75),
            max_length=constraints.get("max_length"),
            pattern_type=constraints.get("prefer_pattern"),
        )
        keywords = set(context.lower().replace("_", " ").split())

        def score(recipe: CookbookRecipe) -> float:
            name_matches = len(keywords.intersection(recipe.name.lower().split()))
            operator_matches = len(keywords.intersection(recipe.sequence))
            use_matches = sum(
                len(keywords.intersection(use_case.lower().split()))
                for use_case in recipe.use_cases
            )
            context_matches = len(
                keywords.intersection(recipe.when_to_use.lower().split())
            )
            return (
                5 * name_matches
                + 3 * (operator_matches + use_matches)
                + 2 * context_matches
                + 10 * recipe.health_metrics.overall_health
            )

        return max(candidates, key=score, default=None)

    def get_all_domains(self) -> list[str]:
        """List the domains available in this cookbook."""
        return [_DOMAIN]

    def get_domain_summary(self, domain: str) -> dict[str, Any]:
        """Summarize registered recipes and their structural scores."""
        self._check_domain(domain)
        recipes = self._recipes.values()
        healths = [recipe.health_metrics.overall_health for recipe in recipes]
        return {
            "domain": domain,
            "recipe_count": len(healths),
            "average_health": sum(healths) / len(healths) if healths else 0.0,
            "health_range": (min(healths, default=0.0), max(healths, default=0.0)),
            "patterns": sorted({recipe.pattern_type for recipe in recipes}),
            "recipes": [recipe.name for recipe in recipes],
        }
