"""The words of a run of the pulse law, and the registered grammar on them.

The set as it stands executes four registered stages: Emission (AL) when a
unit emits, Expansion (VAL) and then Coherence (IL) when the exchange
raises it, and Silence (SHA) when the exchange lowers it. Three of its rules
carry the function of an operator that does not execute: the gate of a
period that of Mutation (ZHIR), the write of relations that of
Self-organization (THOL), and the condition that an emission does not fit
in phase that of Dissonance (OZ). This module names those occurrences on
the record of a run, which the staged law and the exact kernel share, and
reads the registered grammar on the words that result. It executes nothing
and changes nothing: in the canon the grammar is the language of the law,
and no gate on it.

The named occurrences of a unit at an instant, in their order:

* its Emission, ``AL``;
* ``OZ`` when that emission comes before the gate of its own cycle, so
  that it does not take the time since its last emission as its period;
* ``IL`` when it takes that period, or ``ZHIR`` when, coming early, it
  returns to the period that it has alone from one that it had taken;
* ``OZ`` when it did not emit and an emission reaches it out of phase: the
  write read a weight of zero on every relation that it held with an
  emitter of the instant, and moved one of them;
* ``THOL`` when the write of the instant moved a relation of it;
* ``VAL`` and then ``IL`` when the exchange of the instant raises it, or
  ``SHA`` when the exchange lowers it.

*Out of phase* is read as the write reads it: on the stages of the two
units and on their periods, in their whole proportion. The set holds no
other reading of two units in phase, so a name that read the stages alone
would name a condition that no rule of the set reads. A relation counts as
moved from ``1e-9`` of its full conductance. At a share of a step below
one a relation that the write lowers never reaches zero, and one that has
fallen under that bound is no longer a relation that an emission reaches.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Final, Mapping

import networkx as nx

from tnfr.alias import set_attr
from tnfr.config.defaults_core import CORE_DEFAULTS
from tnfr.constants.aliases import ALIAS_EPI
from tnfr.operators.grammar import on_applied_glyph, validate_candidate
from tnfr.pulse.emission import _real
from tnfr.pulse.record import BREAK, KEEP, TAKE, PulseRun
from tnfr.pulse.resonance import FloorResonanceResult

__all__ = [
    "EXECUTED",
    "KINDS",
    "GrammarCount",
    "GrammarReading",
    "Occurrence",
    "named_words_of",
    "occurrences_of",
    "read_grammar",
]

#: What occurred, for each kind of occurrence, as the code of its operator.
KINDS: Final[dict[str, str]] = {
    "emission": "AL",
    "early": "OZ",
    "take": "IL",
    "break": "ZHIR",
    "reception": "OZ",
    "raise": "THOL",
    "lower": "THOL",
    "both": "THOL",
    "rise": "VAL",
    "settle": "IL",
    "fall": "SHA",
}
#: The kinds whose operator the staged law executes as a registered stage.
EXECUTED: Final[frozenset[str]] = frozenset({"emission", "rise", "settle", "fall"})
# Share of its full conductance from which a relation counts as moved.
_MOVED = 1e-9


@dataclass(frozen=True, slots=True)
class Occurrence:
    """One occurrence of the law on one unit, named as an operator.

    ``kind`` is one of :data:`KINDS` and ``code`` the glyph code of its
    operator. ``executed`` says whether the staged law executes the
    registered stage of that operator at the occurrence.
    """

    instant: int
    unit: Any
    kind: str
    code: str
    executed: bool


@dataclass(frozen=True, slots=True)
class GrammarCount:
    """What the grammar said of the occurrences of one kind.

    ``refused`` gives, for every rule that refused one, the number that it
    refused. An occurrence that two rules refuse is counted under both.
    """

    asked: int
    admitted: int
    refused: tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class GrammarReading:
    """The registered grammar read on the words of a run.

    ``counts`` gives a :class:`GrammarCount` for every kind that occurred.
    ``decisions`` lists every occurrence with what the grammar decided and
    the rules that refused it, unless the reading was asked without them.
    ``words`` gives for every unit the codes that the grammar admitted, in
    order: the history on which it read each next occurrence.
    """

    counts: tuple[tuple[str, GrammarCount], ...]
    decisions: tuple[tuple[Occurrence, bool, tuple[str, ...]], ...]
    words: tuple[tuple[Any, tuple[str, ...]], ...]

    def count(self, kind: str) -> GrammarCount:
        """The count of ``kind``, empty when it did not occur."""
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {', '.join(KINDS)}")
        return dict(self.counts).get(kind, GrammarCount(0, 0, ()))


def _full_of(full: float | Mapping[tuple[Any, Any], float]) -> Any:
    if not isinstance(full, Mapping):
        value = _real(full, "full conductance", positive=True)
        return lambda _left, _right: value
    admitted = {
        frozenset(pair): _real(value, "full conductance", positive=True)
        for pair, value in full.items()
    }

    def read(left: Any, right: Any) -> float:
        key = frozenset((left, right))
        if key not in admitted:
            raise ValueError("full needs one value for every pair of the medium")
        return admitted[key]

    return read


def occurrences_of(
    result: FloorResonanceResult | PulseRun,
    full: float | Mapping[tuple[Any, Any], float],
) -> dict[Any, tuple[Occurrence, ...]]:
    """The named occurrences of every unit over a run, in order.

    ``result`` is the record of a run of the set as it stands, from the
    staged law or from the exact kernel. ``full`` is the full conductance
    of the pairs of the medium, one number or one for each pair: a relation
    counts as moved from ``1e-9`` of it. A unit has one Self-organization
    at an instant, whatever the number of its relations that moved.
    """
    if not isinstance(result, (FloorResonanceResult, PulseRun)):
        raise TypeError("result must be the record of a run of the law")
    limit = _full_of(full)
    found: dict[Any, list[Occurrence]] = {unit: [] for unit in result.units}

    def note(instant: int, unit: Any, kind: str) -> None:
        found[unit].append(
            Occurrence(instant, unit, kind, KINDS[kind], kind in EXECUTED)
        )

    for one in result.record:
        number = one.number
        emitters = set(one.emitters)
        for unit, outcome in zip(one.emitters, one.outcomes):
            note(number, unit, "emission")
            if outcome in (KEEP, BREAK):
                note(number, unit, "early")
            if outcome == TAKE:
                note(number, unit, "take")
            elif outcome == BREAK:
                note(number, unit, "break")
        # For a unit that did not emit: the weights read on the relations
        # that it held with an emitter, and whether one of them moved.
        reached: dict[Any, list[float]] = {}
        lowered: set[Any] = set()
        moved: dict[Any, list[float]] = {}
        for left, right, weight, before, after in one.writes:
            change = after - before
            shifted = abs(change) > _MOVED * limit(left, right)
            for unit, other in ((left, right), (right, left)):
                if unit not in emitters and other in emitters and before > 0.0:
                    reached.setdefault(unit, []).append(weight)
                    if shifted:
                        lowered.add(unit)
            if shifted:
                moved.setdefault(left, []).append(change)
                moved.setdefault(right, []).append(change)
        stepped = dict(one.steps)
        for unit in result.units:
            weights = reached.get(unit)
            if weights and max(weights) <= 0.0 and unit in lowered:
                note(number, unit, "reception")
            changes = moved.get(unit)
            if changes:
                kind = "raise" if min(changes) > 0.0 else "lower"
                if min(changes) < 0.0 < max(changes):
                    kind = "both"
                note(number, unit, kind)
            steps = stepped.get(unit, 0.0)
            if steps > 0.0:
                note(number, unit, "rise")
                note(number, unit, "settle")
            elif steps < 0.0:
                note(number, unit, "fall")
    return {unit: tuple(listed) for unit, listed in found.items()}


def named_words_of(
    result: FloorResonanceResult | PulseRun,
    full: float | Mapping[tuple[Any, Any], float],
) -> dict[Any, tuple[str, ...]]:
    """The word of every unit, with its named occurrences.

    The codes of :func:`occurrences_of`, in order. Without the three names
    that no stage executes it is the word of
    :func:`tnfr.pulse.readers.words_of`.
    """
    return {
        unit: tuple(one.code for one in listed)
        for unit, listed in occurrences_of(result, full).items()
    }


def read_grammar(
    occurrences: Mapping[Any, tuple[Occurrence, ...]],
    *,
    decisions: bool = True,
    histories: dict[Any, Any] | None = None,
) -> GrammarReading:
    """Read the registered grammar on the words of every unit.

    Every occurrence is put, in order, to the incremental checks of the
    engine, on a node that holds the last operations of the unit as the
    engine keeps them by default, seven of them, its debt and whether it
    executed Coherence. A graph that configures another history is not
    read here: the reading is that of the registered defaults. An
    occurrence that the grammar admits enters that history. One that it
    refuses does not, as the engine records no operator that it refused,
    and the next is read on the history without it. Nothing acts on the
    law: the reading says what the grammar would have said.

    ``decisions`` off keeps the counts and the words and drops the list of
    every decision, for a long run. ``histories`` continues a reading: a
    mapping that this function fills with what the grammar holds for every
    unit, and that a later call reads on, so that a run read in stretches
    is read as one.
    """
    window = int(CORE_DEFAULTS["GLYPH_HYSTERESIS_WINDOW"])
    tally: dict[str, list[Any]] = {}
    listed: list[tuple[Occurrence, bool, tuple[str, ...]]] = []
    words: list[tuple[Any, tuple[str, ...]]] = []
    held: dict[Any, Any] = {} if histories is None else histories
    for unit, sequence in occurrences.items():
        graph: Any = held.get(unit)
        if graph is None:
            graph = nx.Graph()
            graph.add_node(0, glyph_history=deque(maxlen=window))
            # The rule of initiation reads whether a form is zero, which no
            # chart of the law tells apart: the node stands at a form of one.
            set_attr(graph.nodes[0], ALIAS_EPI, 1.0)
            held[unit] = graph
        admitted: list[str] = []
        for one in sequence:
            if not isinstance(one, Occurrence) or one.kind not in KINDS:
                raise TypeError("occurrences must be those of occurrences_of")
            verdict = validate_candidate(graph, 0, one.code)
            rules = tuple(
                violation.rule
                for violation in verdict.violations
                if violation.severity == "error"
            )
            allowed = bool(verdict.allowed)
            if allowed:
                on_applied_glyph(graph, 0, one.code)
                admitted.append(one.code)
            entry = tally.setdefault(one.kind, [0, 0, {}])
            entry[0] += 1
            entry[1] += int(allowed)
            for rule in rules:
                entry[2][rule] = entry[2].get(rule, 0) + 1
            if decisions:
                listed.append((one, allowed, rules))
        words.append((unit, tuple(admitted)))
    counts = tuple(
        (kind, GrammarCount(asked, passed, tuple(sorted(refused.items()))))
        for kind, (asked, passed, refused) in (
            (kind, tally[kind]) for kind in KINDS if kind in tally
        )
    )
    return GrammarReading(counts=counts, decisions=tuple(listed), words=tuple(words))
