"""The words of the units of the floor rule set, and what the grammar asks.

The law of resonant relations, with the memory of emissions, the gate of
Mutation and the write of Self-organization, makes occurrences at every
instant. ``Words`` names them as operators, in the order of the research
law, and reads on each the incremental rules of the grammar from their
statements: U4a, U4b and U2. It keeps for every unit the codes that were
recorded, a debt and whether the unit ever executed Coherence. No engine
code runs: the research law of the engine is set against this reading.

For a unit at an instant: its Emission; the Dissonance of that emission
when it comes outside the quarter turn of its own cycle; the Mutation of a
unit that returns from a period that it had taken, or the Coherence of a
unit that takes the period. Once the instant has run: the Dissonance of a
unit that did not emit and stands outside the quarter turn of every emitter
among its relations, then the Self-organization of a unit whose relations
the write of the instant moved.

Coherence has a second reading, ``rest``: a unit executes it after each of
its emissions, where its reorganization comes to rest, and before the
Dissonance of that emission. A unit that takes a period then executes
nothing more.

``python -m tests.operators._floor_grammar_words --out runs.jsonl`` runs the
declared grid once, and ``--read runs.jsonl`` prints its regularities.
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from tests.operators import _floor_domain_units as units
from tests.operators import _floor_stage_units as stage
from tests.operators._floor_pressure_sweep import EVENTS_RATIO, MEDIA, start, weighted
from tests.operators._floor_resonant_relation_sweep import rates_of

GATE = 0.25
HANDLERS = frozenset({"IL", "THOL"})
DESTABILIZERS = frozenset({"OZ", "ZHIR", "VAL"})
TRIGGERS = frozenset({"OZ", "ZHIR"})
TRANSFORMERS = frozenset({"ZHIR", "THOL"})
# Operations that a rule reads back: for a handler, for a destabilizer.
CONTEXT, RECENT = 6, 3
# Destabilizers that a unit can hold above its stabilizers.
CAPACITY = 2
# Share of its full conductance from which a relation counts as moved.
MOVED = 1e-9
# Operations after a Recursivity within which U5 asks a stabilizer.
NEAR = 3


class Words:
    """Codes recorded for every unit, and what the rules say of the next."""

    def __init__(self, size, context=True, rest=False):
        # With ``rest`` a unit executes Coherence after each of its emissions.
        self.rest = rest
        self.spoken = [[] for _ in range(size)]
        self.debt = [0] * size
        self.coherent = [False] * size
        self.decisions = []
        self.tally = Counter()
        self.count = -1
        # Without a context the law names only what its contracts name.
        self.context = context
        self._limit = None

    def refused_by(self, unit, code):
        """Rules that refuse ``code`` on the history of ``unit``."""
        recent = self.spoken[unit][-CONTEXT:]
        rules = []
        if code in TRIGGERS and not HANDLERS.intersection(recent):
            rules.append("U4a")
        if code in TRANSFORMERS and (
            not DESTABILIZERS.intersection(recent[-RECENT:])
            or (code == "ZHIR" and not self.coherent[unit])
        ):
            rules.append("U4b")
        if code in DESTABILIZERS and self.debt[unit] + 1 > CAPACITY:
            rules.append("U2")
        return tuple(rules)

    def say(self, unit, code):
        """Record ``code`` in the history of ``unit``."""
        self.spoken[unit].append(code)
        if code in DESTABILIZERS:
            self.debt[unit] += 1
        elif code in HANDLERS:
            self.debt[unit] = max(0, self.debt[unit] - 1)
        self.coherent[unit] = self.coherent[unit] or code == "IL"

    def ask(self, unit, code, kind, role):
        """Put ``code`` to the rules and record it when they admit it."""
        rules = self.refused_by(unit, code)
        self.decisions.append((self.count, unit, code, not rules, rules, kind))
        self.tally[(code, kind, role, not rules, rules)] += 1
        if not rules:
            self.say(unit, code)
        return not rules

    def instant(self, system, fired, outcomes, turns, held):
        """The occurrences of one instant of ``system``, in the order of the law."""
        self.count += 1
        size = len(self.spoken)
        roles = {}
        for unit in fired:
            self.say(unit, "AL")
            roles[unit] = outcome = outcomes.get(unit, "first")
            if not self.context:
                if outcome == "break":
                    self.ask(unit, "ZHIR", "break", outcome)
                continue
            if self.rest:
                self.ask(unit, "IL", "rest", outcome)
            if outcome in ("refuse", "break"):
                self.ask(unit, "OZ", "emission", outcome)
            if outcome == "break":
                self.ask(unit, "ZHIR", "break", outcome)
            if outcome == "take" and not self.rest:
                self.ask(unit, "IL", "take", outcome)
        emitted = np.zeros(size, bool)
        emitted[list(fired)] = True
        gaps = np.abs(np.asarray(turns)[:, None] - np.asarray(turns)[None, :]) % 1.0
        inside = np.minimum(gaps, 1.0 - gaps) < system.gate
        for unit in np.nonzero(~emitted)[0]:
            senders = emitted & (held[unit] > 0.0)
            if not senders.any():
                roles[int(unit)] = "still"
            elif (senders & inside[unit]).any():
                roles[int(unit)] = "in step"
            else:
                roles[int(unit)] = "apart"
                if self.context:
                    self.ask(int(unit), "OZ", "reception", "apart")
        if self._limit is None:
            self._limit = np.zeros((size, size))
            for pair in system.pairs:
                self._limit[pair] = self._limit[pair[::-1]] = MOVED * system.scale(pair)
        moves = system.between - held
        for unit in range(size):
            moved = moves[unit][np.abs(moves[unit]) > self._limit[unit]]
            if moved.size:
                kind = "raise" if moved.min() > 0.0 else "lower"
                if moved.min() < 0.0 < moved.max():
                    kind = "both"
                self.ask(unit, "THOL", kind, roles[unit])


def near_a_recursivity(word, depth=2):
    """Whether U5 holds for a word that a Recursivity of ``depth`` opens."""
    return depth < 2 or bool(HANDLERS.intersection(word[1 : 1 + NEAR]))


def _listed(tally):
    return [[*key[:4], list(key[4]), count] for key, count in sorted(tally.items())]


def run(medium, full, step, kind, begin):
    """One run of the grid: the words of the units, then those of its domains.

    The exact model runs the windows of the grid of domains with the gate
    and the write. Its settled parts are then remeshed, and the shaped law
    runs on them from a Recursivity for ten emissions of every domain.
    """
    graph = MEDIA[medium]()
    size = graph.number_of_nodes()
    intrinsic = rates_of(size, tuple(kind))
    words = Words(size)
    system = stage.StageRelationModel(
        weighted(graph, 0.0),
        full=full,
        step=step,
        intrinsic=intrinsic,
        ratio=EVENTS_RATIO,
        record=False,
        band=GATE,
        rhythm=True,
        words=words,
    )
    state = start(size, begin[1])
    for window in range(units.WINDOWS):
        if window == units.WINDOWS - 1:
            before = Counter(words.tally)
        record, clock = [], 0.0
        for _ in range(units.WINDOW * size):
            elapsed, targets, state = system.event(state)
            clock += elapsed
            units._note(record, clock, elapsed, targets)
    parts = units.together(record, size)
    last = Counter(words.tally)
    last.subtract(before)
    outcome = {
        "parts": [list(part) for part in parts],
        "whole": _listed(words.tally),
        "last": _listed(+last),
        "refusals": system.refusals,
        "breaks": system.breaks,
        "debts": sorted(Counter(words.debt).items()),
        "never_coherent": int(size - sum(words.coherent)),
    }
    levels = [stage.level_of(intrinsic[list(part)], full, GATE) for part in parts]
    memory = (system.last - system.clock, system.period)
    if len(parts) < 2:
        outcome["remesh"] = "one part"
    elif any(level is None for level in levels):
        outcome["remesh"] = "a part has no state in which it rests alone"
    elif any(
        np.ptp(memory[0][list(part)]) > 1e-9 or np.ptp(memory[1][list(part)]) > 1e-9
        for part in parts
    ):
        outcome["remesh"] = "the units of a part hold different memories"
    if "remesh" in outcome:
        return outcome
    count = len(parts)
    above = Words(count)
    for domain in range(count):
        above.say(domain, "REMESH")
    first = [part[0] for part in parts]
    reduced = stage.StageUnitsModel(
        parts,
        intrinsic,
        full=full,
        step=step,
        relations=units.reduce(parts, intrinsic, state, system.between)[3],
        levels=levels,
        last=memory[0][first],
        period=memory[1][first],
        band=GATE,
        rhythm=True,
        words=above,
    )
    form = units.reduce(parts, intrinsic, state, system.between)[2]
    for _ in range(10 * count):
        _elapsed, _targets, form = reduced.event(form)
    outcome["remesh"] = "admitted"
    outcome["domains"] = [word[: 1 + NEAR] for word in above.spoken]
    outcome["near"] = [near_a_recursivity(word) for word in above.spoken]
    outcome["above"] = _listed(above.tally)
    return outcome


def _cell(task):
    try:
        return task, run(*task)
    except Exception as error:  # a run that breaks is recorded and not repeated
        return task, {"error": repr(error)}


def _share(counts):
    asked = sum(counts.values())
    return [counts[True], asked]


def regularities(results):
    """The counts of the declared regularities over ``results``."""
    runs = [(task, outcome) for task, outcome in results if "error" not in outcome]
    read = {"runs": len(runs), "errors": len(results) - len(runs)}
    for name in ("whole", "last"):
        asked = {}
        refused = Counter()
        for _task, outcome in runs:
            for code, kind, role, allowed, rules, count in outcome[name]:
                asked.setdefault((code, kind), Counter())[allowed] += count
                asked.setdefault((code, "role " + role), Counter())[allowed] += count
                asked.setdefault((code, "all"), Counter())[allowed] += count
                if not allowed:
                    refused[(code, *rules)] += count
        read[name] = {
            " ".join(key): _share(counts) for key, counts in sorted(asked.items())
        }
        read[name + " refused by"] = {
            " ".join(key): count for key, count in sorted(refused.items())
        }
    remeshed = [outcome for _task, outcome in runs if outcome["remesh"] == "admitted"]
    read["remesh"] = dict(Counter(outcome["remesh"] for _task, outcome in runs))
    read["runs with every domain near a stabilizer"] = [
        sum(all(outcome["near"]) for outcome in remeshed),
        len(remeshed),
    ]
    read["domains near a stabilizer"] = [
        sum(sum(outcome["near"]) for outcome in remeshed),
        sum(len(outcome["near"]) for outcome in remeshed),
    ]
    read["first words of the domains"] = dict(
        Counter(
            " ".join(word) for outcome in remeshed for word in outcome["domains"]
        ).most_common(12)
    )
    read["breaks"] = sum(outcome["breaks"] for _task, outcome in runs)
    read["runs with a unit in debt at the end"] = sum(
        any(debt > 0 for debt, _count in outcome["debts"]) for _task, outcome in runs
    )
    return read


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out")
    parser.add_argument("--read")
    parser.add_argument("--workers", type=int, default=6)
    arguments = parser.parse_args()
    if arguments.read:
        print(json.dumps(regularities(units.load(arguments.read)), indent=1))
        return
    with (
        ProcessPoolExecutor(arguments.workers) as pool,
        open(arguments.out, "w", encoding="utf-8") as lines,
    ):
        for task, outcome in pool.map(_cell, units.tasks(), chunksize=1):
            lines.write(json.dumps([task, outcome]) + "\n")
            lines.flush()


if __name__ == "__main__":
    main()
