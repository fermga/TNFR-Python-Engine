"""The law of resonant relations when the grammar gates its occurrences.

In :mod:`tests.operators._floor_grammar_words` the grammar is read on the
law and a refused occurrence still acts. Here it does not. The write of a
relation is split by its direction. A relation whose goal lies above it
rises: the bound of U3 holds for its two units, and no rule gates it. A
relation whose goal lies below it falls only when one of its two units is
admitted a Self-organization, which U4b grants after a Dissonance or a
Mutation among its last three operations. A unit that returns from a period
that it had taken asks for Mutation, and when U2 refuses it the unit takes
the period of the emission instead.

``GatedRelationModel`` is the exact model of that law. It makes the
occurrences of an event in the order of the research law: the Emissions;
the Dissonance of an emission that comes before three quarters of its own
cycle; the Dissonance of a unit that has not emitted at the instant and
stands outside the quarter turn of every emitter of the event among its
relations; the Coherence or the Mutation of each emitter; and the write,
with the Self-organization of the units that lower a relation. No engine
code runs.

``python -m tests.operators._floor_gated_words --out runs.jsonl`` runs the
declared grid once, and ``--read runs.jsonl`` prints its regularities. With
``--free words.jsonl`` the parts of the law without the gate are read from
the grid of :mod:`tests.operators._floor_grammar_words`, which runs that
law on the same runs, and are not computed again. With ``--rest`` a unit
executes Coherence after each of its emissions, and not where it takes a
period.
"""

import argparse
import functools
import json
import statistics
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from tests.operators import _floor_domain_units as units
from tests.operators import _floor_emission_model as model
from tests.operators import _floor_grammar_words as grammar
from tests.operators import _floor_stage_units as stage
from tests.operators._floor_pressure_model import PressureFloorModel
from tests.operators._floor_pressure_sweep import EVENTS_RATIO, MEDIA, start, weighted
from tests.operators._floor_resonant_relation_model import weight
from tests.operators._floor_resonant_relation_sweep import rates_of

GATE = grammar.GATE
MOVED = grammar.MOVED


class GatedRelationModel(stage.StageRelationModel):
    """The stage rule with its gate and its write, gated by the grammar.

    ``words`` is the reading of the rules, which here decides. ``raised``,
    ``lowered`` and ``kept`` count the relations that rose, that fell and
    that the gate kept from falling, and ``taken`` the breaks that the
    grammar refused, at which the unit took the period.
    """

    def __init__(self, support, *, words, **options):
        super().__init__(support, **options)
        self.reading = words
        self.raised = self.lowered = self.kept = self.taken = 0

    def event(self, state):
        elapsed, targets, after = PressureFloorModel.event(self, state)
        self.clock += elapsed
        before = after.copy()
        before[list(targets)] -= model.BOOST
        turns = self.stages(before)
        periods, held = self.period.copy(), self.between.copy()
        words = self.reading
        words.count += 1
        gaps = np.abs(turns[:, None] - turns[None, :]) % 1.0
        inside = np.minimum(gaps, 1.0 - gaps) < self.gate
        fired, pending, written, apart = list(targets), list(targets), set(), set()
        while pending:
            batch, roles = list(pending), {}
            for unit in batch:
                words.say(unit, "AL")
                roles[unit] = "first"
                if self.clock > self.last[unit]:
                    kept = self.clock - self.last[unit]
                    early = (
                        self.band is not None
                        and kept < (1.0 - self.band) * self.own[unit]
                    )
                    broke = early and bool(self.period[unit] != self.own[unit])
                    roles[unit] = "break" if broke else "refuse" if early else "take"
                if words.rest:
                    words.ask(unit, "IL", "rest", roles[unit])
            for unit in batch:
                if roles[unit] in ("refuse", "break"):
                    words.ask(unit, "OZ", "emission", roles[unit])
            emitting = np.zeros(len(turns), bool)
            emitting[batch] = True
            for unit in range(len(turns)):
                if unit in fired:
                    continue
                senders = emitting & (held[unit] > 0.0)
                if not senders.any():
                    roles[unit] = "still"
                elif (senders & inside[unit]).any():
                    roles[unit] = "in step"
                else:
                    roles[unit] = "apart"
                    if unit not in apart:
                        apart.add(unit)
                        words.ask(unit, "OZ", "reception", "apart")
            for unit in batch:
                kept = self.clock - self.last[unit]
                if roles[unit] == "take":
                    self.period[unit] = kept
                    if not words.rest:
                        words.ask(unit, "IL", "take", "take")
                elif roles[unit] == "break":
                    self.refusals += 1
                    self.breaks += 1
                    if words.ask(unit, "ZHIR", "break", "break"):
                        self.period[unit] = self.own[unit]
                    else:
                        self.period[unit] = kept
                        self.taken += 1
                elif roles[unit] == "refuse":
                    self.refusals += 1
                self.last[unit] = self.clock
            admitted = {}

            def lowers(unit):
                if unit not in admitted:
                    admitted[unit] = words.ask(unit, "THOL", "lower", roles[unit])
                return admitted[unit]

            for pair in self.pairs:
                if pair in written or not (pair[0] in batch or pair[1] in batch):
                    continue
                share = weight(float(min(gaps[pair], 1.0 - gaps[pair])), self.gate)
                if self.rhythm:
                    short, long = sorted(periods[list(pair)])
                    share *= weight(1.0 - short / long, self.gate)
                scale = self.scale(pair)
                value = (1.0 - self.step) * self.between[
                    pair
                ] + self.step * scale * share
                moved = value - self.between[pair]
                if moved < -MOVED * scale:
                    # Both units are asked: one admitted is enough to lower.
                    first, second = lowers(pair[0]), lowers(pair[1])
                    if first or second:
                        self.lowered += 1
                    else:
                        self.kept += 1
                        value = self.between[pair]
                elif moved < 0.0:
                    value = self.between[pair]
                elif moved > MOVED * scale:
                    self.raised += 1
                self.between[pair] = self.between[pair[::-1]] = value
                written.add(pair)
                self._read[pair] += 1
                self._heard[pair] += share > 0.0
                self._weights[pair] += share
            self._rewire()
            pending = []
            while True:
                opened = [
                    int(unit)
                    for unit in np.nonzero(self.margin(after) <= 1e-9)[0]
                    if unit not in fired
                ]
                if not opened:
                    break
                after[opened] += model.BOOST
                fired += opened
                pending += opened
        np.minimum(self._low, self.between, out=self._low)
        np.maximum(self._high, self.between, out=self._high)
        if self.record:
            self.relations.append(self.between.copy())
        return elapsed, tuple(sorted(fired)), after


def _model(medium, full, step, kind, gated, rest=False):
    graph = MEDIA[medium]()
    size = graph.number_of_nodes()
    options = {
        "full": full,
        "step": step,
        "intrinsic": rates_of(size, tuple(kind)),
        "ratio": EVENTS_RATIO,
        "record": False,
        "band": GATE,
        "rhythm": True,
        "words": grammar.Words(size, rest=rest),
    }
    kind_of = GatedRelationModel if gated else stage.StageRelationModel
    return kind_of(weighted(graph, 0.0), **options), size


def _windows(system, size, seed):
    """The windows of the grid: parts and refusals of each, and the last record.

    Also the tally of the reading as it stood before the last window.
    """
    state, held, earlier = start(size, seed), [], Counter()
    for window in range(units.WINDOWS):
        if window == units.WINDOWS - 1:
            earlier = Counter(system_words(system))
        record, clock, before = [], 0.0, system.refusals
        for _ in range(units.WINDOW * size):
            elapsed, targets, state = system.event(state)
            clock += elapsed
            units._note(record, clock, elapsed, targets)
        held.append((units.together(record, size), system.refusals - before))
    return held, record, earlier


def _reading(system, parts, record, full):
    """What the last window says of the parts of a run."""
    intrinsic = system.intrinsic
    times, whole = units.emissions(record, parts)
    rhythms = [units.rhythm(found) for found in times]
    several = [place for place, part in enumerate(parts) if len(part) > 1]
    close = [
        float(intrinsic[list(parts[place])].min()) / rhythms[place]
        for place in several
        if rhythms[place]
    ]
    owner = {unit: place for place, part in enumerate(parts) for unit in part}
    # Pairs of the medium between every two parts.
    count = Counter(
        tuple(sorted((owner[first], owner[second])))
        for first, second in system.pairs
        if owner[first] != owner[second]
    )
    apart = []
    for left in range(len(parts)):
        for right in range(left + 1, len(parts)):
            if not rhythms[left] or not rhythms[right] or not count[(left, right)]:
                continue
            slow, fast = sorted((rhythms[left], rhythms[right]))
            if slow < 0.7 * fast:
                between = system.between[np.ix_(list(parts[left]), list(parts[right]))]
                reach = full * len(parts[left]) * len(parts[right])
                if count[(left, right)] != len(parts[left]) * len(parts[right]):
                    reach = full * count[(left, right)]
                apart.append(float(between.sum()) / reach)
    return {
        "parts": [list(part) for part in parts],
        "whole": all(whole),
        "rhythms": rhythms,
        "slowest": min(close, default=None),
        "disparate": [len(apart), max(apart, default=0.0)],
    }


def run(medium, full, step, kind, begin, free=None, rest=False):
    """One run of the grid under the gate, and the same run without it.

    ``free`` gives the last parts of the law without the gate when they are
    known already: that law is then not run again. With ``rest`` a unit
    executes Coherence after each of its emissions.
    """
    outcome = {}
    for name, gated in (("gated", True), ("free", False)):
        if free is not None and not gated:
            outcome[name] = {"parts": [list(part) for part in free]}
            continue
        system, size = _model(medium, full, step, kind, gated, rest)
        held, record, earlier = _windows(system, size, begin[1])
        read = _reading(system, held[-1][0], record, full)
        read["formed"] = next(
            (
                place
                for place, (parts, _refusals) in enumerate(held)
                if any(len(part) > 1 for part in parts)
            ),
            None,
        )
        read["refusals"] = [refusals for _parts, refusals in held]
        read["breaks"] = system.breaks
        tally = Counter()
        for (code, _kind, _role, allowed, rules), count in system_words(system).items():
            tally[(code, allowed, rules)] += count
        read["tally"] = [
            [*key[:2], list(key[2]), count] for key, count in sorted(tally.items())
        ]
        late = Counter(system_words(system))
        late.subtract(earlier)
        # Dissonances that U4a refused over the last window: no handler.
        read["unhandled"] = sum(
            count
            for (code, _kind, _role, allowed, rules), count in late.items()
            if code == "OZ" and not allowed and "U4a" in rules
        )
        if gated:
            read["writes"] = [system.raised, system.lowered, system.kept]
            read["taken"] = system.taken
            read["debts"] = sorted(Counter(system.reading.debt).items())
        outcome[name] = read
    outcome["same"] = outcome["gated"]["parts"] == outcome["free"]["parts"]
    return outcome


def system_words(system):
    """The tally of the reading of a model, gated or not."""
    reading = getattr(system, "reading", None) or system.words
    return reading.tally


def _cell(task, free=None, rest=False):
    try:
        known = None if free is None else free[json.dumps(task)]
        return task, run(*task, free=known, rest=rest)
    except Exception as error:  # a run that breaks is recorded and not repeated
        return task, {"error": repr(error)}


def _settled(read):
    return read["refusals"][-1] == 0


def regularities(results):
    """The counts of the declared regularities over ``results``."""
    runs = [(task, outcome) for task, outcome in results if "error" not in outcome]
    read = {"runs": len(runs), "errors": len(results) - len(runs)}
    for name in ("gated", "free"):
        found = [outcome[name] for _task, outcome in runs]
        sizes = [[len(part) for part in entry["parts"]] for entry in found]
        formed = [entry for entry, size in zip(found, sizes) if max(size) > 1]
        read[name] = {
            "a part of several units": len(formed),
            "one part": sum(len(size) == 1 for size in sizes),
            "units in parts of several": sum(
                sum(count for count in size if count > 1) for size in sizes
            ),
            "parts": statistics.mean(len(size) for size in sizes),
        }
        if any("refusals" not in entry for entry in found):
            continue
        read[name].update(
            {
                "settled": sum(_settled(entry) for entry in found),
                "a Dissonance without a handler over the last window": sum(
                    entry.get("unhandled", 0) > 0 for entry in found
                ),
                "every part emits as one": sum(entry["whole"] for entry in found),
                "close rates": [
                    sum(entry["slowest"] >= 1.0 - GATE - 1e-9 for entry in formed),
                    len(formed),
                ],
                "disparate unrelated": [
                    sum(
                        entry["disparate"][1] <= 0.01
                        for entry in found
                        if entry["disparate"][0]
                    ),
                    sum(bool(entry["disparate"][0]) for entry in found),
                ],
                "breaks": sum(entry["breaks"] for entry in found),
            }
        )
    both = [
        outcome
        for _task, outcome in runs
        if max(len(part) for part in outcome["free"]["parts"]) > 1
    ]
    read["formed where the free law forms"] = [
        sum(
            max(len(part) for part in outcome["gated"]["parts"]) > 1 for outcome in both
        ),
        len(both),
    ]
    read["same parts"] = [sum(outcome["same"] for _task, outcome in runs), len(runs)]
    for place, label in ((0, "medium"), (1, "kappa"), (2, "share")):
        for value in sorted({str(task[place]) for task, _outcome in runs}):
            chosen = [outcome for task, outcome in runs if str(task[place]) == value]
            read[f"same parts, {label} {value}"] = [
                sum(outcome["same"] for outcome in chosen),
                len(chosen),
            ]
    coarser = finer = other = 0
    for _task, outcome in runs:
        if outcome["same"]:
            continue
        gated = [set(part) for part in outcome["gated"]["parts"]]
        free = [set(part) for part in outcome["free"]["parts"]]
        if all(any(part <= whole for whole in gated) for part in free):
            coarser += 1
        elif all(any(part <= whole for whole in free) for part in gated):
            finer += 1
        else:
            other += 1
    read["gated parts are unions of the free ones"] = coarser
    read["free parts are unions of the gated ones"] = finer
    read["neither"] = other
    writes = np.array([outcome["gated"]["writes"] for _task, outcome in runs])
    read["writes raised, lowered, kept"] = [int(total) for total in writes.sum(axis=0)]
    read["breaks refused, at which the unit took the period"] = sum(
        outcome["gated"]["taken"] for _task, outcome in runs
    )
    tally = Counter()
    for _task, outcome in runs:
        for code, allowed, rules, count in outcome["gated"]["tally"]:
            tally[(code, allowed, tuple(rules))] += count
    read["gated tally"] = {
        " ".join((key[0], "admitted" if key[1] else "refused", *key[2])): count
        for key, count in sorted(tally.items())
    }
    return read


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out")
    parser.add_argument("--read")
    parser.add_argument("--free")
    parser.add_argument("--rest", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    arguments = parser.parse_args()
    if arguments.read:
        print(json.dumps(regularities(units.load(arguments.read)), indent=1))
        return
    free = None
    if arguments.free:
        free = {
            json.dumps(task): outcome["parts"]
            for task, outcome in units.load(arguments.free)
        }
    cell = functools.partial(_cell, free=free, rest=arguments.rest)
    with (
        ProcessPoolExecutor(arguments.workers) as pool,
        open(arguments.out, "w", encoding="utf-8") as lines,
    ):
        for task, outcome in pool.map(cell, units.tasks(), chunksize=1):
            lines.write(json.dumps([task, outcome]) + "\n")
            lines.flush()


if __name__ == "__main__":
    main()
