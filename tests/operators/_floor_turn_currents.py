"""The current of turns of a medium of several rhythms.

Under the exchange on the pairs a medium has one rhythm, and no pair carries
a turn that keeps going. With supplied rates, and with the exchange on the
relations, a medium can hold units of several rhythms. The count clocks of
two such units drift apart, so their pair is crossed again and again in one
sense: over a stretch it carries as many turns as its two units differ in
emissions, within a bound that the stages give. That is a *current* of
turns across the pair, from one of its two faces to the other. A face holds
one turn at most, so the currents through its pairs balance, and a face
keeps a turn only while the counts of its units stay together: a place on a
face of two rhythms leaves it within a beat.

The module owns the law with supplied rates and the counts that a follower
reads, the follower that logs every carry, the stays of a turn on a face,
the following of a run of the torus under a stated law, and the declared
reading. Exact models only: no engine code runs.

``python -m tests.operators._floor_turn_currents --out runs.jsonl`` makes
the declared reading once. ``--read runs.jsonl`` prints its regularities.
"""

import argparse
import json
import statistics
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from tests.operators import _floor_domain_units as units
from tests.operators import _floor_unit_times as times
from tests.operators import _floor_winding_moves as moves
from tests.operators import _floor_windings as wind
from tests.operators._floor_fast_model import FastRateExchangeModel, FastStageModel
from tests.operators._floor_pressure_sweep import EVENTS_RATIO, start, weighted
from tests.operators._floor_rate_exchange import GATE
from tests.operators._floor_resonant_relation_sweep import rates_of

# The laws that are read: supplied rates, and the exchange on the relations.
LAWS = ("supplied", "relations")
# Emissions of the slowest unit over which a run is followed.
EMISSIONS = 400
# Two units whose emissions over a stretch differ by no more hold one rhythm.
TOGETHER = 2
# A pair keeps going when it carries this many turns in one sense or more.
GOING = 10
# A place travels when it stands this many faces or more from where it began.
FAR = 2
# The share of the time that a face winds is told within this much.
WITHIN = 0.05
# A place lasts when it is made and undone this many periods apart or more.
LONG = 3.0


class CountedStageModel(FastStageModel):
    """The law with the memory and supplied rates, with what a follower reads.

    ``emitted`` counts the emissions of every unit, and ``keeps`` marks the
    units that hold their own period: before their second emission and
    after a refusal. No rate moves.
    """

    def __init__(self, support, **options):
        super().__init__(support, **options)
        self.emitted = np.zeros(len(self.nodes), dtype=int)
        self.keeps = self.period == self.own

    def _after(self, held, last, fired):
        self.emitted[list(fired)] += 1
        for unit in fired:
            if self.clock > last[unit]:
                kept = self.clock - last[unit]
                took = self.band is None or kept >= (1.0 - self.band) * self.own[unit]
                self.keeps[unit] = not took


def model_on(graph, full, share, kind, law):
    """The law ``law`` on a medium given as a graph, and its size.

    ``law`` is ``supplied`` for supplied rates, or a reading of the exchange
    of capacity: ``relations`` or ``pairs``.
    """
    size = graph.number_of_nodes()
    options = {
        "full": full,
        "step": share,
        "intrinsic": rates_of(size, tuple(kind)),
        "ratio": EVENTS_RATIO,
        "record": False,
        "band": GATE,
        "rhythm": True,
    }
    if law == "supplied":
        return CountedStageModel(weighted(graph, 0.0), **options), size
    return FastRateExchangeModel(weighted(graph, 0.0), reading=law, **options), size


class Logged(moves.Follower):
    """The follower of the places, with the time and the faces of every carry."""

    def __init__(self, system, faces):
        self.log = []
        super().__init__(system, faces)
        self.stood = list(self.winding)

    def _carry(self, source, target, when):
        super()._carry(source, target, when)
        self.log.append((self.time, source, target))


def stays(stood, log, end):
    """The stays of a turn on a face: the face, and when it begins and ends.

    ``stood`` gives the windings before the first carry of ``log``, which
    holds the time of every carry with the face that loses a turn and the
    face that gains it. A stay still open at ``end`` closes there.
    """
    since = {face: 0.0 for face, value in enumerate(stood) if value}
    held = list(stood)
    found = []
    for when, source, target in log:
        for face, move in ((source, -1), (target, 1)):
            if held[face]:
                found.append((face, since.pop(face), when))
            held[face] += move
            if held[face]:
                since[face] = when
    found.extend((face, began, end) for face, began in since.items())
    return found


def sets_of(counts, together=TOGETHER):
    """Units in sets of one rhythm, by their emissions over a stretch.

    A unit joins the set of the one before it, in the order of the counts,
    when the two counts differ by ``together`` or less.
    """
    order = [int(unit) for unit in np.argsort(counts, kind="stable")]
    found = [[order[0]]]
    for unit in order[1:]:
        if counts[unit] - counts[found[-1][-1]] <= together:
            found[-1].append(unit)
        else:
            found.append([unit])
    return found


def meeting(face, part_of, counts, apart=GOING):
    """The stages of as many rhythms that meet at a face: three, four or none.

    ``part_of`` gives the part of every unit: two units of one part hold
    one stage. Three stages meet when two neighbours of the face belong to
    one part and its other two units to two more, and four when its units
    belong to four parts. Their rhythms are apart when the emissions of
    every two of those parts differ by ``apart`` or more over the stretch.
    Returns ``"three"``, ``"four"`` or nothing.
    """
    parts = [part_of[unit] for unit in face]
    held = {part_of[unit]: int(counts[unit]) for unit in face}
    if len(held) < 3:
        return None
    around = parts + parts[:1]
    if len(held) == 3 and not any(
        here == there for here, there in zip(around, around[1:])
    ):
        return None
    values = sorted(held.values())
    if any(later - sooner < apart for sooner, later in zip(values, values[1:])):
        return None
    return "three" if len(held) == 3 else "four"


def share_of(count):
    """Share of the time that a face of ``count`` evenly drifting stages winds.

    The winding of such a face is the whole number nearest a sum of
    ``count - 1`` numbers drawn evenly between minus a half and a half: a
    quarter for three stages and a third for four.
    """
    return {3: 0.25, 4: 1.0 / 3.0}[count]


def followed(system, state, faces, emissions=EMISSIONS):
    """A medium followed in its stages while its slowest unit emits ``emissions`` times.

    Returns what the stretch shows of the rhythms, of the current of turns
    and of the places: the parts, the sets of one rhythm with their sizes
    and their emissions, the largest stage, the refusals and the units that
    keep their own period; for the pairs, the largest miss of the turns
    carried against the difference of the emissions of the two units, the
    most turns carried in one sense, the pairs that keep going and the
    largest share of their crossings that go the other way; for the stays
    of a turn on a face, their number, the periods of the longest and the
    most that the counts of two neighbours of the face move apart during one,
    and for the faces where three stages of three rhythms meet, and four of
    four, the sum of the shares of the time that they wind and their number;
    the carries, by what they do and by the faces between their ends; and
    the places, by how they begin and end, with those that last no time,
    the periods that the others last, those that last ``LONG`` periods or
    more with how many of them travel, the farthest that a place stands
    from where it began and its most hops.
    """
    size = len(system.nodes)
    follower = Logged(system, faces)
    whole = follower.whole.copy()
    began, refusals = system.emitted.copy(), system.refusals
    instants, clock = [], 0.0
    emitted = [[] for _ in range(size)]
    stage, keepers, winding, events = 0.0, 0, 0, 0
    crossings = np.zeros(len(whole))
    while (system.emitted - began).min() < emissions:
        last, held, before = system.last.copy(), system.period.copy(), follower.whole
        elapsed, fired, state = system.event(state)
        clock += elapsed
        events += 1
        follower.instant(system, elapsed)
        units._note(instants, clock, elapsed, fired)
        for unit in fired:
            emitted[unit].append(clock)
        stage = max(stage, float(((system.clock - last) / held).max()))
        keepers = max(keepers, int(np.sum(system.keeps)))
        crossings += np.abs(follower.whole - before)
        winding += any(follower.winding)
    found = times.stretch(instants, size)
    counts = system.emitted - began
    period = clock / float(np.mean(counts))
    net = follower.whole - whole
    apart = counts[follower.left] - counts[follower.right]
    going = np.abs(net) >= GOING
    back = (crossings - np.abs(net)) / np.maximum(crossings, 1.0)
    emitted = [np.asarray(found_at) for found_at in emitted]
    stayed, widest, longest = stays(follower.stood, follower.log, clock), 0, 0.0
    share = np.zeros(len(faces))
    for face, since, until in stayed:
        longest = max(longest, (until - since) / period)
        share[face] += (until - since) / clock
        inside = [
            int(np.searchsorted(emitted[unit], until, side="right"))
            - int(np.searchsorted(emitted[unit], since, side="right"))
            for unit in faces[face]
        ]
        sides = zip(inside, inside[1:] + inside[:1])
        widest = max(widest, max(abs(here - there) for here, there in sides))
    part_of = {
        unit: index for index, part in enumerate(found["parts"]) for unit in part
    }
    met = {"three": [0.0, 0], "four": [0.0, 0]}
    for index, face in enumerate(faces):
        name = meeting(list(face), part_of, counts)
        if name:
            met[name][0] += float(share[index])
            met[name][1] += 1
    places = follower.ended()
    lives = sorted(
        (place["to"][0] - place["from"][0]) / period
        for place in places
        if place["begins"] == "made" and place["ends"] == "undone"
    )
    lasting = [value for value in lives if value > 1e-9]
    long = [
        place["farthest"]
        for place in places
        if place["begins"] == "made"
        and place["ends"] == "undone"
        and place["to"][0] - place["from"][0] >= LONG * period
    ]
    sets = sets_of(counts)
    return {
        "kind": found["kind"],
        "parts": len(found["parts"]),
        "sets": [[len(group), int(counts[group].min())] for group in sets],
        "periods": clock / period,
        "stage": stage,
        "refusals": int(system.refusals - refusals),
        "keepers": keepers,
        "missed": follower.missed,
        "forked": follower.forked,
        "miss": float(np.abs(net - apart).max()),
        "net": int(np.abs(net).max()),
        "going": int(np.sum(going)),
        "back": float(back[going].max()) if going.any() else 0.0,
        "stays": len(stayed),
        "longest": longest,
        "widest": widest,
        "met": met,
        "carries": dict(follower.carries),
        "reach": dict(follower.reach),
        "winding": winding / events,
        "places": dict(
            Counter(f"{place['begins']} and {place['ends']}" for place in places)
        ),
        "instant": len(lives) - len(lasting),
        "long": [len(long), sum(far >= FAR for far in long)],
        "lives": (
            [lasting[0], statistics.median(lasting), lasting[-1]] if lasting else None
        ),
        "farthest": dict(
            sorted(Counter(place["farthest"] for place in places).items())
        ),
        "hops": max((place["hops"] for place in places), default=0),
    }


def read_run(law, full, share, kind, seed, emissions=EMISSIONS):
    """A run of the torus under ``law``, followed after the windows of the grids."""
    graph, _cycles, faces = wind.torus()
    system, size = model_on(graph, full, share, kind, law)
    state = start(size, seed)
    for _ in range(units.WINDOWS):
        for _ in range(units.WINDOW * size):
            _elapsed, _fired, state = system.event(state)
        system.close_window()
    return followed(system, state, faces, emissions)


def tasks(laws=LAWS, seeds=wind.STARTS):
    """The declared reading: the cells of the torus under each law."""
    return [
        (law, full, write, kind, seed)
        for law in laws
        for full in wind.FULL
        for write in wind.SHARES
        for kind in units.KINDS
        for seed in seeds
    ]


def _cell(task):
    try:
        return task, read_run(*task)
    except Exception as error:  # a run that breaks is recorded and not repeated
        return task, {"error": repr(error)}


def travels(read):
    """Whether a place of a run stands ``FAR`` faces or more from where it began."""
    return any(int(far) >= FAR for far in read["farthest"])


def criteria(runs):
    """The declared regularities over a set of runs followed.

    Each gives the cases that agree, the cases read and whether it holds,
    or nothing where no case is read. The last two give the share of the
    time that the faces of their kind wind, over the runs together, the
    number of those faces and whether that share is the one of
    ``share_of`` within ``WITHIN``.
    """
    carrying = [read for read in runs if read["carries"]]
    counts = {
        "C1 the windings followed are those read anew at every instant": (
            sum(read["missed"] == 0 for read in runs),
            runs,
        ),
        "C2 a pair carries the turns that its two units differ in emissions": (
            sum(read["miss"] <= 2.0 * read["stage"] + 1.0 for read in runs),
            runs,
        ),
        "C3 a turn stays on a face only while the counts of its units stay together": (
            sum(read["widest"] <= 2.0 * read["stage"] + 1.0 for read in runs),
            runs,
        ),
        "C4 one run in four or more that carries holds a place that travels": (
            sum(travels(read) for read in carrying),
            carrying,
        ),
    }
    found = {}
    for name, (agree, cases) in counts.items():
        holds = agree == len(cases) if cases else None
        if name.startswith("C4") and cases:
            holds = 4 * agree >= len(cases)
        found[name] = [agree, len(cases), holds]
    for name, stages in (("three", 3), ("four", 4)):
        total = sum(read["met"][name][0] for read in runs)
        number = sum(read["met"][name][1] for read in runs)
        title = f"C5 a face where {name} stages of {name} rhythms meet winds its share"
        share = total / number if number else None
        holds = abs(share - share_of(stages)) <= WITHIN if number else None
        found[title] = [share, number, holds]
    return found


def summary(runs):
    """What a set of runs followed shows of their rhythms and their places."""
    count, rhythms, carries, reach, places = (Counter() for _ in range(5))
    lives, longest, far, hops, winding, instant = [], [], Counter(), [], [], 0
    long = [0, 0]
    for read in runs:
        several = len(read["sets"]) > 1
        count["runs"] += 1
        count["of several rhythms"] += several
        count["with a pair that keeps going"] += read["going"] > 0
        count["with a carry"] += bool(read["carries"])
        count["of several rhythms, with a carry"] += several and bool(read["carries"])
        count["of one rhythm, with a face that winds"] += (not several) and (
            read["winding"] > 0
        )
        count["with a hop"] += any(name.startswith("hop") for name in read["carries"])
        count["with a place that travels"] += travels(read)
        count["with units that keep their own period"] += read["keepers"] > 0
        rhythms[min(len(read["sets"]), 6)] += 1
        carries.update(read["carries"])
        reach.update(read["reach"])
        places.update(read["places"])
        far.update({int(key): value for key, value in read["farthest"].items()})
        instant += read["instant"]
        long = [long[0] + read["long"][0], long[1] + read["long"][1]]
        if read["carries"]:
            winding.append(read["winding"])
            hops.append(read["hops"])
            longest.append(read["longest"])
        if read["lives"]:
            lives.append(read["lives"])
    found = dict(count)
    found["runs by their sets of one rhythm, six for six or more"] = dict(
        sorted(rhythms.items())
    )
    found["carries"] = dict(sorted(carries.items()))
    found["carries by the faces between their ends"] = dict(sorted(reach.items()))
    found["places"] = dict(sorted(places.items()))
    found["places made and undone that last no time"] = instant
    found["places that last three periods or more, and those of them that travel"] = (
        long
    )
    found["places by the faces from where they began, at the farthest"] = dict(
        sorted(far.items())
    )
    if lives:
        found["periods that a place made and undone lasts"] = {
            "least": min(low for low, _mid, _high in lives),
            "medians by run": sorted(mid for _low, mid, _high in lives),
            "most": max(high for _low, _mid, high in lives),
        }
    if winding:
        found["share of the instants with a face that winds, by run"] = sorted(winding)
        found["most hops of a place, by run"] = sorted(hops)
        found["periods of the longest stay of a turn on a face, by run"] = sorted(
            longest
        )
    return found


def regularities(results):
    """The declared regularities of the current of turns."""
    runs = [(task, read) for task, read in results if "error" not in read]
    found = {"runs": len(results), "broken": len(results) - len(runs)}
    found.update(criteria([read for _task, read in runs]))
    for law in sorted({task[0] for task, _read in runs}):
        chosen = [read for task, read in runs if task[0] == law]
        found[law] = {"criteria": criteria(chosen), **summary(chosen)}
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out")
    parser.add_argument("--read")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seeds", type=int, nargs="*")
    arguments = parser.parse_args()
    if arguments.read:
        found = regularities(times.load(arguments.read))
        print(json.dumps(found, indent=1, default=lambda value: value.item()))
        return
    jobs = tasks(seeds=tuple(arguments.seeds)) if arguments.seeds else tasks()
    with (
        ProcessPoolExecutor(arguments.workers) as pool,
        open(arguments.out, "w", encoding="utf-8") as lines,
    ):
        for task, read in pool.map(_cell, jobs, chunksize=1):
            lines.write(json.dumps([task, read]) + "\n")
            lines.flush()


if __name__ == "__main__":
    main()
