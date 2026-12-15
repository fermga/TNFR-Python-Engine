"""The places that wind on the way of a medium to rest: their moves.

A unit has a *count clock*, the count of its emissions plus its stage. Along
a pair the difference of two count clocks is followed as a number: it runs
between two instants, at the paces of the periods that the two units hold,
and it jumps at an instant, when a unit emits or a unit that keeps its own
period reads its stage on a new one. The *step* of the pair is that
difference less the nearest whole number, and the winding of a face is the
sum of its steps, as for the lags of a settled medium, where the two agree.

A pair *crosses* when the difference of its count clocks passes a whole
number and a half: its two units stand half a turn apart. A crossing takes
one turn from the winding of one face of the pair and gives it to the other.
Units of one stage cross their neighbours together, so the pairs that cross
at one time make *chains* of faces, and a chain carries one turn from the
face at one of its ends to the face at the other. A *carry* makes two places
of opposite sense at the two ends, undoes two, or moves one place from end
to end: a *hop*. ``Follower`` reads every carry of a model on a torus and
follows each place from where it is made, or stands at the start, to where
it is undone or rests.

The module owns that follower, the push of a settled torus that is followed
through its way to rest, and the declared reading. Exact models only: no
engine code runs.

``python -m tests.operators._floor_winding_moves --out runs.jsonl`` makes
the declared reading once. ``--read runs.jsonl`` prints its regularities.
"""

import argparse
import json
import statistics
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from tests.operators import _floor_domain_units as units
from tests.operators import _floor_settled_passage as passing
from tests.operators import _floor_unit_times as times
from tests.operators import _floor_windings as wind

ROWS, COLUMNS = wind.ROWS, wind.COLUMNS
# Sizes of the pushes that are followed.
PUSHES = (wind.PUSHES[0], wind.PUSHES[-1])
# Crossings whose shares of one passage differ by no more are of one time.
TOGETHER = 1e-9
# A place is listed when a push holds this many places or fewer.
LISTED = 400


def clocks(system):
    """Count clock of every unit: the count of its emissions plus its stage."""
    return system.emitted + (system.clock - system.last) / system.period


def apart(first, second, rows=ROWS, columns=COLUMNS):
    """Faces between two faces of the torus, by the shorter way each way."""
    down = abs(first // columns - second // columns)
    along = abs(first % columns - second % columns)
    return min(down, rows - down) + min(along, columns - along)


def face_windings(held, faces):
    """Winding of every face read on the count clocks ``held``."""
    found = []
    for face in faces:
        around = list(face) + [face[0]]
        total = 0.0
        for here, there in zip(around, around[1:]):
            total += (held[here] - held[there] + 0.5) % 1.0 - 0.5
        found.append(int(round(total)))
    return found


class Follower:
    """The windings of the faces of a torus, followed carry by carry.

    ``faces`` are those of ``torus``: every pair lies on two of them, which
    run along it in opposite senses. ``carries`` counts the carries by what
    they do and by when they fall, between two instants or at one;
    ``reach`` counts them by what they do and by the faces between the two
    ends of their chain. ``places`` holds every place with its sense, the
    time and the face at which it begins and ends, how it begins and ends,
    its hops, the faces that it hopped over and the farthest that it stood
    from where it began. ``missed`` counts the instants at which the
    windings followed are not those read anew on the count clocks.
    """

    def __init__(self, system, faces):
        self.faces = [list(face) for face in faces]
        sides = {}
        for place, face in enumerate(self.faces):
            for here, there in zip(face, face[1:] + face[:1]):
                key = (min(here, there), max(here, there))
                sides.setdefault(key, {})[1 if here < there else -1] = place
        self.pairs = sorted(sides)
        if any(sorted(found) != [-1, 1] for found in sides.values()):
            raise ValueError("a pair does not lie on two faces of opposite sense")
        self.left = np.array([pair[0] for pair in self.pairs])
        self.right = np.array([pair[1] for pair in self.pairs])
        # When the whole number of a pair rises by one, the face that runs
        # along it from its second unit gains a turn and the other loses it.
        self.gains = [sides[pair][-1] for pair in self.pairs]
        self.loses = [sides[pair][1] for pair in self.pairs]
        self.held = clocks(system)
        self.whole = np.floor(self.held[self.left] - self.held[self.right] + 0.5)
        self.pace = 1.0 / system.period
        self.time = self.latest = 0.0
        self.winding = face_windings(self.held, self.faces)
        self.carries, self.reach = Counter(), Counter()
        self.missed = self.forked = 0
        self.places, self.at = [], {}
        for face, value in enumerate(self.winding):
            if value:
                self._begin(face, value, "stands")

    def _begin(self, face, sense, how):
        self.at[face] = len(self.places)
        self.places.append(
            {
                "sense": sense,
                "begins": how,
                "from": [self.time, face],
                "ends": "rests",
                "hops": 0,
                "way": 0,
                "farthest": 0,
                "face": face,
            }
        )
        return self.at[face]

    def _move(self, source, target):
        index = self.at.pop(source)
        self.at[target] = index
        place = self.places[index]
        place["hops"] += 1
        place["way"] += apart(source, target)
        place["face"] = target
        place["farthest"] = max(place["farthest"], apart(place["from"][1], target))

    def _carry(self, source, target, when):
        """One turn leaves the face ``source`` and reaches the face ``target``."""
        down, up = self.winding[source], self.winding[target]
        self.winding[source], self.winding[target] = down - 1, up + 1
        if down == 0 and up == 0:
            kind = "made"
            first = self._begin(target, 1, "made")
            second = self._begin(source, -1, "made")
            self.places[first]["with"] = second
            self.places[second]["with"] = first
        elif down == 1 and up == -1:
            kind = "undone"
            first, second = self.at.pop(source), self.at.pop(target)
            for index, other, face in (
                (first, second, source),
                (second, first, target),
            ):
                place = self.places[index]
                place["ends"], place["to"], place["met"] = (
                    "undone",
                    [self.time, face],
                    other,
                )
        elif down == 1 and up == 0:
            kind = "hop"
            self._move(source, target)
        elif down == 0 and up == -1:
            kind = "hop"
            self._move(target, source)
        else:
            raise ValueError("a face would hold two turns")
        self.latest = self.time
        self.carries[f"{kind} {when}"] += 1
        self.reach[f"{kind} {apart(source, target)}"] += 1

    def _chains(self, crossings, when):
        """The carries of the crossings of one time, chain by chain."""
        root = {}

        def find(face):
            while root.setdefault(face, face) != face:
                root[face] = root[root[face]]
                face = root[face]
            return face

        moved = []
        for pair, turn in crossings:
            target, source = self.gains[pair], self.loses[pair]
            if turn < 0:
                target, source = source, target
            root[find(target)] = find(source)
            moved.append((source, target))
        chains = {}
        for source, target in moved:
            change = chains.setdefault(find(source), Counter())
            change[target] += 1
            change[source] -= 1
        for change in chains.values():
            targets = [face for face in sorted(change) for _ in range(change[face])]
            sources = [face for face in sorted(change) for _ in range(-change[face])]
            self.forked += len(targets) > 1
            for target in targets:
                source = min(sources, key=lambda face: apart(face, target))
                sources.remove(source)
                self._carry(source, target, when)

    def _pass(self, after, start, end, when):
        """Carry every count clock to ``after`` and read the crossings.

        The count clocks are carried at one pace from their values to
        ``after``, and the crossings are read in the order in which that
        passage meets them: those that it meets together are of one time.
        """
        before = self.held[self.left] - self.held[self.right]
        reached = after[self.left] - after[self.right]
        whole = np.floor(reached + 0.5)
        found = []
        for pair in np.nonzero(whole != self.whole)[0]:
            turn = 1 if whole[pair] > self.whole[pair] else -1
            for index in range(int(abs(whole[pair] - self.whole[pair]))):
                edge = self.whole[pair] + turn * (index + 0.5)
                share = (edge - before[pair]) / (reached[pair] - before[pair])
                found.append((float(share), int(pair), turn))
        found.sort()
        first = 0
        while first < len(found):
            last = first + 1
            while last < len(found) and found[last][0] - found[last - 1][0] <= TOGETHER:
                last += 1
            self.time = start + found[first][0] * (end - start)
            self._chains(
                [(pair, turn) for _share, pair, turn in found[first:last]], when
            )
            first = last
        self.held, self.whole, self.time = after, whole, end

    def instant(self, system, elapsed):
        """Read one instant of the model, ``elapsed`` after the last one.

        The count clocks first run for ``elapsed`` at the paces that the
        units held, and then jump to their values after the instant.
        """
        start, end = self.time, self.time + elapsed
        self._pass(self.held + self.pace * elapsed, start, end, "between")
        held = clocks(system)
        self._pass(held, end, end, "at an instant")
        self.pace = 1.0 / system.period
        self.missed += face_windings(held, self.faces) != self.winding

    def ended(self):
        """The places, each with the face at which it rests or was undone."""
        for place in self.places:
            face = place.pop("face")
            place.setdefault("to", [self.time, face])
            place["ends at"] = apart(place["from"][1], place["to"][1])
        return self.places


def watched(
    pairs,
    order,
    gaps,
    low,
    full,
    write,
    part,
    push,
    faces,
    wait=wind.WAIT,
    more=wind.MORE,
):
    """A settled torus pushed and followed, carry by carry, to rest.

    The medium is prepared in its state and the forms of its part ``part``
    are lowered by the share ``push`` just after that part has emitted, as
    in ``pushed`` of the reading of the windings. It is followed over
    ``wait`` cycles at a time, up to ``more`` times, until it rests. Returns
    whether the medium came to rest and kept its cut, the periods followed,
    the windings of its faces before the push, at the end and as its lags
    give them at rest, the carries, the time of the last one and the
    places. Times are in periods of the medium before the push.
    """
    size = len(low)
    period = float(np.sum(gaps))
    system, state, turn = passing.opened(pairs, order, gaps, low, full, write, part)
    state = np.array(state, dtype=float) + passing.lowered(system, state, turn[0], push)
    follower = Follower(system, faces)
    before = list(follower.winding)
    found, clock, rest = None, 0.0, False
    for _ in range(more):
        instants = []
        for _ in range(wait * len(order)):
            elapsed, fired, state = system.event(state)
            clock += elapsed
            follower.instant(system, elapsed)
            units._note(instants, clock, elapsed, fired)
        found = times.stretch(instants[len(instants) // 2 :], size)
        rest = found["kind"] == "one" or (
            "gaps" in found and found["width"] <= wind.NEARLY
        )
        if rest:
            break
    lags = None
    if rest:
        lags = [0] * len(faces)
        if "lags" in found:
            lags = wind.windings(found["lags"], faces)
    places = follower.ended()
    for place in places:
        place["from"][0] /= period
        place["to"][0] /= period
    kinds = Counter(f"{place['begins']} and {place['ends']}" for place in places)
    return {
        "push": push,
        "part": part,
        "rest": rest,
        "cut": sorted(found["parts"]) == sorted(sorted(group) for group in order),
        "periods": clock / period,
        "before": before,
        "after": list(follower.winding),
        "lags": lags,
        "carries": dict(follower.carries),
        "reach": dict(follower.reach),
        "latest": follower.latest / period,
        "forked": follower.forked,
        "missed": follower.missed,
        "kinds": dict(kinds),
        "places": places if len(places) <= LISTED else None,
    }


def read_torus(full, write, kind, seed, sizes=PUSHES):
    """One run of the torus, and each part of a settled one pushed and followed.

    A settled run stores its state: its pairs, its order, its gaps and the
    rates of its units after their emissions.
    """
    graph, _cycles, faces = wind.torus()
    found = wind.run_on(graph, full, write, kind, seed)
    read = {"kind": found["kind"], "parts": len(found["parts"])}
    if found["kind"] != "settled":
        return read
    low = np.asarray(found["low"], float)
    for key in ("pairs", "order", "gaps", "low"):
        read[key] = found[key]
    read["faces"] = wind.windings(found["lags"], faces)
    read["pushes"] = [
        watched(
            found["pairs"],
            found["order"],
            found["gaps"],
            low,
            full,
            write,
            part,
            push,
            faces,
        )
        for part in range(len(found["order"]))
        for push in sizes
    ]
    return read


def tasks():
    """The declared reading: the runs of the torus of the reading of the windings."""
    return [
        (full, write, kind, seed)
        for full in wind.FULL
        for write in wind.SHARES
        for kind in units.KINDS
        for seed in wind.STARTS
    ]


def _cell(task):
    try:
        return task, read_torus(*task)
    except Exception as error:  # a run that breaks is recorded and not repeated
        return task, {"error": repr(error)}


def summary(pushes):
    """What a set of followed pushes shows of their carries and places."""
    count, carries, reach, kinds = Counter(), Counter(), Counter(), Counter()
    latest, lives, undone = [], [], Counter()
    ends, far, came = Counter(), Counter(), Counter()
    for push in pushes:
        total = sum(push["carries"].values())
        count["pushes"] += 1
        count["cut kept"] += push["cut"]
        count["windings kept"] += push["before"] == push["after"]
        count["with a carry"] += bool(total)
        count["windings kept, with a carry"] += bool(total) and (
            push["before"] == push["after"]
        )
        carries.update(push["carries"])
        reach.update(push["reach"])
        kinds.update(push["kinds"])
        if total:
            latest.append(push["latest"])
        for place in push["places"] or ():
            if place["ends"] != "undone":
                held = ends if place["begins"] == "stands" else came
                held[place["ends at"]] += 1
                if place["begins"] == "stands":
                    far[place["farthest"]] += 1
                continue
            other = push["places"][place["met"]]
            if place["begins"] == "made":
                lives.append(place["to"][0] - place["from"][0])
            if place["sense"] > 0:
                first, second = sorted((place["begins"], other["begins"]))
                name = f"{first} with {second}"
                if place.get("with") == place["met"]:
                    name += ", the two made together"
                undone[name] += 1
    found = dict(count)
    found["carries"] = dict(sorted(carries.items()))
    found["carries by the faces between their ends"] = dict(sorted(reach.items()))
    found["places"] = dict(sorted(kinds.items()))
    found["pairs undone"] = dict(sorted(undone.items()))
    for name, held in (
        ("faces from its start of a place that stands and rests", ends),
        ("faces from its start, at the farthest, of such a place", far),
        ("faces from where it was made of a place that rests", came),
    ):
        found[name] = dict(sorted(held.items()))
    for name, values in (
        ("periods to the last carry", latest),
        ("periods that a made place lasts before it is undone", lives),
    ):
        if values:
            found[name] = [min(values), statistics.median(values), max(values)]
    return found


def criteria(pushes):
    """The five declared regularities over a set of followed pushes.

    Each gives the cases that agree, the cases read and whether it holds.
    """
    rest = [push for push in pushes if push["rest"]]
    told = [push for push in rest if None not in push["lags"]]
    carried = [push for push in rest if push["carries"]]
    hops = Counter()
    for push in rest:
        for name, count in push["reach"].items():
            kind, reach = name.split()
            if kind == "hop":
                hops[int(reach)] += count
    followed = sum(push["missed"] == 0 for push in pushes)
    agree = sum(push["lags"] == push["after"] for push in told)
    hopped = sum(
        any(name.startswith("hop") for name in push["carries"]) for push in carried
    )
    far = sum(count for reach, count in hops.items() if reach >= 2)
    total = sum(hops.values())
    kept = [
        place
        for push in rest
        for place in push["places"] or ()
        if place["begins"] == "stands" and place["ends"] == "rests"
    ]
    elsewhere = sum(place["ends at"] > 0 for place in kept)
    return {
        "M1 the windings followed are those read anew at every instant": [
            followed,
            len(pushes),
            bool(pushes) and followed == len(pushes),
        ],
        "M2 at rest the windings followed are those of the lags": [
            agree,
            len(told),
            bool(told) and agree == len(told),
        ],
        "M3 one push in four or more that carries holds a hop": [
            hopped,
            len(carried),
            bool(carried) and 4 * hopped >= len(carried),
        ],
        "M4 one hop in four or more reaches two faces or more": [
            far,
            total,
            bool(total) and 4 * far >= total,
        ],
        "M5 one place in ten or more that stands and rests does so at another face": [
            elsewhere,
            len(kept),
            bool(kept) and 10 * elsewhere >= len(kept),
        ],
    }


def regularities(results):
    """The declared regularities of the moves over ``results``."""
    runs = [(task, outcome) for task, outcome in results if "error" not in outcome]
    found = {"runs": len(results), "broken": len(results) - len(runs)}
    found["kinds of the runs"] = dict(
        Counter(outcome["kind"] for _task, outcome in runs)
    )
    settled = [outcome for _task, outcome in runs if outcome["kind"] == "settled"]
    pushes = [push for outcome in settled for push in outcome["pushes"]]
    rest = [push for push in pushes if push["rest"]]
    found["pushes"] = len(pushes)
    found["pushes that come to rest"] = len(rest)
    found["pushes at rest whose lags leave a face untold"] = sum(
        None in push["lags"] for push in rest
    )
    found["pushes with a chain of more than two ends"] = sum(
        bool(push["forked"]) for push in pushes
    )
    found["pushes at rest whose places are not listed"] = sum(
        push["places"] is None for push in rest
    )
    found.update(criteria(pushes))
    for size in sorted({push["push"] for push in pushes}):
        found[f"push {size}, at rest"] = summary(
            [push for push in rest if push["push"] == size]
        )
    found["not at rest"] = summary([push for push in pushes if not push["rest"]])
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out")
    parser.add_argument("--read")
    parser.add_argument("--workers", type=int, default=6)
    arguments = parser.parse_args()
    if arguments.read:
        found = regularities(times.load(arguments.read))
        print(json.dumps(found, indent=1, default=lambda value: value.item()))
        return
    with (
        ProcessPoolExecutor(arguments.workers) as pool,
        open(arguments.out, "w", encoding="utf-8") as lines,
    ):
        for task, outcome in pool.map(_cell, tasks(), chunksize=1):
            lines.write(json.dumps([task, outcome]) + "\n")
            lines.flush()


if __name__ == "__main__":
    main()
