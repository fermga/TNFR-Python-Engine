"""The media that do not settle: their long cycles and what their places do.

A medium is settled when its emitters repeat with a cycle in which every
unit emits once, at intervals of one period. Some media of the law with the
exchange on the pairs do not settle: the intervals of a unit differ from one
emission to the next. Such a medium can still repeat itself after a *long
cycle*, a stretch after which its emitters and its gaps come back, in which
every unit emits the same whole number of times.

The count clocks of two units of a medium of one rhythm stay within a bound,
so a pair is crossed about as often in one sense as in the other: no turn
keeps going around a part. In a medium that repeats itself after a long
cycle every difference of two count clocks comes back, and so does every
winding: a place is on its face again after each long cycle, whatever it
does within it.

The module owns the long cycle of a stretch of instants, the following of a
medium in its stages with the follower of the places that wind, and the
declared reading of the media that do not settle of the reading of the
moves. Exact models only: no engine code runs.

``python -m tests.operators._floor_long_cycles --states moves.jsonl --out
runs.jsonl`` makes the declared reading once, on the runs that the reading
of the moves stored. ``--read runs.jsonl`` prints its regularities.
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
from tests.operators import _floor_winding_moves as moves
from tests.operators import _floor_windings as wind

# The gaps of a long cycle repeat within this share of a period.
REPEATS = 1e-9
# Emissions of every unit over which a medium is followed.
EMISSIONS = 2400
# What a carry does and when it falls, as the follower names them.
CARRIES = tuple(
    f"{kind} {when}"
    for kind in ("made", "undone", "hop")
    for when in ("between", "at an instant")
)
# Two halves of a stretch hold as many carries within this share and one.
STEADY = 0.2


def long_cycle(instants, period, repeats=REPEATS):
    """The least number of instants after which emitters and gaps repeat.

    ``instants`` holds a clock and the units that emitted at it. The
    stretch is read from its first third on, and a cycle is looked for up
    to a third of it. Returns the number of instants of the cycle and the
    largest miss of a gap over ``period``. Without a cycle the number is
    nothing, and what follows it is the least such miss with the number of
    instants that gives it, or nothing if the emitters never repeat.
    """
    names = {}
    fired = np.array(
        [names.setdefault(tuple(emitters), len(names)) for _clock, emitters in instants]
    )
    gaps = np.diff([clock for clock, _emitters in instants])
    third = len(instants) // 3
    nearest = None
    for lag in range(1, third + 1):
        if not np.array_equal(fired[third + lag :], fired[third:-lag]):
            continue
        miss = float(np.abs(gaps[third + lag :] - gaps[third:-lag]).max()) / period
        if miss <= repeats:
            return lag, miss
        if nearest is None or miss < nearest[0]:
            nearest = (miss, lag)
    return None, nearest


def stays(patterns, clocks, period):
    """The stays of a medium away from the windings that it holds most often.

    ``patterns`` gives the windings after every instant and ``clocks`` the
    time of the instant. Returns the number of patterns, how many of those
    of the second half of the instants are not found in the first, the
    share of the instants in the most frequent one, the number of stays
    away from it, and the least, the median and the largest of the periods
    from the start of one stay to the start of the next and of the periods
    that a stay lasts.
    """
    count = Counter(patterns)
    home = count.most_common(1)[0][0]
    half = len(patterns) // 2
    new = len(set(patterns[half:]) - set(patterns[:half]))
    starts, lasts, began = [], [], None
    for place, pattern in enumerate(patterns):
        if pattern != home and began is None and place:
            began = clocks[place]
            starts.append(began)
        elif pattern == home and began is not None:
            lasts.append((clocks[place] - began) / period)
            began = None
    between = [(later - sooner) / period for sooner, later in zip(starts, starts[1:])]

    def spread(values):
        if not values:
            return None
        return [min(values), statistics.median(values), max(values)]

    return {
        "patterns": len(count),
        "new": new,
        "home": count[home] / len(patterns),
        "stays": len(starts),
        "between": spread(between),
        "lasts": spread(lasts),
    }


def after_windows(full, share, kind, seed):
    """A run of the torus after the windows of the declared grids.

    Returns its model, its forms and the faces of the torus.
    """
    graph, _cycles, faces = wind.torus()
    system, size = wind.model_on(graph, full, share, kind)
    state = wind.start(size, seed)
    for _ in range(units.WINDOWS):
        for _ in range(units.WINDOW * size):
            _elapsed, _fired, state = system.event(state)
        system.close_window()
    return system, state, faces


def after_push(
    pairs, order, gaps, low, full, write, part, push, wait=wind.WAIT, more=wind.MORE
):
    """A settled torus pushed and left for the cycles of the reading of the moves.

    Returns its model and its forms after ``more`` stretches of ``wait``
    cycles, where that reading stops following a push that has not come to
    rest.
    """
    system, state, turn = passing.opened(pairs, order, gaps, low, full, write, part)
    state = np.array(state, dtype=float) + passing.lowered(system, state, turn[0], push)
    for _ in range(more * wait * len(order)):
        _elapsed, _fired, state = system.event(state)
    return system, state


def followed(system, state, faces, emissions=EMISSIONS):
    """A medium followed in its stages while every unit emits ``emissions`` times.

    Returns what the stretch shows of the medium, of its long cycle and of
    its places: the kind of the stretch, its parts, the spread of the
    intervals of a unit, the range of the difference of two counts, the
    rhythms, the largest stage at which a unit stands, the refusals of the
    gate and the most units that keep their own period at an instant; the
    carries, by what they do and by the faces between their ends, and
    those of each half of the stretch; the most turns that a pair carries
    in one sense over the other and the most crossings of one pair; the
    faces that wind at some instant, the stays of ``stays`` and the places,
    by how they begin and end. For a medium with a long cycle it also gives
    the instants and the emissions of a unit in it, and over the last one
    the carries, the faces that wind, whether the windings come back and
    the most turns that a pair carries.
    """
    size = len(system.nodes)
    follower = moves.Follower(system, faces)
    began, refusals = system.emitted.copy(), system.refusals
    instants, clock = [], 0.0
    carried, winds, wholes = [], [], [follower.whole.astype(np.int16)]
    stage, keepers = 0.0, 0
    crossings = np.zeros(len(follower.whole))
    while (system.emitted - began).min() < emissions:
        last, held, before = system.last.copy(), system.period.copy(), follower.whole
        elapsed, fired, state = system.event(state)
        clock += elapsed
        joins = bool(instants) and elapsed < units.SAME
        follower.instant(system, elapsed)
        units._note(instants, clock, elapsed, fired)
        stage = max(stage, float(((system.clock - last) / held).max()))
        keepers = max(keepers, int(np.sum(system.keeps)))
        crossings += np.abs(follower.whole - before)
        if joins:
            carried.pop(), winds.pop(), wholes.pop()
        carried.append([follower.carries[name] for name in CARRIES])
        winds.append(tuple(follower.winding))
        wholes.append(follower.whole.astype(np.int16))
    found = times.stretch(instants, size)
    rhythm = np.asarray(found["rhythm"], float)
    period = float(np.mean(1.0 / rhythm))
    clocks = [at for at, _emitters in instants]
    middle = int(np.searchsorted(clocks, 0.5 * (clocks[0] + clocks[-1])))
    total = sum(carried[-1])
    read = {
        "kind": found["kind"],
        "parts": sorted(len(part) for part in found["parts"]),
        "width": found["width"],
        "slack": found["slack"],
        "rhythms": [float(rhythm.min()), float(rhythm.max())],
        "periods": (clocks[-1] - clocks[0]) / period,
        "stage": stage,
        "refusals": int(system.refusals - refusals),
        "keepers": keepers,
        "missed": follower.missed,
        "forked": follower.forked,
        "carries": dict(follower.carries),
        "reach": dict(follower.reach),
        "halves": [sum(carried[middle]), total - sum(carried[middle])],
        "net": int(np.abs(wholes[-1] - wholes[0]).max()),
        "crossings": int(crossings.max()),
        "faces": sorted(
            {int(face) for found in set(winds) for face in np.flatnonzero(found)}
        ),
        "stays": stays(winds, clocks, period),
    }
    lag, miss = long_cycle(instants, period)
    read["cycle"] = None
    read["nearest"] = None
    if lag is None and miss is not None:
        read["nearest"] = [
            miss[1],
            miss[0],
            (clocks[-1] - clocks[-1 - miss[1]]) / period,
        ]
    if lag is not None:
        counts = np.zeros(size, dtype=int)
        for _clock, emitters in instants[-lag:]:
            counts[list(emitters)] += 1
        within = set(winds[-lag:])
        read["cycle"] = {
            "instants": lag,
            "emissions": [int(counts.min()), int(counts.max())],
            "periods": (clocks[-1] - clocks[-1 - lag]) / period,
            "miss": miss,
            "carries": {
                name: after - before
                for name, before, after in zip(CARRIES, carried[-1 - lag], carried[-1])
                if after != before
            },
            "returns": winds[-1 - lag] == winds[-1],
            "net": int(np.abs(wholes[-1] - wholes[-1 - lag]).max()),
            "faces": sorted(
                {int(face) for found in within for face in np.flatnonzero(found)}
            ),
        }
    places = follower.ended()
    read["places"] = dict(
        Counter(f"{place['begins']} and {place['ends']}" for place in places)
    )
    lives = sorted(
        (place["to"][0] - place["from"][0]) / period
        for place in places
        if place["begins"] == "made" and place["ends"] == "undone"
    )
    read["lives"] = [lives[0], statistics.median(lives), lives[-1]] if lives else None
    read["lasting"] = [
        [
            place["sense"],
            place["from"][1],
            place["to"][1],
            place["hops"],
            place["farthest"],
        ]
        for place in places
        if place["begins"] == "stands" and place["ends"] == "rests"
    ]
    return read


def read_run(full, share, kind, seed, emissions=EMISSIONS):
    """A run of the torus followed after its windows."""
    system, state, faces = after_windows(full, share, kind, seed)
    return followed(system, state, faces, emissions)


def read_push(pairs, order, gaps, low, full, write, part, push, emissions=EMISSIONS):
    """A settled torus pushed, left as in the reading of the moves, and followed."""
    _graph, _cycles, faces = wind.torus()
    low = np.asarray(low, float)
    system, state = after_push(pairs, order, gaps, low, full, write, part, push)
    return followed(system, state, faces, emissions)


def tasks(path):
    """The media that do not settle among the runs stored at ``path``.

    They are the runs of the reading of the moves that are moving, and the
    pushes of its settled runs that have not come to rest.
    """
    found = []
    for task, outcome in times.load(path):
        if "error" in outcome:
            continue
        full, write, kind, seed = task
        if outcome["kind"] == "moving":
            found.append(("run", [full, write, kind, seed], None))
        if outcome["kind"] != "settled":
            continue
        for push in outcome["pushes"]:
            if push["rest"]:
                continue
            state = [outcome[key] for key in ("pairs", "order", "gaps", "low")]
            found.append(
                ("push", [full, write, kind, seed, push["part"], push["push"]], state)
            )
    return found


def _cell(job):
    name, task, state = job
    try:
        if name == "run":
            full, write, kind, seed = task
            return [name, task], read_run(full, write, tuple(kind), seed)
        full, write, _kind, _seed, part, push = task
        return [name, task], read_push(*state, full, write, part, push)
    except Exception as error:  # a medium that breaks is recorded and not repeated
        return [name, task], {"error": repr(error)}


def steady(read):
    """Whether the two halves of a stretch hold as many carries."""
    first, second = read["halves"]
    return abs(first - second) <= STEADY * max(first, second) + 1


def criteria(media):
    """The five declared regularities over a set of media followed.

    Each gives the cases that agree, the cases read and whether it holds,
    or nothing where no case is read.
    """
    cycled = [read for read in media if read["cycle"]]
    carrying = [read for read in media if read["carries"]]
    counts = {
        "L1 the windings followed are those read anew at every instant": (
            sum(read["missed"] == 0 for read in media),
            media,
        ),
        "L2 no pair carries more turns in one sense than its bound": (
            sum(
                read["net"] <= read["slack"] + 2.0 * read["stage"] + 1.0
                for read in media
            ),
            media,
        ),
        "L3 after a long cycle every unit has emitted as often and every winding is back": (
            sum(
                len(set(read["cycle"]["emissions"])) == 1
                and read["cycle"]["returns"]
                and read["cycle"]["net"] == 0
                for read in cycled
            ),
            cycled,
        ),
        "L4 the windings of the second half were found in the first": (
            sum(read["stays"]["new"] == 0 for read in media),
            media,
        ),
        "L5 a medium that carries does so at one pace in its two halves": (
            sum(steady(read) for read in carrying),
            carrying,
        ),
    }
    return {
        name: [agree, len(cases), agree == len(cases) if cases else None]
        for name, (agree, cases) in counts.items()
    }


def summary(media):
    """What a set of media followed shows of their cycles and their carries."""
    count, cycles, carries, reach = Counter(), Counter(), Counter(), Counter()
    places, nets, crossings, paces = Counter(), [], [], []
    for read in media:
        total = sum(read["carries"].values())
        count["media"] += 1
        count["with units that keep their own period"] += read["keepers"] > 0
        count["with a carry"] += bool(total)
        count["with a face that winds at some instant"] += bool(read["faces"])
        count["with a place that stands through the stretch"] += bool(read["lasting"])
        nets.append(read["net"])
        crossings.append(read["crossings"])
        carries.update(read["carries"])
        reach.update(read["reach"])
        places.update(read["places"])
        if total and read["stays"]["between"]:
            paces.append(read["stays"]["between"][1])
        if not read["cycle"]:
            cycles["none"] += 1
            count["with a carry and no long cycle"] += bool(total)
            continue
        cycle = read["cycle"]
        cycles[f"{cycle['emissions'][1]} emissions of a unit"] += 1
        count["with a carry in its long cycle"] += bool(cycle["carries"])
        count["with a face that winds in its long cycle"] += bool(cycle["faces"])
    found = dict(count)
    found["long cycles"] = dict(sorted(cycles.items()))
    found["carries"] = dict(sorted(carries.items()))
    found["carries by the faces between their ends"] = dict(sorted(reach.items()))
    found["places"] = dict(sorted(places.items()))
    found["periods from one stay away to the next, at the median"] = sorted(paces)
    if media:
        found["most turns that a pair carries in one sense over the other"] = max(nets)
        found["most crossings of one pair"] = max(crossings)
    return found


def regularities(results):
    """The declared regularities of the media that do not settle."""
    media = [(name, read) for name, read in results if "error" not in read]
    found = {"media": len(results), "broken": len(results) - len(media)}
    found["stretches by kind"] = dict(Counter(read["kind"] for _name, read in media))
    found.update(criteria([read for _name, read in media]))
    for kind, title in (("run", "runs"), ("push", "pushes")):
        found[title] = summary([read for name, read in media if name[0] == kind])
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--states")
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
        for name, read in pool.map(_cell, tasks(arguments.states), chunksize=1):
            lines.write(json.dumps([name, read]) + "\n")
            lines.flush()


if __name__ == "__main__":
    main()
