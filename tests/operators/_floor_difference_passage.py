"""The passage of a difference through the rules of the law, and its reading.

Two runs of the law that differ by little are compared at the same events.
A *difference* holds, for the second run less the first, the forms, the
relations, the ages and the periods at an event, each read at the instant
that the event has in its own run, and the difference of that instant. An
age is the time since the last emission of a unit.

``Passage`` carries differences along a run of ``StageRelationModel`` by
the passage that the chapter derives for each rule of the law:

- the flow between two instants, with the relations held, which shrinks a
  difference of forms and turns a difference of a relation into one;
- the emission of the unit at its level, which sets the instant: it removes
  the part of a difference that lies along the fall of the forms and makes
  of it a difference of instant;
- the emissions that a wave opens, which take that instant and pass the
  forms as they are;
- the write of a relation, which keeps one less the share of its difference
  and takes the share of that of its goal, read on two stages and on two
  periods;
- the taking of a period, which copies the difference of an age, and its
  refusal, which erases it.

Where the law has a corner the passage takes its two sides: units at one
stage or at one period move apart whichever comes first, and of several
units at their level the first one sets the instant. The passage holds
while both runs make the same emissions in the same order.

A difference is carried in one of two ways. A *small* one is carried by the
passage as it stands, which is homogeneous: its size is free, and it can be
brought to a norm of one after every event to read how fast it grows. A
*sized* one has the size of the difference between two given runs. For it
the flow and the emission at the level pass to first order, the units that
stand near their level at an instant count with the distance at which they
stand, and the write and the taking of a period are read as they are on the
moved stages and periods, corners and gates included.

``pair_pull`` and ``pair_slope`` give, to first order in a held relation,
the map of the lag of two units of one rate that do not emit as one, and
``written_slope`` the same when the relation is written at a share of one.

``twin`` runs a stretch again from an opening with its forms moved, and
``run`` reads on one run of a grid the stretch, its twin and the passage.
No engine code runs.

``python -m tests.operators._floor_difference_passage --out runs.jsonl``
runs the declared grids once, and ``--read runs.jsonl`` prints their
regularities.
"""

import argparse
import copy
import json
import math
import statistics
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from tests.operators import _floor_domain_units as units
from tests.operators import _floor_emission_model as model
from tests.operators import _floor_gated_words as gate
from tests.operators import _floor_sparse_media as sparse
from tests.operators import _floor_stage_units as stage
from tests.operators._floor_pressure_sweep import EVENTS_RATIO, MEDIA, start, weighted
from tests.operators._floor_resonant_relation_sweep import rates_of

GATE = gate.GATE
# Margin under which a unit stands at its level with the one that sets the
# instant, and distance under which two stages or two periods are one.
TIE, CORNER = 1e-11, 1e-9
# Margin within which a unit of an instant is read with its distance to its
# level, for a sized difference.
REACH = 1e-3
# Every form moves by this or less at the opening of a twin, and the
# passage is set against the twin while their instants differ by less.
MOVED, SMALL = 1e-8, 1e-6
# A twin keeps the instants of its stretch within ten times what moved it,
# and departs from them beyond a thousand times.
KEEPS, DEPARTS = 10.0 * MOVED, 1000.0 * MOVED
# A small difference grows over a stretch when it ends a thousand times
# larger, and the passage gives a twin when it stands within this of it.
GROWS, WITHIN = math.log(1000.0), 0.02
# Nine runs in ten.
MOST = 0.9
# Difference of instants under which a twin is not read against the passage:
# the rounding of two runs reaches it.
FLOOR = 1e-9
# What the write passes in each of the four differences that a run carries.
ENTRIES = {
    "all": (True, True),
    "no stage": (False, True),
    "no rhythm": (True, False),
    "held": (False, False),
}
# Seed of the direction in which the forms move.
DIRECTION = 5


def pair_pull(lag):
    """Pull of a held relation on the lag of two units of one rate.

    ``lag`` is the share of a period by which the second unit emits after
    the first. To first order in the relation ``b`` the lag falls by ``b``
    times this at every cycle. A unit that the other has just passed emits
    sooner, because its level reads the form of the other, and falls more
    slowly while that form stands above its own.
    """

    def sooner(share):
        ahead = math.exp(1.0 - share)
        level = (1.0 - math.exp(-1.0)) * (ahead - 1.0)
        return level + 1.0 - (1.0 - share) * math.exp(-share) - share * ahead

    return sooner(lag) - sooner(1.0 - lag)


def pair_slope(lag, relation, width=1e-6):
    """Factor by which one cycle enlarges a difference of the lag of a pair."""
    fall = (pair_pull(lag + width) - pair_pull(lag - width)) / (2.0 * width)
    return 1.0 - relation * fall


def written_slope(lag, full, gate=GATE):
    """The factor of ``pair_slope`` when the write follows the lag.

    At a share of one the relation of the pair is ``full`` times the weight
    of its lag, inside the quarter turn. A larger lag then also weakens the
    relation that closes it, which adds the pull over the gate to the slope.
    """
    weight = 1.0 - lag / gate
    held = pair_slope(lag, 1.0) - 1.0
    return 1.0 + full * (weight * held + pair_pull(lag) / gate)


class Difference:
    """A difference between two runs, carried at the same events.

    ``stage`` and ``rhythm`` say whether the write passes what it reads on
    the stages and on the periods: with both off the relations are held as
    the first run wrote them. ``growth`` adds the logarithm of every
    rescaling, and ``clock`` the difference of the instant. ``sized`` says
    that the difference has the size of that between two given runs.
    """

    def __init__(self, size, pairs, *, stage=True, rhythm=True, sized=False):
        self.forms, self.relations = np.zeros(size), np.zeros(pairs)
        self.ages, self.periods = np.zeros(size), np.zeros(size)
        self.stage, self.rhythm, self.sized = stage, rhythm, sized
        self.clock = self.growth = 0.0

    def norm(self):
        parts = (self.forms, self.relations, self.ages, self.periods)
        return math.sqrt(sum(float(part @ part) for part in parts))

    def rescale(self):
        """Bring the difference to a norm of one and note what it had."""
        norm = self.norm()
        if norm == 0.0:
            self.growth = -math.inf
            return
        self.growth += math.log(norm)
        for part in (self.forms, self.relations, self.ages, self.periods):
            part /= norm


class Passage:
    """Differences carried along a run of ``StageRelationModel``."""

    def __init__(self, system):
        self.system = system
        size, pairs = len(system.nodes), len(system.pairs)
        self.left = np.array([pair[0] for pair in system.pairs], dtype=int)
        self.right = np.array([pair[1] for pair in system.pairs], dtype=int)
        self.incidence = np.zeros((size, pairs))
        self.incidence[self.left, np.arange(pairs)] = 1.0
        self.incidence[self.right, np.arange(pairs)] = -1.0
        self.level = model.FLOOR - system.sink
        # Units at their level together, and the slowest approach, by event.
        self.tied, self.slowest = 0, math.inf

    def difference(self, **entry):
        return Difference(len(self.system.nodes), len(self.system.pairs), **entry)

    def event(self, state, differences):
        """One event of the model, and every difference carried through it."""
        system = self.system
        between = system.between.copy()
        last, period, clock = system.last.copy(), system.period.copy(), system.clock
        # The gate reads the period that a unit has alone before the event:
        # an exchange of capacity moves it once the instant has closed.
        own = np.array(system.own, dtype=float)
        if np.isnan(last).any():
            raise ValueError("a unit has not emitted yet")
        rates, sinks = system.intrinsic, system.sinks
        start = np.array(state, dtype=float) - system.sink
        # The flow in its modes, from the symmetric form of its generator.
        outward = np.diag(sinks + between.sum(axis=1)) - between
        root = np.sqrt(rates)
        values, turned = np.linalg.eigh(root[:, None] * outward * root[None, :])
        vectors, inverse = root[:, None] * turned, turned.T / root[None, :]
        elapsed, fired, after = system.event(state)
        decay = np.exp(-values * elapsed)
        modes = inverse @ start
        heights = vectors @ (decay * modes)
        velocity = -rates * (outward @ heights)
        carry = (vectors * decay) @ inverse
        # What a held difference of each relation makes of the forms.
        gap = (values[:, None] - values[None, :]) * elapsed
        near = np.abs(gap) < 1e-7
        safe = np.where(near, 1.0, gap)
        spread = (
            elapsed
            * decay[None, :]
            * np.where(near, 1.0 - 0.5 * gap, -np.expm1(-safe) / safe)
        )
        pushes = inverse @ (rates[:, None] * self.incidence)
        reads = (self.incidence.T @ vectors) * modes[None, :]
        answer = -vectors @ (pushes * (spread @ reads.T))
        # The units at their level: the first of them sets the instant.
        margin = outward @ heights - sinks * self.level
        leaders = np.nonzero(margin <= TIE)[0]
        if not len(leaders):
            leaders = np.array([int(margin.argmin())])
        self.tied += len(leaders) > 1
        slope = outward[leaders] @ velocity
        alone = rates[leaders] * sinks[leaders] ** 2 * self.level
        self.slowest = min(self.slowest, float((-slope / alone).min()))
        direct = self.incidence[leaders] * (self.incidence.T @ heights)[None, :]
        # What the write reads, on the memory held before the instant.
        age = clock + elapsed - last
        theta = age / period
        apart = theta[self.left] - theta[self.right]
        turn = np.abs(apart) % 1.0
        distance = np.minimum(turn, 1.0 - turn)
        side = np.sign(apart) * np.where(turn < 0.5, 1.0, -1.0)
        first = np.maximum(0.0, 1.0 - distance / system.gate)
        ahead, behind = period[self.left], period[self.right]
        long, short = np.maximum(ahead, behind), np.minimum(ahead, behind)
        lag = 1.0 - short / long
        second = np.maximum(0.0, 1.0 - lag / system.gate)
        if not system.rhythm:
            second = np.ones_like(second)
        emitted = np.zeros(len(rates), dtype=bool)
        emitted[list(fired)] = True
        written = emitted[self.left] | emitted[self.right]
        taken = emitted & (
            (system.band is None) | (age >= (1.0 - (system.band or 0.0)) * own)
        )
        scale = np.array([system.scale(pair) for pair in system.pairs])
        goal = scale * first * second
        # The units of the instant that stood within reach of their level.
        falls = outward @ velocity
        close = np.nonzero(emitted & (margin <= REACH) & (falls < 0.0))[0]
        lifts = self.incidence[close] * (self.incidence.T @ heights)[None, :]
        for found in differences:
            moved = carry @ found.forms + answer @ found.relations
            if found.sized:
                # The margin of the leader is the residual of the event of the
                # model, about 1e-15, and a sized difference adds it each time.
                lift = outward[close] @ moved + lifts @ found.relations
                wait = float(((margin[close] + lift) / -falls[close]).min())
            else:
                lift = outward[leaders] @ moved + direct @ found.relations
                wait = float((-lift / slope).min())
            forms = moved + velocity * wait
            ages = found.ages + wait
            found.clock += wait
            if found.sized:
                self._read(
                    found, forms, ages, age, period, goal, written, emitted, taken, own
                )
                continue
            stages = (ages - theta * found.periods) / period
            across = stages[self.left] - stages[self.right]
            farther = np.where(distance < CORNER, np.abs(across), side * across)
            passed = np.zeros_like(farther)
            if found.stage:
                passed += np.where(distance < system.gate, -farther / system.gate, 0.0)
                passed *= second
            if found.rhythm and system.rhythm:
                slower = np.where(
                    ahead <= behind,
                    found.periods[self.left] * long - short * found.periods[self.right],
                    found.periods[self.right] * long - short * found.periods[self.left],
                )
                lagging = np.where(
                    np.abs(ahead - behind) < CORNER * long,
                    np.abs(found.periods[self.left] - found.periods[self.right]) / long,
                    -slower / long**2,
                )
                passed += first * np.where(
                    lag < system.gate, -lagging / system.gate, 0.0
                )
            found.relations = np.where(
                written,
                (1.0 - system.step) * found.relations + system.step * scale * passed,
                found.relations,
            )
            found.periods = np.where(emitted, np.where(taken, ages, 0.0), found.periods)
            found.forms, found.ages = forms, np.where(emitted, 0.0, ages)
        return elapsed, fired, after

    def _read(
        self, found, forms, ages, age, period, goal, written, emitted, taken, before
    ):
        """The write and the period of a sized difference, read as they are.

        ``before`` holds the period that each unit had alone before the event,
        which the gate reads. A unit that refuses holds the one of after it.
        """
        system = self.system
        gate, own = system.gate, system.own
        other, held = age + ages, period + found.periods
        theta = other / held
        turn = np.abs(theta[self.left] - theta[self.right]) % 1.0
        read = np.maximum(0.0, 1.0 - np.minimum(turn, 1.0 - turn) / gate)
        if system.rhythm:
            ahead, behind = held[self.left], held[self.right]
            lag = 1.0 - np.minimum(ahead, behind) / np.maximum(ahead, behind)
            read = read * np.maximum(0.0, 1.0 - lag / gate)
        scale = np.array([system.scale(pair) for pair in system.pairs])
        found.relations = np.where(
            written,
            (1.0 - system.step) * found.relations + system.step * (scale * read - goal),
            found.relations,
        )
        takes = emitted & (
            (system.band is None) | (other >= (1.0 - (system.band or 0.0)) * before)
        )
        found.periods = np.where(
            emitted,
            np.where(takes, other, own) - np.where(taken, age, own),
            found.periods,
        )
        found.forms, found.ages = forms, np.where(emitted, 0.0, ages)


def opening(medium, full, step, kind, begin, gated=False):
    """The model of a run of the grids at the opening of its stretch.

    Returns it with its forms and its parts over the last window. With
    ``gated`` the grammar gates the write and every emitter executes
    Coherence after its Emission.
    """
    relation, seed = begin
    if gated:
        system, size = gate._model(medium, full, step, kind, True, rest=True)
    else:
        graph = MEDIA[medium]()
        size = graph.number_of_nodes()
        system = stage.StageRelationModel(
            weighted(graph, full if relation == "full" else 0.0),
            full=full,
            step=step,
            intrinsic=rates_of(size, tuple(kind)),
            ratio=EVENTS_RATIO,
            record=False,
            band=GATE,
            rhythm=True,
        )
    state, last, clock = start(size, seed), [], 0.0
    for window in range(units.WINDOWS):
        for _ in range(units.WINDOW * size):
            elapsed, targets, state = system.event(state)
            if window == units.WINDOWS - 1:
                clock += elapsed
                units._note(last, clock, elapsed, targets)
        system.close_window()
    return system, state, units.together(last, size)


def stretch(system, state, events, carried=None, differences=()):
    """A stretch of ``events`` events: its instants, and what the passage says.

    Returns the instant and the emitters of every event, the same with the
    events of one instant joined, and the difference of instant that the
    first of ``differences`` holds after each event. The others are brought
    to a norm of one after each event.
    """
    record, joined, told, clock = [], [], [], 0.0
    for _ in range(events):
        if carried is None:
            elapsed, targets, state = system.event(state)
        else:
            elapsed, targets, state = carried.event(state, differences)
            told.append(differences[0].clock)
            for found in differences[1:]:
                found.rescale()
        clock += elapsed
        record.append((clock, targets))
        units._note(joined, clock, elapsed, targets)
    return record, joined, told


def direction(size):
    """A share of ``MOVED`` for every form, between minus one and one."""
    return np.random.default_rng(DIRECTION).uniform(-1.0, 1.0, size)


def twin(system, state, events, moved, unit=None):
    """The stretch from a copy of ``system`` with its forms moved.

    ``moved`` is added to every form, or to that of ``unit`` when one is
    given.
    """
    other = np.array(state, dtype=float)
    if unit is None:
        other += moved
    else:
        other[unit] += moved
    return stretch(copy.deepcopy(system), other, events)


def _rhythms(joined, parts):
    times, whole = units.emissions(joined, parts)
    return [units.rhythm(found) for found in times], all(whole)


def apart(base, other, size):
    """How far the instants of a twin stand from those of its stretch.

    For every event of ``base``, the largest distance between its instant
    and the instant at which each of its units makes the same emission in
    ``other``, counted in the emissions of that unit: ``None`` from the
    first event one of whose emissions ``other`` does not have.
    """
    instants = [[] for _ in range(size)]
    for clock, fired in other:
        for unit in fired:
            instants[unit].append(clock)
    count, gaps = [0] * size, []
    for clock, fired in base:
        if any(count[unit] >= len(instants[unit]) for unit in fired):
            break
        gaps.append(max(abs(instants[unit][count[unit]] - clock) for unit in fired))
        for unit in fired:
            count[unit] += 1
    return gaps + [None] * (len(base) - len(gaps))


def run(medium, full, step, kind, begin, gated=False):
    """One run of the grids: its stretch, the twin of it and the passage.

    The twin moves every form, so that what it moves stands above the
    rounding of two runs in every part. The passage is carried for the law
    without the gate of the grammar: a sized difference from the forms that
    the twin moves, and four small ones in the same direction, one for each
    entry of ``ENTRIES``.
    """
    system, state, parts = opening(medium, full, step, kind, begin, gated)
    size = len(state)
    events = units.AFTER * units.WINDOW * size
    first = copy.deepcopy(system)
    carried, differences = None, []
    moved = MOVED * direction(size)
    if not gated:
        carried = Passage(first)
        seed = carried.difference(sized=True)
        seed.forms[:] = moved
        differences.append(seed)
        for stage_read, rhythm_read in ENTRIES.values():
            found = carried.difference(stage=stage_read, rhythm=rhythm_read)
            found.forms[:] = moved
            found.rescale()
            found.growth = 0.0
            differences.append(found)
    base, joined, told = stretch(first, state.copy(), events, carried, differences)
    other, joined_twin, _told = twin(system, state, events, moved)
    seen = apart(base, other, size)
    tenth = max(1, events // 10)
    rhythm, whole = _rhythms(joined, parts)
    rhythm_twin, whole_twin = _rhythms(joined_twin, parts)
    shifts = [
        abs(b / a - 1.0) if a and b else None for a, b in zip(rhythm, rhythm_twin)
    ]
    outcome = {
        "parts": [list(part) for part in parts],
        "events": events,
        "span": base[-1][0],
        "split": next(
            (place for place, (a, b) in enumerate(zip(base, other)) if a[1] != b[1]),
            None,
        ),
        "seen": [
            max((gap for gap in seen[at : at + tenth] if gap is not None), default=None)
            for at in range(0, events, tenth)
        ],
        "rhythm": rhythm,
        "twin": rhythm_twin,
        "whole": [whole, whole_twin],
        "moved": None if None in shifts else max(shifts, default=0.0),
    }
    if carried is not None:
        upto = next(
            (at for at, gap in enumerate(seen) if gap is None or gap > SMALL), events
        )
        window = range(max(0, upto - tenth), upto)
        outcome["small"] = [
            max((seen[place] for place in window), default=None),
            max((abs(told[place]) for place in window), default=None),
            upto,
            max(
                (
                    abs(seen[place] - abs(told[place])) / max(abs(told[place]), FLOOR)
                    for place in range(upto)
                ),
                default=None,
            ),
        ]
        outcome["growth"] = {
            name: found.growth for name, found in zip(ENTRIES, differences[1:])
        }
        outcome["tied"], outcome["slowest"] = carried.tied, carried.slowest
    return outcome


def tasks():
    """The runs of the declared grids, without the gate and with it."""
    grid = units.tasks(units.NAMES + sparse.NAMES)
    return [(*task, gated) for gated in (False, True) for task in grid]


def _cell(task):
    try:
        return task, run(*task)
    except Exception as error:  # a run that breaks is recorded and not repeated
        return task, {"error": repr(error)}


def kind_of(outcome):
    """Whether a twin keeps the instants of its stretch, drifts or departs."""
    largest = max(gap for gap in outcome["seen"] if gap is not None)
    if largest > DEPARTS:
        return "departs"
    return "keeps" if largest <= KEEPS else "drifts"


def _share(count, total):
    return [int(count), int(total), bool(total and count >= MOST * total)]


def _by(runs, place):
    """Runs that keep, drift and depart for every value of one entry of a task."""
    table = {}
    for task, outcome in runs:
        table.setdefault(str(task[place]), Counter())[kind_of(outcome)] += 1
    return {
        key: [found["keeps"], found["drifts"], found["departs"]]
        for key, found in table.items()
    }


def regularities(results, known=()):
    """The declared regularities over ``results``, a list of task and outcome.

    ``known`` lists runs, without their last entry, that were read before the
    declared runs: the regularities of the passage are read again without
    them.
    """
    runs = [(task, outcome) for task, outcome in results if "error" not in outcome]
    read = {"runs": len(results), "broken": len(results) - len(runs)}
    seen = {json.dumps(list(task)) for task in known}
    if seen:
        fresh = [
            (task, outcome)
            for task, outcome in runs
            if not task[5] and json.dumps(list(task[:5])) not in seen
        ]
        read["the passage without the runs read before"] = {
            "runs": len(fresh),
            **_passage(fresh),
        }
    for gated in (False, True):
        mine = [(task, outcome) for task, outcome in runs if bool(task[5]) == gated]
        found = {"runs": len(mine)}
        kinds = Counter(kind_of(outcome) for _task, outcome in mine)
        found["keeps, drifts, departs"] = [
            kinds["keeps"],
            kinds["drifts"],
            kinds["departs"],
        ]
        for name, place in (("medium", 0), ("kappa", 1), ("share", 2)):
            found[f"by {name}"] = _by(mine, place)
        for name, media in (("complete", units.NAMES), ("few pairs", sparse.NAMES)):
            some = [(task, outcome) for task, outcome in mine if task[0] in media]
            found[f"by share, {name}"] = _by(some, 2)
        away = [outcome for _task, outcome in mine if kind_of(outcome) == "departs"]
        shifts = sorted(
            outcome["moved"] for outcome in away if outcome["moved"] is not None
        )
        found["rhythms of the twins that depart"] = {
            "runs": len(away),
            "a part breaks": sum(outcome["moved"] is None for outcome in away),
            "median": statistics.median(shifts) if shifts else None,
            "largest": shifts[-1] if shifts else None,
            "beyond 0.001": sum(shift > 1e-3 for shift in shifts),
            "beyond 0.01": sum(shift > 1e-2 for shift in shifts),
        }
        calm = [
            outcome["moved"]
            for _task, outcome in mine
            if kind_of(outcome) != "departs" and outcome["moved"] is not None
        ]
        found["largest shift of a rhythm of a twin that does not depart"] = max(
            calm, default=None
        )
        if not gated:
            found.update(_passage(mine))
        read["gated" if gated else "free"] = found
    return read


def _passage(mine):
    """The regularities of the passage over the runs without the gate."""
    found = {}
    close = [
        outcome["small"][3] is not None and outcome["small"][3] <= WITHIN
        for _task, outcome in mine
    ]
    found["T1 the passage gives the twin"] = _share(sum(close), len(mine))
    worst = [outcome["small"][3] for _task, outcome in mine if outcome["small"][3]]
    found["largest distance of the passage from a twin"] = max(worst, default=None)
    named = [
        (outcome["growth"]["all"] > GROWS) == (kind_of(outcome) == "departs")
        for _task, outcome in mine
    ]
    found["T2 the passage names the twins that depart"] = _share(sum(named), len(mine))
    grows = {
        name: [outcome["growth"][name] > GROWS for _task, outcome in mine]
        for name in ENTRIES
    }
    found["runs in which the passage grows"] = {
        name: sum(flags) for name, flags in grows.items()
    }
    full = [task[2] == 1.0 for task, _outcome in mine]
    held = sum(flag and whole for flag, whole in zip(grows["held"], full))
    found["T3 at a share of one nothing grows with the relations held"] = [
        held,
        sum(full),
        bool(sum(full) and held < (1.0 - MOST) * sum(full)),
    ]
    both = sum(
        a and b and whole for a, b, whole in zip(grows["all"], grows["no stage"], full)
    )
    whole_grows = sum(a and whole for a, whole in zip(grows["all"], full))
    found["T3 at a share of one nothing grows without the reading of the stage"] = [
        both,
        whole_grows,
        bool(whole_grows and both < (1.0 - MOST) * whole_grows),
    ]
    slow_grows = sum(a and not whole for a, whole in zip(grows["all"], full))
    slow_held = sum(
        a and b and not whole for a, b, whole in zip(grows["all"], grows["held"], full)
    )
    found["T4 at a slower share the relations held enlarge"] = [
        slow_held,
        slow_grows,
        bool(slow_grows and 2 * slow_held >= slow_grows),
    ]
    table = {}
    for task, outcome in mine:
        entry = table.setdefault(str(task[2]), {name: [] for name in ENTRIES})
        for name in ENTRIES:
            entry[name].append(outcome["growth"][name])
    found["median growth by share"] = {
        share: {name: statistics.median(values) for name, values in entry.items()}
        for share, entry in table.items()
    }
    found["runs with units at their level together"] = sum(
        outcome["tied"] > 0 for _task, outcome in mine
    )
    found["slowest approach of a level, over a unit alone"] = min(
        (outcome["slowest"] for _task, outcome in mine), default=None
    )
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out")
    parser.add_argument("--read")
    parser.add_argument("--known", help="runs read before, for --read")
    parser.add_argument("--workers", type=int, default=6)
    arguments = parser.parse_args()
    if arguments.read:
        known = ()
        if arguments.known:
            known = [task for task, _outcome in units.load(arguments.known)]
        found = regularities(units.load(arguments.read), known)
        print(json.dumps(found, indent=1))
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
