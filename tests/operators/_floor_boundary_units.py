"""A domain as one unit that keeps the forms of its units, and its reading.

On a medium of few pairs the units at the boundary of a domain carry its
exchange with the outside, and the remesh that gives a domain one form and
one level misses its rhythm. A set that emits as one at a period, with no
relation outside, holds forms that are a function of the time since its
last emission and of that period: the two numbers of its memory. This module
owns those forms, the reduced law in which a part keeps them, the split that
leaves the units of a boundary as units, and the declared reading of the
grid of media that are not complete with those laws.

The *kept* law takes every part as one unit. Its content moves, each of its
units stands at that content plus the offset that the forms of the set give
it, and the part emits when the first of its units reaches the level of a
unit. The *free* law leaves as units those that have a pair outside their
part, and what is left of a part is one unit that reads the forms of the
whole part. On single units the model is the law itself, computed in another
arithmetic: the control of the reading.

Research evidence for the floor rule set; the set is not canonical. The
exact models run no engine code.

``python -m tests.operators._floor_boundary_units --out runs.jsonl`` runs
the declared reading once. ``--read runs.jsonl`` prints its regularities,
and with ``--first`` and the reading of the grid without the gate, whether
the exact stretch of every run is the one of that reading.
"""

import argparse
import json
import math
import statistics
from concurrent.futures import ProcessPoolExecutor

import networkx as nx
import numpy as np

from tests.operators import _floor_domain_units as units
from tests.operators import _floor_emission_model as model
from tests.operators import _floor_sparse_media as sparse
from tests.operators import _floor_stage_units as stage
from tests.operators._floor_pressure_sweep import EVENTS_RATIO, MEDIA
from tests.operators._floor_resonant_relation_model import set_at_rest, weight

GATE = sparse.GATE
NAMES = sparse.NAMES
LEVEL, BOOST, TURN = units.LEVEL, model.BOOST, sparse.TURN
# Largest error of a rhythm that a law is allowed, and the one above which
# the second computation of the law on the units names a run sensitive.
RHYTHM, SENSITIVE = units.RHYTHM, 0.001
LAWS = ("shaped", "kept", "free", "units")


def modes(rates, between):
    """Rates of decay and modes of the flow of a set with no relation outside.

    The units have unit sink conductances, the rates ``rates`` and the
    relations ``between``. Returns ``decay``, ``right`` and ``left``, with
    the generator of the flow of their heights above the sink equal to
    ``right @ diag(decay) @ left``.
    """
    rates, between = np.asarray(rates, float), np.asarray(between, float)
    stiff = np.eye(len(rates)) + np.diag(between.sum(axis=1)) - between
    root = np.sqrt(rates)
    values, vectors = np.linalg.eigh(root[:, None] * stiff * root[None, :])
    return -values, root[:, None] * vectors, vectors.T / root[None, :]


def forms_of(rates, between, period, since):
    """Heights of a set that emits as one at every ``period``, ``since`` the last.

    Above the sink, with no relation outside the set: the fixed point of its
    flow over one period followed by the rise of every unit, carried by that
    flow over the time ``since`` its last emission. No model runs.
    """
    decay, right, left = modes(rates, between)
    kick = left @ np.full(len(decay), BOOST)
    return right @ (kick * np.exp(decay * since) / -np.expm1(decay * period))


def boundary_split(parts, medium):
    """The split that leaves as units those with a pair outside their part.

    Returns the pieces and, for each, the part that it comes from. What is
    left of a part is one piece for each set of it that pairs of the medium
    join.
    """
    medium = np.asarray(medium, float)
    pieces = []
    for part in parts:
        inside = list(part)
        outward = medium[inside].sum(axis=1) - medium[np.ix_(inside, inside)].sum(
            axis=1
        )
        rest = [unit for unit, pairs in zip(inside, outward) if pairs == 0]
        graph = nx.Graph()
        graph.add_nodes_from(rest)
        graph.add_edges_from(
            (left, right)
            for left in rest
            for right in rest
            if left < right and medium[left, right]
        )
        found = [(unit,) for unit in inside if unit not in rest]
        found += [tuple(sorted(piece)) for piece in nx.connected_components(graph)]
        pieces += [(piece, tuple(part)) for piece in found]
    pieces.sort()
    return tuple(piece for piece, _home in pieces), tuple(home for _p, home in pieces)


class KeptFormsModel:
    """Pieces of a medium as units of the stage rule that keep their forms.

    ``pieces`` splits the units of ``medium``, which holds one where two
    units can relate. A piece has the sink conductance, the rate and the
    content of its reduced unit, one memory, and with another piece a
    relation whose goal is ``full`` times the pairs of the medium between
    them times the weight of their stages and of their periods. That
    relation is shared evenly by those pairs.

    Each unit of a piece stands at its content plus an offset: the one that
    it has in the forms of a set that emits as one at the period that the
    piece holds, at the time since its last emission. That set is the piece,
    or the wider set of ``parents`` that the piece is cut from. With ``rest``
    the forms are those of the set at rest alone, read at the stage of the
    piece. A piece emits when the first of its units reaches the level of a
    unit, and every unit of it rises.

    ``unopened`` counts the emissions of a piece at which the units at their
    level, by the relations inside it, do not open every other one.
    """

    def __init__(
        self,
        pieces,
        intrinsic,
        medium,
        *,
        full,
        step,
        relations,
        contents,
        last,
        period,
        band=None,
        rhythm=False,
        gate=GATE,
        parents=None,
        rest=False,
    ):
        self.pieces = tuple(tuple(piece) for piece in pieces)
        self.intrinsic = np.asarray(intrinsic, float)
        self.medium = np.asarray(medium, float)
        size, count = len(self.intrinsic), len(self.pieces)
        self.full, self.step, self.band = full, step, band
        self.rhythm, self.gate, self.rest = rhythm, gate, rest
        self.owner = np.empty(size, int)
        for place, piece in enumerate(self.pieces):
            self.owner[list(piece)] = place
        self.member = np.zeros((size, count))
        self.member[np.arange(size), self.owner] = 1.0
        self.count = self.member.T @ self.medium @ self.member
        np.fill_diagonal(self.count, 0.0)
        self.pairs = tuple(
            (left, right)
            for left in range(count)
            for right in range(left + 1, count)
            if self.count[left, right] > 0
        )
        self.between = np.array(relations, float)
        self.rate = np.array(
            [1.0 / (1.0 / self.intrinsic[list(piece)]).sum() for piece in self.pieces]
        )
        self.state = np.array(contents, float)
        self.clock = 0.0
        self.last, self.period = np.array(last, float), np.array(period, float)
        if np.isnan(self.last).any():
            raise ValueError("every piece needs the time of its last emission")
        self.breaks = self.refusals = self.unopened = 0
        if parents is None:
            parents = self.pieces
        self._tables(tuple(tuple(parent) for parent in parents))
        self._rewire()

    def _tables(self, parents):
        """Modes of the forms of every piece of several units, and its period alone."""
        size = len(self.intrinsic)
        several = [
            (place, list(piece), list(parent))
            for place, (piece, parent) in enumerate(zip(self.pieces, parents))
            if len(piece) > 1
        ]
        total = sum(len(whole) for _place, _inside, whole in several)
        self.decay, self.kick = np.zeros(total), np.zeros(total)
        self.mode_owner = np.zeros(total, int)
        self.offsets, self.own_rows = np.zeros((size, total)), np.zeros((size, total))
        self.inside = np.zeros((size, size))
        self.own = TURN / self.rate
        at = 0
        for place, inside, whole in several:
            number = len(inside)
            held = self.full * self.medium[np.ix_(inside, inside)]
            self.inside[np.ix_(inside, inside)] = held
            stiff = np.eye(number) + np.diag(held.sum(axis=1)) - held
            around = self.full * self.medium[np.ix_(whole, whole)]
            decay, right, left = modes(self.intrinsic[whole], around)
            share = self.rate[place] / self.intrinsic[inside]
            apart = (np.eye(number) - np.outer(np.ones(number), share)) @ right[
                [whole.index(unit) for unit in inside], :
            ]
            slots = list(range(at, at + len(whole)))
            self.decay[slots] = decay
            self.kick[slots] = left @ np.full(len(whole), BOOST)
            self.mode_owner[slots] = place
            self.offsets[np.ix_(inside, slots)] = apart
            self.own_rows[np.ix_(inside, slots)] = stiff @ apart
            self.own[place] = set_at_rest(self.intrinsic[whole], around, EVENTS_RATIO)[
                0
            ]
            at += len(whole)

    def amplitudes(self):
        """Amplitude of every mode of the forms of every piece, now."""
        own = self.mode_owner
        since, held = self.clock - self.last[own], self.period[own]
        if self.rest:
            since, held = since * self.own[own] / held, self.own[own]
        return self.kick * np.exp(self.decay * since) / -np.expm1(self.decay * held)

    def stages(self):
        """Stage of every piece now."""
        return (self.clock - self.last) / self.period

    def _rewire(self):
        """Rows of the units and of the contents on the present relations."""
        per = np.divide(
            self.between,
            self.count,
            out=np.zeros_like(self.between),
            where=self.count > 0,
        )
        unit = per[np.ix_(self.owner, self.owner)] * self.medium
        outside = unit.sum(axis=1)
        self._contents = self.member * (1.0 + outside)[:, None] - unit @ self.member
        self._modes = (
            self.own_rows + outside[:, None] * self.offsets - unit @ self.offsets
        )
        root = np.sqrt(self.rate)
        whole = self.member.T @ self._contents
        values, vectors = np.linalg.eigh(root[:, None] * whole * root[None, :])
        self._fall = values
        self._out, self._in = root[:, None] * vectors, vectors.T / root[None, :]
        self._forcing = self._in @ (-self.rate[:, None] * (self.member.T @ self._modes))

    def _settle(self):
        """Amplitudes and rates of the modes at the opening of an event."""
        own = self.mode_owner
        self._speed = self.decay.copy()
        if self.rest:
            self._speed *= self.own[own] / self.period[own]
        self._start = self.amplitudes()
        self._total = self._speed[None, :] + self._fall[:, None]
        self._plain = self._total.size == 0 or np.abs(self._total).min() > 1e-5
        if self._plain:
            self._ratio = self._forcing / self._total

    def flow(self, time):
        """Contents and amplitudes after ``time`` with the relations held."""
        grown = self._start * np.exp(self._speed * time)
        fallen = np.exp(-self._fall * time)
        if self._plain:
            moved = fallen * (self._in @ self.state - self._ratio @ self._start)
            moved += self._ratio @ grown
        else:
            turned = self._total * time
            kernel = np.ones_like(turned)
            np.divide(
                np.expm1(turned), turned, out=kernel, where=np.abs(turned) > 1e-12
            )
            moved = self._in @ self.state + time * (
                (self._forcing * kernel) @ self._start
            )
            moved *= fallen
        return self._out @ moved, grown

    def rows(self, contents, amplitudes):
        """Outflow of every unit of the medium."""
        return self._contents @ contents + self._modes @ amplitudes

    def _low(self, time):
        return float((self.rows(*self.flow(time)) - LEVEL).min())

    def _opened(self, fired):
        low = self.rows(self.state, self._start) - LEVEL
        found = sorted(set(self.owner[np.nonzero(low <= 1e-9)[0]].tolist()))
        return [place for place in found if place not in fired]

    def _wave(self, place):
        """Whether the units of a piece at their level open its other units."""
        inside = list(self.pieces[place])
        if len(inside) == 1:
            return True
        low = (self.rows(self.state, self._start) - LEVEL)[inside]
        held = self.inside[np.ix_(inside, inside)]
        risen = low <= 1e-9
        while True:
            more = (low - BOOST * held[:, risen].sum(axis=1) <= 1e-9) & ~risen
            if not more.any():
                return bool(risen.all())
            risen |= more

    def _rise(self, fired):
        """Raise the pieces at their level, wave by wave; return the new ones."""
        new = []
        while True:
            opened = self._opened(fired)
            if not opened:
                return new
            self.unopened += sum(not self._wave(place) for place in opened)
            self.state[opened] += BOOST
            fired += opened
            new += opened

    def event(self):
        """Advance to the first unit at its level; return the time and the pieces."""
        self._settle()
        late = 0.0
        if self._low(0.0) > 1e-12:
            late = 0.02
            while self._low(late) > 0.0:
                late *= 2.0
                if late > 1e6:
                    raise RuntimeError("no unit reaches its level")
            early = 0.0
            for _ in range(60):
                middle = 0.5 * (early + late)
                if self._low(middle) > 0.0:
                    early = middle
                else:
                    late = middle
            self.state, self._start = self.flow(late)
            self.clock += late
        turns = self.stages()
        fired = []
        pending, written = self._rise(fired), set()
        while pending:
            for pair in self.pairs:
                if pair in written or not (pair[0] in pending or pair[1] in pending):
                    continue
                gap = abs(turns[pair[0]] - turns[pair[1]]) % 1.0
                share = weight(min(gap, 1.0 - gap), self.gate)
                if self.rhythm:
                    short, long = sorted(self.period[list(pair)])
                    share *= weight(1.0 - short / long, self.gate)
                goal = self.full * self.count[pair] * share
                value = (1.0 - self.step) * self.between[pair] + self.step * goal
                self.between[pair] = self.between[pair[::-1]] = value
                written.add(pair)
            self._rewire()
            pending = self._rise(fired)
        for place in fired:
            if self.clock > self.last[place]:
                kept = self.clock - self.last[place]
                if self.band is None or kept >= (1.0 - self.band) * self.own[place]:
                    self.period[place] = kept
                else:
                    self.refusals += 1
                    self.breaks += int(self.period[place] != self.own[place])
                    self.period[place] = self.own[place]
            self.last[place] = self.clock
        return late, tuple(sorted(fired))


def contents_of(pieces, intrinsic, state):
    """Content of every piece above the sink: its forms by their inverse rates."""
    intrinsic, state = np.asarray(intrinsic, float), np.asarray(state, float)
    found = []
    for piece in pieces:
        slow = 1.0 / intrinsic[list(piece)]
        found.append(float(slow @ (state[list(piece)] - units.SINK) / slow.sum()))
    return np.array(found)


def reduced(
    pieces, intrinsic, medium, opening, memory, *, full, step, horizon, **options
):
    """A run of the pieces as units from the exact state and memory.

    ``opening`` holds the forms and the relations of the units and ``memory``
    their last emissions and periods. Each piece takes the memory of its
    first unit. Returns the record of its events over ``horizon``, the mean
    of its relations in time and the model.
    """
    state, between = opening
    medium = np.asarray(medium, float)
    member = np.zeros((len(intrinsic), len(pieces)))
    for place, piece in enumerate(pieces):
        member[list(piece), place] = 1.0
    relations = member.T @ (np.asarray(between, float) * medium) @ member
    np.fill_diagonal(relations, 0.0)
    first = [piece[0] for piece in pieces]
    system = KeptFormsModel(
        pieces,
        intrinsic,
        medium,
        full=full,
        step=step,
        relations=relations,
        contents=contents_of(pieces, intrinsic, state),
        last=np.asarray(memory[0], float)[first],
        period=np.asarray(memory[1], float)[first],
        **options,
    )
    count = len(pieces)
    record, total, clock = [], np.zeros((count, count)), 0.0
    while True:
        before = system.between.copy()
        elapsed, fired = system.event()
        if clock + elapsed > horizon + 1e-9:
            total += before * (horizon - clock)
            break
        clock += elapsed
        total += before * elapsed
        units._note(record, clock, elapsed, fired)
    return record, total / horizon, system


def read(record, relations, pieces, parts, full, count):
    """What a run of ``pieces`` gives for the parts that they split.

    The rhythm of a part is that of the instants at which all its pieces
    emit. A part whose pieces emit apart at some instant has none.
    """
    place = {unit: at for at, piece in enumerate(pieces) for unit in piece}
    groups = tuple(tuple(sorted({place[unit] for unit in part})) for part in parts)
    times, whole = units.emissions(record, groups)
    times = [found if kept else [] for found, kept in zip(times, whole)]
    member = np.zeros((len(pieces), len(parts)))
    for at, group in enumerate(groups):
        member[list(group), at] = 1.0
    summed = member.T @ np.asarray(relations, float) @ member
    np.fill_diagonal(summed, 0.0)
    found = units._reading(times, summed, parts, full, count)
    found["whole"] = all(whole)
    return found


def run(medium, full, step, kind, begin, laws=LAWS):
    """One run of the declared reading: the exact stretch and its reduced laws."""
    found = stage.exact(medium, full, step, kind, begin, band=GATE, rhythm=True)
    parts, intrinsic = found["parts"], found["intrinsic"]
    near = sparse.adjacency(MEDIA[medium]())
    size = len(intrinsic)
    times, whole = units.emissions(found["record"], parts)
    several = len(parts) > 1 and any(len(part) > 1 for part in parts)
    outcome = {
        "parts": [list(part) for part in parts],
        "viable": found["viable"],
        "whole": all(whole),
        "scope": bool(several and found["viable"] and all(whole)),
        "refusals": found["refusals"],
    }
    if not outcome["scope"]:
        return outcome
    count = sparse.pairs_between(parts, near).tolist()
    opening, memory, horizon = found["opening"], found["memory"], found["elapsed"]
    summed = units.reduce(parts, intrinsic, opening[0], found["relations"])[3]
    outcome["exact"] = units._reading(times, summed, parts, full, count)
    levels = [
        stage.level_of(
            intrinsic[list(part)], full, GATE, near[np.ix_(list(part), list(part))]
        )
        for part in parts
    ]
    pieces, homes = boundary_split(parts, near)
    outcome["pieces"] = [list(piece) for piece in pieces]
    single = tuple((unit,) for unit in range(size))
    splits = {"kept": (parts, None), "free": (pieces, homes), "units": (single, None)}
    for name in laws:
        if name == "shaped" and any(level is None for level in levels):
            continue
        same = name == "units" and len(pieces) == size and "free" in outcome
        if same and "error" not in outcome["free"]:
            outcome["units"] = outcome["free"]
            continue
        try:
            if name == "shaped":
                record, relations = stage.reduced(
                    parts,
                    intrinsic,
                    opening,
                    memory,
                    full=full,
                    step=step,
                    horizon=horizon,
                    levels=levels,
                    band=GATE,
                    rhythm=True,
                    pairs=count,
                )
                alone = tuple((place,) for place in range(len(parts)))
                outcome[name] = units._reading(
                    units.emissions(record, alone)[0], relations, parts, full, count
                )
                outcome[name].update(whole=True, units=len(parts))
                continue
            split, parents = splits[name]
            record, relations, system = reduced(
                split,
                intrinsic,
                near,
                opening,
                memory,
                full=full,
                step=step,
                horizon=horizon,
                parents=parents,
                band=GATE,
                rhythm=True,
            )
            outcome[name] = read(record, relations, split, parts, full, count)
            outcome[name].update(
                units=len(split), unopened=system.unopened, refusals=system.refusals
            )
        except Exception as error:  # a reduced run that breaks is recorded
            outcome[name] = {"error": repr(error)}
    return outcome


def tasks():
    """The runs of the declared reading: the grid of media that are not complete."""
    return sparse.tasks()


def _cell(task):
    try:
        return task, run(*task)
    except Exception as error:  # a run that breaks is recorded and not repeated
        return task, {"error": repr(error)}


def worst(outcome, law):
    """Largest error of a rhythm of ``law`` in one run; infinite with no run."""
    found = units.judged(outcome, law) if law in outcome else None
    return math.inf if found is None else found[0]


def _share(count, total):
    return [int(count), int(total), bool(total and count >= sparse.MOST * total)]


def regularities(results):
    """The declared regularities over ``results``, a list of task and outcome.

    A run counts when the remesh with a level of its own has a run on it.
    Each count comes with its total and with whether it reaches nine in ten.
    """
    runs = [(task, outcome) for task, outcome in results if "error" not in outcome]
    scope = [
        (task, outcome)
        for task, outcome in runs
        if outcome["scope"] and units.judged(outcome, "shaped") is not None
    ]
    errors = {law: [worst(outcome, law) for _task, outcome in scope] for law in LAWS}
    read_ = {
        "runs": len(results),
        "broken": len(results) - len(runs),
        "in scope": sum(outcome["scope"] for _task, outcome in runs),
        "with a remesh of one level": len(scope),
    }
    calm = [error <= SENSITIVE for error in errors["units"]]
    read_["sensitive runs"] = len(scope) - sum(calm)
    for law in LAWS:
        found = errors[law]
        finite = sorted(error for error in found if math.isfinite(error))
        read_[law] = {
            "every rhythm within one percent": _share(
                sum(error <= RHYTHM for error in found), len(found)
            ),
            "in the runs that are not sensitive": _share(
                sum(error <= RHYTHM for error, kept in zip(found, calm) if kept),
                sum(calm),
            ),
            "median error": statistics.median(finite) if finite else None,
            "within two and within five percent": [
                sum(error <= 0.02 for error in found),
                sum(error <= 0.05 for error in found),
            ],
            "no run, or a part that does not emit as one": sum(
                not math.isfinite(error) for error in found
            ),
            "ratios too": sum(
                error <= RHYTHM and units.judged(outcome, law)[1]
                for error, (_task, outcome) in zip(found, scope)
                if math.isfinite(error)
            ),
            "by medium": {
                name: _share(
                    sum(
                        error <= RHYTHM
                        for error, (task, _o) in zip(found, scope)
                        if task[0] == name
                    ),
                    sum(task[0] == name for task, _o in scope),
                )
                for name in NAMES
            },
            "by full conductance": {
                str(full): _share(
                    sum(
                        error <= RHYTHM
                        for error, (task, _o) in zip(found, scope)
                        if task[1] == full
                    ),
                    sum(task[1] == full for task, _o in scope),
                )
                for full in units.FULL
            },
            "by share": {
                str(step): _share(
                    sum(
                        error <= RHYTHM
                        for error, (task, _o) in zip(found, scope)
                        if task[2] == step
                    ),
                    sum(task[2] == step for task, _o in scope),
                )
                for step in units.STEPS
            },
        }
    read_["kept nearer than the remesh of one level, farther, equal"] = [
        sum(mine < theirs for mine, theirs in zip(errors["kept"], errors["shaped"])),
        sum(mine > theirs for mine, theirs in zip(errors["kept"], errors["shaped"])),
        sum(mine == theirs for mine, theirs in zip(errors["kept"], errors["shaped"])),
    ]
    for law in ("kept", "free"):
        kept = [
            (outcome[law]["units"], sum(len(part) for part in outcome["parts"]))
            for _task, outcome in scope
            if law in outcome and "error" not in outcome[law]
        ]
        read_[f"{law}: units of the law over units of the medium"] = [
            sum(mine for mine, _all in kept),
            sum(total for _mine, total in kept),
        ]
        read_[f"{law}: emissions that its units at their level do not open"] = sum(
            outcome[law]["unopened"]
            for _task, outcome in scope
            if law in outcome and "error" not in outcome[law]
        )
    lumped = [
        any(len(piece) > 1 for piece in outcome["pieces"]) for _task, outcome in scope
    ]
    read_["free: runs with a piece of several units, and within one percent"] = [
        sum(lumped),
        sum(error <= RHYTHM for error, held in zip(errors["free"], lumped) if held),
    ]
    read_["sensitive runs, by full conductance"] = {
        str(full): sum(
            not kept and task[1] == full for kept, (task, _o) in zip(calm, scope)
        )
        for full in units.FULL
    }
    read_["sensitive runs, by share"] = {
        str(step): sum(
            not kept and task[2] == step for kept, (task, _o) in zip(calm, scope)
        )
        for step in units.STEPS
    }
    return read_


def same_stretch(results, first):
    """Whether the exact stretch of every run is that of the first reading.

    ``first`` lists the runs of the reading of the grid without the gate.
    Counts the runs with the same parts, those in scope in both, those of
    them whose exact rhythms agree within ``1e-9``, and those in which the
    remesh with one level gives every rhythm within one percent in both
    readings or in neither.
    """
    earlier = {json.dumps(task): outcome for task, outcome in first}
    read_ = {"runs": len(results), "same parts": 0, "in scope in both": 0}
    read_.update({"same rhythms": 0, "same verdict of the remesh with one level": 0})
    for task, outcome in results:
        other = earlier.get(json.dumps(task))
        if other is None or "error" in outcome or "error" in other:
            continue
        read_["same parts"] += outcome["parts"] == other["parts"]
        if not (outcome["scope"] and other["scope"]):
            continue
        read_["in scope in both"] += 1
        read_["same rhythms"] += all(
            mine == theirs
            or (None not in (mine, theirs) and abs(mine - theirs) <= 1e-9 * theirs)
            for mine, theirs in zip(
                outcome["exact"]["rhythm"], other["exact"]["rhythm"]
            )
        )
        read_["same verdict of the remesh with one level"] += (
            worst(outcome, "shaped") <= RHYTHM
        ) == (worst(other, "shaped") <= RHYTHM)
    return read_


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out")
    parser.add_argument("--read")
    parser.add_argument("--first", help="the reading without the gate, for --read")
    parser.add_argument("--workers", type=int, default=6)
    arguments = parser.parse_args()
    if arguments.read:
        results = units.load(arguments.read)
        print(json.dumps(regularities(results), indent=1))
        if arguments.first:
            found = same_stretch(results, units.load(arguments.first))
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
