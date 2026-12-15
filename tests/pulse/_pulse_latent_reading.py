"""A latent stretch after an emission: the runs of a declared reading.

The founding document gives Silence a latent node, which does not
reorganize and does not propagate, is not disconnected and comes back at a
threshold of restart. The set as it stands executes Silence as the lowering
of a rate. This module runs the set beside three forms of a latent stretch
that add no number, from the same starts and at the numbers of the set, on
the exact kernel of the engine (``theory/PULSE_LATENT.md``, Proposition 66).

A unit that is *latent* at an instant does not emit at it: it is neither
one of the units that stand at their level nor one that a rise opens. Its
form follows the form row, its relations are kept, and the write, the gate
and the exchange act as in the set. A unit that has not emitted is not
latent. The forms:

- ``quarter``: a unit is latent while the time since its last emission is
  below a quarter of its own period, the one that it has alone at the rate
  that it holds.
- ``gate``: a unit is latent while that time is below three quarters of its
  own period, which is while its gate would refuse the period.
- ``exchange``: a unit is latent from an exchange that lowers it to the
  next one that raises it.

A latent unit that stands at its level emits at the first instant at which
it is not latent and still stands there.

The model extends the kernel of the engine in this module, and the engine
holds none of the forms. With no form the run is that of the kernel.

A start takes one of five media, one of two kinds of rates, a seed and a
share of a step. Each law flows from it for the time of ``FORMATION``
windows and is then read over ``READ`` more. The media, the kinds of rates,
the forms of a start and the kinds of a stretch are those of
``tests/pulse/_pulse_rest_reading.py``.

The criteria are those of ``theory/PULSE_LATENT.md``, which declares them
before the reserved starts are run. ``PILOT`` are the starts on which the
instrument was tried and ``RESERVED`` those of the reading.

``python -m tests.pulse._pulse_latent_reading --out runs.jsonl`` runs the
reserved grid once. ``--starts pilot`` runs the pilot starts, and ``--read
runs.jsonl`` prints the regularities of a file of runs.
"""

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import tnfr.pulse as pulse
from tests.pulse import _pulse_rest_reading as rest
from tnfr.pulse import kernel as owner
from tnfr.pulse.kernel import PulseKernel
from tnfr.pulse.record import PulseEvent, PulseInstant, PulseRun

MEDIA = tuple(rest.MEDIA)
KINDS = rest.KINDS
PILOT = (0, 1)
RESERVED = (12, 13, 14, 15)
# The time of a window, the windows of the formation and those read.
WINDOW, FORMATION, READ = rest.WINDOW, 24, rest.READ
# The shares of a step: a relation that is what its last write read, and one
# that a write moves by a tenth.
SHARES = (1.0, 0.1)
# The laws that run from every start: the set and the three forms.
SET, QUARTER, GATE, EXCHANGE = "set", "quarter", "gate", "exchange"
LAWS = (SET, QUARTER, GATE, EXCHANGE)
# Two instants are at one time within this, and two records are one when
# their instants hold the same emitters at times within the second.
SAME_TIME, SAME_RECORD = 1e-9, 1e-8
# A relation is held from this share of its full conductance.
HELD = 1e-9
# A number that a proof gives is met within this share of it.
EXACT = 1e-9
# The share of the starts of a criterion that has to meet it.
MOST = 0.9


class LatentKernel(PulseKernel):
    """The kernel of the engine with a latent stretch after an emission.

    ``latent`` is one of ``LAWS``. With ``SET`` no unit is ever latent and
    a run is that of the kernel. The kernel counts the emissions by their
    place in the own cycle of the emitter, the stretches in which a unit
    stood at its level when an instant had closed, and the emissions of a
    unit that had so waited.
    """

    def __init__(self, *, latent=SET, **given):
        super().__init__(**given)
        if latent not in LAWS:
            raise ValueError("latent must be one of the laws of the reading")
        self._law = latent
        self._asleep = np.zeros(self.size, dtype=bool)
        # At the time of its last emission, below a quarter of its own
        # cycle, from there to the gate, from the gate on, and first ones.
        self.places = [0, 0, 0, 0, 0]
        self.waited = 0
        self.ended = 0
        self._noted = set()
        self._waiting = np.zeros(self.size, dtype=bool)
        self.trace = []

    def _stretch(self):
        """The share of its own period for which a unit is latent."""
        return self._gate if self._law == QUARTER else 1.0 - self._gate

    def _latent(self):
        if self._law == SET:
            return np.zeros(self.size, dtype=bool)
        if self._law == EXCHANGE:
            return self._asleep.copy()
        with np.errstate(invalid="ignore"):
            return (self._clock - self._last) < self._stretch() * self._own

    def _remember(self, unit):
        since = float(self._last[unit])
        if math.isnan(since):
            self.places[4] += 1
        else:
            kept, own = self._clock - since, float(self._own[unit])
            if kept <= 0.0:
                self.places[0] += 1
            elif kept < self._gate * own:
                self.places[1] += 1
            elif kept < (1.0 - self._gate) * own:
                self.places[2] += 1
            else:
                self.places[3] += 1
        if self._waiting[unit]:
            self.ended += 1
            self._waiting[unit] = False
        return super()._remember(unit)

    def _search_among(self, limit, among):
        """Flow to the first crossing of a unit of ``among``, or over ``limit``.

        The search of the kernel, with the units outside ``among`` left out
        of it: they wait at their level inside a stretch.
        """
        if not self._solved:
            self._solve()
        self.searches += 1
        decay, back, lead = self._decay, self._back, self._lead
        modes = self._onto @ self._y
        if not among.any():
            self._y = back @ (modes * np.exp(-decay * limit))
            self.flows += 1
            return limit, False
        weight = np.abs(lead) * np.abs(modes)[None, :]
        tolerance = self._tolerance
        elapsed = 0.0
        height = self._y
        arrived = False
        for _ in range(owner._MAX_SEARCH):
            fall = np.exp(-decay * elapsed)
            part = modes * fall
            height = back @ part
            margin = (self._matrix @ height - self._level)[among]
            self.flows += 1
            if margin.min() <= tolerance:
                arrived = True
                break
            slope = -(lead @ (part * decay))[among]
            bound = (weight @ (fall * decay * decay))[among]
            root = np.sqrt(slope * slope + 2.0 * bound * margin)
            with np.errstate(divide="ignore", invalid="ignore"):
                reach = np.where(
                    slope > 0.0,
                    (slope + root) / bound,
                    2.0 * margin / (root - slope),
                )
            reach = np.where(np.isnan(reach), np.inf, reach)
            step = float(reach.min())
            if not elapsed + step < limit:
                elapsed = limit
                height = back @ (modes * np.exp(-decay * elapsed))
                self.flows += 1
                break
            if not elapsed + step > elapsed:
                raise ValueError("the clock does not resolve the first crossing")
            elapsed += step
        else:
            raise RuntimeError("the first crossing could not be located")
        self._y = height
        return elapsed, arrived

    def _instant_among(self, latent):
        """The instant of the kernel, with the latent units left out of it."""
        units, sink = self.units, self._sink
        tolerance = self._tolerance
        stage, periods = self._stages(), self._period.copy()
        emitted = np.zeros(self.size, dtype=bool)
        written = np.zeros(len(self.pairs), dtype=bool)
        events, rewrites, emitters, outcomes, writes = [], [], [], [], []
        while True:
            targets = (self._margin() <= tolerance) & ~emitted & ~latent
            if not targets.any():
                break
            before = tuple((self._y + sink).tolist())
            fired = targets.copy()
            self._y[targets] += self._boost
            while True:
                opened = (self._margin() <= tolerance) & ~fired & ~emitted & ~latent
                if not opened.any():
                    break
                self._y[opened] += self._boost
                fired |= opened
            after = tuple((self._y + sink).tolist())
            emitted |= fired
            changes = self._write(stage, periods, fired, written)
            order = np.flatnonzero(fired).tolist()
            for unit in order:
                outcomes.append(self._remember(unit))
                emitters.append(units[unit])
            events.append(
                PulseEvent(
                    self._clock, tuple(units[unit] for unit in order), before, after
                )
            )
            rewrites.append(
                tuple(
                    (units[one], units[other], read, value)
                    for one, other, read, _held, value in changes
                )
            )
            writes.extend(
                (units[one], units[other], read, held, value)
                for one, other, read, held, value in changes
            )
        if not events:
            return None
        moved = self._exchange(emitted)
        if self._law == EXCHANGE:
            for unit, change in moved:
                if change < 0.0:
                    self._asleep[unit] = True
                elif change > 0.0:
                    self._asleep[unit] = False
        instant = PulseInstant(
            number=self._instants,
            time=self._clock,
            emitters=tuple(emitters),
            outcomes=tuple(outcomes),
            writes=tuple(writes),
            steps=tuple((units[unit], number) for unit, number in moved),
        )
        self._instants += 1
        return events, rewrites, instant

    def run(self, horizon, *, max_instants=None):
        """Run the law over ``horizon`` and return its record."""
        if self._law == SET:
            found = super().run(horizon, max_instants=max_instants)
            self.trace.extend((one.time, tuple(one.emitters)) for one in found.record)
            return found
        start = self._clock
        end = start + float(horizon)
        refusals, breaks = self.refusals, self.breaks
        searches, flows = self.searches, self.flows
        events, numbers, rewrites, record, exchanges = [], [], [], [], []
        tolerance = self._tolerance
        on_cycle = self._law in (QUARTER, GATE)
        while self._clock < end and (
            max_instants is None or len(record) < max_instants
        ):
            latent = self._latent()
            low = self._margin() <= tolerance
            waiting = low & latent
            for unit in np.flatnonzero(waiting & ~self._waiting).tolist():
                key = (unit, float(self._last[unit]))
                if key not in self._noted:
                    self._noted.add(key)
                    self.waited += 1
            self._waiting = waiting
            if not (low & ~latent).any():
                # No unit that may emit stands at its level. The units that
                # wait are left out of the search, which stops where the
                # stretch of the first of them ends.
                stop = end
                if on_cycle and waiting.any():
                    ends = self._last[waiting] + self._stretch() * self._own[waiting]
                    stop = min(end, float(ends.min()))
                clock = self._clock
                if not stop > clock:
                    self._clock = math.nextafter(clock, math.inf)
                    continue
                elapsed, arrived = self._search_among(stop - clock, ~waiting)
                if arrived:
                    if not clock + elapsed > clock:
                        raise ValueError(
                            "the clock does not resolve the first crossing"
                        )
                    self._clock = clock + elapsed
                    continue
                if stop >= end:
                    self._clock = end
                    break
                self._clock = stop
                continue
            found = self._instant_among(latent)
            if found is None:
                continue
            fresh, written, instant = found
            events.extend(fresh)
            numbers.extend([instant.number] * len(fresh))
            rewrites.extend(written)
            record.append(instant)
            self.trace.append((instant.time, tuple(instant.emitters)))
            if instant.steps:
                exchanges.append((instant.number, instant.steps))
        units = self.units
        return PulseRun(
            units=units,
            events=tuple(events),
            instants=tuple(numbers),
            rewrites=tuple(rewrites),
            start_time=start,
            end_time=self._clock,
            forms=self.forms,
            relations=tuple(
                (units[left], units[right], float(value))
                for (left, right), value in zip(self.pairs, self._k.tolist())
                if value > 0.0
            ),
            memory=self.memory,
            rates=self.rates,
            refusals=self.refusals - refusals,
            breaks=self.breaks - breaks,
            exchanges=tuple(exchanges),
            record=tuple(record),
            searches=self.searches - searches,
            flows=self.flows - flows,
        )


def first_difference(one, other, within=SAME_RECORD):
    """The first instant at which two traces part and its time, or ``None``."""
    for place, (left, right) in enumerate(zip(one, other)):
        if left[1] != right[1] or abs(left[0] - right[0]) > within:
            return [place, left[0]]
    if len(one) != len(other):
        place = min(len(one), len(other))
        longer = one if len(one) > len(other) else other
        return [place, longer[place][0]]
    return None


def by_time(record, units):
    """A stretch read by time: its times, its parts and its kind.

    The instants that stand within ``SAME_TIME`` of the one before are one
    time. Two units are in one part when they emitted at the same times,
    and the kind of the stretch is that of the reading at rest, on the
    times in the place of the instants. The last number counts the
    emissions of a unit beyond its first at one time.
    """
    times = []
    for one in record:
        if times and abs(one.time - times[-1][0]) <= SAME_TIME:
            times[-1][1].extend(one.emitters)
        else:
            times.append([one.time, list(one.emitters)])
    seen = {unit: [] for unit in units}
    again = 0
    for place, (_time, emitters) in enumerate(times):
        again += len(emitters) - len(set(emitters))
        for unit in set(emitters):
            seen[unit].append(place)
    groups = {}
    for unit in units:
        groups.setdefault(tuple(seen[unit]), []).append(unit)
    parts = list(groups.values())
    fired = [tuple(sorted(set(emitters))) for _time, emitters in times]
    count = len(parts)
    width = 0.0
    for unit in units:
        spans = np.diff([times[place][0] for place in seen[unit]])
        if len(spans) > 1:
            width = max(width, float((spans.max() - spans.min()) / spans.mean()))
    if count == 1:
        kind = "one"
    else:
        repeats = all(
            fired[place] == fired[place - count] for place in range(count, len(fired))
        )
        once = sorted(fired[:count]) == sorted(tuple(sorted(part)) for part in parts)
        kind = "settled" if repeats and once and width <= rest.WIDTH else "moving"
    return len(times), parts, kind, again


def numbers_of_the_set():
    """The numbers at which every law of the reading runs."""
    return {
        "full": pulse.FULL_CONDUCTANCE,
        "rise": pulse.REGISTERED_RISE,
        "quarter": pulse.QUARTER_TURN,
    }


def kernel_of(law, *, forms, rates, pairs, share, **more):
    """A kernel of one law at the numbers of the set."""
    numbers = numbers_of_the_set()
    return LatentKernel(
        latent=law,
        forms=forms,
        rates=rates,
        pairs=pairs,
        full=numbers["full"],
        share=share,
        rise=numbers["rise"],
        gate=numbers["quarter"],
        **more,
    )


def run(name, kind, seed, share):
    """The four laws from one start, with what the last stretch of each shows."""
    graph = rest.MEDIA[name]()
    size = graph.number_of_nodes()
    pairs = [tuple(sorted(pair)) for pair in graph.edges]
    began = rest.rates_of(size, kind)
    mean = math.exp(float(np.mean(np.log(began))))
    full = pulse.FULL_CONDUCTANCE
    found = {"size": size, "pairs": len(pairs)}
    base = None
    for law in LAWS:
        clock = time.time()
        kernel = kernel_of(
            law, forms=rest.forms_of(size, seed), rates=began, pairs=pairs, share=share
        )
        instants = 0
        for _window in range(FORMATION):
            instants += len(kernel.run(WINDOW).record)
        stretch = kernel.run(READ * WINDOW)
        parts, stretch_kind, _width = rest.stretch_of(stretch)
        times, timed_parts, timed_kind, again = by_time(stretch.record, stretch.units)
        place = {unit: index for index, part in enumerate(timed_parts) for unit in part}
        relations = dict(zip(pairs, kernel.relations))
        between = [pair for pair in pairs if place[pair[0]] != place[pair[1]]]
        if law == SET:
            base = kernel.trace
        found[law] = {
            "kind": stretch_kind,
            "parts": sorted(len(part) for part in parts),
            "timed_kind": timed_kind,
            "timed_parts": sorted(len(part) for part in timed_parts),
            "instants": instants + len(stretch.record),
            "read_instants": len(stretch.record),
            "read_times": times,
            "again": again,
            "coherence": sum(relations.values()) / (full * len(pairs)),
            "held_between": sum(1 for pair in between if relations[pair] > HELD * full),
            "pairs_between": len(between),
            "kept": math.exp(float(np.mean(np.log(kernel.rates)))) / mean,
            "refusals": kernel.refusals,
            "read_refusals": stretch.refusals,
            "breaks": kernel.breaks,
            "read_exchanges": len(stretch.exchanges),
            "places": list(kernel.places),
            "waited": kernel.waited,
            "ended": kernel.ended,
            "parted": None if law == SET else first_difference(base, kernel.trace),
            "seconds": round(time.time() - clock, 1),
        }
    return found


def tasks(starts=RESERVED):
    """The grid: every share, medium, kind of rates and start."""
    return [
        (name, list(kind), seed, share)
        for share in SHARES
        for name in MEDIA
        for kind in KINDS
        for seed in starts
    ]


def _cell(task):
    name, kind, seed, share = task
    try:
        found = run(name, tuple(kind), seed, share)
    except Exception as failure:  # A start that fails is a start that is missing.
        found = {"error": f"{type(failure).__name__}: {failure}"}
    return list(task), found


def _most(count, total):
    """Whether most of ``total`` starts meet a criterion: none to read, none said."""
    return None if not total else count / total >= MOST


def _rests(kind):
    return kind in ("one", "settled")


def summary_of(found):
    """What the runs of one law show together."""
    return {
        "runs": len(found),
        "one": sum(1 for one in found if one["kind"] == "one"),
        "settled": sum(1 for one in found if one["kind"] == "settled"),
        "moving": sum(1 for one in found if one["kind"] == "moving"),
        "parts": float(np.mean([len(one["parts"]) for one in found])),
        "timed_one": sum(1 for one in found if one["timed_kind"] == "one"),
        "timed_settled": sum(1 for one in found if one["timed_kind"] == "settled"),
        "timed_moving": sum(1 for one in found if one["timed_kind"] == "moving"),
        "timed_parts": float(np.mean([len(one["timed_parts"]) for one in found])),
        "coherence": float(np.mean([one["coherence"] for one in found])),
        "at_one_time": sum(
            1 for one in found if one["read_instants"] != one["read_times"]
        ),
        "refusals": sum(one["refusals"] for one in found),
        "breaks": sum(one["breaks"] for one in found),
        "read_exchanges": sum(one["read_exchanges"] for one in found),
        "places": np.sum([one["places"] for one in found], axis=0).tolist(),
    }


def regularities(results):
    """The criteria of the declared reading and what is recorded with them."""
    results = list(results)
    missing = sum(1 for _task, found in results if "error" in found)
    starts = [(task, found) for task, found in results if "error" not in found]

    # The controls: what Proposition 66 proves of the two stretches read on
    # the cycle, and what the exchange keeps under every law.
    kept_gate = {"runs": 0, "held": 0}
    kept_quarter = {"runs": 0, "held": 0}
    refused = {"runs": 0, "held": 0}
    apart = {"runs": 0, "held": 0}
    product = {"runs": 0, "held": 0}
    for _task, found in starts:
        if found[SET]["refusals"] == 0:
            kept_gate["runs"] += 1
            kept_gate["held"] += found[GATE]["parted"] is None
        early = found[SET]["places"][0] + found[SET]["places"][1]
        if early == 0:
            kept_quarter["runs"] += 1
            kept_quarter["held"] += found[QUARTER]["parted"] is None
        refused["runs"] += 1
        refused["held"] += (
            found[GATE]["refusals"] == 0
            and found[GATE]["breaks"] == 0
            and sum(found[GATE]["places"][:3]) == 0
        )
        apart["runs"] += 1
        apart["held"] += sum(found[QUARTER]["places"][:2]) == 0
        for law in LAWS:
            product["runs"] += 1
            product["held"] += abs(found[law]["kept"] - 1.0) <= EXACT

    # The criteria that the pilots suggest and nothing proves.
    same = sum(1 for _task, found in starts if found[QUARTER]["parted"] is None)
    waits = sum(
        1
        for _task, found in starts
        if any(found[law]["waited"] or found[law]["ended"] for law in (QUARTER, GATE))
    )
    rest_gate = sum(1 for _task, found in starts if _rests(found[GATE]["timed_kind"]))
    rest_set = sum(1 for _task, found in starts if _rests(found[SET]["timed_kind"]))
    fewer = sum(
        1
        for _task, found in starts
        if len(found[GATE]["timed_parts"]) <= len(found[SET]["timed_parts"])
    )
    split = sum(
        1
        for _task, found in starts
        if found[EXCHANGE]["read_instants"] != found[EXCHANGE]["read_times"]
    )
    plain = sum(
        1
        for _task, found in starts
        if found[SET]["read_instants"] == found[SET]["read_times"]
        and found[SET]["again"] == 0
    )

    table = {}
    by_medium = {}
    same_by_time = {}
    for share in SHARES:
        chosen = [(task, found) for task, found in starts if task[3] == share]
        for law in LAWS:
            if not chosen:
                continue
            table[f"{law} | {share}"] = summary_of([found[law] for _t, found in chosen])
            same_by_time[f"{law} | {share}"] = sum(
                1
                for _task, found in chosen
                if found[law]["timed_kind"] == found[SET]["timed_kind"]
                and found[law]["timed_parts"] == found[SET]["timed_parts"]
            )
            for name in MEDIA:
                rows = [found[law] for task, found in chosen if task[0] == name]
                if rows:
                    by_medium[f"{law} | {share} | {name}"] = {
                        "kinds": "".join(one["kind"][0] for one in rows),
                        "parts": [len(one["parts"]) for one in rows],
                        "timed_kinds": "".join(one["timed_kind"][0] for one in rows),
                        "timed_parts": [len(one["timed_parts"]) for one in rows],
                    }
    total = len(starts)
    return {
        "starts": len(results),
        "missing": missing,
        "C1": {
            "gate": kept_gate,
            "quarter": kept_quarter,
            "holds": kept_gate["held"] == kept_gate["runs"]
            and kept_quarter["held"] == kept_quarter["runs"]
            and kept_gate["runs"] + kept_quarter["runs"] > 0,
        },
        "C2": {
            "gate": refused,
            "quarter": apart,
            "holds": total > 0
            and refused["held"] == refused["runs"]
            and apart["held"] == apart["runs"],
        },
        "C3": {
            "runs": product["runs"],
            "held": product["held"],
            "holds": product["runs"] > 0 and product["held"] == product["runs"],
        },
        "T1": {"starts": total, "same": same, "holds": total > 0 and same == total},
        "T2": {"starts": total, "waits": waits, "holds": total > 0 and waits == 0},
        "T3": {
            "starts": total,
            "rest": [rest_gate, rest_set],
            "holds": bool(_most(rest_gate, total)) and rest_gate >= rest_set,
        },
        "T4": {"starts": total, "fewer": fewer, "holds": _most(fewer, total)},
        "T5": {"starts": total, "split": split, "holds": _most(split, total)},
        "T6": {"starts": total, "plain": plain, "holds": total > 0 and plain == total},
        "same_by_time": same_by_time,
        "table": table,
        "by_medium": by_medium,
    }


def load(path):
    with open(path, encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", help="run the grid once and write its runs")
    parser.add_argument("--read", help="print the regularities of a file of runs")
    parser.add_argument("--starts", choices=("reserved", "pilot"), default="reserved")
    parser.add_argument("--workers", type=int, default=8)
    arguments = parser.parse_args()
    if arguments.read:
        print(json.dumps(regularities(load(arguments.read)), indent=1))
        return
    if not arguments.out:
        parser.error("give --out to run the grid, or --read to read a file of runs")
    todo = tasks(RESERVED if arguments.starts == "reserved" else PILOT)
    with (
        ProcessPoolExecutor(max_workers=arguments.workers) as pool,
        open(arguments.out, "w", encoding="utf-8") as out,
    ):
        for task, found in pool.map(_cell, todo):
            out.write(json.dumps([task, found]) + "\n")
            out.flush()
    print(json.dumps(regularities(load(arguments.out)), indent=1))


if __name__ == "__main__":
    main()
