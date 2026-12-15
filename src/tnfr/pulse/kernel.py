"""The exact kernel of the pulse law.

The reference law of the canon is the floor rule set as it stands
(``theory/PULSE_FOUNDATIONS.md``). :func:`tnfr.pulse.law.run_pulse` executes
it on a graph through the registered stages of Emission, Expansion,
Coherence and Silence, under the live grammar, and integrates the flow at a
declared step. This module runs the same law on arrays, with no stage and no
step, so that a long run costs what its arithmetic costs.

Between two events the form row is linear with held coefficients,

    dx_i/dt = r_i [c_i (s - x_i) + sum_j k_ij (x_j - x_i)],

so its flow has a closed form. With ``y = x - s`` and the symmetric matrix
``L = diag(c) + Laplacian(k)``, the heights follow ``dy/dt = -R L y``. The
kernel solves the symmetric matrix ``R^(1/2) L R^(1/2)`` once for every state
of the relations and of the rates and evaluates the flow from its modes.

A unit emits when its outflow ``(L y)_i`` falls to the level that a unit
alone has at its floor. The margin of a unit above that level is a sum of
decaying exponentials, and the bound of its second derivative at a time
holds at every later time. From a time at which every margin is positive
the kernel therefore advances by the largest step for which that bound
keeps every margin positive, which is a Newton step taken from the safe
side. It reaches the first crossing without stepping over one. The
arithmetic is binary64 and carries no certificate of its rounding.

The times of a run are held on the clock of the graph, so an instant is
told within the spacing of that clock: ``1e-13`` at a clock of a thousand
and ``1e-7`` at one of a billion. A clock that does not tell the stretch
flowed to a crossing is refused, as the staged law refuses one that does
not tell its step, unless no margin moved by more than the tolerance over
that stretch: two crossings that close are one time.

The rules at an instant are those of the set: the memory of emissions with
its gate, the write of relations read on stages and on periods in their
whole proportion, and the exchange of capacity when the instant has closed.
An instant holds the emissions of one time, each unit once. A unit that
stands at its level again after its rise emits at that time in another
instant.

The kernel names no operator and executes no registered stage. What its
events are in the language of the operators is what the staged law executes
at them, and :mod:`tnfr.pulse.language` reads the words of a run from the
record that the two executions share.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from tnfr.alias import set_attr
from tnfr.constants.aliases import ALIAS_EPI, ALIAS_THETA, ALIAS_VF
from tnfr.operators._capacity_rails import capacity_within_rails, resolve_capacity_rails
from tnfr.operators.network_stage import GraphTransactionSnapshot
from tnfr.pulse.emission import (
    _RELATIVE,
    _capacity,
    _form,
    _real,
    write_floor_pressures,
)
from tnfr.pulse.law import BOOST, FLOOR, QUARTER_TURN, SINK_FORM, PulseMedium
from tnfr.pulse.record import (
    AGAIN,
    BREAK,
    FIRST,
    KEEP,
    TAKE,
    PulseEvent,
    PulseInstant,
    PulseRun,
)
from tnfr.pulse.resonance import _admitted_medium
from tnfr.utils import edge_version_update, mark_dnfr_prep_dirty

__all__ = ["PulseKernel", "run_pulse_exact"]

# Steps of one search of a first crossing. The step is a Newton step from
# the safe side, so a search that needs more has met a margin that it
# cannot resolve.
_MAX_SEARCH = 2000


def _reals(values: Iterable[Any], label: str, *, positive: bool = False) -> Any:
    return np.array(
        [_real(value, label, positive=positive) for value in values], dtype=float
    )


def _each(value: Any, count: int, label: str, *, positive: bool = False) -> Any:
    """One number for every item, from one number or from one per item."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return np.full(count, _real(value, label, positive=positive))
    if isinstance(value, (bool, str)) or len(value) != count:
        raise ValueError(f"{label} needs one value, or one for each item")
    return _reals(value, label, positive=positive)


class PulseKernel:
    """A medium of the pulse law on arrays, and the rules of the set.

    The units are numbered in their order. ``forms`` and ``rates`` give
    every unit its form and its rate, the number of its emissions per unit
    time when it is alone at a turn of one. ``pairs`` are the pairs of
    units, by their numbers, that can relate, ``full`` their full
    conductance, one number or one for each pair, and ``relations`` the
    conductance that each holds at the start, none unless given.

    ``share``, ``rise`` and ``gate`` are the share of a step of the write,
    the rise of the exchange and the quarter turn of the gate and of the
    two weights. ``sinks`` and ``floors`` give every unit its sink
    conductance and its floor, ``sink_form`` is the form of every sink and
    ``boost`` the rise of a form at an emission. Their defaults are the
    canonical chart of :mod:`tnfr.pulse.law`.

    ``last`` and ``periods`` are the memory of the start: for every unit
    the time of its last emission, or ``None``, and the period that it
    holds, or ``None`` for the one that it has alone. A held period that is
    the one that the unit has alone, up to rounding, is read as that one,
    which the exchange moves with its rate.
    ``steps`` gives every pair two numbers: the steps that its first unit
    takes at an emission of the second that it does not share, and those of
    the second at an emission of the first. They are one and one unless
    given, and a medium of domains takes those of its remesh.

    ``rails`` is an interval of capacity that an exchange may not cross,
    as the staged law refuses it on a graph that declares one.
    """

    def __init__(
        self,
        *,
        forms: Sequence[float],
        rates: Sequence[float],
        pairs: Sequence[tuple[int, int]],
        full: float | Sequence[float],
        share: float,
        rise: float,
        gate: float = QUARTER_TURN,
        relations: Sequence[float] | None = None,
        sinks: Sequence[float] | None = None,
        floors: float | Sequence[float] = FLOOR,
        sink_form: float = SINK_FORM,
        boost: float = BOOST,
        last: Sequence[float | None] | None = None,
        periods: Sequence[float | None] | None = None,
        steps: Sequence[tuple[float, float]] | None = None,
        clock: float = 0.0,
        tolerance: float = 1e-12,
        rails: tuple[float, float] | None = None,
        units: Sequence[Any] | None = None,
    ) -> None:
        size = len(forms)
        if size < 1:
            raise ValueError("a medium needs a unit")
        self.units: tuple[Any, ...] = (
            tuple(range(size)) if units is None else tuple(units)
        )
        if len(self.units) != size or len(set(self.units)) != size:
            raise ValueError("units needs one name for every unit, each given once")
        self._sink = _real(sink_form, "sink form")
        self._boost = _real(boost, "boost", positive=True)
        self._y = _reals(forms, "form") - self._sink
        if np.any(self._y <= 0.0):
            raise ValueError("every form of the start must lie above the sink")
        if len(rates) != size:
            raise ValueError("rates needs one value per unit")
        self._r = _reals(rates, "rate", positive=True)
        if sinks is None:
            self._c = np.ones(size)
        else:
            if len(sinks) != size:
                raise ValueError("sinks needs one value per unit")
            self._c = _reals(sinks, "sink conductance", positive=True)
        heights = _each(floors, size, "floor") - self._sink
        if np.any(heights <= 0.0):
            raise ValueError("every floor must lie above the sink")
        self._level = self._c * heights
        self._span = heights + self._boost
        self._turn = np.log(self._span / heights)

        listed: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for pair in pairs:
            if len(pair) != 2:
                raise ValueError("a pair of the medium has two units")
            left, right = pair
            for place in (left, right):
                if isinstance(place, bool) or not isinstance(place, (int, np.integer)):
                    raise TypeError("a pair names its two units by their numbers")
                if not 0 <= place < size:
                    raise ValueError("a pair of the medium names a unit that is none")
            if left == right:
                raise ValueError("a pair of the medium joins two different units")
            key = (int(min(left, right)), int(max(left, right)))
            if key in seen:
                raise ValueError("a pair of the medium is given twice")
            seen.add(key)
            listed.append(key)
        self.pairs: tuple[tuple[int, int], ...] = tuple(listed)
        count = len(listed)
        self._left = np.array([pair[0] for pair in listed], dtype=int)
        self._right = np.array([pair[1] for pair in listed], dtype=int)
        self._full = _each(full, count, "full conductance", positive=True)
        if relations is None:
            self._k = np.zeros(count)
        else:
            if len(relations) != count:
                raise ValueError("relations needs one value per pair of the medium")
            self._k = _reals(relations, "relation")
            if np.any(self._k < 0.0) or np.any(
                self._k > self._full * (1.0 + _RELATIVE)
            ):
                raise ValueError(
                    "a relation lies between zero and the full conductance"
                )
        self._share = _real(share, "share", positive=True)
        if self._share > 1.0:
            raise ValueError("share must lie in (0, 1]")
        self._rise = _real(rise, "rise", positive=True)
        if self._rise <= 1.0:
            raise ValueError("rise must be greater than one")
        self._gate = _real(gate, "gate", positive=True)
        if self._gate > 0.5:
            raise ValueError("gate must lie in (0, 1/2]")
        if steps is None:
            self._steps = np.ones((count, 2))
        else:
            if len(steps) != count or any(len(both) != 2 for both in steps):
                raise ValueError("steps needs two values per pair of the medium")
            self._steps = np.array(
                [
                    [_real(value, "steps of a pair", positive=True) for value in both]
                    for both in steps
                ],
                dtype=float,
            ).reshape(count, 2)

        self._clock = _real(clock, "clock")
        self._tolerance = _real(tolerance, "tolerance", positive=True)
        self._own = self._turn / (self._r * self._c)
        self._last = np.full(size, np.nan)
        if last is not None:
            if len(last) != size:
                raise ValueError("last needs one value per unit")
            for place, since in enumerate(last):
                if since is None:
                    continue
                since = _real(since, "last emission")
                if since > self._clock:
                    raise ValueError("a last emission cannot lie after the start")
                self._last[place] = since
        self._period = self._own.copy()
        if periods is not None:
            if len(periods) != size:
                raise ValueError("periods needs one value per unit")
            for place, held in enumerate(periods):
                if held is not None:
                    self._period[place] = _real(held, "held period", positive=True)
        # The units that hold the period that they have alone, and not one
        # that they took: an exchange moves that period with their rate.
        self._keeps = np.abs(self._period - self._own) <= _RELATIVE * self._own
        self._period[self._keeps] = self._own[self._keeps]
        if rails is not None:
            rails = (_real(rails[0], "VF_MIN"), float(rails[1]))
        self._rails = rails
        self.refusals = 0
        self.breaks = 0
        self.searches = 0
        self.flows = 0
        self._instants = 0
        self._assemble()

    # ------------------------------------------------------------------
    # State
    # ------------------------------------------------------------------
    @property
    def size(self) -> int:
        """The number of units."""
        return len(self.units)

    @property
    def clock(self) -> float:
        """The time of the state."""
        return self._clock

    @property
    def forms(self) -> tuple[float, ...]:
        """The form of every unit."""
        return tuple((self._y + self._sink).tolist())

    @property
    def rates(self) -> tuple[float, ...]:
        """The rate of every unit."""
        return tuple(self._r.tolist())

    @property
    def relations(self) -> tuple[float, ...]:
        """The conductance that every pair of the medium holds."""
        return tuple(self._k.tolist())

    @property
    def memory(self) -> tuple[tuple[float | None, float], ...]:
        """The last emission of every unit, or ``None``, and its period."""
        return tuple(
            (None if math.isnan(since) else since, period)
            for since, period in zip(self._last.tolist(), self._period.tolist())
        )

    def margins(self) -> tuple[float, ...]:
        """The outflow of every unit above the level at which it emits."""
        return tuple(self._margin().tolist())

    def stages(self) -> tuple[float, ...]:
        """The stage of every unit, in turns and not wrapped.

        The time since its last emission over the period that it holds. A
        unit that has not emitted has the angle of its form: the share of
        the fall of a unit alone, from its raised form to its floor, that
        its form has covered.
        """
        return tuple(self._stages().tolist())

    # ------------------------------------------------------------------
    # The flow
    # ------------------------------------------------------------------
    def _assemble(self) -> None:
        """The matrix of the outflow on the present relations."""
        size = self.size
        between = np.zeros((size, size))
        between[self._left, self._right] = self._k
        between[self._right, self._left] = self._k
        matrix = -between
        matrix[np.diag_indices(size)] += self._c + between.sum(axis=1)
        self._matrix = matrix
        self._solved = False

    def _solve(self) -> None:
        """The modes of the flow at the present relations and rates."""
        root = np.sqrt(self._r)
        decay, vectors = np.linalg.eigh(root[:, None] * self._matrix * root[None, :])
        self._decay = decay
        self._back = root[:, None] * vectors
        self._onto = vectors.T / root[None, :]
        self._lead = self._matrix @ self._back
        self._solved = True

    def _margin(self) -> Any:
        return self._matrix @ self._y - self._level

    def _search(self, limit: float) -> tuple[float, bool]:
        """Flow to the first crossing, or over ``limit`` when none comes first.

        Returns the time flowed and whether a unit stands at its level.
        Every margin is positive at the start. At a time ``t`` the margin
        ``m`` of a unit has the slope ``v``, and the absolute value of its
        second derivative is at most ``b`` from then on, so the margin
        stays positive for ``2 m / (sqrt(v^2 + 2 b m) - v)`` more. The
        search advances by the least of those times.
        """
        if not self._solved:
            self._solve()
        self.searches += 1
        decay, back, lead = self._decay, self._back, self._lead
        modes = self._onto @ self._y
        weight = np.abs(lead) * np.abs(modes)[None, :]
        tolerance = self._tolerance
        time = 0.0
        height = self._y
        arrived = False
        for _ in range(_MAX_SEARCH):
            fall = np.exp(-decay * time)
            part = modes * fall
            height = back @ part
            margin = self._matrix @ height - self._level
            self.flows += 1
            if margin.min() <= tolerance:
                arrived = True
                break
            slope = -(lead @ (part * decay))
            bound = weight @ (fall * decay * decay)
            root = np.sqrt(slope * slope + 2.0 * bound * margin)
            with np.errstate(divide="ignore", invalid="ignore"):
                reach = np.where(
                    slope > 0.0,
                    (slope + root) / bound,
                    2.0 * margin / (root - slope),
                )
            reach = np.where(np.isnan(reach), np.inf, reach)
            step = float(reach.min())
            if not time + step < limit:
                # No margin reaches zero before the end of the stretch.
                time = limit
                height = back @ (modes * np.exp(-decay * time))
                self.flows += 1
                break
            if not time + step > time:
                raise ValueError(
                    "the clock does not resolve the first crossing within the "
                    "tolerance"
                )
            time += step
        else:
            raise RuntimeError("the first crossing could not be located")
        self._y = height
        return time, arrived

    # ------------------------------------------------------------------
    # The rules at an instant
    # ------------------------------------------------------------------
    def _stages(self) -> Any:
        kept = (self._clock - self._last) / self._period
        with np.errstate(divide="ignore", invalid="ignore"):
            angle = np.log(self._span / self._y) / self._turn
        return np.where(np.isnan(self._last), angle, kept)

    def _weight(self, apart: Any) -> Any:
        """The weight of a distance in turns: one at zero, zero from the gate."""
        return np.maximum(0.0, 1.0 - apart / self._gate)

    def _write(
        self, stage: Any, periods: Any, fired: Any, written: Any
    ) -> list[tuple[int, int, float, float, float]]:
        """Rewrite once every pair with a unit that emitted in the event.

        The weight of a pair is that of its two stages times that of its
        two periods, read in their whole proportion: the stage of the
        slower unit is counted as many times as the whole number of
        periods of the quicker nearest to its own, and the periods weigh
        by the turns of that circle by which they miss it.
        """
        chosen = np.flatnonzero(~written & (fired[self._left] | fired[self._right]))
        if not chosen.size:
            return []
        left, right = self._left[chosen], self._right[chosen]
        first, second = periods[left], periods[right]
        short, long = np.minimum(first, second), np.maximum(first, second)
        count = np.maximum(1.0, np.rint(long / short))
        turns_left = np.where(first > second, count, 1.0)
        turns_right = np.where(second > first, count, 1.0)
        gap = np.abs(turns_left * stage[left] - turns_right * stage[right]) % 1.0
        weight = self._weight(np.minimum(gap, 1.0 - gap))
        weight = weight * self._weight(count * np.abs(1.0 - count * short / long))
        before = self._k[chosen]
        after = (1.0 - self._share) * before + self._share * self._full[chosen] * weight
        self._k[chosen] = after
        written[chosen] = True
        self._assemble()
        return [
            (int(one), int(other), float(read), float(held), float(value))
            for one, other, read, held, value in zip(left, right, weight, before, after)
        ]

    def _remember(self, unit: int) -> str:
        """The memory of ``unit`` at its emission, and what it did with its period."""
        since = float(self._last[unit])
        outcome = FIRST
        if not math.isnan(since):
            outcome = AGAIN
            if self._clock > since:
                kept = self._clock - since
                if kept >= (1.0 - self._gate) * self._own[unit]:
                    self._period[unit] = kept
                    self._keeps[unit] = False
                    outcome = TAKE
                else:
                    self.refusals += 1
                    outcome = KEEP
                    if self._period[unit] != self._own[unit]:
                        self.breaks += 1
                        outcome = BREAK
                    self._period[unit] = self._own[unit]
                    self._keeps[unit] = True
        self._last[unit] = self._clock
        return outcome

    def _exchange(self, emitted: Any) -> tuple[tuple[int, float], ...]:
        """The steps of capacity of the instant that closed.

        Every pair of the medium with one unit that emitted moves: the
        other unit rises by its steps and the emitter lowers by its own.
        """
        chosen = np.flatnonzero(emitted[self._left] != emitted[self._right])
        if not chosen.size:
            return ()
        left, right = self._left[chosen], self._right[chosen]
        emits = emitted[left]
        change = np.zeros(self.size)
        np.add.at(
            change,
            np.where(emits, right, left),
            np.where(emits, self._steps[chosen, 1], self._steps[chosen, 0]),
        )
        np.subtract.at(
            change,
            np.where(emits, left, right),
            np.where(emits, self._steps[chosen, 0], self._steps[chosen, 1]),
        )
        moved = np.flatnonzero(change)
        factor = self._rise ** change[moved]
        if self._rails is not None:
            total = np.diag(self._matrix)[moved]
            held = self._r[moved] * total
            for before, declared in zip(held.tolist(), (held * factor).tolist()):
                if capacity_within_rails(before, declared, self._rails) != declared:
                    raise ValueError(
                        "the exchange carries a capacity across a configured rail: "
                        "declare rails of capacity, VF_MIN and VF_MAX, that hold the run"
                    )
        self._r[moved] = self._r[moved] * factor
        self._own = self._turn / (self._r * self._c)
        self._period[self._keeps] = self._own[self._keeps]
        self._solved = False
        return tuple((int(unit), float(change[unit])) for unit in moved)

    def _instant(self) -> tuple[list[PulseEvent], list[Any], PulseInstant] | None:
        """Run the instant at which a unit stands at its level."""
        units, sink = self.units, self._sink
        tolerance = self._tolerance
        stage, periods = self._stages(), self._period.copy()
        emitted = np.zeros(self.size, dtype=bool)
        written = np.zeros(len(self.pairs), dtype=bool)
        events: list[PulseEvent] = []
        rewrites: list[Any] = []
        emitters: list[Any] = []
        outcomes: list[str] = []
        writes: list[tuple[Any, Any, float, float, float]] = []
        while True:
            targets = (self._margin() <= tolerance) & ~emitted
            if not targets.any():
                # No unit stands at its level that has not emitted at this
                # instant: it has closed. A unit that emitted and stands at
                # its level again emits in the instant that follows.
                break
            before = tuple((self._y + sink).tolist())
            fired = targets.copy()
            self._y[targets] += self._boost
            while True:
                opened = (self._margin() <= tolerance) & ~fired & ~emitted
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
        steps = tuple((units[unit], number) for unit, number in self._exchange(emitted))
        instant = PulseInstant(
            number=self._instants,
            time=self._clock,
            emitters=tuple(emitters),
            outcomes=tuple(outcomes),
            writes=tuple(writes),
            steps=steps,
        )
        self._instants += 1
        return events, rewrites, instant

    # ------------------------------------------------------------------
    # A run
    # ------------------------------------------------------------------
    def run(self, horizon: float, *, max_instants: int | None = None) -> PulseRun:
        """Run the law over ``horizon`` and return its record.

        ``max_instants`` stops the run when that many instants have closed.
        The kernel stays at the state that the run reaches, so a further
        run continues it.
        """
        horizon = _real(horizon, "horizon", positive=True)
        if max_instants is not None and (
            isinstance(max_instants, bool)
            or not isinstance(max_instants, int)
            or max_instants < 1
        ):
            raise ValueError("max_instants must be a positive integer or None")
        start = self._clock
        end = _real(start + horizon, "end time")
        refusals, breaks = self.refusals, self.breaks
        searches, flows = self.searches, self.flows
        events: list[PulseEvent] = []
        numbers: list[int] = []
        rewrites: list[Any] = []
        record: list[PulseInstant] = []
        exchanges: list[tuple[int, tuple[tuple[Any, float], ...]]] = []
        while self._clock < end and (
            max_instants is None or len(record) < max_instants
        ):
            margin = self._margin()
            if margin.min() > self._tolerance:
                clock, held = self._clock, self._y
                elapsed, arrived = self._search(end - clock)
                if not arrived:
                    self._clock = end
                    break
                event = _real(clock + elapsed, "event clock")
                if not clock < clock + 0.5 * elapsed < event and (
                    float(np.abs(self._margin() - margin).max()) > self._tolerance
                ):
                    # The clock does not tell the stretch that was flowed,
                    # and the margins moved by more than the tolerance over
                    # it: its instant would stand at the time of another.
                    self._y = held
                    raise ValueError(
                        "the clock does not resolve the first crossing within the "
                        "tolerance"
                    )
                self._clock = event
                continue
            found = self._instant()
            if found is None:
                continue
            fresh, written, instant = found
            events.extend(fresh)
            numbers.extend([instant.number] * len(fresh))
            rewrites.extend(written)
            record.append(instant)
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

    # ------------------------------------------------------------------
    # The graph of the staged law
    # ------------------------------------------------------------------
    @classmethod
    def from_graph(
        cls,
        graph: Any,
        *,
        pairs: Iterable[tuple[Any, Any]],
        full: float | Mapping[tuple[Any, Any], float],
        share: float,
        rise: float,
        floor: float | Mapping[Any, float] = FLOOR,
        boost: float = BOOST,
        gate: float = QUARTER_TURN,
        memory: Mapping[Any, tuple[float | None, float]] | None = None,
        steps: Mapping[tuple[Any, Any], float] | None = None,
        tolerance: float = 1e-12,
    ) -> PulseKernel:
        """The kernel of a graph prepared for the staged law.

        The arguments are those of
        :func:`tnfr.pulse.resonance.run_floor_resonance` for the set as it
        stands: ``pairs`` is its ``medium``, ``rise`` its ``exchange`` and
        ``steps`` its ``exchange_steps``. ``gate`` is the quarter turn of the
        set, which the gate of the memory and the two weights of the write
        read. The staged law takes its own ``gate`` for the memory alone and
        reads its weights at the registered quarter turn, so the two laws
        are one at that value, the default, and at no other. The units are
        the nodes of positive capacity, each with held sinks of one form
        for the whole medium. The graph is read and not changed:
        :meth:`commit` writes a state back.
        """
        units = tuple(node for node in graph if _capacity(graph, node) > 0.0)
        if not units:
            raise ValueError("at least one node of positive capacity is required")
        order = {node: place for place, node in enumerate(units)}
        listed, fulls = _admitted_medium(graph, order, pairs, full)
        sinks: list[float] = []
        rates: list[float] = []
        rests: set[float] = set()
        for unit in units:
            held = total = 0.0
            for other, data in graph[unit].items():
                weight = _real(data.get("weight", 1.0), "conductance")
                if weight < 0.0:
                    raise ValueError("conductance must be nonnegative")
                total += weight
                if other not in order:
                    held += weight
                    rests.add(_form(graph, other))
            if held <= 0.0:
                raise ValueError("every unit needs a held sink")
            sinks.append(held)
            rates.append(_capacity(graph, unit) / total)
        if len(rests) != 1:
            raise ValueError("the kernel needs one form for every sink of the medium")
        if isinstance(floor, Mapping):
            if set(floor) != set(units):
                raise ValueError("floor needs exactly one value per unit")
            floors: float | list[float] = [floor[unit] for unit in units]
        else:
            floors = floor
        last: list[float | None] = [None] * len(units)
        periods: list[float | None] = [None] * len(units)
        for unit, (since, held_period) in ({} if memory is None else memory).items():
            if unit not in order:
                raise ValueError("memory names a node that is no unit")
            last[order[unit]] = since
            periods[order[unit]] = held_period
        return cls(
            forms=[_form(graph, unit) for unit in units],
            rates=rates,
            pairs=[(order[left], order[right]) for left, right in listed],
            full=[fulls[pair] for pair in listed],
            share=share,
            rise=rise,
            gate=gate,
            relations=[
                (
                    _real(graph[left][right].get("weight", 1.0), "conductance")
                    if graph.has_edge(left, right)
                    else 0.0
                )
                for left, right in listed
            ],
            sinks=sinks,
            floors=floors,
            sink_form=rests.pop(),
            boost=boost,
            clock=_real(graph.graph.get("_t", 0.0), "graph clock"),
            tolerance=tolerance,
            rails=resolve_capacity_rails(graph.graph),
            units=units,
            last=last,
            periods=periods,
            steps=(
                None
                if steps is None
                else [
                    (steps[(left, right)], steps[(right, left)])
                    for left, right in listed
                ]
            ),
        )

    def commit(self, graph: Any) -> None:
        """Write the state of the kernel to the graph that it was read from.

        The forms, the relations, the capacities and the clock are written
        as the staged law leaves them. The stored phase of every unit is
        written from its stage at that clock, and each of its sinks stands
        half a turn from it. The stored pressure is refreshed by its owner
        in the engine and held to the form row of the kernel, as the
        staged law holds it to its own at the end of a run. No registered
        stage runs, so the history of operators that the engine keeps for
        a node does not move. On failure the graph is left as it was.
        """
        units = self.units
        if any(unit not in graph for unit in units):
            raise ValueError("the graph does not hold the units of the kernel")
        transaction = GraphTransactionSnapshot(graph)
        try:
            with edge_version_update(graph):
                for (left, right), value in zip(self.pairs, self._k.tolist()):
                    one, other = units[left], units[right]
                    if value > 0.0:
                        graph.add_edge(one, other, weight=value)
                    elif graph.has_edge(one, other):
                        graph.remove_edge(one, other)
            total = np.diag(self._matrix)
            stage = self._stages() % 1.0
            inside = set(units)
            for place, unit in enumerate(units):
                data = graph.nodes[unit]
                phase = math.tau * float(stage[place])
                set_attr(data, ALIAS_EPI, float(self._y[place] + self._sink))
                set_attr(data, ALIAS_VF, float(self._r[place] * total[place]))
                set_attr(data, ALIAS_THETA, phase)
                for other in graph[unit]:
                    if other not in inside:
                        set_attr(
                            graph.nodes[other],
                            ALIAS_THETA,
                            (phase + math.pi) % math.tau,
                        )
            graph.graph["_t"] = self._clock
            mark_dnfr_prep_dirty(graph)
            pressures = write_floor_pressures(graph)
            flow = (-(self._r * (self._matrix @ self._y))).tolist()
            for unit, rate in zip(units, flow):
                stored = _capacity(graph, unit) * pressures[unit]
                if abs(stored - rate) > _RELATIVE * max(1.0, abs(rate)):
                    raise RuntimeError(
                        "the live default pressure differs from the form row of "
                        "the kernel"
                    )
        except BaseException as failure:
            transaction.restore_after_failure(graph, failure)
            raise


def run_pulse_exact(
    medium: PulseMedium,
    *,
    horizon: float,
    memory: Mapping[Any, tuple[float | None, float]] | None = None,
    max_instants: int | None = None,
    tolerance: float = 1e-12,
) -> PulseRun:
    """Run the set as it stands on ``medium`` over ``horizon``, in closed form.

    The law is that of :func:`tnfr.pulse.law.run_pulse`, which executes it
    through registered stages at a declared step of the flow. Here no stage
    runs and the flow has no step: see :class:`PulseKernel`. ``memory``
    continues an earlier run on the same medium, and
    :func:`tnfr.pulse.law.memory_of` gives it from either record.

    The graph of the medium is left at the end of the run with the forms,
    the capacities, the relations, the clock, the stored phases and the
    stored pressure that :func:`tnfr.pulse.law.run_pulse` leaves, so either
    execution continues the other. The history of operators of a node,
    which a registered stage alone writes, does not move. On failure the
    graph is not changed.
    """
    if not isinstance(medium, PulseMedium):
        raise TypeError("medium must be a PulseMedium")
    numbers = medium.numbers
    kernel = PulseKernel.from_graph(
        medium.graph,
        pairs=medium.pairs,
        full=numbers.full,
        share=numbers.share,
        rise=numbers.rise,
        memory=memory,
        tolerance=tolerance,
    )
    run = kernel.run(horizon, max_instants=max_instants)
    kernel.commit(medium.graph)
    return run
