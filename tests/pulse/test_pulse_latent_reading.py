"""A latent stretch after an emission: the statements and the instrument.

Proposition 66 of ``theory/PULSE_LATENT.md`` is held here on runs of the
model of the reading, which extends the exact kernel of the engine, and on
the solved cases of the chapter. The instrument of the declared reading is
held to the kernel where no unit is latent, on a start short enough to say
what it has to read and on results made by hand. No reserved start runs
here.
"""

import hashlib
import itertools
import math
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

import tnfr.pulse as pulse
from tests.pulse import _pulse_latent_reading as lat
from tests.pulse import _pulse_rest_reading as rest
from tests.pulse import _pulse_tolerance_reading as tol
from tnfr.pulse import readers
from tnfr.pulse.kernel import PulseKernel
from tnfr.pulse.record import KEEP, TAKE

DRAWN = ("draw", 0.15, 72)
FORMS = (lat.QUARTER, lat.GATE, lat.EXCHANGE)


def _start(name, seed, kind=DRAWN):
    """The start of a medium of the reading, or of every pair of ``name`` units."""
    graph = rest.MEDIA[name]() if isinstance(name, str) else nx.complete_graph(name)
    size = graph.number_of_nodes()
    return {
        "forms": rest.forms_of(size, seed),
        "rates": rest.rates_of(size, kind),
        "pairs": [tuple(sorted(pair)) for pair in graph.edges],
    }


def _trace(run):
    return [(one.time, tuple(one.emitters)) for one in run.record]


class _Never(lat.LatentKernel):
    """The run of a form in which no unit is ever latent."""

    def _latent(self):
        return np.zeros(self.size, dtype=bool)


# ---------------------------------------------------------------------------
# The model against the kernel of the engine
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["ring24", "complete12"])
def test_with_no_latent_unit_the_model_is_the_kernel(name):
    numbers = lat.numbers_of_the_set()
    start = _start(name, 0)
    base = PulseKernel(
        full=numbers["full"],
        share=1.0,
        rise=numbers["rise"],
        gate=numbers["quarter"],
        **start,
    )
    found = base.run(120.0)
    same = lat.kernel_of(lat.SET, share=1.0, **start)
    again = same.run(120.0)
    assert same.trace == _trace(found)
    assert again.forms == found.forms and again.rates == found.rates
    assert again.relations == found.relations
    # The run of a form, on its own path of the model, with no unit latent.
    never = _Never(
        latent=lat.GATE,
        full=numbers["full"],
        share=1.0,
        rise=numbers["rise"],
        gate=numbers["quarter"],
        **start,
    )
    last = never.run(120.0)
    assert lat.first_difference(_trace(found), never.trace, within=1e-9) is None
    assert last.rates == pytest.approx(found.rates, rel=1e-12)
    assert last.forms == pytest.approx(found.forms, abs=1e-9)
    assert last.refusals == found.refusals and never.waited == 0


def test_the_numbers_of_the_reading_are_those_of_the_set():
    assert lat.numbers_of_the_set() == {
        "full": pulse.FULL_CONDUCTANCE,
        "rise": pulse.REGISTERED_RISE,
        "quarter": pulse.QUARTER_TURN,
    }
    with pytest.raises(ValueError, match="one of the laws"):
        lat.kernel_of("silent", share=1.0, **_start("complete12", 0))


# ---------------------------------------------------------------------------
# Proposition 66
# ---------------------------------------------------------------------------
def test_a_run_that_the_gate_does_not_refuse_is_kept_by_the_stretches():
    """The first statement, on a ring that the set brings to rest."""
    start = _start("ring24", 0)
    base = lat.kernel_of(lat.SET, share=1.0, **start)
    found = base.run(150.0)
    assert found.refusals == 0 and base.places[:3] == [0, 0, 0]
    for law in (lat.QUARTER, lat.GATE):
        kernel = lat.kernel_of(law, share=1.0, **start)
        kernel.run(150.0)
        assert lat.first_difference(base.trace, kernel.trace) is None
        assert kernel.waited == 0 and kernel.ended == 0


def test_to_the_gate_no_emission_is_refused():
    """The third statement, (a), where the gate of the set refuses often."""
    start = _start("torus36", 0)
    base = lat.kernel_of(lat.SET, share=1.0, **start)
    found = base.run(200.0)
    assert found.refusals > 100 and base.places[2] == found.refusals
    gate = lat.kernel_of(lat.GATE, share=1.0, **start)
    again = gate.run(200.0)
    assert again.refusals == 0 and again.breaks == 0
    assert gate.places[:3] == [0, 0, 0]
    assert lat.first_difference(base.trace, gate.trace) is not None
    # The quarter turn has nothing to hold back there.
    quarter = lat.kernel_of(lat.QUARTER, share=1.0, **start)
    quarter.run(200.0)
    assert lat.first_difference(base.trace, quarter.trace) is None


def test_the_exchange_brings_a_latent_unit_to_its_gate_at_the_same_time():
    """The third statement, (b): the solved instant of the chapter."""
    start = _start("complete12", 0)
    base = lat.kernel_of(lat.SET, share=1.0, **start)
    before = lat.kernel_of(lat.SET, share=1.0, **start)
    before.run(1.5, max_instants=3)
    found = base.run(1.5)
    fourth = found.record[3]
    assert len(fourth.emitters) == 12
    assert fourth.outcomes[fourth.emitters.index(7)] == KEEP
    place = (fourth.time - found.record[2].time) * before.rates[7]
    assert place == pytest.approx(0.703, abs=5e-4)
    quarter, rise = pulse.QUARTER_TURN, pulse.REGISTERED_RISE
    assert (1.0 - quarter) / rise**11 <= place < 1.0 - quarter

    gate = lat.kernel_of(lat.GATE, share=1.0, **start)
    again = gate.run(1.5)
    held, late = again.record[3], again.record[4]
    assert held.time == fourth.time
    assert sorted(held.emitters) == [unit for unit in range(12) if unit != 7]
    assert dict(held.steps)[7] == 11.0
    assert late.time == held.time and late.emitters == (7,)
    assert late.outcomes == (TAKE,) and dict(late.steps)[7] == -11.0
    assert gate.waited == 0 and gate.ended == 0


def _followed(law, openers, start=0.99, step=0.002, span=40.0):
    """The lowest ratios at which a unit stays with ``openers`` units of rate one.

    The set starts together with whole relations, and the rate of the unit
    is lowered by ``step`` from the state that the run before left. The
    first ratio is the lowest at which it shares every instant with no
    refusal and no step of the exchange, and the second the lowest at which
    it emits at every time of the set with every relation whole.
    """
    size = openers + 1
    pairs = list(itertools.combinations(range(size), 2))
    full = pulse.FULL_CONDUCTANCE
    state = {
        "forms": [pulse.form_at_stage(0.0)] * size,
        "relations": [full] * len(pairs),
        "last": None,
        "periods": None,
        "clock": 0.0,
    }
    ratio = start
    by_instant = by_time = None
    together = True
    while ratio > 0.4:
        kernel = lat.kernel_of(
            law, rates=[1.0] * openers + [ratio], pairs=pairs, share=1.0, **state
        )
        run = kernel.run(span)
        _times, parts, _kind, _again = lat.by_time(run.record, run.units)
        whole = all(value >= (1.0 - 1e-9) * full for value in kernel.relations)
        if len(parts) != 1 or run.refusals or not whole:
            break
        by_time = ratio
        together = together and len(readers.parts_of(run)) == 1 and not run.exchanges
        if together:
            by_instant = ratio
        memory = kernel.memory
        state = {
            "forms": list(kernel.forms),
            "relations": list(kernel.relations),
            "last": [since for since, _period in memory],
            "periods": [period for _since, period in memory],
            "clock": kernel.clock,
        }
        ratio = round(ratio - step, 6)
    return by_instant, by_time


@pytest.mark.slow
@pytest.mark.parametrize(
    ("law", "openers", "by_instant", "by_time"),
    [
        (lat.SET, 2, 0.746, 0.746),
        (lat.GATE, 1, 0.746, 0.742),
        (lat.GATE, 2, 0.746, 0.638),
        (lat.GATE, 3, 0.746, 0.592),
        (lat.GATE, 4, 0.746, 0.548),
    ],
)
def test_by_time_the_edge_to_the_gate_reads_the_units_that_open(
    law, openers, by_instant, by_time
):
    """The third statement, (c): the solved edges of the chapter."""
    found = _followed(law, openers)
    assert found[0] == pytest.approx(by_instant, abs=0.0021)
    assert found[1] == pytest.approx(by_time, abs=0.0021)
    if law == lat.GATE:
        quarter, rise = pulse.QUARTER_TURN, pulse.REGISTERED_RISE
        closed = max(
            tol.wave_edge(pulse.FULL_CONDUCTANCE * openers),
            (1.0 - quarter) / rise**openers,
        )
        assert abs(found[1] - closed) <= 0.009


def test_under_the_quarter_turn_a_unit_emits_once_at_a_time():
    """The fourth statement, where the set has units that emit again at once."""
    start = _start(64, 0)
    base = lat.kernel_of(lat.SET, share=1.0, **start)
    base.run(5.0)
    assert base.places[0] > 100
    quarter = lat.kernel_of(lat.QUARTER, share=1.0, **start)
    found = quarter.run(5.0)
    assert quarter.places[:2] == [0, 0]
    assert quarter.waited >= 1
    assert len(quarter.trace) < len(base.trace)
    times = readers.emission_times(found)
    own = 1.0 / max(quarter.rates)
    for emitted in times.values():
        assert all(gap > 0.2 * own for gap in np.diff(emitted))


def _pair(law, ratio=0.9, lag=0.4):
    kernel = lat.kernel_of(
        law,
        forms=[pulse.form_at_stage(0.0), pulse.form_at_stage(lag)],
        rates=[1.0, ratio],
        pairs=[(0, 1)],
        share=1.0,
    )
    kernel.run(900.0)
    return kernel, kernel.run(60.0)


def test_under_the_stretch_of_the_exchange_a_pair_shares_a_time_and_no_instant():
    """The fifth statement, on a pair that the set brings to emit as one."""
    kernel, stretch = _pair(lat.EXCHANGE)
    times, parts, kind, again = lat.by_time(stretch.record, stretch.units)
    assert len(readers.parts_of(stretch)) == 2
    assert (len(parts), kind, again) == (1, "one", 0)
    assert len(stretch.record) == 2 * times == len(stretch.exchanges)
    assert kernel.relations[0] == pytest.approx(pulse.FULL_CONDUCTANCE)
    for first, second in zip(stretch.record[::2], stretch.record[1::2]):
        assert second.time - first.time <= lat.SAME_TIME
        (one,), (other,) = first.emitters, second.emitters
        assert one != other
        assert dict(first.steps) == {one: -1.0, other: 1.0}
        assert dict(second.steps) == {one: 1.0, other: -1.0}
    # Once one unit has emitted without the other, no instant holds the two.
    alone = [len(emitters) == 1 for _time, emitters in kernel.trace]
    assert all(alone[alone.index(True) :])

    for law in (lat.SET, lat.GATE):
        kernel, stretch = _pair(law)
        assert len(readers.parts_of(stretch)) == 1 and not stretch.exchanges
        assert all(len(one.emitters) == 2 for one in stretch.record)


@pytest.mark.slow
def test_pairs_of_the_chapter_under_the_three_laws():
    """Every fifth ratio of the 41 of the chapter, at its four lags."""
    ratios = [round(0.60 + 0.05 * place, 4) for place in range(9)]
    counted = {law: {"one": 0, "split": 0} for law in (lat.SET, lat.GATE, lat.EXCHANGE)}
    for law, ratio, lag in itertools.product(counted, ratios, (0.2, 0.4, 0.6, 0.8)):
        kernel, stretch = _pair(law, ratio, lag)
        times, parts, _kind, _again = lat.by_time(stretch.record, stretch.units)
        whole = kernel.relations[0] >= (1.0 - 1e-9) * pulse.FULL_CONDUCTANCE
        counted[law]["one"] += len(parts) == 1 and whole
        counted[law]["split"] += len(stretch.record) != times
        if law != lat.EXCHANGE:
            assert len(readers.parts_of(stretch)) == 1 and not stretch.exchanges
        elif len(stretch.record) != times:
            assert stretch.exchanges
    assert counted[lat.SET] == {"one": 36, "split": 0}
    assert counted[lat.GATE] == {"one": 36, "split": 0}
    assert counted[lat.EXCHANGE]["one"] == 36
    assert counted[lat.EXCHANGE]["split"] >= 30


class _Followed(lat.LatentKernel):
    """The model, with every unit that waited followed to its next emission."""

    def __init__(self, **given):
        super().__init__(**given)
        self.after = []

    def _remember(self, unit):
        since = float(self._last[unit])
        if (unit, since) in self._noted:
            self.after.append((self._clock - since) / float(self._own[unit]))
        return super()._remember(unit)


@pytest.mark.parametrize(("law", "stretch"), [(lat.QUARTER, 0.25), (lat.GATE, 0.75)])
def test_a_unit_that_waited_emits_later_in_its_cycle(law, stretch):
    """What the instrument could not count, on the solved case of 64 units.

    The count that the instrument keeps of the emissions of a unit that had
    waited is taken off before it can be read, so it stays at zero. Here the
    unit that waits is followed to its next emission.
    """
    numbers = lat.numbers_of_the_set()
    kernel = _Followed(
        latent=law,
        full=numbers["full"],
        share=1.0,
        rise=numbers["rise"],
        gate=numbers["quarter"],
        **_start(64, 0),
    )
    kernel.run(5.0)
    assert kernel.waited == 1 and len(kernel.after) == 1
    assert kernel.after[0] == pytest.approx(0.89, abs=0.01)
    assert abs(kernel.after[0] - stretch) > 0.1
    assert kernel.ended == 0


def test_a_held_form_moves_the_sink_ratio_of_the_identity():
    """The sixth statement, in closed form."""
    above = pulse.FLOOR - pulse.SINK_FORM
    turn = math.log((above + pulse.BOOST) / above)
    assert turn == pytest.approx(1.0)
    assert pulse.BOOST / (above + pulse.BOOST) == pytest.approx(1.0 - 1.0 / math.e)
    held = pulse.QUARTER_TURN
    # At the sink ratio of the set a unit alone would live a third longer.
    assert turn / (1.0 - held) == pytest.approx(4.0 / 3.0)
    # The identity of capacity and rhythm holds where the fall takes the
    # rest of the period.
    ratio = 1.0 - math.exp(-(1.0 - held))
    floor = pulse.BOOST * (1.0 - ratio) / ratio
    assert math.log((floor + pulse.BOOST) / floor) == pytest.approx(1.0 - held)
    assert ratio == pytest.approx(0.5276, abs=5e-5)


# ---------------------------------------------------------------------------
# The instrument
# ---------------------------------------------------------------------------
# The text declared before the runs: its length in bytes, with line endings as
# the repository stores them, and its SHA-256.
DECLARED = 25176
PREFIX = "b97e382070924bd911de4aa220b69273b966da1cf704bbe419954d8aea4cb54a"


def test_the_instrument_and_the_declaration_are_kept_as_they_ran():
    """The module that made the runs and the text declared before them."""
    root = Path(__file__).resolve().parents[2]
    chapter = root / "theory" / "PULSE_LATENT.md"
    if not chapter.is_file():
        pytest.skip("the chapter of the reading is not in this tree")
    module = Path(lat.__file__).read_bytes().replace(b"\r\n", b"\n")
    digest = hashlib.sha256(module).hexdigest()
    assert digest == (
        "20fcbe902a9cc5c7d408759257a6b706b734c1b207dc1eed4772f78d6bdd7d4d"
    )
    stored = chapter.read_bytes().replace(b"\r\n", b"\n")
    declared = stored[:DECLARED]
    assert declared.endswith(b"What follows was written after the runs. -->\n")
    assert digest.encode() in declared
    assert hashlib.sha256(declared).hexdigest() == PREFIX


def test_the_grid_is_the_declared_one():
    assert lat.MEDIA == tuple(rest.MEDIA) and lat.KINDS == rest.KINDS
    assert (lat.WINDOW, lat.FORMATION, lat.READ) == (100.0, 24, 3)
    assert lat.SHARES == (1.0, 0.1)
    assert lat.LAWS == ("set", "quarter", "gate", "exchange")
    todo = lat.tasks()
    assert len(todo) == 80
    assert (
        len({(name, tuple(kind), seed, share) for name, kind, seed, share in todo})
        == 80
    )
    assert {task[2] for task in todo} == {12, 13, 14, 15}
    # No look and no earlier reading of the line ran the reserved starts.
    earlier = set(rest.PILOT) | set(rest.RESERVED) | set(tol.RESERVED) | {2, 3}
    assert not set(lat.RESERVED) & (earlier | set(lat.PILOT))
    assert len(lat.tasks(lat.PILOT)) == 40


def test_a_start_reads_the_four_laws(monkeypatch):
    monkeypatch.setattr(lat, "FORMATION", 2)
    found = lat.run("complete12", DRAWN, 0, 1.0)
    assert (found["size"], found["pairs"]) == (12, 66)
    for law in lat.LAWS:
        one = found[law]
        assert one["kept"] == pytest.approx(1.0, abs=1e-9)
        assert sum(one["parts"]) == sum(one["timed_parts"]) == 12
        assert one["read_times"] <= one["read_instants"] <= one["instants"]
        assert sum(one["places"]) >= one["instants"]
    assert found[lat.SET]["parted"] is None and found[lat.QUARTER]["parted"] is None
    assert found[lat.SET]["refusals"] >= 1
    assert found[lat.GATE]["parted"][0] == 3
    assert found[lat.GATE]["refusals"] == 0 and found[lat.GATE]["breaks"] == 0
    assert found[lat.EXCHANGE]["parted"] is not None
    assert found[lat.SET]["read_instants"] == found[lat.SET]["read_times"]


def test_a_stretch_is_read_by_time():
    class Instant:
        def __init__(self, time, emitters):
            self.time, self.emitters = time, emitters

    # Two units at one time in two instants, and a third that takes turns.
    record = []
    for cycle in range(4):
        record.append(Instant(float(cycle), (0,)))
        record.append(Instant(cycle + 5e-10, (1,)))
        record.append(Instant(cycle + 0.5, (2,)))
    times, parts, kind, again = lat.by_time(record, (0, 1, 2))
    assert (times, kind, again) == (8, "settled", 0)
    assert sorted(parts) == [[0, 1], [2]]
    # A unit that emits twice at one time is counted once in its part.
    record = [Instant(1.0, (0, 1)), Instant(1.0, (0,)), Instant(2.0, (0, 1))]
    times, parts, kind, again = lat.by_time(record, (0, 1))
    assert (times, kind, again) == (2, "one", 1) and parts == [[0, 1]]


def _law(**changes):
    found = {
        "kind": "one",
        "parts": [12],
        "timed_kind": "one",
        "timed_parts": [12],
        "instants": 20,
        "read_instants": 5,
        "read_times": 5,
        "again": 0,
        "coherence": 1.0,
        "held_between": 0,
        "pairs_between": 0,
        "kept": 1.0,
        "refusals": 0,
        "read_refusals": 0,
        "breaks": 0,
        "read_exchanges": 0,
        "places": [0, 0, 0, 48, 12],
        "waited": 0,
        "ended": 0,
        "parted": None,
        "seconds": 0.0,
    }
    found.update(changes)
    return found


def _made(**laws):
    found = {"size": 12, "pairs": 66}
    for law in lat.LAWS:
        found[law] = laws.get(law, _law())
    if lat.EXCHANGE not in laws:
        found[lat.EXCHANGE] = _law(
            kind="settled", parts=[6, 6], read_instants=10, parted=[1, 0.5]
        )
    return found


def _grid(changed=None):
    results = []
    for share in lat.SHARES:
        for seed in range(10):
            task = ["complete12", ["step", 0.3], seed, share]
            results.append((task, _made()))
    for place, found in (changed or {}).items():
        results[place] = (results[place][0], found)
    return results


def test_the_criteria_are_read_from_the_runs():
    found = lat.regularities(_grid())
    assert (found["starts"], found["missing"]) == (20, 0)
    assert found["C1"] == {
        "gate": {"runs": 20, "held": 20},
        "quarter": {"runs": 20, "held": 20},
        "holds": True,
    }
    assert found["C3"] == {"runs": 80, "held": 80, "holds": True}
    for name in ("C2", "T1", "T2", "T3", "T4", "T5", "T6"):
        assert found[name]["holds"] is True
    assert found["T3"]["rest"] == [20, 20] and found["T5"]["split"] == 20
    assert found["table"]["exchange | 1.0"]["at_one_time"] == 10
    assert found["same_by_time"]["gate | 0.1"] == 10
    assert found["by_medium"]["set | 1.0 | complete12"]["kinds"] == "o" * 10

    # A start in which the set refuses and moves, and the stretch to the
    # gate rests in fewer parts: no control reads it, and T3 and T4 hold.
    moved = _made(
        set=_law(
            kind="moving",
            parts=[6, 6],
            timed_kind="moving",
            timed_parts=[6, 6],
            refusals=3,
            places=[0, 0, 3, 45, 12],
        ),
        quarter=_law(
            kind="moving",
            parts=[6, 6],
            timed_kind="moving",
            timed_parts=[6, 6],
            refusals=3,
            places=[0, 0, 3, 45, 12],
        ),
        gate=_law(parted=[4, 2.0], read_instants=10),
    )
    found = lat.regularities(_grid({0: moved}))
    assert found["C1"]["gate"] == {"runs": 19, "held": 19}
    assert found["T3"] == {"starts": 20, "rest": [20, 19], "holds": True}
    assert found["T1"]["holds"] and found["T4"]["holds"] and found["C2"]["holds"]
    assert found["same_by_time"]["gate | 1.0"] == 9
    assert found["table"]["gate | 1.0"]["at_one_time"] == 1


def test_each_criterion_fails_on_what_it_reads():
    parted = _made(quarter=_law(parted=[2, 1.0]))
    found = lat.regularities(_grid({3: parted}))
    assert not found["C1"]["holds"] and not found["T1"]["holds"]
    assert found["C1"]["quarter"] == {"runs": 20, "held": 19}

    refused = _made(gate=_law(refusals=1, places=[0, 0, 1, 47, 12]))
    assert not lat.regularities(_grid({3: refused}))["C2"]["holds"]
    early = _made(quarter=_law(places=[1, 0, 0, 47, 12], parted=[2, 1.0]))
    assert not lat.regularities(_grid({3: early}))["C2"]["holds"]
    drifted = _made(gate=_law(kept=1.0 + 1e-6))
    assert not lat.regularities(_grid({3: drifted}))["C3"]["holds"]

    waited = _made(gate=_law(waited=1, ended=1, parted=[2, 1.0]))
    found = lat.regularities(_grid({3: waited}))
    assert found["T2"] == {"starts": 20, "waits": 1, "holds": False}

    restless = _made(gate=_law(timed_kind="moving", timed_parts=[4, 4, 4]))
    found = lat.regularities(_grid({place: restless for place in (1, 2, 3)}))
    assert found["T3"]["rest"] == [17, 20] and not found["T3"]["holds"]
    assert found["T4"] == {"starts": 20, "fewer": 17, "holds": False}

    whole = _made(exchange=_law())
    found = lat.regularities(_grid({place: whole for place in (1, 2, 3)}))
    assert found["T5"] == {"starts": 20, "split": 17, "holds": False}

    twice = _made(set=_law(again=1))
    assert not lat.regularities(_grid({3: twice}))["T6"]["holds"]

    results = _grid()
    results[5] = (results[5][0], {"error": "ValueError: no run"})
    found = lat.regularities(results)
    assert (found["starts"], found["missing"]) == (20, 1)
    assert found["T1"] == {"starts": 19, "same": 19, "holds": True}
