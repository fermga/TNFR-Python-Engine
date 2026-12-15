"""Whether one tolerance can stand for three: the statements and the instrument.

Proposition 65 of ``theory/PULSE_TOLERANCE.md`` is held here to closed forms
that another module owns, to the exact kernel followed from a state of rest,
and to pairs of units run along the line. The instrument of the declared
reading is held on runs small enough to say what it has to read, on runs of
the pilot starts and on results made by hand. No reserved start runs here.
"""

import hashlib
import itertools
import math
from pathlib import Path

import numpy as np
import pytest

import tnfr.pulse as pulse
from tests.operators import _floor_supplied_numbers as numbers
from tests.pulse import _pulse_rest_reading as rest
from tests.pulse import _pulse_tolerance_reading as tol
from tnfr.pulse import readers
from tnfr.pulse.kernel import PulseKernel

LINE = (0.05, 0.1, 0.15, 0.25, 0.35, 0.5)


def _power(point):
    return math.log(point["rise"]) / math.log(pulse.REGISTERED_RISE)


# ---------------------------------------------------------------------------
# The line: closed forms, against those of the reading of the numbers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tolerance", LINE)
def test_on_the_line_the_three_tolerances_are_one(tolerance):
    point = tol.point_of(tolerance)
    owned = numbers.tolerances(
        power=_power(point), quarter=point["quarter"], relations=point["full"]
    )
    assert list(owned.values()) == pytest.approx([tolerance] * 3, abs=1e-12)
    assert tol.tolerances_of(point) == pytest.approx(tuple(owned.values()), abs=1e-12)
    assert point["full"] == pytest.approx(numbers.relations_at(1.0 - tolerance))


def test_off_the_line_the_registered_point_holds_three_tolerances():
    low, high = (tol.tolerances_of(tol.registered(full)) for full in tol.BASES)
    assert low == pytest.approx((0.07371, 0.09727, 0.25), abs=5e-6)
    assert high == pytest.approx((0.07371, 0.24209, 0.25), abs=5e-6)
    assert numbers.tolerances(relations=0.3)["wave"] == pytest.approx(high[1])


def test_the_line_in_numbers():
    fulls = [tol.point_of(value)["full"] for value in np.linspace(0.01, 0.9, 90)]
    assert all(later > earlier for earlier, later in zip(fulls, fulls[1:]))
    # The full conductance starts below the tolerance, by the slope
    # e / (e - 1) ** 2, and crosses it once.
    assert fulls[0] / 0.01 == pytest.approx(math.e / (math.e - 1.0) ** 2, rel=0.02)
    low, high = 0.03, 0.15
    for _ in range(80):
        middle = 0.5 * (low + high)
        if tol.point_of(middle)["full"] < middle:
            low = middle
        else:
            high = middle
    assert low == pytest.approx(0.0737349, abs=1e-7)
    # The registered step and the registered quarter turn are points of it.
    step = tol.point_of(tol.REGISTERED_STEP)
    assert step["rise"] == pytest.approx(pulse.REGISTERED_RISE, rel=1e-12)
    assert step["full"] == pytest.approx(0.0737097, abs=1e-7)
    quarter = tol.point_of(pulse.QUARTER_TURN)
    assert quarter["rise"] == pytest.approx(4.0 / 3.0)
    assert quarter["full"] == pytest.approx(0.3133, abs=5e-5)
    with pytest.raises(ValueError, match="between zero and one"):
        tol.point_of(1.0)


@pytest.mark.parametrize("tolerance", LINE)
def test_the_closed_hold_edge_is_one_for_every_number_of_openers(tolerance):
    point = tol.point_of(tolerance)
    for openers in range(1, 7):
        assert tol.hold_edge(point, openers) == pytest.approx(
            1.0 - tolerance, abs=1e-12
        )
    # The wave alone would hold further with every unit more that opens.
    waves = [tol.wave_edge(openers * point["full"]) for openers in range(1, 5)]
    assert waves[0] == pytest.approx(1.0 - tolerance, abs=1e-12)
    assert all(later < earlier for earlier, later in zip(waves, waves[1:]))


def test_off_the_line_the_closed_hold_edge_reads_the_number_of_openers():
    point = tol.registered(0.1)
    by_hand = [
        math.log(1.0 + 1.0 / (1.0 / (math.e - 1.0) + 0.1 * openers))
        for openers in (1, 2, 3)
    ]
    assert [tol.hold_edge(point, openers) for openers in (1, 2, 3)] == pytest.approx(
        by_hand
    )
    assert by_hand == pytest.approx([0.9027, 0.8237, 0.7579], abs=5e-5)
    assert tol.hold_edge(point, 4) == 0.75


@pytest.mark.parametrize("tolerance", LINE)
def test_the_window_of_a_pair_apart_in_closed_form(tolerance):
    point = tol.point_of(tolerance)
    closed = (1.0 - tolerance + tolerance**2) / (1.0 - tolerance**2)
    assert tol.apart_edge(point) == pytest.approx(closed, abs=1e-12)
    owned = numbers.apart_window(rise=point["rise"], quarter=point["quarter"])
    assert owned == pytest.approx((closed, 1.0 / closed), abs=1e-12)
    # It lies inside one step of the exchange and closes at a half.
    assert 1.0 - tolerance < closed <= 1.0
    assert (closed == pytest.approx(1.0)) == (tolerance == 0.5)


# ---------------------------------------------------------------------------
# The hold edge on the kernel, followed from a state of rest
# ---------------------------------------------------------------------------


def _followed(point, openers, start=0.99, step=0.002, time=40.0):
    """The lowest ratio at which a unit stays with ``openers`` units of rate one.

    The set starts together with whole relations. The rate of the unit is
    lowered by ``step`` from the state that the run before left, and the
    unit is held while it shares every emission, the gate refuses nothing
    and the exchange never acts. Returns that ratio and the rhythm there.
    """
    size = openers + 1
    pairs = list(itertools.combinations(range(size), 2))
    state = {
        "forms": [pulse.form_at_stage(0.0)] * size,
        "relations": [point["full"]] * len(pairs),
        "last": None,
        "periods": None,
        "clock": 0.0,
    }
    ratio, held, rhythm = start, None, None
    while ratio > 0.4:
        kernel = PulseKernel(
            rates=[1.0] * openers + [ratio],
            pairs=pairs,
            full=point["full"],
            share=1.0,
            rise=point["rise"],
            gate=point["quarter"],
            **state,
        )
        run = kernel.run(time)
        if run.exchanges or run.refusals or len(readers.parts_of(run)) != 1:
            break
        held, rhythm = ratio, readers.structural_frequencies(run)[0]
        memory = kernel.memory
        state = {
            "forms": list(kernel.forms),
            "relations": list(kernel.relations),
            "last": [since for since, _period in memory],
            "periods": [period for _since, period in memory],
            "clock": kernel.clock,
        }
        ratio = round(ratio - step, 6)
    return held, rhythm


def test_beside_two_openers_the_edge_of_the_line_is_that_of_the_gate():
    held, rhythm = _followed(tol.point_of(0.15), 2)
    assert held == pytest.approx(0.85, abs=0.003)
    # In the unit of the rhythm of the set, the edge is one less the tolerance.
    assert held / rhythm == pytest.approx(0.85, abs=0.004)


@pytest.mark.slow
def test_the_edge_followed_from_rest_is_one_on_the_line_and_three_off_it():
    """Solved cases: one, two and three units that open a slower one."""
    for tolerance, edge in ((0.1, 0.900), (0.15, 0.850), (0.25, 0.746), (0.35, 0.642)):
        point = tol.point_of(tolerance)
        found = [_followed(point, openers) for openers in (1, 2, 3)]
        assert [held for held, _rhythm in found] == pytest.approx([edge] * 3, abs=1e-9)
        # Over the rhythm of the set it is one less the tolerance, within
        # the step by which the rate is lowered.
        for held, rhythm in found:
            assert 0.0 <= held / rhythm - (1.0 - tolerance) <= 0.002
    # Off the line the edge follows the wave: the table solved under
    # Proposition 48 for a full conductance of 0.1 gives 0.901, 0.821, 0.753.
    registered = [_followed(tol.registered(0.1), openers)[0] for openers in (1, 2, 3)]
    assert registered == pytest.approx([0.902, 0.822, 0.754], abs=1e-9)
    assert registered == pytest.approx([0.901, 0.821, 0.753], abs=0.003)
    # At a full conductance of 0.3 the gate binds from two units on.
    wider = [_followed(tol.registered(0.3), openers)[0] for openers in (1, 2, 3)]
    assert wider == pytest.approx([0.750, 0.746, 0.746], abs=1e-9)


# ---------------------------------------------------------------------------
# Two units on one pair, along the line
# ---------------------------------------------------------------------------


def _pair(point, ratio, lag):
    kernel = PulseKernel(
        forms=[pulse.form_at_stage(0.0), pulse.form_at_stage(lag)],
        rates=[1.0, ratio],
        pairs=[(0, 1)],
        full=point["full"],
        share=1.0,
        rise=point["rise"],
        gate=point["quarter"],
    )
    kernel.run(900.0)
    stretch = kernel.run(60.0)
    return kernel, stretch


def _pairs_along(tolerance, every):
    """Where pairs of start ratios within one step end, and what holds them apart."""
    point = tol.point_of(tolerance)
    rise = point["rise"]
    low, high = numbers.apart_window(rise=rise, quarter=tolerance)
    ends = {"one": 0, "apart": 0}
    ratios = np.exp(np.linspace(-math.log(rise), math.log(rise), 31)[1:-1])
    for ratio in ratios[::every]:
        kernel, stretch = _pair(point, float(ratio), 0.4)
        if len(readers.parts_of(stretch)) == 1:
            ends["one"] += 1
            continue
        ends["apart"] += 1
        paces = readers.structural_frequencies(stretch)
        times = readers.emission_times(stretch)
        _before, after = tol.rates_around(stretch, kernel.rates, rise)
        first, second = (0, 1) if times[0][-1] < times[1][-1] else (1, 0)
        ratio_after = after[first] / after[second]
        lagged = ((times[second][-1] - times[first][-1]) * paces[0]) % 1.0
        # Held by the exchange alone: no relation, one rhythm, the lag of two
        # units that take turns, with their ratio inside the window.
        assert kernel.relations == (0.0,)
        assert paces[0] == pytest.approx(paces[1], rel=1e-9)
        assert low < ratio_after < high
        assert lagged == pytest.approx(numbers.lag_alone(ratio_after, rise), abs=1e-8)
        assert tolerance < lagged < 1.0 - tolerance
    return ends


def test_a_pair_apart_on_the_line_stands_in_the_closed_window():
    """Ten start ratios within one step, at a tolerance of 0.15."""
    assert _pairs_along(0.15, 3) == {"one": 4, "apart": 6}


@pytest.mark.slow
@pytest.mark.parametrize(("tolerance", "apart"), [(0.1, 17), (0.15, 17), (0.25, 13)])
def test_pairs_within_one_step_end_as_one_or_in_the_window(tolerance, apart):
    assert _pairs_along(tolerance, 1) == {"one": 29 - apart, "apart": apart}


def test_the_rates_around_an_emission():
    """Two units that take turns: each rises one step and lowers one."""
    point = tol.point_of(0.15)
    rise = point["rise"]
    kernel, stretch = _pair(point, 0.9, 0.4)
    assert len(readers.parts_of(stretch)) == 2 and kernel.relations == (0.0,)
    before, after = tol.rates_around(stretch, kernel.rates, rise)
    for unit, start in enumerate((1.0, 0.9)):
        assert before[unit] == pytest.approx(after[unit] * rise, rel=1e-12)
        steps = math.log(after[unit] / start) / math.log(rise)
        assert steps == pytest.approx(round(steps), abs=1e-9)
    # The faster unit stands one step down after its emission.
    assert after == pytest.approx([1.0 / rise, 0.9], rel=1e-12)
    # The exchange keeps the product of the rates that the two hold at one time.
    assert math.prod(kernel.rates) == pytest.approx(0.9, rel=1e-12)
    # A unit with no relation reads a period at least its own: the rate at
    # which the gate reads it is at least its rhythm.
    paces = readers.structural_frequencies(stretch)
    assert all(before[unit] >= paces[unit] for unit in (0, 1))


# ---------------------------------------------------------------------------
# The decision: one tolerance of the relations, and a step that is not tied
# ---------------------------------------------------------------------------


def _ends(point, ratios, lags=(0.4,)):
    """How pairs of those start ratios end, and the relations of those apart."""
    ends = {"one": 0, "apart": 0}
    held = []
    for ratio in ratios:
        for lag in lags:
            kernel, stretch = _pair(point, float(ratio), lag)
            if len(readers.parts_of(stretch)) == 1:
                ends["one"] += 1
            else:
                ends["apart"] += 1
                held.append(kernel.relations[0])
    return ends, held


def test_the_set_takes_the_point_at_which_the_wave_holds_as_far_as_the_gate():
    adopted = tol.registered(pulse.FULL_CONDUCTANCE)
    exchange, wave, gate = tol.tolerances_of(adopted)
    assert wave == pytest.approx(gate) == pytest.approx(0.25)
    assert exchange == pytest.approx(tol.REGISTERED_STEP)
    # It shares the quarter turn and the full conductance of a point of the
    # line, and not its rise.
    line = tol.point_of(pulse.QUARTER_TURN)
    assert adopted["full"] == pytest.approx(line["full"], rel=1e-12)
    assert adopted["quarter"] == line["quarter"]
    assert line["rise"] == pytest.approx(4.0 / 3.0)
    assert adopted["rise"] == pulse.REGISTERED_RISE
    for openers in range(1, 7):
        assert tol.hold_edge(adopted, openers) == pytest.approx(0.75, abs=1e-12)


def test_a_unit_that_emits_alone_steps_once_for_each_of_its_pairs():
    """A step is counted by pair, and the gate reads the rate of a unit."""
    forms = [pulse.form_at_stage(0.9)] + [
        pulse.form_at_stage(0.1 * place) for place in (1, 2, 3)
    ]
    ends = {}
    for label, point in (
        ("adopted", tol.registered(pulse.FULL_CONDUCTANCE)),
        ("line", tol.point_of(pulse.QUARTER_TURN)),
    ):
        kernel = PulseKernel(
            forms=forms,
            rates=[1.0] * 4,
            pairs=[(0, 1), (0, 2), (0, 3)],
            full=point["full"],
            share=1.0,
            rise=point["rise"],
            gate=point["quarter"],
        )
        run = kernel.run(5.0, max_instants=1)
        assert run.record[0].emitters == (0,)
        assert run.record[0].steps == ((0, -3.0), (1, 1.0), (2, 1.0), (3, 1.0))
        assert kernel.rates[0] == pytest.approx(point["rise"] ** -3, rel=1e-12)
        ends[label] = kernel.rates[0]
    # Three pairs: 0.79 of its rate at the registered step, and 0.42 of it
    # where one step is the whole tolerance of the gate.
    assert ends["adopted"] == pytest.approx(0.7948, abs=5e-5)
    assert ends["line"] == pytest.approx(27.0 / 64.0, rel=1e-12)


def test_a_pair_within_the_tolerance_couples_at_the_registered_step():
    """Two units 0.78 and 0.82 of each other, inside the quarter of the gate."""
    adopted = tol.registered(pulse.FULL_CONDUCTANCE)
    for ratio in (0.78, 0.82):
        kernel, stretch = _pair(adopted, ratio, 0.4)
        assert len(readers.parts_of(stretch)) == 1
        assert kernel.relations[0] == pytest.approx(adopted["full"], rel=1e-9)
        # The exchange brought them one step nearer each, and they emit as one.
        assert kernel.rates == pytest.approx(
            (1.0 / adopted["rise"], ratio * adopted["rise"]), rel=1e-12
        )
    # On the line the same pairs take turns for good, with no relation.
    ends, held = _ends(tol.point_of(pulse.QUARTER_TURN), (0.78, 0.82))
    assert ends == {"one": 0, "apart": 2} and held == [0.0, 0.0]


@pytest.mark.slow
def test_on_the_line_the_exchange_holds_apart_pairs_that_the_tolerance_admits():
    """Thirteen start ratios from 0.76 to one, at two lags."""
    ratios = np.linspace(0.76, 1.0, 13)
    ends, held = _ends(tol.point_of(pulse.QUARTER_TURN), ratios, (0.4, 0.8))
    assert ends == {"one": 16, "apart": 10} and held == [0.0] * 10
    ends, _held = _ends(tol.registered(pulse.FULL_CONDUCTANCE), ratios, (0.4, 0.8))
    assert ends == {"one": 26, "apart": 0}


# ---------------------------------------------------------------------------
# The instrument
# ---------------------------------------------------------------------------


def test_the_instrument_and_the_declaration_are_kept_as_they_ran():
    """The module that made the runs and the text declared before them."""
    root = Path(__file__).resolve().parents[2]
    chapter = root / "theory" / "PULSE_TOLERANCE.md"
    if not chapter.is_file():
        pytest.skip("the chapter of the reading is not in this tree")
    module = Path(tol.__file__).read_bytes().replace(b"\r\n", b"\n")
    digest = hashlib.sha256(module).hexdigest()
    assert digest == (
        "4b617c09f8b1c4472832cc861e42ad2058be6425c4ff7bdea75c60e3c27e95cd"
    )
    stored = chapter.read_bytes().replace(b"\r\n", b"\n")
    declared = stored[:19831]
    assert declared.endswith(b"What follows was written after the runs. -->\n")
    assert digest.encode() in declared
    assert hashlib.sha256(declared).hexdigest() == (
        "cf343bfcc57b2d52ace761b12f1687a438801b0b761e34708af7777647b21cd4"
    )


def test_the_grid_is_the_declared_one():
    assert tol.MEDIA == tuple(rest.MEDIA) and tol.KINDS == rest.KINDS
    assert (tol.WINDOW, tol.FORMATION, tol.READ) == (100.0, 24, 3)
    assert tol.TOLERANCES == (
        0.05,
        tol.REGISTERED_STEP,
        0.1,
        0.15,
        0.2,
        0.25,
        0.3,
        0.35,
        0.5,
    )
    assert tol.REGISTERED_STEP == pytest.approx(0.0737117, abs=1e-7)
    assert tol.SHARES == (1.0, 1.0 - 1.0 / math.e) and tol.BASES == (0.1, 0.3)
    labels = [label for label, _point in tol.points()]
    assert labels[:2] == ["line 0.0500", "line 0.0737"]
    assert labels[-2:] == ["registered 0.1", "registered 0.3"] and len(labels) == 11
    assert len(tol.tasks()) == 11 * 2 * 5 * 2 * 4 == 880
    assert len(tol.tasks(tol.PILOT)) == 440
    # Starts that no look and no reading of the line have run.
    used = set(tol.PILOT) | set(rest.PILOT) | set(rest.RESERVED) | set(numbers.STARTS)
    assert not used & set(tol.RESERVED) and len(tol.RESERVED) == 4
    assert {task[2] for task in tol.tasks()} == set(tol.RESERVED)
    assert set(tol.FEW) | set(tol.EVERY) == set(tol.MEDIA)


def test_a_medium_within_the_tolerance_is_one_at_its_start_rates():
    """A run of the pilot starts: twelve units whose rates lie 0.25 apart."""
    point = tol.point_of(0.3)
    found = tol.run("complete12", ("draw", 0.15, 72), 0, point, 1.0)
    assert (found["size"], found["pairs"]) == (12, 66)
    assert found["kind"] == "one" and found["parts"] == [12]
    assert found["spread"] == pytest.approx(0.25005, abs=5e-6) and found["spread"] < 0.3
    assert found["coherence"] == pytest.approx(1.0) and found["whole"] == 66
    # The exchange left every rate where the start put it.
    assert found["steps"] == pytest.approx([0.0, 0.0], abs=1e-9)
    assert found["kept"] == pytest.approx(1.0, abs=1e-12)
    low, high = found["rhythms"]
    assert low == high and low > found["mean"]
    # The slowest unit stands inside the gate, at 0.777 of the rhythm.
    assert 1.0 - point["quarter"] <= found["gated"] == pytest.approx(0.7767, abs=5e-5)
    assert found["read_refusals"] == 0


@pytest.mark.slow
def test_a_medium_beyond_the_tolerance_is_cut_and_rests():
    """A run of the pilot starts: rates 0.3 apart at a tolerance of a tenth."""
    point = tol.point_of(0.1)
    found = tol.run("complete12", ("step", 0.3), 1, point, 1.0)
    assert found["kind"] == "settled" and found["parts"] == [5, 7]
    # Every pair inside a part is whole, and no pair between the two is held.
    assert (found["held"], found["whole"], found["held_between"]) == (31, 31, 0)
    assert found["coherence"] == pytest.approx(31 / 66, abs=1e-12)
    assert found["pairs_between"] == 35
    assert found["gated"] >= 0.9 and found["read_refusals"] == 0
    whole = [round(value) for value in found["steps"]]
    assert found["steps"] == pytest.approx(whole, abs=1e-9) and whole == [-7, 0]
    assert found["rhythms"][0] == pytest.approx(found["rhythms"][1], rel=1e-9)
    assert found["rhythms"][0] > found["mean"]
    assert found["kept"] == pytest.approx(1.0, abs=1e-12)


def _found(kind="settled", parts=(4, 8), **changes):
    base = {
        "size": 12,
        "kind": kind,
        "parts": list(parts),
        "rhythms": [1.05, 1.05],
        "mean": 1.0,
        "kept": 1.0,
        "coherence": 0.5,
        "gated": 0.99,
        "read_refusals": 0,
        "seconds": 1.0,
    }
    base.update(changes)
    return base


def _grid(change=None):
    """Results made by hand in which every criterion holds, but for ``change``."""
    results = []
    for label, point in tol.points():
        value = point["quarter"] if label.startswith("line") else None
        for share in tol.SHARES:
            for name in tol.MEDIA:
                for seed in (4, 5):
                    if value is None:
                        found = _found("settled", (6, 6), coherence=0.9)
                    elif value >= 0.3:
                        found = _found("one", (12,), coherence=1.0)
                    elif value in tol.MIDDLE and name in tol.EVERY:
                        found = _found("moving", (6, 6), coherence=0.4 + value)
                    else:
                        count = max(2, round(0.6 / value))
                        found = _found("settled", (1,) * count, coherence=0.4 + value)
                    task = [name, ["step", 0.3], seed, label, point, share]
                    if change is not None:
                        found = change(task, found)
                    results.append((task, found))
    return results


def test_the_criteria_are_read_from_the_runs():
    found = tol.regularities(_grid())
    assert (found["runs"], found["missing"]) == (220, 0)
    for key in ("C1", "C2", "T4", "T6", "T7", "T8"):
        assert found[key]["holds"] is True
    assert found["T8"] == {"rest": 204, "refused": 0, "holds": True}
    assert found["C1"]["runs"] == 204
    for key in ("T1", "T2", "T3", "T5"):
        assert set(found[key]) == {"1.0", str(round(tol.TIED_SHARE, 6))}
        assert all(cell["holds"] is True for cell in found[key].values())
    assert found["share"] == {"compared": 110, "same": 110}
    assert found["T6"] == {"rest": 108, "runs": 108, "holds": True}
    assert found["T7"] == {"moving": 16, "runs": 16, "holds": True}

    def at(label, **fields):
        def change(task, one):
            return dict(one, **fields) if task[3] == label else one

        return change

    quarter = tol.label_of(0.25)
    # The gate: a unit below the edge in a stretch at rest with no refusal.
    low = tol.regularities(_grid(at(quarter, gated=0.7499)))
    assert low["C1"]["holds"] is False and low["C1"]["worst"] < 0.0
    assert low["T8"]["holds"] is True
    # A refusal in a stretch at rest is counted apart: the proof does not
    # bound that run, and the control leaves it out.
    refused = tol.regularities(_grid(at(quarter, read_refusals=1, gated=0.7)))
    assert refused["T8"]["holds"] is False and refused["T8"]["refused"] == 20
    assert refused["C1"]["holds"] is True and refused["C1"]["runs"] == 184
    # The product of the rates.
    assert tol.regularities(_grid(at(quarter, kept=1.001)))["C2"]["holds"] is False
    # The order of the cut: more parts at a larger tolerance.
    more = tol.regularities(_grid(at(tol.label_of(0.35), parts=[1] * 12)))
    assert all(cell["holds"] is False for cell in more["T1"].values())
    # One below the spread, or parts at a tolerance of a half.
    one = tol.regularities(_grid(at(tol.label_of(0.1), kind="one", parts=[12])))
    assert all(cell["holds"] is False for cell in one["T2"].values())
    cut = tol.regularities(_grid(at(tol.label_of(0.5), kind="settled", parts=[6, 6])))
    assert all(cell["holds"] is False for cell in cut["T2"].values())
    # Rest from a tolerance of 0.3.
    moving = tol.regularities(_grid(at(tol.label_of(0.3), kind="moving")))
    assert all(cell["holds"] is False for cell in moving["T3"].values())
    # One rhythm, at the mean of the rates or above.
    two = tol.regularities(_grid(at(quarter, rhythms=[1.05, 1.06])))
    assert two["T4"]["holds"] is False
    under = tol.regularities(_grid(at(quarter, rhythms=[0.99, 0.99])))
    assert under["T4"]["holds"] is False
    # Beside the registered point at the quarter turn.
    apart = tol.regularities(_grid(at(quarter, parts=[1] * 12)))
    assert all(cell["holds"] is False for cell in apart["T5"].values())
    # The two kinds of media.
    few = tol.regularities(
        _grid(
            lambda task, one: dict(one, kind="moving") if task[0] == "ring24" else one
        )
    )
    assert few["T6"]["holds"] is False
    still = tol.regularities(
        _grid(
            lambda task, one: (
                dict(one, kind="settled") if task[0] in tol.EVERY else one
            )
        )
    )
    assert still["T7"]["holds"] is False
    # A run that failed is a run that is missing.
    missing = tol.regularities(_grid()[:-1] + [(_grid()[-1][0], {"error": "x"})])
    assert missing["missing"] == 1
