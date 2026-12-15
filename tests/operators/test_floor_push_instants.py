"""The answers of a medium to one push on a rate, over the instants at which it falls.

A push on the rate of a unit comes from outside the law, so the instant of
the period at which it falls is free. A settled medium is the same one
period later, so the answers to one push are a function on a circle. An
answer that rests in a held state is met over a stretch of instants. A
torus of equal units that emits as one gives the same turns at every
instant, a settled torus in several parts gives one answer to a push of one
step, and a push of eight steps up meets several answers, in stretches and
in bands that narrow toward an instant at the rate at which a difference
between two runs grows.

Research evidence for the floor rule set; the set is not canonical. The
statements are derived or observed on exact models at stated parameters. The
[module](_floor_push_instants.py) owns the carrying of a medium to an
instant, the answer at rest, the grids and the declared reading, and no
engine code runs here.
"""

import json

import numpy as np
import pytest

from tests.operators import _floor_push_instants as instants
from tests.operators import _floor_rate_pushes as pushes
from tests.operators import _floor_settled_passage as passing
from tests.operators import _floor_windings as wind
from tests.operators.test_floor_windings import TORUS, _settled

RISE = instants.RISE

# A settled run of the torus from a start that no declared table uses, as
# it ended: its cell, the parts in their order of emission, the whole steps
# that the rate of each unit stands from the one supplied after its
# emission, and the shares of the period that follow the emission of each
# part.
ROWS = (
    (0.1, 1.0, ("step", 0.3)),
    [[*range(24), *range(30, 36)], [*range(24, 30)]],
    [*(6 * [-2]), *(6 * [-1]), *(18 * [0]), *(6 * [1])],
    [0.767373, 0.232627],
)
# A stretch of the period of that run over which a push of eight steps up
# on its first unit meets bands of two answers, and in it four couples of
# instants: the first of each rests in three parts and the second in six.
STRETCH = (0.136, 0.142)
COUPLES = ((70, 90), (130, 157), (181, 201), (218, 233))
MARKS = 384


def _state(stored):
    """The pairs, the order, the gaps and the rates of a stored settled run."""
    cell, order, steps, shares = stored
    graph, _cycles, _faces = wind.torus()
    system, _size = wind.model_on(graph, *cell)
    pairs, low, gaps, _found = _settled(system, order, steps, shares, cell[0])
    return pairs, order, gaps, low


def test_a_medium_is_carried_through_the_emissions_of_a_stretch():
    """Carried for a period and a part, a settled medium stands as after the part.

    The forms, the relations and the rates come back with the period, and
    the medium has passed one emission of each of its parts more.
    """
    cell, order = TORUS[0], TORUS[1]
    pairs, order, gaps, low = _state(TORUS)
    period = float(np.sum(gaps))
    found = []
    for time in (0.3 * period, 1.3 * period):
        system, state, _turned = passing.opened(pairs, order, gaps, low, *cell[:2], 0)
        state, passed = instants.carried(system, state, time)
        found.append((state, passed, system.between.copy(), system.intrinsic.copy()))
    (first, early, held, rates), (second, late, kept, moved) = found
    assert late - early == len(order)
    assert second == pytest.approx(first, abs=1e-9)
    assert kept == pytest.approx(held, abs=1e-9)
    assert moved == pytest.approx(rates, rel=1e-12)


def test_a_medium_carried_for_no_time_is_left_as_it_is():
    cell = TORUS[0]
    pairs, order, gaps, low = _state(TORUS)
    system, state, _turned = passing.opened(pairs, order, gaps, low, *cell[:2], 0)
    clock = system.clock
    after, passed = instants.carried(system, state, 0.0)
    assert passed == 0 and system.clock == clock
    assert np.array_equal(after, state)


def test_the_time_to_the_next_emission_commits_nothing():
    cell = TORUS[0]
    pairs, order, gaps, low = _state(TORUS)
    system, state, _turned = passing.opened(pairs, order, gaps, low, *cell[:2], 0)
    clock, emitted = system.clock, system.emitted.copy()
    wait = instants.ahead(system, state)
    assert system.clock == clock and np.array_equal(system.emitted, emitted)
    elapsed, _fired, _state_after = system.event(state)
    assert wait == pytest.approx(elapsed, rel=1e-12)
    assert wait == pytest.approx(gaps[0], rel=1e-9)


@pytest.mark.parametrize("steps, refuses", [(-8, True), (-1, False), (8, False)])
def test_the_gate_reads_a_push_that_falls_beside_the_emission_of_its_unit(
    steps, refuses
):
    """A unit of the second part of a settled torus, pushed beside its emission.

    Just after its emission the unit has taken the period of the medium,
    whatever the push. Just before it the gate reads its own period as
    pushed: slowed by eight steps the unit refuses the period and keeps its
    own, and slowed by one step or sped by eight it takes it.
    """
    cell = TORUS[0]
    pairs, order, gaps, low = _state(TORUS)
    period = float(np.sum(gaps))
    found = []
    for shift in (-1e-6, 1e-6):
        system, state, _turned = passing.opened(pairs, order, gaps, low, *cell[:2], 0)
        state, _passed = instants.carried(system, state, gaps[0] + shift * period)
        pushes.push_rate(system, 0, RISE**steps)
        if shift < 0.0:
            _elapsed, fired, state = system.event(state)
            assert 0 in fired
        found.append((bool(system.keeps[0]), float(system.period[0]) / period))
    (kept, held), (after, taken) = found
    assert kept is refuses and not after
    assert taken == pytest.approx(1.0, abs=1e-5)
    if refuses:
        assert held > 2.0
    else:
        assert held == pytest.approx(1.0, abs=1e-5)


@pytest.mark.parametrize("instant", [0.0, 0.4, 0.9])
def test_a_push_of_no_step_leaves_a_settled_medium_at_every_instant(instant):
    cell, order = TORUS[0], TORUS[1]
    pairs, order, gaps, low = _state(TORUS)
    read = instants.read_settled(pairs, order, gaps, low, *cell[:2], 15, 0, instant)
    assert read["rested"] and read["kind"] == "settled"
    assert read["groups"] == sorted(sorted(part) for part in order)
    assert set(read["steps"]) == {0} and read["apart"] < 1e-9
    assert read["after"] == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("instant", [0.0, 0.5])
def test_a_part_carries_a_unit_slowed_by_one_step_at_every_instant(instant):
    """A unit of a part of sixteen, slowed by one step.

    The cut stays, the unit keeps its step, no other rate moves and the
    rhythm of the medium stays, whenever the push falls.
    """
    cell, order = TORUS[0], TORUS[1]
    pairs, order, gaps, low = _state(TORUS)
    read = instants.read_settled(pairs, order, gaps, low, *cell[:2], 0, -1, instant)
    assert read["rested"] and read["groups"] == sorted(sorted(part) for part in order)
    assert read["steps"] == [-1, *(35 * [0])]
    assert read["after"] == pytest.approx(1.0, abs=1e-4)


def test_a_push_of_eight_steps_up_meets_two_answers_by_its_instant():
    """The same unit sped by eight steps, a quarter and five eighths into the period.

    The medium rests in five parts from the first instant and in six from
    the second, at two rhythms, and the unit keeps one step of the eight
    in both.
    """
    cell, order = TORUS[0], TORUS[1]
    pairs, order, gaps, low = _state(TORUS)
    early, late = (
        instants.read_settled(pairs, order, gaps, low, *cell[:2], 0, 8, instant)
        for instant in (0.25, 0.625)
    )
    assert early["rested"] and late["rested"]
    assert (len(early["groups"]), len(late["groups"])) == (5, 6)
    assert early["steps"][0] == late["steps"][0] == 1
    assert early["after"] == pytest.approx(0.975, abs=5e-4)
    assert late["after"] == pytest.approx(0.9816, abs=5e-4)
    assert instants.answer(early) != instants.answer(late)


@pytest.mark.parametrize("instant", [0.0, 0.5])
def test_a_torus_as_one_carries_the_same_turns_at_every_instant(instant):
    read = instants.read_one(0.1, 1.0, 0.5, instant)
    assert read["one"] and read["turns"] == 2 and read["bounds"] == [2, 2]
    assert read["kind"] == "one" and not read["within"]


@pytest.mark.slow
def test_beside_a_size_at_which_the_turns_change_the_instant_decides():
    """A torus as one at a share of a tenth, one unit pushed to 1.28.

    The push to 1.26 carries no turn at eight instants and the push to 1.30
    one. Between them the unit takes one turn when the push falls just
    after the emission, and none an eighth of a period later.
    """
    first = instants.read_one(0.1, 0.1, 1.28, 0.0)
    second = instants.read_one(0.1, 0.1, 1.28, 0.125)
    assert first["bounds"] == second["bounds"] == [0, 1]
    assert (first["turns"], second["turns"]) == (1, 0)
    assert (first["kind"], second["kind"]) == ("one", "settled")


@pytest.mark.slow
def test_bands_narrow_as_a_difference_between_two_runs_grows():
    """Bands of two answers beside an instant, and the run that their runs share.

    In a stretch of the period of a settled torus in two parts, a push of
    eight steps up meets bands that rest in three parts and in six. Four
    bands of six parts begin at instants found by halving, and the
    stretches between them fall by 0.73. Two runs from neighbouring bands
    share their emitters for 125 instants, through cycles of five parts in
    which their difference grows by 1.39. The two numbers multiply to one.
    """
    cell = ROWS[0]
    pairs, order, gaps, low = _state(ROWS)
    lower, upper = STRETCH

    def at(mark):
        return lower + (upper - lower) * mark / MARKS

    def parts(mark):
        read = instants.read_settled(pairs, order, gaps, low, *cell[:2], 0, 8, at(mark))
        assert read["rested"]
        return len(read["groups"])

    edges = []
    for first, last in COUPLES:
        assert (parts(first), parts(last)) == (3, 6)
        before, after = float(first), float(last)
        for _ in range(7):
            middle = 0.5 * (before + after)
            if parts(middle) == 6:
                after = middle
            else:
                before = middle
        edges.append(0.5 * (before + after))
    widths = np.diff(edges)
    ratios = widths[1:] / widths[:-1]
    assert ratios == pytest.approx([0.7275, 0.7245], abs=0.01)
    runs = [
        instants.followed(pairs, order, gaps, low, *cell[:2], 0, 8, at(mark), 190)
        for mark in (201.0, 233.0)
    ]
    count = instants.shared(*runs)
    assert count == 125
    assert [len(fired) for _clock, fired in runs[0][count - 10 : count]] == 2 * [
        3,
        4,
        26,
        1,
        2,
    ]
    grown = float(np.median(instants.growth(*runs, 5)[-9:-1]))
    assert grown == pytest.approx(1.387, abs=0.01)
    assert ratios * grown == pytest.approx([1.0, 1.0], abs=0.02)


def test_the_changes_and_the_shares_of_a_grid():
    line = ["a", "a", "b", "b", "b", "a", "c", "c"]
    assert instants.changes(line) == 4
    assert instants.changes(["a"]) == 0 and instants.changes(8 * ["a"]) == 0
    assert instants.shares(line) == {"a": 0.375, "b": 0.375, "c": 0.25}
    assert instants.nested(line, 4) == ["a", "b", "b", "c"]
    assert instants.nested(line, 2) == ["a", "b"]
    with pytest.raises(ValueError):
        instants.nested(line, 3)
    with pytest.raises(ValueError):
        instants.nested(line, 16)


def test_a_frequency_lies_within_half_a_stretch_for_each_change():
    """Two answers on a circle with changes at stated instants.

    The first answer holds the instants from 0.13 to 0.58. On every grid
    that separates the two changes its share is within half a stretch of
    that length for each of them, and it tends to it.
    """
    first, last = 0.13, 0.58
    misses = []
    for count in (8, 16, 64, 256):
        line = [first <= part / count < last for part in range(count)]
        estimate = instants.shares(line)[True]
        low, high = instants.told(estimate, instants.changes(line), count)
        assert low <= last - first <= high
        assert high - low == pytest.approx(2.0 / count)
        misses.append(abs(estimate - (last - first)))
    assert misses[-1] < 0.01 and misses[-1] <= misses[0]


def test_the_changes_of_bands_that_narrow_grow_slower_than_the_grid():
    """Bands that fall in width by a stated ratio toward an instant.

    The answer alternates from band to band. A grid twice as fine resolves
    as many bands more as the ratio allows, so the changes grow with a
    power of the grid that falls toward nothing, far below the power of
    one of changes spread like the instants.
    """
    ratio, place = 0.7, 0.5
    edges = [place - 0.4 * ratio**band for band in range(60)]

    def found(instant):
        if not edges[0] <= instant < place:
            return "out"
        return sum(instant >= edge for edge in edges) % 2

    counts = []
    for count in (64, 256, 1024, 4096, 16384):
        line = [found(part / count) for part in range(count)]
        counts.append(instants.changes(line))
    assert counts == [9, 12, 16, 20, 24]
    resolved = np.log(4.0) / np.log(1.0 / ratio)
    grown = [later - earlier for earlier, later in zip(counts, counts[1:])]
    assert all(abs(more - resolved) < 1.0 for more in grown)
    powers = [
        instants.exponent(earlier, later, 4)
        for earlier, later in zip(counts, counts[1:])
    ]
    assert all(later <= earlier for earlier, later in zip(powers, powers[1:]))
    assert 0.0 < powers[-1] < 0.15 < powers[0]
    spread = instants.exponent(8, 32, 4)
    assert spread == pytest.approx(1.0)
    assert instants.exponent(0, 5, 4) is None


def test_a_medium_that_does_not_rest_gives_one_answer_of_its_own():
    rested = {"rested": True, "groups": [[0, 1], [2]], "steps": [1, 0, -1]}
    other = {"rested": True, "groups": [[0, 1], [2]], "steps": [1, 0, 0]}
    moving = {"rested": False, "groups": [[0], [1], [2]], "steps": [0, 0, 0]}
    assert instants.answer(rested) == (((0, 1), (2,)), (1, 0, -1))
    assert instants.answer(rested) != instants.answer(other)
    assert instants.answer(moving) == instants.MOVING
    assert instants.answer({**moving, "steps": [5, 5, 5]}) == instants.MOVING


def _one(full, share, ratio, turns, within=False, bounds=(1, 2)):
    return [
        (
            ["one", [full, share, ratio, part, len(turns)]],
            {
                "one": True,
                "turns": found,
                "less": 4 * [found],
                "kind": "one",
                "within": within,
                "bounds": list(bounds),
                "last": 3.0,
            },
        )
        for part, found in enumerate(turns)
    ]


def _settled_line(seed, steps, kept, moving=()):
    count = len(kept)
    return [
        (
            ["settled", [0.1, 1.0, ["draw", 0.3, 72], seed, 0, steps, part, count]],
            {
                "groups": [[0, 1], [2]],
                "steps": [found, 0, -found],
                "apart": 0.0,
                "rested": part not in moving,
                "kind": "settled",
                "after": 1.0,
                "passed": 0,
                "periods": 100.0,
            },
        )
        for part, found in enumerate(kept)
    ]


def test_the_reading_counts_the_answers_and_the_changes():
    """A reading of two pushes as one, and of settled runs with their grids.

    One refined case holds four changes on each of its grids, and the
    other holds two on the grid of 24 instants and six on that of 96.
    """
    few = [found for found in (0, 1, 0, 2) for _ in range(24)]
    more = [*(40 * [0]), 1, 0, 1, 0, *(52 * [1])]
    results = [
        *_one(0.04, 1.0, 2.5, 12 * [3], bounds=(2, 3)),
        *_one(0.04, 1.0, 1.3, [0, 1, *(10 * [1])], bounds=(0, 1)),
        *_settled_line(2, 8, few),
        *_settled_line(3, 8, more),
        *_settled_line(4, 8, 12 * [2]),
        *_settled_line(2, 1, 12 * [1]),
        *_settled_line(2, -1, [*(11 * [-1]), 0], moving={3}),
        *_settled_line(2, -8, 12 * [-3]),
    ]
    found = instants.regularities(results)
    assert found["cases"] == len(results) and found["broken"] == 0
    held = {name[:2]: value for name, value in found.items() if name[:1] == "I"}
    assert held["I1"] == [1, 2, False]
    assert held["I2"] == [1, 2, False]
    assert held["I3"] == [2, 3, True]
    assert held["I4"] == [2, 2, True]
    assert held["I5"] == [10, 6, True]
    assert found["power of the grid with which the changes grow"] == pytest.approx(
        np.log(10 / 6) / np.log(4)
    )
    table = found["pushes of a settled run, by their steps"]
    assert table["8"]["pushes"] == 3 and table["8"]["answers 1"] == 1
    assert table["-1"]["moving at some instant"] == 1
    assert table["-1"]["answers 3"] == 1
    grids = found["the refined cases, by their grid"]
    assert grids["24"]["changes"] == 6 and grids["96"]["changes"] == 10
    assert grids["12"]["cases"] == 2
    one = found["the torus of equal units"]["kappa 0.04"]
    assert one["pushes"] == one["two bounds that differ"] == 2
    assert one["the most at every instant"] == 1 and one["one answer"] == 1
    assert one["the least and the most, by the instant"] == 1
    cases = found["the refined cases, one by one"]
    assert [case["changes by grid"] for case in cases] == [[4, 4, 4, 4], [2, 2, 2, 6]]
    assert cases[0]["share of the first answer by grid"] == [0.5, 0.5, 0.5, 0.5]
    broken = [*results, (["one", [0.04, 1.0, 2.5, 0, 12]], {"error": "broke"})]
    assert instants.regularities(broken)["broken"] == 1


def test_the_tasks_of_the_reading(tmp_path):
    assert len(instants.tasks()) == 4 * 2 * 14 * instants.INSTANTS
    path = tmp_path / "states.jsonl"
    with open(path, "w", encoding="utf-8") as lines:
        for seed in range(7):
            outcome = {
                "kind": "settled" if seed != 3 else "moving",
                "pairs": [[0, 1]],
                "order": [[seed % 2], [1 - seed % 2]],
                "gaps": [0.5, 0.5],
                "low": [1.0, 1.0],
            }
            lines.write(json.dumps([[0.1, 1.0, ["step", 0.3], seed], outcome]) + "\n")
    found = instants.tasks(path, conductances=())
    settled = [task for name, task, _state_ in found if name == "settled"]
    assert len(found) == len(settled)
    by = {}
    for task in settled:
        by.setdefault((task[3], task[5]), []).append(task)
    assert len(by) == 6 * len(instants.STEPS)
    fine = {key for key, tasks in by.items() if len(tasks) == instants.GRIDS[-1]}
    assert fine == {(0, 8), (6, 8)}
    assert all(
        len(tasks) == instants.INSTANTS for key, tasks in by.items() if key not in fine
    )
    assert {task[4] for task in settled if task[3] == 1} == {1}
