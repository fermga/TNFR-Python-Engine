"""The current of turns of a medium of several rhythms.

Over a stretch a pair carries as many turns, in one sense over the other, as
its two units differ in emissions, within a bound that the stages give. A
face holds one turn at most, so it keeps a turn only while the counts of its
units stay together, and a place on a face of two rhythms leaves it within a
beat. Where the stages of a face drift past each other evenly the face winds
a quarter of the time if three stages meet at it and a third if four do.
With one rhythm nothing is carried.

Research evidence for the floor rule set; the set is not canonical. The
statements are derived or observed on exact models at stated parameters. The
[module](_floor_turn_currents.py) owns the law with supplied rates, the
follower that logs every carry, the stays of a turn on a face and the
declared reading, and no engine code runs here.
"""

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_turn_currents as currents
from tests.operators import _floor_windings as wind
from tests.operators._floor_fast_model import FastStageModel
from tests.operators._floor_pressure_sweep import start

COLUMNS = wind.COLUMNS


class _Alone:
    """Units that emit each at its own period, with no law between them.

    A unit emits when its stage reaches one, so its count clock runs evenly
    and never jumps. It is read as a model is read.
    """

    def __init__(self, period, stage):
        self.period = np.array(period, dtype=float)
        self.nodes = list(range(len(self.period)))
        self.clock, self.refusals = 0.0, 0
        self.last = -np.array(stage, dtype=float) * self.period
        self.emitted = np.zeros(len(self.nodes), dtype=int)
        self.keeps = np.zeros(len(self.nodes), dtype=bool)

    def event(self, state):
        due = self.last + self.period
        at = float(due.min())
        fired = tuple(int(unit) for unit in np.flatnonzero(due <= at + 1e-12))
        elapsed, self.clock = at - self.clock, at
        self.last[list(fired)] = at
        self.emitted[list(fired)] += 1
        return elapsed, fired, state


def _read(period, stage, emissions):
    _graph, _cycles, faces = wind.torus()
    return currents.followed(_Alone(period, stage), None, faces, emissions)


def test_the_stays_of_a_turn_on_a_face_from_the_log_of_the_carries():
    stood = [0, 1, -1, 0]
    log = [(1.0, 1, 0), (2.5, 0, 3), (4.0, 3, 2)]
    found = currents.stays(stood, log, 6.0)
    assert sorted(found) == [(0, 1.0, 2.5), (1, 0.0, 1.0), (2, 0.0, 4.0), (3, 2.5, 4.0)]
    # A turn that still stands when the stretch ends closes there.
    assert currents.stays([0, 1], [], 3.0) == [(1, 0.0, 3.0)]
    assert currents.stays([0, 0], [(1.0, 0, 1)], 3.0) == [(0, 1.0, 3.0), (1, 1.0, 3.0)]


def test_the_sets_of_one_rhythm_and_the_stages_that_meet_at_a_face():
    counts = np.array([400, 401, 403, 420, 421, 460])
    assert currents.sets_of(counts) == [[0, 1, 2], [3, 4], [5]]
    part_of = {0: 0, 1: 0, 2: 1, 3: 2, 4: 3}
    emitted = np.array([400, 400, 420, 440, 460])
    assert currents.meeting([0, 1, 2, 3], part_of, emitted) == "three"
    assert currents.meeting([0, 2, 3, 4], part_of, emitted) == "four"
    # Two units of one part that are not neighbours leave the face two steps
    # that cancel, and two parts whose emissions are close are not apart.
    assert currents.meeting([0, 2, 1, 3], part_of, emitted) is None
    assert currents.meeting([0, 1, 2, 2], part_of, emitted) is None
    assert currents.meeting([0, 2, 3, 4], part_of, emitted, apart=30) is None


@pytest.mark.parametrize("stages", [3, 4])
def test_the_winding_of_even_stages_is_the_whole_number_nearest_their_sum(stages):
    """Stages drawn evenly, with the last two units of three sharing one.

    The winding of the face is the whole number nearest the sum of the
    steps but the last, each drawn evenly between minus a half and a half.
    """
    draw = np.random.default_rng(stages)
    held = draw.uniform(size=(200000, stages))
    around = np.hstack([held, held[:, :1]])
    steps = (around[:, :-1] - around[:, 1:] + 0.5) % 1.0 - 0.5
    winding = np.rint(steps.sum(axis=1))
    assert np.array_equal(winding, np.rint(steps[:, :-1].sum(axis=1)))
    assert np.abs(winding).max() == 1
    assert np.mean(winding != 0) == pytest.approx(currents.share_of(stages), abs=5e-3)
    assert np.mean(winding == 1) == pytest.approx(np.mean(winding == -1), abs=5e-3)


def test_the_law_with_supplied_rates_counts_and_moves_no_rate():
    graph = nx.cycle_graph(6)
    cell = (0.1, 1.0, ("draw", 0.3, 72))
    system, size = currents.model_on(graph, *cell, "supplied")
    plain = FastStageModel(
        currents.weighted(graph, 0.0),
        full=cell[0],
        step=cell[1],
        intrinsic=system.intrinsic.copy(),
        ratio=currents.EVENTS_RATIO,
        record=False,
        band=currents.GATE,
        rhythm=True,
    )
    rates = np.array(system.intrinsic, dtype=float)
    first, second, fired = start(size, 0), start(size, 0), 0
    for _ in range(120):
        one = system.event(first)
        other = plain.event(second)
        assert one[:2] == other[:2]
        first, second = one[2], other[2]
        fired += len(one[1])
    assert system.emitted.sum() == fired
    assert np.array_equal(system.intrinsic, rates)
    assert not system.keeps.all()


def test_units_of_several_rhythms_carry_what_they_differ_in_emissions():
    """Thirty-six units alone on the torus, each at a period of its own.

    Their count clocks run evenly, so every pair is crossed in one sense
    only, and it carries the difference of the emissions of its two units
    within three turns.
    """
    draw = np.random.default_rng(5)
    read = _read(draw.uniform(0.8, 1.25, 36), draw.uniform(0.0, 1.0, 36), 120)
    assert read["missed"] == 0 and read["stage"] == pytest.approx(1.0, abs=1e-9)
    assert read["miss"] <= 3 and read["widest"] <= 3
    assert read["going"] >= 40 and read["back"] == 0.0
    assert len(read["sets"]) == 9 and read["net"] == 62
    kinds = {name.split()[0] for name in read["carries"]}
    assert kinds == {"made", "undone", "hop"}
    assert currents.travels(read)
    found = currents.criteria([read])
    for name in ("C1", "C2", "C3", "C4"):
        (holds,) = [value[2] for key, value in found.items() if key.startswith(name)]
        assert holds is True


def test_units_of_one_rhythm_carry_nothing():
    """The same units at one period: no pair is crossed and no place moves."""
    draw = np.random.default_rng(5)
    read = _read(np.ones(36), draw.uniform(0.0, 1.0, 36), 40)
    assert len(read["sets"]) == 1 and read["carries"] == {}
    assert (read["net"], read["going"], read["miss"]) == (0, 0, 0.0)
    assert read["stays"] > 0 and read["longest"] == pytest.approx(read["periods"])
    assert read["met"] == {"three": [0.0, 0], "four": [0.0, 0]}


def test_under_the_exchange_on_the_pairs_a_rate_counts_the_turns_around_its_unit():
    """The torus from a start, while its rates still move.

    On the pairs the rate of a unit takes one step for each emission of a
    neighbour less each of its own. A pair carries that difference in
    turns, so the steps of a rate are the turns that have gone around its
    unit, within the bound of its four pairs. On the relations two units
    that hold no relation exchange nothing, and the turns go around with
    no step of a rate.
    """
    graph, _cycles, faces = wind.torus()
    found = {}
    for law in ("pairs", "relations"):
        system, size = currents.model_on(graph, 0.1, 1.0, ("draw", 0.3, 72), law)
        state = start(size, 0)
        for _ in range(40):
            _elapsed, _fired, state = system.event(state)
        follower = currents.Logged(system, faces)
        whole, moved, stage = follower.whole.copy(), system.moved.copy(), 0.0
        for _ in range(1500):
            last, held = system.last.copy(), system.period.copy()
            elapsed, _fired, state = system.event(state)
            follower.instant(system, elapsed)
            stage = max(stage, float(((system.clock - last) / held).max()))
        around = np.zeros(size)
        for place, (left, right) in enumerate(follower.pairs):
            around[right] += follower.whole[place] - whole[place]
            around[left] -= follower.whole[place] - whole[place]
        steps = system.moved - moved
        found[law] = (
            float(np.abs(steps - around).max()),
            float(np.abs(around).max()),
            stage,
        )
        assert follower.missed == 0
    apart, turns, stage = found["pairs"]
    assert (
        apart <= 4.0 * (2.0 * stage + 1.0) and turns <= 4.0 * (2.0 * stage + 1.0) + 6.0
    )
    apart, turns, _stage = found["relations"]
    assert turns > 100.0 and apart > 100.0


@pytest.mark.slow
def test_a_face_winds_a_quarter_of_the_time_with_three_stages_and_a_third_with_four():
    """Units alone on the torus: pairs of one stage in every other row.

    Each part has a period of its own, two percent from the next, and the
    stages drift past each other evenly. Eighteen faces meet three stages
    and eighteen meet four.
    """
    parts = {}
    for row in range(6):
        for column in range(6):
            name = (row, column // 2) if row % 2 == 0 else (row, column, "alone")
            parts.setdefault(name, []).append(row * COLUMNS + column)
    draw = np.random.default_rng(11)
    order = draw.permutation(len(parts))
    period, stage = np.empty(36), np.empty(36)
    for place, units_of in zip(order, parts.values()):
        period[units_of] = 0.75 * (1.3 / 0.75) ** (place / (len(parts) - 1))
        stage[units_of] = draw.uniform()
    read = _read(period, stage, 600)
    assert read["missed"] == 0 and read["parts"] == 27
    (three, faces_of_three), (four, faces_of_four) = (
        read["met"]["three"],
        read["met"]["four"],
    )
    assert (faces_of_three, faces_of_four) == (18, 18)
    assert three / 18 == pytest.approx(0.25, abs=0.03)
    assert four / 18 == pytest.approx(1.0 / 3.0, abs=0.03)
    assert read["miss"] <= 3 and read["widest"] <= 3


@pytest.mark.slow
def test_a_torus_with_supplied_rates_holds_a_current_of_turns():
    """One run of the torus with drawn rates, after its windows.

    The units hold several rhythms, and the pairs between them keep going:
    each carries the difference of the emissions of its two units. Places
    are made, hop and are undone, and some travel.
    """
    read = currents.read_run("supplied", 0.3, 1.0, ("draw", 0.3, 72), 0, 120)
    assert read["missed"] == 0 and len(read["sets"]) >= 5
    assert read["miss"] <= 2.0 * read["stage"] + 1.0
    assert read["widest"] <= 2.0 * read["stage"] + 1.0
    assert read["going"] >= 20 and read["back"] < 0.2
    kinds = {name.split()[0] for name in read["carries"]}
    assert kinds == {"made", "undone", "hop"}
    assert currents.travels(read) and read["hops"] >= 3


def _run(sets=1, carries=None, farthest=None, missed=0, miss=1.0, widest=1, met=None):
    return {
        "kind": "moving",
        "parts": 10,
        "sets": [[3, 400 + 20 * place] for place in range(sets)],
        "periods": 400.0,
        "stage": 1.1,
        "refusals": 0,
        "keepers": 0,
        "missed": missed,
        "forked": 0,
        "miss": miss,
        "net": 40 if sets > 1 else 0,
        "going": 12 if sets > 1 else 0,
        "back": 0.0,
        "stays": 30,
        "longest": 4.0,
        "widest": widest,
        "met": met or {"three": [0.0, 0], "four": [0.0, 0]},
        "carries": carries or {},
        "reach": {},
        "winding": 0.5 if carries else 0.0,
        "places": {},
        "instant": 0,
        "long": [3, 2] if carries else [0, 0],
        "lives": [0.2, 1.0, 5.0] if carries else None,
        "farthest": farthest or {},
        "hops": 4 if carries else 0,
    }


def test_the_reading_counts_the_currents_and_the_places():
    moving = {"hop between": 30, "made between": 10, "undone between": 10}
    results = [
        (
            ["supplied", 0.1, 1.0, ["draw", 0.3, 72], 2],
            _run(
                5, moving, {"0": 8, "3": 2}, met={"three": [1.0, 4], "four": [2.0, 6]}
            ),
        ),
        (
            ["supplied", 0.1, 1.0, ["step", 0.3], 2],
            _run(3, met={"three": [0.5, 1], "four": [0.0, 0]}),
        ),
        (["supplied", 0.3, 1.0, ["step", 0.3], 2], _run(2, missed=1, miss=4.0)),
        (
            ["relations", 0.1, 1.0, ["draw", 0.3, 72], 2],
            _run(1, {"made between": 2}, {"0": 4}, widest=5),
        ),
        (["relations", 0.3, 1.0, ["step", 0.3], 2], {"error": "broken"}),
    ]
    read = currents.regularities(results)
    assert (read["runs"], read["broken"]) == (5, 1)
    name = "C1 the windings followed are those read anew at every instant"
    assert read[name] == [3, 4, False]
    name = "C2 a pair carries the turns that its two units differ in emissions"
    assert read[name] == [3, 4, False]
    name = "C3 a turn stays on a face only while the counts of its units stay together"
    assert read[name] == [3, 4, False]
    name = "C4 one run in four or more that carries holds a place that travels"
    assert read[name] == [1, 2, True]
    name = "C5 a face where three stages of three rhythms meet winds its share"
    assert read[name] == [pytest.approx(0.3), 5, True]
    name = "C5 a face where four stages of four rhythms meet winds its share"
    assert read[name] == [pytest.approx(1.0 / 3.0), 6, True]
    supplied, relations = read["supplied"], read["relations"]
    assert supplied["of several rhythms"] == 3 and supplied["with a carry"] == 1
    assert supplied["with a place that travels"] == 1
    lasting = "places that last three periods or more, and those of them that travel"
    assert supplied[lasting] == [3, 2]
    assert relations["criteria"][name] == [None, 0, None]
    assert relations["of several rhythms"] == 0 and relations["with a carry"] == 1
