"""The passage of a difference through the rules of the law, against twins.

The chapter derives how a difference between two runs passes through the
flow, the emission at the level, the wave, the write of a relation and the
taking of a period. Each test sets that passage against a second run of the
exact model that differs from the first by a small amount: no engine code
runs.
"""

import copy

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_difference_passage as passage
from tests.operators import _floor_stage_units as stage
from tests.operators._floor_pressure_sweep import EVENTS_RATIO, start, weighted

GATE = passage.GATE
TINY = 1e-7


def _system(rates, pairs, *, full, step, relation=0.0, band=GATE, rhythm=True):
    graph = nx.Graph()
    graph.add_nodes_from(range(len(rates)))
    graph.add_edges_from(pairs)
    return stage.StageRelationModel(
        weighted(graph, relation),
        full=full,
        step=step,
        intrinsic=np.asarray(rates, float),
        ratio=EVENTS_RATIO,
        record=False,
        band=band,
        rhythm=rhythm,
    )


def _opened(system, events, seed=0):
    """The model after ``events`` events from a drawn start, and its forms."""
    state = start(len(system.nodes), seed)
    for _ in range(events):
        _elapsed, _targets, state = system.event(state)
    return state


def _ring(size, fall, **options):
    pairs = [(unit, (unit + 1) % size) for unit in range(size)]
    return _system(np.linspace(1.0, 1.0 - fall, size), pairs, **options)


def _carried(system, state, events, seed, sized=False):
    """The instants of a stretch and the difference that ``seed`` holds in it."""
    first = copy.deepcopy(system)
    carried = passage.Passage(first)
    found = carried.difference(sized=sized)
    seed(found)
    record, _joined, told = passage.stretch(
        first, state.copy(), events, carried, [found]
    )
    return record, told, found, carried


def _instants(system, state, events):
    record, _joined, _told = passage.stretch(system, state, events)
    return record


def _agree(base, other, told, size=TINY, within=0.02):
    """Whether the twin has the emitters and the instants that the passage says."""
    assert [fired for _clock, fired in base] == [fired for _clock, fired in other]
    seen = np.array([b[0] - a[0] for a, b in zip(base, other)])
    said = size * np.array(told)
    assert np.abs(said).max() > 100.0 * 1e-12
    return bool(np.all(np.abs(seen - said) <= within * np.abs(said) + 2e-12))


def test_a_unit_alone_keeps_a_difference_of_instant_and_nothing_else():
    system = _system([0.8], [], full=0.1, step=1.0)
    state = _opened(system, 3)

    def seed(found):
        found.forms[0] = 1.0

    base, told, found, _carried_ = _carried(system, state, 12, seed)
    other = passage.twin(system, state, 12, TINY, unit=0)[0]
    # The whole difference becomes one of instant at the first emission.
    assert found.forms[0] == pytest.approx(0.0, abs=1e-12)
    assert told == pytest.approx([told[0]] * 12)
    # A form higher by d reaches its level later by d over its fall there.
    height = state[0] - system.sink
    assert told[0] == pytest.approx(1.0 / (0.8 * height))
    assert _agree(base, other, told)
    periods = np.diff([clock for clock, _fired in base])
    assert periods == pytest.approx(np.full(11, 1.0 / 0.8))


def test_the_passage_of_a_form_gives_the_twin_on_a_ring():
    """The flow, the emission at the level, the wave, the write, the period."""
    for full, step in ((0.1, 1.0), (0.3, 0.3)):
        system = _ring(6, 0.25, full=full, step=step)
        state = _opened(system, 400)

        def seed(found):
            found.forms[2] = 1.0

        base, told, _found, _carried_ = _carried(system, state, 150, seed)
        other = passage.twin(system, state, 150, TINY, unit=2)[0]
        assert _agree(base, other, told)

        def sized(found):
            found.forms[2] = TINY

        base, told, _found, _carried_ = _carried(system, state, 150, sized, True)
        assert _agree(base, other, told, size=1.0)


def test_the_passage_of_a_relation_gives_the_twin():
    """A held difference of a relation moves the forms and the instants."""
    system = _ring(6, 0.25, full=0.1, step=0.3)
    state = _opened(system, 400)
    place = 2
    left, right = system.pairs[place]

    def seed(found):
        found.relations[place] = 1.0

    base, told, _found, _carried_ = _carried(system, state, 150, seed)
    second = copy.deepcopy(system)
    second.between[left, right] += TINY
    second.between[right, left] += TINY
    second._rewire()
    assert _agree(base, _instants(second, state.copy(), 150), told)


def test_the_passage_of_a_memory_gives_the_twin():
    """A period and an age pass through the write, and the age into a period."""
    system = _ring(6, 0.25, full=0.1, step=0.3)
    state = _opened(system, 400)
    for name in ("periods", "ages"):

        def seed(found, name=name):
            getattr(found, name)[3] = 1.0

        base, told, _found, _carried_ = _carried(system, state, 150, seed)
        second = copy.deepcopy(system)
        if name == "periods":
            second.period[3] += TINY
        else:
            second.last[3] -= TINY
        assert _agree(base, _instants(second, state.copy(), 150), told)


def test_a_write_keeps_one_less_the_share_of_a_difference_of_a_relation():
    system = _ring(6, 0.25, full=0.1, step=0.3)
    state = _opened(system, 400)
    first = copy.deepcopy(system)
    carried = passage.Passage(first)
    found = carried.difference(stage=False, rhythm=False)
    found.relations[:] = 1.0
    writes = np.zeros(len(first.pairs), dtype=int)
    for _ in range(40):
        _elapsed, fired, state = carried.event(state, [found])
        for place, pair in enumerate(first.pairs):
            writes[place] += pair[0] in fired or pair[1] in fired
    assert writes.min() > 5
    assert found.relations == pytest.approx(0.7**writes)


def test_two_sets_with_no_relation_hold_two_shifts():
    """Rates of 1 and 0.6: the periods are too far apart for a relation."""
    system = _system([1.0, 0.6], [(0, 1)], full=0.1, step=1.0)
    state = _opened(system, 60)
    assert system.between[0, 1] == 0.0

    def seed(found):
        found.forms[0] = 1.0

    base, told, found, _carried_ = _carried(system, state, 40, seed)
    other = passage.twin(system, state, 40, TINY, unit=0)[0]
    assert _agree(base, other, told)
    shifts = {fired: [] for fired in ((0,), (1,))}
    for (_clock, fired), shift in zip(base, told):
        shifts[fired].append(shift)
    # After its first emission the moved unit holds one shift for good, and
    # the other unit none.
    assert shifts[(0,)][1:] == pytest.approx(
        [shifts[(0,)][1]] * (len(shifts[(0,)]) - 1)
    )
    assert abs(shifts[(0,)][1]) > 1.0
    assert shifts[(1,)][1:] == pytest.approx([0.0] * (len(shifts[(1,)]) - 1), abs=1e-9)


def test_of_two_units_at_their_level_the_first_sets_the_instant():
    """Two equal units in one state: the passage has a corner there.

    A form moved up delays its own unit, and the other one sets the instant;
    moved down, its own unit sets it. The two sides are not opposite.
    """
    system = _system([1.0, 1.0], [(0, 1)], full=0.3, step=1.0, relation=0.3)
    state = np.full(2, start(2, 0)[0])
    for _ in range(6):
        _elapsed, fired, state = system.event(state)
        assert fired == (0, 1)
    said = {}
    for sign in (1.0, -1.0):

        def seed(found, sign=sign):
            found.forms[0] = sign

        base, told, _found, carried = _carried(system, state, 1, seed)
        other = passage.twin(system, state, 1, sign * TINY, unit=0)[0]
        assert carried.tied == 1
        assert other[0][1] == base[0][1] == (0, 1)
        assert other[0][0] - base[0][0] == pytest.approx(TINY * told[0], rel=1e-3)
        said[sign] = told[0]
    assert said[1.0] > 0.0 > said[-1.0]
    assert -said[-1.0] > 5.0 * said[1.0]


def test_a_unit_a_little_above_its_level_comes_to_set_the_instant():
    """A corner at a distance: a sized difference counts that distance."""
    system = _system([1.0, 1.0], [(0, 1)], full=0.3, step=1.0, relation=0.3)
    state = np.full(2, start(2, 0)[0])
    for _ in range(6):
        _elapsed, _fired, state = system.event(state)
    state[1] += 3e-8
    said = {}
    for sized in (False, True):

        def seed(found, sized=sized):
            found.forms[0] = TINY if sized else 1.0

        base, told, _found, carried = _carried(system, state, 1, seed, sized)
        assert carried.tied == 0 and base[0][1] == (0, 1)
        said[sized] = told[0] if sized else TINY * told[0]
    other = passage.twin(system, state, 1, TINY, unit=0)[0]
    seen = other[0][0] - base[0][0]
    # The moved unit would set the instant later; the other one sets it first.
    assert seen == pytest.approx(said[True], rel=1e-3)
    assert said[False] > 2.5 * seen > 0.0


def test_the_units_of_a_set_that_emits_as_one_hold_one_difference_of_age():
    pairs = [(0, 1), (0, 2), (1, 2)]
    system = _system([1.0, 0.97, 0.94], pairs, full=0.3, step=1.0)
    state = _opened(system, 200)
    first = copy.deepcopy(system)
    carried = passage.Passage(first)
    found = carried.difference()
    found.forms[:] = (0.4, -1.0, 0.7)
    found.periods[:] = (0.3, 0.1, -0.2)
    for _ in range(12):
        _elapsed, fired, state = carried.event(state, [found])
        assert fired == (0, 1, 2)
        # One instant for the three: one period taken, and no age left.
        assert found.periods == pytest.approx([found.periods[0]] * 3)
        assert np.all(found.ages == 0.0)
        # No difference passes into the relations of units at one stage.
        if _ > 1:
            assert found.relations == pytest.approx(np.zeros(3), abs=1e-12)
    # The difference of the forms dies: the set fixes its rhythm.
    assert found.norm() < 1e-3


def _lags(relation, lag, cycles, full=None):
    """Lags of two units of one rate, cycle by cycle.

    The relation is held, or written at a share of one toward ``full``
    times the weight of the lag when a full conductance is given.
    """
    system = _system(
        [1.0, 1.0],
        [(0, 1)],
        full=full or 0.3,
        step=0.0 if full is None else 1.0,
        relation=relation,
        band=None,
    )
    level = passage.units.LEVEL
    # The first unit has just risen from its level; the second is ``lag`` of
    # a period of a unit alone above its own, and emitted that much later.
    state = system.sink + np.array([level + 0.5, level * np.exp(lag)])
    system.last, system.period = np.array([0.0, lag - 1.0]), np.ones(2)
    times, clock = ([0.0], []), 0.0
    while len(times[0]) <= cycles + 1:
        elapsed, fired, state = system.event(state)
        clock += elapsed
        assert len(fired) == 1
        times[fired[0]].append(clock)
    first, second = times
    return [
        (second[place] - first[place]) / (first[place + 1] - first[place])
        for place in range(1, cycles + 1)
    ]


def test_a_held_relation_pulls_the_lag_of_a_pair_as_solved():
    relation = 0.01
    lags = _lags(relation, 0.4, 8)
    for before, after in zip(lags, lags[1:]):
        assert 0.3 < after < before
        pull = passage.pair_pull(before)
        assert after - before == pytest.approx(-relation * pull, rel=0.05)
    assert passage.pair_pull(0.25) == pytest.approx(0.494, abs=1e-3)
    assert passage.pair_pull(0.5) == pytest.approx(0.0, abs=1e-12)
    assert passage.pair_pull(0.7) == pytest.approx(-passage.pair_pull(0.3))


def test_a_pair_that_does_not_emit_as_one_enlarges_a_difference_of_lag():
    """Two runs of one pair a little apart: each cycle parts them further."""
    relation = 0.05
    near, far = _lags(relation, 0.4, 6), _lags(relation, 0.4 + 1e-4, 6)
    gaps = [b - a for a, b in zip(near, far)]
    for place in range(len(gaps) - 1):
        grown = gaps[place + 1] / gaps[place]
        assert grown > 1.08
        assert grown == pytest.approx(
            passage.pair_slope(near[place], relation), abs=0.02
        )
    # The slope of the pull lies between 1.91 and 2.70 at every lag.
    shares = np.linspace(0.001, 0.999, 999)
    slopes = [passage.pair_slope(lag, 1.0) - 1.0 for lag in shares]
    assert 1.91 < min(slopes) < 1.92
    assert 2.69 < max(slopes) < 2.71


def test_the_write_at_a_share_of_one_adds_its_own_enlargement():
    """The same pair with its relation written from its lag at every emission."""
    full = 0.01
    near = _lags(full * 0.2, 0.2, 6, full=full)
    far = _lags(full * (0.2 - 4e-4), 0.2 + 1e-4, 6, full=full)
    for place in range(len(near) - 1):
        lag = near[place]
        pull = full * (1.0 - 4.0 * lag) * passage.pair_pull(lag)
        assert near[place + 1] - lag == pytest.approx(-pull, rel=0.06)
        grown = (far[place + 1] - near[place + 1]) / (far[place] - near[place])
        written = passage.written_slope(lag, full)
        held = passage.pair_slope(lag, full * (1.0 - 4.0 * lag))
        assert grown == pytest.approx(written, abs=0.003)
        # Five sixths of what a cycle adds come from the write.
        assert written - 1.0 > 5.0 * (held - 1.0)


def test_the_declared_reading_is_the_two_grids_with_and_without_the_gate():
    tasks = passage.tasks()
    assert len(tasks) == 864
    assert sum(not task[5] for task in tasks) == 432
    by_medium = {}
    for task in tasks:
        by_medium[task[0]] = by_medium.get(task[0], 0) + 1
    assert by_medium == dict.fromkeys(
        ("complete12", "complete24", "ring12", "ring24", "random20", "random40"), 144
    )
    assert {task[2] for task in tasks} == {1.0, 0.1, 0.01}
    assert (passage.KEEPS, passage.DEPARTS, passage.MOVED) == (1e-7, 1e-5, 1e-8)


def test_the_distance_of_a_twin_counts_the_emissions_of_each_unit():
    base = [(1.0, (0,)), (1.5, (1,)), (2.0, (0, 1)), (3.0, (1,))]
    # The twin makes the same emissions, the third as two events.
    other = [(1.02, (0,)), (1.49, (1,)), (2.05, (1,)), (2.06, (0,))]
    gaps = passage.apart(base, other, 2)
    assert gaps[:3] == pytest.approx([0.02, 0.01, 0.06])
    # The twin does not have the last emission of the stretch.
    assert gaps[3] is None
    assert passage.kind_of({"seen": [5e-8, None]}) == "keeps"
    assert passage.kind_of({"seen": [5e-8, 5e-6]}) == "drifts"
    assert passage.kind_of({"seen": [2e-5, 5e-6]}) == "departs"


def _outcome(largest, growth, worst=0.001, moved=0.0):
    return {
        "seen": [largest],
        "small": [largest, largest, 1, worst],
        "growth": dict(zip(passage.ENTRIES, growth)),
        "moved": moved,
        "tied": 0,
        "slowest": 0.5,
    }


def test_the_reading_counts_what_it_declares():
    kind, begin = ["step", 0.3], ["none", 0]
    first = ["ring12", 0.1, 1.0, kind, begin, False]
    results = [
        # Departs at a share of one: grows as a whole and with nothing held.
        (first, _outcome(1e-3, (10.0, -1.0, 9.0, -2.0), moved=2e-3)),
        (
            ["ring12", 0.1, 1.0, kind, ["none", 1], False],
            _outcome(5e-8, (-3.0, -3.0, -3.0, -3.0), moved=1e-10),
        ),
        # Departs at a slower share, and grows with the relations held.
        (
            ["complete12", 0.3, 0.1, kind, begin, False],
            _outcome(2e-5, (8.0, 7.5, 8.0, 9.0), moved=5e-5),
        ),
        # Grows without departing, and the passage stands away from the twin.
        (
            ["complete12", 0.3, 0.01, kind, begin, False],
            _outcome(5e-6, (7.2, 1.0, 1.0, 1.0), worst=0.5, moved=1e-9),
        ),
        (["ring12", 0.1, 1.0, kind, begin, True], {"seen": [1e-2], "moved": 0.02}),
        (["ring12", 0.3, 1.0, kind, begin, True], {"error": "broken"}),
    ]
    read = passage.regularities(results, known=[first[:5]])
    assert (read["runs"], read["broken"]) == (6, 1)
    free = read["free"]
    assert free["keeps, drifts, departs"] == [1, 1, 2]
    assert free["by medium"] == {"ring12": [1, 0, 1], "complete12": [0, 1, 1]}
    assert free["by share"] == {"1.0": [1, 0, 1], "0.1": [0, 0, 1], "0.01": [0, 1, 0]}
    assert free["by share, complete"] == {"0.1": [0, 0, 1], "0.01": [0, 1, 0]}
    assert free["T1 the passage gives the twin"] == [3, 4, False]
    assert free["T2 the passage names the twins that depart"] == [3, 4, False]
    assert free["T3 at a share of one nothing grows with the relations held"] == [
        0,
        2,
        True,
    ]
    stage_read = "T3 at a share of one nothing grows without the reading of the stage"
    assert free[stage_read] == [0, 1, True]
    assert free["T4 at a slower share the relations held enlarge"] == [1, 2, True]
    assert free["runs in which the passage grows"] == {
        "all": 3,
        "no stage": 1,
        "no rhythm": 2,
        "held": 1,
    }
    shifts = free["rhythms of the twins that depart"]
    assert (shifts["runs"], shifts["beyond 0.001"], shifts["beyond 0.01"]) == (2, 1, 0)
    assert shifts["median"] == pytest.approx(1.025e-3)
    assert free["largest shift of a rhythm of a twin that does not depart"] == 1e-9
    gated = read["gated"]
    assert gated["keeps, drifts, departs"] == [0, 0, 1]
    assert gated["rhythms of the twins that depart"]["beyond 0.01"] == 1
    assert "T1 the passage gives the twin" not in gated
    fresh = read["the passage without the runs read before"]
    assert fresh["runs"] == 3
    assert fresh["T3 at a share of one nothing grows with the relations held"][1] == 1


@pytest.mark.slow
def test_a_cell_of_the_declared_reading_where_the_write_enlarges():
    """A ring of twelve at a share of one: the twin departs by the stages."""
    outcome = passage.run("ring12", 0.1, 1.0, ("step", 0.3), ("none", 0))
    assert passage.kind_of(outcome) == "departs"
    assert outcome["small"][3] < passage.WITHIN
    growth = outcome["growth"]
    assert growth["all"] > passage.GROWS
    assert growth["no rhythm"] > passage.GROWS
    # With the relations held, or without the stages, the difference dies.
    assert growth["held"] < 0.0
    assert growth["no stage"] < 0.0
    assert outcome["tied"] == 0


@pytest.mark.slow
def test_a_cell_of_the_declared_reading_where_the_relations_that_stay_enlarge():
    """The same ring at a share of 0.1: it departs with its relations held."""
    outcome = passage.run("ring12", 0.3, 0.1, ("step", 0.6), ("none", 1))
    assert passage.kind_of(outcome) == "departs"
    assert outcome["small"][3] < passage.WITHIN
    growth = outcome["growth"]
    assert growth["all"] > passage.GROWS
    assert growth["held"] > passage.GROWS


@pytest.mark.slow
def test_a_cell_of_the_declared_reading_whose_twin_keeps_its_instants():
    """Three parts on a ring of twelve: every difference dies."""
    outcome = passage.run("ring12", 0.3, 1.0, ("draw", 0.15, 72), ("none", 0))
    assert passage.kind_of(outcome) == "keeps"
    assert len(outcome["parts"]) == 3
    assert outcome["small"][3] < passage.WITHIN
    assert all(value < 0.0 for value in outcome["growth"].values())
    assert outcome["whole"] == [True, True]
    assert outcome["moved"] < 1e-9


@pytest.mark.slow
def test_two_starts_of_one_cell_end_in_other_parts_that_each_holds():
    """One ring, one set of rates, one law: the start decides the parts."""
    cell = ("ring12", 0.3, 0.1, ("step", 0.3))
    found = []
    for seed in (0, 1):
        system, state, parts = passage.opening(*cell, ("none", seed))
        events = passage.units.AFTER * passage.units.WINDOW * len(state)
        _record, joined, _told = passage.stretch(system, state, events)
        rhythm, whole = passage._rhythms(joined, parts)
        assert whole
        found.append({unit: rate for part, rate in zip(parts, rhythm) for unit in part})
        found.append(sorted(sorted(part) for part in parts))
    first, parts_first, second, parts_second = found
    assert parts_first == [[0, 1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11]]
    assert parts_second == [[0, 1, 2, 3, 4, 5, 6, 7, 8], [9, 10, 11]]
    # Three units run a sixth faster from one start than from the other.
    for unit in (6, 7, 8):
        assert second[unit] / first[unit] == pytest.approx(1.18, abs=0.01)
    for unit in range(6):
        assert second[unit] == pytest.approx(first[unit], rel=1e-3)
