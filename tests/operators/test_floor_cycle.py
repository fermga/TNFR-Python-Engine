"""The cycle of Emission, Coherence and Dissonance under a floor on pressure.

Every unit that emits then executes Coherence, and a unit related to an
emitter that did not emit and stands outside its gate asks for Dissonance.
Two rules of the registered grammar decide that request, and the exact
model keeps its own account of them: the comparison with the registered
stages is in ``test_floor_cycle_engine``.

What the two rules bound is derived. The outcomes on a pair and on supports
are finite observations at the stated couplings and starts.
"""

import math

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_emission_model as model
from tests.operators._floor_cycle_model import CycleModel
from tests.operators._floor_pressure_model import PressureFloorModel
from tnfr.constants.canonical import COHERENCE_RETENTION

KEEP = COHERENCE_RETENTION
LEADS = np.round(np.arange(0.02, 1.0, 0.04), 2)
TREE = nx.random_labeled_tree(20, seed=3)


def _weighted(support, coupling):
    weighted = support.copy()
    nx.set_edge_attributes(weighted, coupling, "weight")
    return weighted


def _start(size, seed):
    spread = np.random.default_rng(seed).uniform(0.02, 0.98, size)
    return model.FLOOR + model.BOOST * spread


def _emitters(system, state, events):
    """Units that emitted at each of ``events`` events from ``state``."""
    state, record = np.array(state, dtype=float), []
    for _ in range(events):
        _elapsed, targets, state = system.event(state)
        record.append(targets)
    return record


def _settled(record, size):
    """First event from which every event is one emission of all the units."""
    late = [place for place, targets in enumerate(record) if len(targets) < size]
    return late[-1] + 1 if late else 0


def _shared_instants(record):
    """Most events at one instant, and whether a unit emitted twice at one."""
    most, run, seen, twice = 1, 1, set(record[0][1]), False
    for (before, *_first), (clock, targets, *_rest) in zip(record, record[1:]):
        if clock == before:
            run += 1
            twice = twice or bool(seen & set(targets))
            seen |= set(targets)
        else:
            run, seen = 1, set(targets)
        most = max(most, run)
    return most, twice


def _count(system, rule):
    return sum(rule in rules for _t, _d, refused in system.log for _u, rules in refused)


def test_a_unit_alone_runs_the_cycle_of_a_smaller_sink_ratio():
    """Emission and Coherence: the height after them is ``keep`` times the span."""
    alone = CycleModel(nx.empty_graph(1), keep=KEEP)
    record, state = alone.run([model.RAISED], 6)
    spans = np.diff([clock for clock, *_rest in record])
    assert spans == pytest.approx(math.log(KEEP / (1.0 - model.RATIO)), abs=1e-12)
    assert state[0] - alone.sink == pytest.approx(KEEP * (model.RAISED - alone.sink))
    assert alone.angles(state)[0] == pytest.approx(0.0, abs=1e-12)
    assert alone.history[0] == ["AL", "IL"] * 6 and alone.debt == [0]


def test_the_grammar_refuses_a_unit_that_has_not_emitted_and_admits_it_after():
    pair = CycleModel(_weighted(nx.path_graph(2), 0.1), keep=KEEP)
    record, _state = pair.run((model.RAISED, model.RAISED - 0.3 * model.BOOST), 9)
    assert record[0][1:] == ((1,), (), ((0, ("U4a",)),))
    assert record[1][1:] == ((0,), (1,), ())
    joint = [len(entry[1]) == 2 for entry in record]
    assert joint.index(True) == 6 and all(joint[6:])
    assert pair.history[1][:4] == ["AL", "IL", "OZ", "AL"]


@pytest.mark.slow
@pytest.mark.parametrize(
    "coupling, without, coherence, free, cycle, refusals",
    [(0.1, 50, 59, 6, 9, 17), (0.3, 19, 9, 2, 2, 11)],
)
def test_the_cycle_shortens_the_way_of_a_pair_to_a_joint_emission(
    coupling, without, coherence, free, cycle, refusals
):
    """Events before the first joint emission, at worst over twenty-five starts."""
    support = _weighted(nx.path_graph(2), coupling)
    worst, refused, debts = {}, 0, 0
    for name, options in (
        ("without", None),
        ("coherence", {"dissonance": False}),
        ("free", {"u4a": False, "u2": False}),
        ("cycle", {}),
    ):
        firsts = []
        for lead in LEADS:
            system = (
                PressureFloorModel(support)
                if options is None
                else CycleModel(support, keep=KEEP, **options)
            )
            start = (model.RAISED, model.RAISED - lead * model.BOOST)
            record = _emitters(system, start, 150)
            firsts.append(next(i for i, units in enumerate(record) if len(units) == 2))
            assert _settled(record, 2) < 100
            if name == "cycle":
                refused += _count(system, "U4a")
                debts += _count(system, "U2")
        worst[name] = max(firsts)
    assert worst == {
        "without": without,
        "coherence": coherence,
        "free": free,
        "cycle": cycle,
    }
    # On a pair only the rule of the handler acts: no unit holds three debts.
    assert refused == refusals and debts == 0


@pytest.mark.parametrize(
    "coupling, alone, cycle",
    [(0.1, 0.0676, 0.1035), (0.3, 0.1800, 0.2459), (0.9, 0.4035, 0.4689)],
)
def test_the_cycle_widens_the_slowdown_that_a_pair_holds(coupling, alone, cycle):
    """Coherence after a joint Emission contracts the difference of the pair."""
    support = _weighted(nx.path_graph(2), coupling)
    start = (model.RAISED, model.RAISED)
    narrow = (KEEP * (1.0 + 2.0 * coupling) - coupling) / (1.0 + coupling)
    window = coupling * model.BOOST / (1.0 + 2.0 * coupling)
    for edge, make in (
        (alone, lambda rates: PressureFloorModel(support, intrinsic=rates)),
        (cycle, lambda rates: CycleModel(support, keep=KEEP, intrinsic=rates)),
    ):
        for slowdown, held in ((edge - 0.002, True), (edge + 0.002, False)):
            record = _emitters(make((1.0, 1.0 - slowdown)), start, 400)
            assert all(len(units) == 2 for units in record[-60:]) is held
    # At the edge the difference of a joint emission fills the window.
    system = CycleModel(support, keep=KEEP, intrinsic=(1.0, 1.0 - cycle + 0.001))
    _record, state = system.run(start, 400)
    assert (state[1] - state[0]) / narrow == pytest.approx(window, rel=2e-2)
    assert not any(dissonant for _targets, dissonant, _refused in system.log)


def test_a_dissonance_opens_the_emission_of_a_related_unit_at_the_same_instant():
    """A star of five: the hub is set back twice, and then the grammar refuses."""
    star = CycleModel(_weighted(nx.star_graph(4), 0.3), keep=KEEP)
    record, _state = star.run(_start(5, 2), 9)
    log = [entry[1:] for entry in record]
    assert log[0] == ((0, 1, 3), (), ((2, ("U4a",)), (4, ("U4a",))))
    assert log[1:3] == [((4,), (0,), ()), ((3,), (0,), ())]
    # The second Dissonance of the hub raises it and opens leaf 2 at once.
    assert record[3][0] == record[2][0] and log[3] == ((2,), (), ((0, ("U2",)),))
    assert log[4] == ((1,), (), ((0, ("U2",)),))
    assert all(entry == ((0, 1, 2, 3, 4), (), ()) for entry in log[5:])
    assert star.debt == [0] * 5


@pytest.mark.parametrize(
    "support",
    [nx.path_graph(4), nx.star_graph(4), nx.cycle_graph(6), nx.complete_graph(5)],
)
def test_at_a_coupling_of_three_tenths_small_supports_end_in_one_emission(support):
    """Three starts each, under both rules of the grammar."""
    size = support.number_of_nodes()
    for seed in (0, 1, 2):
        system = CycleModel(_weighted(support, 0.3), keep=KEEP)
        record = _emitters(system, _start(size, seed), 60 * size)
        assert _settled(record, size) < 20 * size
        assert not any(dissonant for _t, dissonant, _r in system.log[-20 * size :])


@pytest.mark.slow
@pytest.mark.parametrize(
    "support",
    [
        nx.cycle_graph(12),
        nx.star_graph(8),
        nx.random_regular_graph(3, 20, seed=5),
        TREE,
    ],
)
def test_at_a_coupling_of_three_tenths_larger_supports_end_in_one_emission(support):
    """Three starts each. Two events at most share an instant."""
    size = support.number_of_nodes()
    for seed in (0, 1, 2):
        system = CycleModel(_weighted(support, 0.3), keep=KEEP)
        record, _state = system.run(_start(size, seed), 60 * size)
        assert _settled([entry[1] for entry in record], size) < 20 * size
        most, twice = _shared_instants(record)
        assert most <= 2 and not twice


@pytest.mark.slow
def test_without_the_bound_on_debt_a_unit_of_a_tree_is_held_back_without_end():
    """A tree of twenty at a coupling of 0.3: a periodic state and what ends it."""
    free = CycleModel(_weighted(TREE, 0.3), keep=KEEP, u4a=False, u2=False)
    free.run(_start(20, 1), 2000)
    tail = free.log[-600:]
    assert all(tail[place] == tail[place + 34] for place in range(len(tail) - 34))
    emits, set_back = np.zeros(20, dtype=int), np.zeros(20, dtype=int)
    for targets, dissonant, _refused in tail[-34:]:
        emits[list(targets)] += 1
        set_back[list(dissonant)] += 1
    # One unit of degree four is set back nine times for each of its emissions.
    held = int(np.argmax(set_back))
    assert TREE.degree[held] == 4 and (emits[held], set_back[held]) == (3, 27)
    assert sorted(np.delete(emits, held).tolist()) == [9] * 18 + [10]
    assert set_back.sum() == 28

    # The bound on debt admits two Dissonances more than Coherences.
    for options, first in (({"u4a": False}, 23), ({}, 49)):
        bounded = CycleModel(_weighted(TREE, 0.3), keep=KEEP, **options)
        record = _emitters(bounded, _start(20, 1), 400)
        assert _settled(record, 20) == first
        assert _count(bounded, "U2") > 5 and max(bounded.debt) == 0


@pytest.mark.slow
def test_at_a_weak_coupling_dissonance_keeps_a_star_from_a_common_rhythm():
    """A star of five at a coupling of 0.1, two starts."""
    for seed, first in ((0, 53), (1, 135)):
        start = _start(5, seed)
        quiet = CycleModel(
            _weighted(nx.star_graph(4), 0.1), keep=KEEP, dissonance=False
        )
        assert _settled(_emitters(quiet, start, 400), 5) == first

        star = CycleModel(_weighted(nx.star_graph(4), 0.1), keep=KEEP)
        timed, _state = star.run(start, 3000)
        assert _shared_instants(timed) == (2, False)
        record = [entry[1] for entry in timed]
        tail = record[-400:]
        assert sum(len(units) < 5 for units in tail) > 200
        assert sum(len(dissonant) for _t, dissonant, _r in star.log[-400:]) > 80
        assert _count(star, "U2") > 300
        counts = np.zeros(5, dtype=int)
        for units in tail:
            counts[list(units)] += 1
        assert counts.max() - counts.min() > 10


@pytest.mark.slow
def test_at_a_weak_coupling_coherence_leaves_a_tree_in_groups_at_a_short_lag():
    """A tree of twenty at a coupling of 0.1: without the cycle it ends as one."""
    start = _start(20, 0)
    plain = PressureFloorModel(_weighted(TREE, 0.1))
    assert _settled(_emitters(plain, start, 600), 20) < 300

    for options, sizes in (({"dissonance": False}, [3, 8, 9]), ({}, [4, 4, 12])):
        system = CycleModel(_weighted(TREE, 0.1), keep=KEEP, **options)
        record = _emitters(system, start, 2000)
        tail = record[-300:]
        groups = sorted({units for units in tail}, key=len)
        assert [len(group) for group in groups] == sizes
        assert sorted(unit for group in groups for unit in group) == list(range(20))
        counts = np.zeros(20, dtype=int)
        for units in tail:
            counts[list(units)] += 1
        assert counts.max() == counts.min() == 100
        # The groups stand inside each other's gate: no Dissonance is asked.
        assert not any(
            dissonant or refused for _t, dissonant, refused in system.log[-300:]
        )
