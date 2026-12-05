"""An organization under the rule of resonant relations, and its sweep.

The chapter states what an organization is under the rule, proves what a
state of rest is and declares a sweep before any run on a support. The
module of the sweep owns the grid and repeats it. These tests hold the
proposition, the reading of the regularities and a part of the grid. Every
run uses the exact models: no engine code runs.
"""

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_emission_model as model
from tests.operators import _floor_resonant_relation_model as resonant
from tests.operators import _floor_resonant_relation_sweep as sweep
from tests.operators._floor_pressure_model import PressureFloorModel
from tests.operators._floor_pressure_sweep import EVENTS_RATIO as RATIO
from tests.operators._floor_pressure_sweep import start, weighted, window


@pytest.mark.parametrize("count", [1, 3, 11])
@pytest.mark.parametrize("relation", [0.1, 0.3])
def test_units_that_emit_together_open_a_unit_from_further_behind(count, relation):
    """The window of a unit related to several emitters of one form."""
    reach = count * relation * model.BOOST / (1.0 + (count + 1) * relation)
    if count == 1:
        assert reach == pytest.approx(window(relation))
    assert reach < model.BOOST
    star = weighted(nx.star_graph(count), relation)
    for share, opened in ((0.99, True), (1.01, False)):
        apart = share * reach
        system = PressureFloorModel(star, ratio=RATIO)
        level = model.FLOOR - system.sink
        # The emitters stand at their level, a hair below it.
        state = np.full(count + 1, system.sink + level + relation * apart - 1e-10)
        state[0] += apart
        assert system.margin(state)[1:] == pytest.approx(-1e-10, abs=1e-12)
        elapsed, emitted, _after = system.event(state)
        assert elapsed == 0.0 and set(range(1, count + 1)) <= set(emitted)
        assert (0 in emitted) is opened


def test_equal_units_at_rest_have_equal_forms_and_their_full_relations():
    """A set that emits as one in a state that repeats."""
    full, size = 0.3, 5
    system = resonant.ResonantRelationModel(
        weighted(nx.complete_graph(size), 0.0), full=full, step=0.3, ratio=RATIO
    )
    inside = model.FLOOR + model.BOOST * np.array([0.5, 0.55, 0.6, 0.66, 0.7])
    state, readings = sweep._stretch(system, inside, 2)
    pairs, moved, emitted, clock = readings[-1]
    assert sweep.domains(pairs, size) == [list(range(size))]
    assert all(units == tuple(range(size)) for units in emitted)
    assert moved < 1e-12 and np.ptp(state) < 1e-12
    related = system.between[~np.eye(size, dtype=bool)]
    assert related == pytest.approx(full, abs=1e-12)
    # The period is that of a unit alone, whose turn is one at this ratio.
    assert clock / len(emitted) == pytest.approx(1.0, abs=1e-9)
    period, heights, angles, opens = resonant.set_at_rest(
        np.ones(size), system.between, RATIO
    )
    assert opens and period == pytest.approx(1.0, abs=1e-9)
    assert np.ptp(heights) < 1e-12 and angles == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize(
    "rates, full",
    [
        ((1.0, 0.98, 0.96, 0.94), 0.3),
        pytest.param((1.0, 0.97, 0.94, 0.91, 0.88), 0.3, marks=pytest.mark.slow),
        pytest.param((1.0, 0.98, 0.96, 0.94), 0.1, marks=pytest.mark.slow),
    ],
)
def test_unequal_units_reach_a_state_of_rest_that_holds_at_every_share(rates, full):
    """The end of a run solves the equation of rest, which no share enters."""
    size = len(rates)
    medium = weighted(nx.complete_graph(size), 0.0)
    system = resonant.ResonantRelationModel(
        medium, full=full, step=0.3, intrinsic=rates, ratio=RATIO, record=False
    )
    state, readings = sweep._stretch(system, start(size, 0), 4)
    pairs, moved, emitted, clock = readings[-1]
    assert sweep.domains(pairs, size) == [list(range(size))]
    assert moved < 1e-12 and all(len(units) == size for units in emitted)

    # The fixed point of the linear flow, solved without running a model.
    period, _heights, angles, opens = resonant.set_at_rest(rates, system.between, RATIO)
    assert opens and period == pytest.approx(clock / len(emitted), abs=1e-10)
    assert 1.0 < period < 1.01
    for left in range(size):
        for right in range(left + 1, size):
            goal = full * resonant.weight(abs(angles[left] - angles[right]))
            assert system.between[left, right] == pytest.approx(goal, abs=1e-10)
            # A relation is weaker the more the rates of its units differ.
            if right + 1 < size:
                assert system.between[left, right + 1] < system.between[left, right]
    assert system.between.max() < full

    for share in (1.0, 0.1):
        other = resonant.ResonantRelationModel(
            medium, full=full, step=share, intrinsic=rates, ratio=RATIO, record=False
        )
        other.between[:] = system.between
        other._rewire()
        other.close_window()
        _state, again = sweep._stretch(other, state, 1)
        assert again[-1][1] < 1e-12 and sorted(again[-1][0]) == sorted(pairs)


def _complete(size):
    return nx.to_numpy_array(nx.complete_graph(size))


@pytest.mark.parametrize("size, edges", [(2, (0.0645, 0.1155)), (3, (0.1065, 0.1682))])
def test_the_slowdown_that_one_domain_holds_is_solved_without_a_run(size, edges):
    """The largest stepping of rates with every unit at rest in one domain."""
    found = [
        resonant.largest_stepping(_complete(size), full, RATIO) for full in (0.1, 0.3)
    ]
    assert found == pytest.approx(edges, abs=3e-4)
    if size == 2:
        # The edge of the proposition on a pair, which is solved another way.
        assert found == pytest.approx([0.0647, 0.1157], abs=5e-4)


@pytest.mark.slow
def test_one_domain_holds_a_wider_slowdown_the_larger_it_is():
    """Complete media of 6, 12 and 24 units, and a ring of 12."""
    six = [resonant.largest_stepping(_complete(6), full, RATIO) for full in (0.1, 0.3)]
    twelve = [
        resonant.largest_stepping(_complete(12), full, RATIO) for full in (0.1, 0.3)
    ]
    ring = nx.to_numpy_array(nx.cycle_graph(12))
    around = [resonant.largest_stepping(ring, full, RATIO) for full in (0.1, 0.3)]
    assert six == pytest.approx([0.1749, 0.2595], abs=3e-4)
    assert twelve == pytest.approx([0.2472, 0.3273], abs=3e-4)
    large = [
        resonant.largest_stepping(_complete(24), full, RATIO) for full in (0.1, 0.3)
    ]
    assert large == pytest.approx([0.3147, 0.4850], abs=3e-4)
    assert around == pytest.approx([0.1016, 0.2206], abs=3e-4)
    # At the edge of twelve units the two ends of the domain are unrelated.
    rates = np.linspace(1.0, 1.0 - twelve[0], 12)
    between, _period, angles = resonant.rest_as_one(rates, 0.1, _complete(12), RATIO)
    assert between[0, 11] == 0.0 and angles[0] - angles[11] > 1.0 / 3.0
    assert all(between[unit, unit + 1] > 0.05 for unit in range(11))


def test_a_solved_state_of_rest_is_a_state_of_the_model():
    """Started on the solved forms and relations, the model stays there."""
    size, full, fall = 6, 0.3, 0.2
    rates = np.linspace(1.0, 1.0 - fall, size)
    between, period, angles = resonant.rest_as_one(rates, full, _complete(size), RATIO)
    _period, heights, _angles, opens = resonant.set_at_rest(rates, between, RATIO)
    assert opens and between.max() < full
    # The fastest and the slowest unit differ by a fifth and are related.
    assert between[0, size - 1] > 0.0 and angles[0] - angles[size - 1] < 0.25
    system = resonant.ResonantRelationModel(
        weighted(nx.complete_graph(size), 0.0),
        full=full,
        step=0.3,
        intrinsic=rates,
        ratio=RATIO,
        record=False,
    )
    system.between[:] = between
    system._rewire()
    system.close_window()
    forms = system.sink + heights + model.BOOST
    state, readings = sweep._stretch(system, forms, 1)
    pairs, moved, emitted, clock = readings[-1]
    assert all(len(units) == size for units in emitted) and moved < 1e-10
    assert clock / len(emitted) == pytest.approx(period, abs=1e-9)
    assert system.between == pytest.approx(between, abs=1e-10)
    assert state == pytest.approx(forms, abs=1e-9)
    assert len(pairs) == np.count_nonzero(np.triu(between))


@pytest.mark.parametrize(
    "first, second, slower, full, step, apart",
    [
        (3, 2, 0.05, 0.1, 0.3, 0.3),
        (2, 6, 0.2, 0.3, 0.1, 0.2),
        (5, 7, 0.1, 0.1, 1.0, 0.6),
    ],
)
def test_two_domains_of_equal_units_are_two_units_of_the_same_law(
    first, second, slower, full, step, apart
):
    """Sink conductances and inverse rates add, and so does the full conductance."""
    size = first + second
    rates = [1.0] * first + [1.0 - slower] * second
    whole = resonant.ResonantRelationModel(
        weighted(nx.complete_graph(size), 0.0),
        full=full,
        step=step,
        intrinsic=rates,
        ratio=RATIO,
        record=False,
    )
    two = resonant.reduced_pair(
        first, second, (1.0, 1.0 - slower), full=full, step=step, ratio=RATIO
    )
    later = whole.sink + (model.RAISED - whole.sink) * np.exp(-apart)
    state = np.array([model.RAISED] * first + [later] * second)
    small = np.array([model.RAISED, later])
    for _ in range(120):
        elapsed, targets, state = whole.event(state)
        lapse, units, small = two.event(small)
        assert elapsed == pytest.approx(lapse, abs=1e-11)
        # A band emits as one, and the two units emit as the two bands do.
        bands = {0 if unit < first else 1 for unit in targets}
        assert tuple(sorted(bands)) == units
        assert len(targets) == sum(first if band == 0 else second for band in bands)
        assert np.ptp(state[:first]) < 1e-11 and np.ptp(state[first:]) < 1e-11
        assert (state[0], state[-1]) == pytest.approx(tuple(small), abs=1e-11)
        across = whole.between[:first, first:]
        assert np.ptp(across) < 1e-11
        assert across.sum() == pytest.approx(two.between[0, 1], abs=1e-10)
    assert 0.0 < two.between[0, 1] < first * second * full


def test_a_larger_fast_band_holds_a_slower_unit_that_one_unit_does_not():
    """The slowdown between two bands of equal units that one domain holds."""
    found = {
        (first, second): resonant.two_bands(first, second, 0.1, RATIO)
        for first, second in ((1, 1), (3, 3), (6, 6), (5, 1), (1, 5))
    }
    assert found[(1, 1)] == pytest.approx(0.0647, abs=5e-4)
    assert found[(3, 3)] == pytest.approx(0.116, abs=2e-3)
    assert found[(6, 6)] == pytest.approx(0.149, abs=2e-3)
    assert found[(5, 1)] == pytest.approx(0.129, abs=2e-3)
    assert found[(1, 5)] == pytest.approx(0.071, abs=2e-3)
    # One fast unit hardly holds a slow band; a fast band holds a slow unit.
    assert found[(1, 5)] < 1.2 * found[(1, 1)] and found[(5, 1)] > 1.9 * found[(1, 1)]


def test_the_domains_the_bands_and_the_places_of_an_organization():
    assert sweep.domains([(0, 1), (1, 2), (4, 5)], 7) == [[0, 1, 2], [4, 5]]
    assert sweep.domains([], 3) == []
    rates = [1.0, 0.9, 0.8, 0.7, 0.6]
    assert sweep.bands([[0, 1, 2], [3, 4]], rates)
    assert not sweep.bands([[0, 2]], rates)
    # A unit of equal rate outside a domain does not break a band.
    assert sweep.bands([[0, 1]], [1.0, 0.9, 0.9, 0.5])
    assert sweep.places([[3, 4], [0, 2]], [0.5, 0.9, 0.7, 1.0, 0.8]) == [[0, 2], [3, 4]]
    assert sweep.perturbed_unit([[0, 1], [2, 3, 4]], rates) == 4
    assert sweep.perturbed_unit([[2, 3], [0, 1]], rates) == 1


def test_the_grid_is_the_declared_one():
    cells = sweep.tasks()
    assert len(cells) == 960 and len(set(cells)) == 960
    assert sweep.rates_of(12, ("step", 0.6)) == pytest.approx(np.linspace(1, 0.4, 12))
    drawn = sweep.rates_of(12, ("draw", 0.15, 72))
    assert drawn.min() >= 0.85 and drawn.max() <= 1.15
    assert (sweep.WINDOW, sweep.WINDOWS, sweep.AFTER) == (100, 6, 3)
    declared = [cell for cell in cells if cell[4] == ("none", 0)]
    assert len(declared) == 240
    assert start(12, 0).min() > model.FLOOR


@pytest.mark.slow
def test_one_domain_of_the_sweep_is_the_solved_state_of_rest():
    """A cell of the grid: twelve units whose rates step down by 0.3 in all."""
    full, kind = 0.3, ("step", 0.3)
    outcome = sweep.run("complete12", full, 0.3, kind, ("none", 0))
    assert outcome["domains"] == [list(range(12))] and len(outcome["pairs"]) == 66
    assert outcome["viable"] and outcome["steady"] and outcome["as_one"] == [True]
    rates = sweep.rates_of(12, kind)
    between, period, _angles = resonant.rest_as_one(rates, full, _complete(12), RATIO)
    related = between[np.triu_indices(12, 1)] / full
    assert outcome["inside"] == pytest.approx([related.min(), related.max()], abs=1e-8)
    assert outcome["elapsed"] / (sweep.WINDOW * 12) == pytest.approx(period, abs=1e-8)
    # The fastest and the slowest unit differ by 0.3 and keep a relation.
    assert outcome["widest"] == pytest.approx(0.3) and outcome["inside"][0] > 0.38
    back = outcome["perturbed"]
    assert back["kick"]["unit"] == back["loss"]["unit"] == 11
    assert back["kick"]["returns"] and back["loss"]["returns"]
    # Every pair of the medium resonates, so no relation is foreign.
    assert back["foreign"] is None


@pytest.mark.slow
def test_two_domains_of_the_sweep_are_bands_of_rates():
    """A cell of the grid with drawn rates, where no state of rest joins all."""
    full, kind = 0.1, ("draw", 0.15, 72)
    rates = sweep.rates_of(12, kind)
    assert resonant.rest_as_one(rates, full, _complete(12), RATIO) is None
    outcome = sweep.run("complete12", full, 1.0, kind, ("none", 0), perturb=False)
    fast, slow = outcome["domains"]
    assert (fast, slow) == ([0, 4, 6, 9, 10], [1, 2, 3, 5, 7, 8, 11])
    assert min(rates[fast]) > max(rates[slow]) and sweep.bands([fast, slow], rates)
    assert outcome["as_one"] == [True, True] and outcome["viable"]
    # Their relations come and go, and their rhythms keep twelve to eleven.
    assert not outcome["steady"]
    assert (outcome["counts"][fast[0]], outcome["counts"][slow[0]]) == (900, 825)


@pytest.mark.slow
def test_the_share_of_a_step_chooses_at_the_widest_stepping():
    """Two cells of the grid that differ by the share alone."""
    kind = ("step", 0.6)
    assert (
        resonant.rest_as_one(sweep.rates_of(12, kind), 0.3, _complete(12), RATIO)
        is None
    )
    quick = sweep.run("complete12", 0.3, 1.0, kind, ("none", 0), perturb=False)
    slower = sweep.run("complete12", 0.3, 0.3, kind, ("none", 0), perturb=False)
    assert quick["domains"] == [[0, 1, 2]] and quick["as_one"] == [True]
    assert slower["domains"] == [[0, 1, 2], list(range(4, 12))]
    # The second domain is a train: its units resonate and do not emit as one.
    assert slower["as_one"] == [True, False]
    counts = slower["counts"]
    assert counts[4] == counts[5] == counts[6] > counts[7] > counts[9] > counts[11]
    assert not quick["steady"] and not slower["steady"]


@pytest.mark.slow
def test_equal_units_of_the_sweep_end_in_domains_a_quarter_turn_apart():
    outcome = sweep.run("complete12", 0.3, 1.0, ("step", 0.0), ("none", 2))
    assert [len(part) for part in outcome["domains"]] == [7, 5]
    assert outcome["viable"] and outcome["steady"] and outcome["as_one"] == [True, True]
    assert (
        outcome["apart"] == pytest.approx(0.4514, abs=1e-4) and outcome["apart"] > 0.25
    )
    assert outcome["inside"] == pytest.approx([1.0, 1.0], abs=1e-9)
    # Each domain keeps the period of a unit alone: two events to a turn.
    assert outcome["elapsed"] == pytest.approx(600.0, abs=1e-6)
    assert "perturbed" not in outcome or outcome["perturbed"]["kick"]["viable"]


def _outcome(domains, size, viable=True, pairs=None, widest=0.1, perturbed=None):
    pairs = [[0, 1]] if pairs is None and domains else (pairs or [])
    outcome = {
        "viable": viable,
        "steady": True,
        "as_one": [True] * len(domains),
        "domains": domains,
        "pairs": pairs,
        "widest": widest if pairs else None,
    }
    if perturbed is not None:
        outcome["perturbed"] = perturbed
    return outcome


def test_the_regularities_read_each_declared_failure():
    """Hand-made outcomes: one medium joins everything, another nothing."""
    results = []
    for full in sweep.FULL:
        for step in sweep.STEPS:
            for kind in sweep.KINDS:
                rates = sweep.rates_of(24, kind)
                order = sorted(range(24), key=lambda unit: (-rates[unit], unit))
                # Two bands of rates, and a domain that skips a rate.
                bands = sorted([sorted(order[:3]), sorted(order[5:7])])
                broken = [sorted((order[0], order[2]))]
                for begin in sweep.STARTS:
                    cell = (full, step, kind, begin)
                    whole = _outcome([list(range(12))], 12)
                    results.append((("complete12", *cell), whole))
                    results.append((("ring12", *cell), _outcome([], 12)))
                    mixed = bands if begin[0] == "none" else broken
                    if kind == ("step", 0.6):
                        mixed = [list(range(24))]
                    back = {
                        "kick": {"returns": True, "viable": True, "domains": mixed},
                        "loss": {"returns": False, "viable": True, "domains": []},
                        "foreign": None,
                    }
                    results.append(
                        (
                            ("complete24", *cell),
                            _outcome(
                                mixed,
                                24,
                                widest=0.3 if begin[0] == "full" else 0.1,
                                perturbed=back if begin == ("none", 0) else None,
                            ),
                        )
                    )
    report = sweep.regularities(results)
    assert report["runs"] == 720 and report["broken"] == 0
    assert report["F"]["cells"] == report["F"]["held"] == 180
    assert report["F"]["with_a_domain"] == 360
    assert report["G"]["complete12"]["fails_by_everything"]
    assert report["G"]["ring12"]["fails_by_nothing"]
    assert not report["G"]["complete24"]["fails_by_everything"]
    assert not report["G"]["complete24"]["fails_by_nothing"]
    assert report["G"]["random20"]["runs"] == 0
    # The start from full relations breaks the bands on the medium of 24.
    unequal = 2 * 3 * 9
    assert report["H1"] == {"runs": 8 * unequal, "held": 8 * unequal - 2 * 3 * 8}
    assert report["H2"]["cells"] == 3 * unequal
    assert report["H2"]["held"] == 2 * unequal + 2 * 3
    assert report["H2"]["held_without_relations"] == 3 * unequal
    assert report["H3"]["cells"] == report["H3"]["held"] == 3 * 2 * 10 * 4
    assert report["H4"]["widest"] == 0.3
    assert report["H4"]["runs"] - report["H4"]["held"] == 2 * 3 * 9
    assert report["I"]["kick"] == {"runs": 60, "returned": 60, "others_viable": 0}
    assert report["I"]["loss"] == {"runs": 60, "returned": 0, "others_viable": 60}
    assert report["I"]["foreign"]["runs"] == 0
    # One set of places for every set of rates is the third outcome.
    assert report["third"] == {
        "complete12": True,
        "complete24": False,
        "ring12": True,
        "random20": False,
    }
