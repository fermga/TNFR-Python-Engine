"""The share of a step of the rule of resonant relations.

A relation is a mean of the weights that it read, so at a small share it is
its full conductance times the mean weight that the motion gives with the
relations held. The chapter solves that averaged law for a pair and
declares, before its runs, a sweep of the rule over the share on a pair and
a check on a support. The module owns both grids. These tests hold the
proposition, the solved states and a part of each grid. Every run uses the
exact models: no engine code runs.
"""

import numpy as np
import pytest

from tests.operators import _floor_resonant_relation_model as resonant
from tests.operators import _floor_resonant_relation_sweep as sweep
from tests.operators import _floor_resonant_share as share

RATIO = share.EVENTS_RATIO


def _rule(relation, weights, full, step):
    """The relations after each reading of ``weights``."""
    found = []
    for weight in weights:
        relation = (1.0 - step) * relation + step * full * weight
        found.append(relation)
    return found


def test_a_relation_is_a_mean_of_the_weights_that_it_read():
    """The closed form of the rule applied to a sequence of readings."""
    full, step, begin = 0.3, 0.2, 0.11
    weights = [0.0, 1.0, 0.4, 0.0, 0.7, 0.25, 1.0, 0.0]
    count = len(weights)
    closed = (1.0 - step) ** count * begin + step * full * sum(
        (1.0 - step) ** (count - place) * weight
        for place, weight in enumerate(weights, start=1)
    )
    assert _rule(begin, weights, full, step)[-1] == pytest.approx(closed, abs=1e-15)
    # The weights of the mean add up to one, less what is left of the start.
    kept = (1.0 - step) ** count
    shares = [step * (1.0 - step) ** (count - place) for place in range(1, count + 1)]
    assert sum(shares) + kept == pytest.approx(1.0, abs=1e-15)
    # While it reads the weight zero a relation keeps one minus the share.
    fading = _rule(begin, [0.0] * 5, full, step)
    assert fading == pytest.approx(
        [begin * (1.0 - step) ** n for n in range(1, 6)], abs=1e-15
    )


@pytest.mark.parametrize("step, period", [(0.01, 12), (0.03, 7), (0.1, 3), (0.3, 5)])
def test_a_small_share_keeps_a_relation_near_the_mean_weight(step, period):
    """Weights that repeat: the relation stays within half the share times the period."""
    full = 0.3
    weights = np.random.default_rng(period).uniform(0.0, 1.0, period)
    weights[0], weights[-1] = 0.0, 1.0
    mean = float(weights.mean())
    turns = int(60 / step / period) + 2
    settled = _rule(0.0, list(weights) * turns, full, step)[-period:]
    bound = full * step * period / 2.0
    assert max(abs(value - full * mean) for value in settled) <= bound
    # The relation that repeats is the weighted mean of the last period.
    kept = 1.0 - (1.0 - step) ** period
    for place, value in enumerate(settled):
        back = [weights[(place - lag) % period] for lag in range(period)]
        closed = full * sum(
            step * (1.0 - step) ** lag * w for lag, w in enumerate(back)
        )
        assert value == pytest.approx(closed / kept, abs=1e-12)
    # A larger share follows the last readings and leaves the mean.
    if step * period >= 1.0:
        assert max(abs(v - full * mean) for v in settled) > 0.1 * full * mean


def test_an_even_sweep_of_the_turn_reads_a_quarter():
    """The mean weight is the bound of U3 as a share of a turn."""
    angles = (np.arange(40000) + 0.5) / 40000
    weights = [resonant.weight(min(angle, 1.0 - angle)) for angle in angles]
    assert np.mean(weights) == pytest.approx(resonant.GATE, abs=1e-6)
    # Two units without a relation pass each other almost evenly.
    read, joint = share.mean_weight(0.06, 0.0, skip=200, events=2000)
    assert read == pytest.approx(0.25, abs=0.02) and joint < 0.05


@pytest.mark.slow
def test_the_averaged_law_of_a_pair_has_one_state_or_two():
    """Below a slowdown the state of rest alone; beyond it a drifting one too."""
    grid = (0.05, 0.11, 0.17, 0.23, 0.29, 0.4, 0.5, 0.6, 0.8, 1.0)
    options = {"shares": grid, "skip": 600, "events": 2000}
    drifting, rest = share.averaged_states(0.04, 0.3, **options)
    assert drifting is None and rest == pytest.approx(0.835, abs=0.02)
    assert rest == pytest.approx(
        resonant.resting_relation(0.04, 0.3, RATIO) / 0.3, abs=0.02
    )
    drifting, rest = share.averaged_states(0.10, 0.3, **options)
    assert drifting == pytest.approx(0.195, abs=0.03)
    assert rest == pytest.approx(
        resonant.resting_relation(0.10, 0.3, RATIO) / 0.3, abs=0.02
    )
    # The drifting relation is too weak to hold the pair: it does not emit together.
    _read, joint = share.mean_weight(0.10, drifting * 0.3, skip=600, events=2000)
    assert joint < 0.5
    # Beyond the state of rest the drifting state is the only one.
    drifting, rest = share.averaged_states(0.14, 0.3, **options)
    assert drifting == pytest.approx(0.18, abs=0.03) and rest is None


@pytest.mark.slow
def test_between_the_two_edges_a_fast_share_selects_and_a_slow_one_does_not():
    """Cells of the declared grid at a slowdown of 0.1 and a full conductance of 0.3."""
    full, slower = 0.3, 0.10
    rest = resonant.resting_relation(slower, full, RATIO) / full
    quick = share.run(full, slower, 1.0, 0.5)
    assert quick["together"] and quick["relation"] == pytest.approx(rest, abs=1e-6)
    apart = share.run(full, slower, 0.03, 0.5)
    assert not apart["together"] and apart["joint"] < 0.5
    # The mean relation is that of the drifting state of the averaged law.
    assert apart["relation"] == pytest.approx(0.194, abs=0.03)
    assert 0.0 < apart["least"] and apart["largest"] < rest
    assert apart["weight"] == pytest.approx(apart["relation"], abs=0.02)
    joint = share.run(full, slower, 0.03, "together")
    assert joint["together"] and joint["relation"] == pytest.approx(rest, abs=1e-6)


@pytest.mark.slow
def test_outside_the_two_edges_every_share_ends_alike():
    """Together below the edge of the drifting state, drifting beyond rest."""
    full = 0.3
    for step in (1.0, 0.03):
        below = share.run(full, 0.07, step, 0.5)
        assert below["together"] and below["largest"] - below["least"] < 1e-9
        beyond = share.run(full, 0.14, step, "together")
        assert not beyond["together"]
        assert beyond["relation"] == pytest.approx(0.19, abs=0.03)


@pytest.mark.slow
def test_a_slow_share_on_a_support_keeps_a_relation_between_two_domains():
    """A cell of the declared check: twelve units with drawn rates."""
    kind = ("draw", 0.3, 72)
    outcome = share.support_run("complete12", 0.3, 0.01, kind, ("none", 0))
    fast, slow = outcome["domains"]
    assert (fast, slow) == ([0, 4, 6, 9, 10], [1, 2, 3, 5, 7, 8, 11])
    rates = sweep.rates_of(12, kind)
    assert sweep.bands([fast, slow], rates) and outcome["as_one"] == [True, True]
    assert outcome["viable"] and outcome["counts"][0] > outcome["counts"][1]
    # The units of the two domains pass each other and keep a mean relation.
    assert outcome["background"] == pytest.approx(0.148, abs=0.01)
    # The mean relations are the weights that the rule reads with them held.
    assert outcome["gap"] < 0.05
    # A share of one keeps two domains of five units from the same start.
    quick = sweep.run("complete12", 0.3, 1.0, kind, ("none", 0), perturb=False)
    assert sorted(len(part) for part in quick["domains"]) == [5, 5]


def test_the_grids_are_the_declared_ones():
    cells = share.tasks()
    assert len(cells) == 360 and len(set(cells)) == 360
    assert share.STEPS == (1.0, 0.3, 0.1, 0.03, 0.01)
    assert share.STARTS == (0.1, 0.3, 0.5, 0.7, 0.9, "together")
    for full, slowdowns in share.SLOWDOWNS.items():
        edge = {0.1: 0.0647, 0.3: 0.1157}[full]
        assert sum(slower < edge for slower in slowdowns) == 5
        assert sum(slower > edge for slower in slowdowns) == 1
    assert len(share.support_tasks()) == 64
