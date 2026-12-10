"""A part of the declared sweep under the floor on pressure.

The chapter declares the grid and the criteria before any run, and
``_floor_pressure_sweep`` owns them. The whole grid ran once. These tests
run again every cell that failed regularity A, a sample of the cells that
held, and samples of the other regularities. Run the module to repeat the
whole grid.
"""

import pytest

from tests.operators import _floor_pressure_sweep as sweep


def test_the_grid_is_the_declared_one():
    assert sweep.RATIOS == (0.2, 0.35, 0.5, 0.65, 0.8)
    assert sweep.COUPLINGS == (0.05, 0.1, 0.3, 0.9)
    assert sweep.SEEDS == (0, 1, 2) and sweep.DRAWS == (72, 73)
    assert list(sweep.SUPPORTS) == [
        "pair",
        "path8",
        "ring12",
        "ring30",
        "star5",
        "star9",
        "complete8",
        "random20",
        "tree20",
        "torus36",
    ]
    cells = {part: len(sweep.tasks(part)) for part in "ABCDE"}
    assert cells == {"A": 600, "B": 36, "C": 18, "D": 216, "E": 480}
    # The cycle is not run at the sink ratio where its factor leaves no rhythm.
    assert all(arguments[0] > 0.2 for _kind, arguments in sweep.tasks("E"))
    assert sweep.window(0.3) == pytest.approx(0.09375)
    assert sweep.estimate(0.5, 0.3) == pytest.approx(0.1812, abs=1e-4)


@pytest.mark.slow
@pytest.mark.parametrize(
    "ratio, coupling, events",
    [
        # The five cells of 200 that failed: a star of nine at a weak coupling.
        (0.2, 0.05, (None, None, None)),
        (0.35, 0.05, (None, None, None)),
        (0.5, 0.05, (None, None, None)),
        (0.65, 0.05, (None, 648, None)),
        (0.5, 0.1, (522, None, 368)),
    ],
)
def test_a_star_of_nine_at_a_weak_coupling_reaches_no_common_emission(
    ratio, coupling, events
):
    found = tuple(
        sweep.one_emission(ratio, coupling, "star9", seed) for seed in sweep.SEEDS
    )
    assert found == events


@pytest.mark.slow
@pytest.mark.parametrize(
    "ratio, coupling, support, events",
    [
        (0.2, 0.05, "pair", (104, 134, 10)),
        (0.8, 0.05, "star9", (126, 88, 332)),
        (0.35, 0.1, "random20", (94, 133, 199)),
        (0.5, 0.3, "ring30", (39, 47, 49)),
        (0.2, 0.9, "tree20", (29, 22, 19)),
        (0.8, 0.9, "torus36", (12, 12, 12)),
    ],
)
def test_equal_units_reach_one_emission_across_the_grid(
    ratio, coupling, support, events
):
    """Events before ten consecutive common emissions, for the three starts."""
    found = tuple(
        sweep.one_emission(ratio, coupling, support, seed) for seed in sweep.SEEDS
    )
    assert found == events


@pytest.mark.slow
@pytest.mark.parametrize(
    "ratio, coupling, edge, error, widened",
    [
        (0.2, 0.1, 0.0219, 0.001, None),
        (0.35, 0.3, 0.1167, 0.000, 0.2164),
        (0.5, 0.5, 0.2697, 0.003, 0.3422),
        (0.65, 0.3, 0.2611, 0.034, 0.3110),
        (0.8, 0.9, 0.6728, 0.174, 0.6910),
    ],
)
def test_the_tolerance_fills_the_window_and_the_estimate_fails_at_a_high_ratio(
    ratio, coupling, edge, error, widened
):
    """The criterion of Proposition 26 holds; its closed estimate does not."""
    slowdown, share = sweep.tolerance(ratio, coupling)
    assert slowdown == pytest.approx(edge, abs=2e-4)
    assert share == pytest.approx(1.0, abs=2e-3)
    assert sweep.estimate(ratio, coupling) / slowdown - 1.0 == pytest.approx(
        error, abs=2e-3
    )
    assert (error <= 0.02) is (ratio <= 0.5)
    if widened is not None:
        # The cycle widens it, and its edge fills the same window.
        slowdown, share = sweep.tolerance(ratio, coupling, cycle=True)
        assert slowdown == pytest.approx(widened, abs=2e-4) and slowdown > edge
        assert share == pytest.approx(1.0, abs=2e-3)


@pytest.mark.slow
@pytest.mark.parametrize(
    "ratio, coupling, multiple, edge, period, counts",
    [
        (0.5, 0.3, 2.5, 0.1800, 2, (2, 1, 1)),
        (0.35, 0.3, 2.5, 0.1167, 9, (7, 5, 3)),
        (0.5, 0.1, 2.5, 0.0676, 318, (190, 159, 31)),
        # Just beyond the tolerance and at a weak coupling no period was found.
        (0.35, 0.3, 1.5, 0.1167, None, None),
        (0.65, 0.1, 4.0, 0.1038, None, None),
    ],
)
def test_beyond_its_tolerance_a_pair_locks_at_a_strong_coupling_and_not_always(
    ratio, coupling, multiple, edge, period, counts
):
    held = sweep.tolerance(ratio, coupling)[0]
    assert held == pytest.approx(edge, abs=2e-4)
    slowdown, found, emissions = sweep.locked_pair(ratio, coupling, multiple, held)
    assert slowdown == pytest.approx(multiple * held)
    assert found == period
    assert (None if emissions is None else tuple(emissions)) == counts


@pytest.mark.slow
def test_the_domains_of_two_supports_lock_on_part_of_the_grid():
    """A ring of two rates locks two to one; a path of stepping rates does not."""
    period, domains = sweep.locked_support(0.5, 0.3, "ring12")
    assert period == 2
    assert [(len(units), count) for units, count in domains] == [(6, 2), (6, 1)]
    # At a high ratio and a strong coupling the two rates emit as one.
    period, domains = sweep.locked_support(0.65, 0.9, "ring12")
    assert (period, [len(units) for units, _count in domains]) == (1, [12])
    assert sweep.locked_support(0.5, 0.1, "path8") == (None, None)


@pytest.mark.slow
@pytest.mark.parametrize(
    "ratio, relation, medium, seed, sizes, as_one",
    [
        # The three runs of 108 that failed: one tree of twenty-four.
        (0.35, 0.05, "complete24", 2, [24], False),
        (0.5, 0.05, "complete24", 2, [24], False),
        (0.65, 0.05, "complete24", 1, [24], False),
        (0.5, 0.3, "complete24", 0, [24], True),
        (0.5, 0.3, "ring12", 0, [1, 11], True),
        (0.35, 0.3, "random40", 0, [2, 2, 8, 28], True),
    ],
)
def test_the_pieces_that_coupling_creates_emit_as_one_but_for_a_large_weak_tree(
    ratio, relation, medium, seed, sizes, as_one
):
    pieces, together, apart, angles, _refused = sweep.created_pieces(
        ratio, relation, medium, seed
    )
    assert pieces == sizes and together is as_one
    # Pieces that the medium joins stand apart, at three angles at most on
    # a complete medium.
    assert apart and (not medium.startswith("complete") or angles <= 3)


@pytest.mark.slow
@pytest.mark.parametrize(
    "ratio, relation, medium, spread, together",
    [
        (0.5, 0.05, "ring12", 0.02, (False, False)),
        (0.65, 0.05, "ring12", 0.02, (True, True)),
        (0.5, 0.3, "complete12", 0.05, (True, True)),
        (0.5, 0.3, "complete12", 0.15, (False, False)),
        (0.65, 0.3, "random20", 0.15, (True, True)),
        # The one run of 108 that the estimate of a pair does not predict.
        (0.35, 0.3, "random20", 0.05, (True, False)),
    ],
)
def test_unequal_rates_complete_one_tree_in_every_cell(
    ratio, relation, medium, spread, together
):
    """Whether the tree emits as one follows the tolerance of a pair."""
    size = sweep.MEDIA[medium]().number_of_nodes()
    for draw, joint in zip(sweep.DRAWS, together):
        tree, pieces, found = sweep.created_tree(ratio, relation, medium, spread, draw)
        assert tree and pieces == 1 and found is joint
        drawn = sweep.rates(size, spread, draw)
        slowest = 1.0 - drawn.min() / drawn.max()
        predicted = bool(slowest <= sweep.estimate(ratio, relation))
        assert (predicted is joint) or (ratio, draw) == (0.35, 73)


@pytest.mark.slow
@pytest.mark.parametrize(
    "ratio, coupling, support, events",
    [
        # The cycle loses the common emission at a weak coupling.
        (0.35, 0.3, "tree20", (None, None, None)),
        (0.5, 0.1, "star5", (None, None, None)),
        (0.5, 0.1, "path8", (30, 40, None)),
        # It keeps it at a strong one, and gains one cell that fails without it.
        (0.35, 0.9, "star9", (11, 11, 11)),
        (0.5, 0.3, "tree20", (18, 59, 273)),
        (0.65, 0.05, "star9", (73, 87, 73)),
    ],
)
def test_the_cycle_keeps_one_emission_at_a_strong_coupling_only(
    ratio, coupling, support, events
):
    found = tuple(
        sweep.one_emission(ratio, coupling, support, seed, cycle=True)
        for seed in sweep.SEEDS
    )
    assert found == events
