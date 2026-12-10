"""Tests of the faster exact models of the stage rule and of the exchange.

The models of ``_floor_fast_model`` have to return the numbers of their
parents. Every comparison here is an equality and none a tolerance.
"""

import numpy as np
import pytest

from tests.operators import _floor_fast_model as fast
from tests.operators import _floor_rate_exchange as rates
from tests.operators import _floor_stage_units as stage
from tests.operators._floor_pressure_sweep import EVENTS_RATIO, MEDIA, start, weighted
from tests.operators._floor_resonant_relation_sweep import rates_of

STATE = (
    "between intrinsic period last own rate fixed values vectors inverse "
    "_read _heard _weights _low _high clock refusals breaks"
).split()
EXCHANGE = "keeps emitted moved steps".split()
CASES = [
    ("ring12", 0.3, 1.0, ("step", 0.3), "pairs", 0),
    ("ring12", 0.1, 0.1, ("draw", 0.3, 72), "relations", 1),
    ("complete12", 0.3, 0.1, ("draw", 0.15, 73), "relations", 1),
    ("random20", 0.3, 0.01, ("draw", 0.3, 73), "pairs", 0),
]


def _build(model, medium, full, step, kind, **options):
    graph = MEDIA[medium]()
    size = graph.number_of_nodes()
    system = model(
        weighted(graph, 0.0),
        full=full,
        step=step,
        intrinsic=rates_of(size, tuple(kind)),
        ratio=EVENTS_RATIO,
        record=False,
        band=rates.GATE,
        rhythm=True,
        **options,
    )
    return system, size


def _same(first, second):
    first, second = np.asarray(first), np.asarray(second)
    return np.array_equal(first, second, equal_nan=first.dtype.kind in "fc")


def _follow(slow, quick, size, seed, events):
    """Run both models from one start and require the same numbers."""
    first, second = start(size, seed), start(size, seed)
    for place in range(events):
        one, two = slow.event(first), quick.event(second)
        first, second = one[2], two[2]
        assert one[0] == two[0] and one[1] == two[1], place
        assert _same(first, second), place
    names = STATE + (EXCHANGE if isinstance(slow, rates.RateExchangeModel) else [])
    for name in names:
        assert _same(getattr(slow, name), getattr(quick, name)), name


@pytest.mark.parametrize("medium, full, step, kind, reading, seed", CASES)
def test_the_fast_exchange_returns_the_numbers_of_its_parent(
    medium, full, step, kind, reading, seed
):
    slow, size = _build(
        rates.RateExchangeModel, medium, full, step, kind, reading=reading
    )
    quick, _ = _build(
        fast.FastRateExchangeModel, medium, full, step, kind, reading=reading
    )
    _follow(slow, quick, size, seed, 300)
    # The parent flows the medium more than sixty times at an instant.
    assert quick.flows < 30 * 300


@pytest.mark.parametrize("medium, full, step, kind, _reading, seed", CASES[:2])
def test_the_fast_stage_rule_returns_the_numbers_of_its_parent(
    medium, full, step, kind, _reading, seed
):
    slow, size = _build(stage.StageRelationModel, medium, full, step, kind)
    quick, _ = _build(fast.FastStageModel, medium, full, step, kind)
    _follow(slow, quick, size, seed, 300)


def test_every_halving_flowed_returns_the_numbers_of_its_parent():
    medium, full, step, kind, reading, seed = CASES[2]
    slow, size = _build(
        rates.RateExchangeModel, medium, full, step, kind, reading=reading
    )
    quick, _ = _build(
        fast.FastRateExchangeModel,
        medium,
        full,
        step,
        kind,
        reading=reading,
        search="halving",
    )
    _follow(slow, quick, size, seed, 150)
    assert quick.flows > 50 * 150


def test_an_instant_with_no_clear_margin_is_searched_as_the_parent_does(monkeypatch):
    # With no margin taken as clear of zero, no halving is decided by its
    # side: every instant falls back on the search of the parent.
    monkeypatch.setattr(fast, "CLEAR", 1e3)
    medium, full, step, kind, reading, seed = CASES[0]
    slow, size = _build(
        rates.RateExchangeModel, medium, full, step, kind, reading=reading
    )
    quick, _ = _build(
        fast.FastRateExchangeModel, medium, full, step, kind, reading=reading
    )
    _follow(slow, quick, size, seed, 150)
    assert quick.flows > 50 * 150


def test_the_fast_models_refuse_what_they_do_not_serve():
    medium, full, step, kind, _reading, _seed = CASES[0]
    with pytest.raises(ValueError, match="unknown search"):
        _build(fast.FastStageModel, medium, full, step, kind, search="guess")
    with pytest.raises(ValueError, match="no reader of words"):
        _build(fast.FastStageModel, medium, full, step, kind, words=object())
    with pytest.raises(ValueError, match="no rise of the pressure floor"):
        _build(fast.FastStageModel, medium, full, step, kind, rise=1.1)


@pytest.mark.slow
def test_a_whole_run_on_the_fast_model_is_the_run_of_its_parent():
    """A run of the length of those of the declared reading, from another start."""
    cell = ("ring12", 0.3, 1.0, ("step", 0.3), 0, "pairs")
    assert rates.run(*cell, model=fast.FastRateExchangeModel) == rates.run(*cell)
