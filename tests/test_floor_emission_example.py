"""The floor emission example against the exact arithmetic model."""

from __future__ import annotations

import warnings
from pathlib import Path

import networkx as nx
import pytest

from tests.example_protocol_helpers import load_example
from tests.operators import _floor_emission_model as model
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_VF
from tnfr.constants.canonical import EN_MIX_FACTOR
from tnfr.research.floor_emission import prepare_floor_units

EXAMPLE = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "01_foundations"
    / "floor_emission_rhythm.py"
)


@pytest.fixture(scope="module")
def example():
    return load_example(EXAMPLE)


@pytest.mark.parametrize("reception", [None, EN_MIX_FACTOR])
def test_the_example_follows_the_exact_model(example, reception):
    assert (example.SINK, example.FLOOR, example.BOOST) == (
        model.SINK,
        model.FLOOR,
        model.BOOST,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        report = example.floor_emission_rhythm(reception)

    exact = model.FloorEmissionModel(
        nx.complete_graph(3), example.COUPLING, mix=reception or 0.0, intrinsic=1.0
    )
    trace = exact.trace(example.FORMS, len(report["emissions"]))

    assert len(report["emissions"]) >= 9
    for (time, targets), receivers, expected in zip(
        report["emissions"], report["receivers"], trace
    ):
        assert time == pytest.approx(expected[0], abs=1e-6)
        assert targets == expected[1]
        assert receivers == expected[2]
    emitted = [targets[0] for _time, targets in report["emissions"]]
    assert set(emitted) == {0, 1, 2}


def test_prepared_units_carry_the_capacity_of_the_set():
    graph = prepare_floor_units(
        nx.path_graph(3),
        coupling=0.25,
        sink=-0.6,
        forms=(0.3, 0.2, 0.1),
        boost=0.5,
        intrinsic=2.0,
        reception=0.2,
    )
    assert list(graph)[:3] == [0, 1, 2]
    capacities = [get_attr(graph.nodes[unit], ALIAS_VF, 0.0) for unit in (0, 1, 2)]
    assert capacities == pytest.approx([2.5, 3.0, 2.5])
    assert graph.graph["GLYPH_FACTORS"] == {"AL_boost": 0.5, "EN_mix": 0.2}
    assert graph[0][("sink", 0)]["weight"] == 1.0 and graph[0][1]["weight"] == 0.25

    for bad in (
        {"forms": (0.3, 0.2)},
        {"coupling": -0.1},
        {"reception": 1.5},
        {"boost": True},
    ):
        options = {
            "coupling": 0.25,
            "sink": -0.6,
            "forms": (0.3, 0.2, 0.1),
            "boost": 0.5,
        }
        options.update(bad)
        with pytest.raises((TypeError, ValueError)):
            prepare_floor_units(nx.path_graph(3), **options)
