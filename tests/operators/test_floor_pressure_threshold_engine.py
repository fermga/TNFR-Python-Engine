"""A floor that reads a share of the pressure, in the research law.

With a declared ``pressure`` the research law opens Emission when the sink
term of a unit plus that share of the excess of its form over its relations
falls to the level of a unit alone. A unit that an Emission stage brings to
its floor emits in a further stage at the same time. The exact model gives
the expected values and runs no engine code; it reports the stages of one
instant as one event, so the events of the law are merged by their time.
"""

import math
import warnings

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_emission_model as model
from tests.operators._floor_pressure_model import PressureFloorModel
from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_EPI
from tnfr.constants.canonical import COHERENCE_RETENTION, DISSONANCE_AMPLIFICATION
from tnfr.operators.coherence import Coherence
from tnfr.operators.dissonance import Dissonance
from tnfr.operators.emission import Emission
from tnfr.operators.grammar import StructuralGrammarError
from tnfr.operators.network_stage import (
    execute_dissonance_stage,
    execute_pointwise_stage,
)
from tnfr.research.floor_emission import (
    commit_floor_pressures,
    prepare_floor_units,
    run_floor_emission,
    set_capacity_by_total_conductance,
    write_floor_pressures,
)

# Share of a turn that the registered Coherence advances a unit alone.
ADVANCE = math.log2(1.0 / COHERENCE_RETENTION)


def _merged(result):
    """Events of one instant as one: time, units that emitted, forms after."""
    merged = []
    for event in result.events:
        if merged and abs(event.time - merged[-1][0]) <= 1e-9:
            emitted = tuple(sorted({*merged[-1][1], *event.targets}))
            merged[-1] = (event.time, emitted, event.forms_after)
        else:
            merged.append((event.time, tuple(sorted(event.targets)), event.forms_after))
    return merged


@pytest.mark.parametrize(
    "support, coupling, start, share, rates, events",
    [
        (nx.path_graph(2), 0.3, (0.02, 1.0), 1.0, None, 6),
        (nx.path_graph(2), 0.3, (0.5, 1.0), 1.0, None, 8),
        (nx.path_graph(2), 0.3, (0.5, 1.0), 0.03, None, 8),
        (nx.cycle_graph(5), 0.3, (0.05, 0.95, 0.5, 0.12, 0.7), 1.0, None, 10),
        (nx.complete_graph(4), 0.2, (0.9, 0.3, 0.55, 0.1), 0.5, None, 10),
        (nx.path_graph(3), 0.25, (0.4, 1.0, 0.7), 1.0, (1.0, 0.9, 1.1), 10),
    ],
)
def test_the_research_law_with_a_floor_on_pressure_follows_the_exact_model(
    support, coupling, start, share, rates, events
):
    forms = [model.FLOOR + model.BOOST * part for part in start]
    weighted = support.copy()
    nx.set_edge_attributes(weighted, coupling, "weight")
    exact = PressureFloorModel(weighted, share=share, intrinsic=rates)
    state, clock, expected = np.array(forms), 0.0, []
    for _ in range(events):
        elapsed, targets, state = exact.event(state)
        clock += elapsed
        expected.append((clock, targets, state.copy()))

    graph = prepare_floor_units(
        support, coupling=coupling, sink=model.SINK, forms=forms, boost=model.BOOST
    )
    if rates is not None:
        set_capacity_by_total_conductance(graph, dict(zip(support, rates)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = run_floor_emission(
            graph,
            floor=model.FLOOR,
            boost=model.BOOST,
            horizon=expected[-1][0] + 0.004,
            step=0.02,
            pressure=share,
        )

    assert result.pressure == share
    merged = _merged(result)
    assert len(merged) == len(expected)
    for (time, emitted, after), (clock, targets, wanted) in zip(merged, expected):
        assert time == pytest.approx(clock, abs=1e-7)
        assert emitted == targets
        assert after == pytest.approx(wanted, abs=1e-7)
    if len(forms) == 2:
        # Only the pair below the critical share of the relations stays apart.
        together = [len(emitted) == 2 for _time, emitted, _after in merged]
        assert together[-1] == any(together) == (share != 0.03)


def test_the_floor_on_pressure_rejects_a_share_outside_its_range():
    graph = prepare_floor_units(
        nx.path_graph(2),
        coupling=0.3,
        sink=model.SINK,
        forms=[model.RAISED, model.RAISED],
        boost=model.BOOST,
    )
    for share in (0.0, 1.5, True):
        with pytest.raises((ValueError, TypeError)):
            run_floor_emission(
                graph,
                floor=model.FLOOR,
                boost=model.BOOST,
                horizon=1.0,
                step=0.02,
                pressure=share,
            )


@pytest.mark.parametrize("related", [False, True])
def test_coherence_and_dissonance_are_inverse_moves_of_a_unit(related):
    """Their registered writes of pressure, carried into the form of the unit."""
    span = model.RAISED - model.SINK
    forms = [model.SINK + span * 0.5**0.3, model.SINK + span * 0.5**0.7]
    support = nx.path_graph(2) if related else nx.empty_graph(1)
    graph = prepare_floor_units(
        support,
        coupling=0.3,
        sink=model.SINK,
        forms=forms[: len(support)],
        boost=model.BOOST,
    )
    graph.graph["RANDOM_SEED"] = 3
    assert COHERENCE_RETENTION * DISSONANCE_AMPLIFICATION == pytest.approx(1.0)

    def form(node):
        return get_attr(graph.nodes[node], ALIAS_EPI, 0.0)

    def stored(node):
        return get_attr(graph.nodes[node], ALIAS_DNFR, 0.0)

    written = write_floor_pressures(graph)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        execute_pointwise_stage(graph, Coherence(), (0,), require_exact_operator=True)
    assert form(0) == forms[0]
    assert stored(0) == pytest.approx(COHERENCE_RETENTION * written[0], rel=1e-12)
    moves = commit_floor_pressures(graph, written)
    # The form moved by minus the change of the pressure, and its refreshed
    # pressure is the one that Coherence wrote.
    assert moves == {
        0: pytest.approx((1.0 - COHERENCE_RETENTION) * written[0], rel=1e-12)
    }
    assert stored(0) == pytest.approx(COHERENCE_RETENTION * written[0], rel=1e-12)
    turn = math.log2(span / (form(0) - model.SINK))
    if related:
        assert form(1) == forms[1] and 0.3 < turn < 0.3 + ADVANCE
    else:
        assert turn == pytest.approx(0.3 + ADVANCE, abs=1e-12)

    written = write_floor_pressures(graph)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        execute_dissonance_stage(graph, Dissonance(), (0,), require_exact_operator=True)
    commit_floor_pressures(graph, written)
    assert form(0) == pytest.approx(forms[0], abs=1e-12)
    assert list(graph.nodes[0]["glyph_history"]) == ["IL", "OZ"]


def _word(names):
    """Execute the stages of ``names`` on a unit alone; return those admitted."""
    graph = prepare_floor_units(
        nx.empty_graph(1),
        coupling=0.0,
        sink=model.SINK,
        forms=[model.FLOOR + 0.3],
        boost=0.05,
    )
    graph.graph["RANDOM_SEED"] = 3
    for index, name in enumerate(names):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                if name == "OZ":
                    execute_dissonance_stage(
                        graph, Dissonance(), (0,), require_exact_operator=True
                    )
                else:
                    operator = Coherence() if name == "IL" else Emission()
                    execute_pointwise_stage(
                        graph, operator, (0,), require_exact_operator=True
                    )
            except StructuralGrammarError as refusal:
                return names[:index], str(refusal)
    return names, ""


def test_the_grammar_gates_dissonance_by_a_handler_and_a_debt_of_two():
    """What U4 and U2 allow a unit that is set back by Dissonance."""
    admitted, refusal = _word(["OZ"])
    assert admitted == [] and "has no handler" in refusal
    assert _word(["IL", "OZ", "OZ"]) == (["IL", "OZ", "OZ"], "")
    admitted, refusal = _word(["IL", "OZ", "OZ", "OZ"])
    assert admitted == ["IL", "OZ", "OZ"] and "debt 2 -> 3" in refusal
    # A new Coherence discharges the debt, and four Emissions do not age the handler.
    for word in (["IL", "OZ", "OZ", "IL", "OZ"], ["IL", "AL", "AL", "AL", "AL", "OZ"]):
        assert _word(word) == (word, "")


def test_the_research_law_ends_an_exchange_of_capacity_once_a_pair_emits_together():
    """A pair beyond its tolerance, with the floor on pressure and the exchange."""
    rise, coupling, rates = 1.0 + 1.0 / (4.0 * math.pi), 0.3, (1.0, 0.7)
    weighted = nx.path_graph(2)
    weighted[0][1]["weight"] = coupling
    exact = PressureFloorModel(weighted, intrinsic=rates, rise=rise)
    forms = [model.RAISED, model.RAISED]
    state, clock, expected = np.array(forms), 0.0, []
    for _ in range(30):
        elapsed, targets, state = exact.event(state)
        clock += elapsed
        expected.append((clock, targets, state.copy(), exact.rate.copy()))

    graph = prepare_floor_units(
        nx.path_graph(2),
        coupling=coupling,
        sink=model.SINK,
        forms=forms,
        boost=model.BOOST,
    )
    graph.graph["RANDOM_SEED"] = 3
    set_capacity_by_total_conductance(graph, dict(zip((0, 1), rates)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        result = run_floor_emission(
            graph,
            floor=model.FLOOR,
            boost=model.BOOST,
            horizon=expected[-1][0] + 0.004,
            step=0.02,
            pressure=1.0,
            exchange=rise,
        )

    assert len(result.events) == len(expected)
    for event, (clock, targets, after, capacity) in zip(result.events, expected):
        assert event.time == pytest.approx(clock, abs=1e-6)
        assert event.targets == targets
        assert event.forms_after == pytest.approx(after, abs=1e-6)
        assert event.capacities == pytest.approx(capacity, rel=1e-9)
        assert bool(event.exchanges) == (len(targets) == 1)
    # The last events are joint emissions, with one stage for each wave.
    assert all(event.targets == (0, 1) for event in result.events[-4:])
    assert all(len(event.waves) == 1 for event in result.events[-4:])
