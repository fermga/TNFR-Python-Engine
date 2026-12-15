"""The making of a unit, executed by the research law.

``run_floor_history`` runs floor units under the law of resonant relations
with the memory and the exchange of capacity. A unit that rises in an
exchange makes a unit: it executes the registered derived member of
Expansion (VAL), in the place of the plain stage, then the registered
Coherence (IL), and the registered Coupling (UM) admits the pair of the two,
all under live grammar. The emitter executes the registered Silence (SHA),
and every emission the registered Emission (AL). The exact model of the
histories gives the expected events, births, rates and relations, and runs
no engine code.

Research evidence for the floor rule set; the set is not canonical. That an
Expansion makes a unit, the ratio one of its form and of its rate, the sink
of the new unit and the pair that it adds to the medium are rules of the
research law, and the conductance of that pair is written by the law and
not by the Coupling stage.
"""

import warnings

import networkx as nx
import pytest

from tests.operators import _floor_emission_model as model
from tests.operators import _floor_history as hist
from tests.operators import _floor_rate_exchange as rates
from tests.operators._floor_pressure_sweep import EVENTS_RATIO as RATIO
from tnfr.research.floor_emission import (
    prepare_floor_units,
    set_capacity_by_total_conductance,
)
from tnfr.research.floor_history import run_floor_history
from tnfr.research.floor_resonance import run_floor_resonance

SINK = model.RAISED - model.BOOST / RATIO
RISE = rates.RISE
FULL = 0.1


def _units(forms):
    graph = prepare_floor_units(
        nx.empty_graph(len(forms)),
        coupling=0.0,
        sink=SINK,
        forms=list(forms),
        boost=model.BOOST,
    )
    set_capacity_by_total_conductance(graph, dict.fromkeys(range(len(forms)), 1.0))
    return graph


def _law(graph, horizon, share=1.0, order="post_val", **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return run_floor_history(
            graph,
            medium=[(0, 1)],
            full=FULL,
            share=share,
            floor=model.FLOOR,
            boost=model.BOOST,
            horizon=horizon,
            step=0.02,
            exchange=RISE,
            gate=rates.GATE,
            source_order=order,
            **options,
        )


def _exact(angle, horizon, share=1.0, order="post"):
    """The events of the exact model up to ``horizon``, and its rates then."""
    pairs, forms = hist.pair_start(angle)
    history = hist.History(
        pairs, forms, full=FULL, share=share, rule="mother", order=order
    )
    events, rate = [], history.system.intrinsic.copy()
    while True:
        _elapsed, fired, made = history.event()
        if history.clock > horizon:
            break
        events.append((history.clock, fired, made))
        rate = history.system.intrinsic.copy()
    births = [birth for birth in history.births if birth[0] <= horizon]
    return forms, events, births, rate


def _named(unit):
    """The name that the law gives the unit ``unit`` of the exact model."""
    return unit if unit < 2 else ("unit", unit - 2)


def _history(graph, node):
    return list(graph.nodes[node].get("glyph_history", ()))


@pytest.mark.parametrize(
    "horizon, count", [(1.2, 2), pytest.param(3.0, 6, marks=pytest.mark.slow)]
)
def test_a_history_in_the_research_law_follows_the_exact_model(horizon, count):
    forms, events, births, rate = _exact(0.5, horizon)
    graph = _units(forms)
    result = _law(graph, horizon)
    # The same births, at the same instants, by the same makers in turn.
    assert len(result.births) == len(births) == count
    for (when, maker, child), (clock, mother, _emitters, unit) in zip(
        result.births, births
    ):
        assert when == pytest.approx(clock, abs=1e-6)
        assert (maker, child) == (mother, _named(unit))
    assert [maker for _when, maker, _child in result.births] == [0, 1] * (count // 2)
    # The same emissions: the units of an instant emit at one time.
    emitted = {}
    for event in result.events:
        emitted.setdefault(round(event.time, 6), set()).update(event.targets)
    assert len(emitted) == len(events)
    for (when, targets), (clock, fired, _made) in zip(sorted(emitted.items()), events):
        assert when == pytest.approx(clock, abs=1e-6)
        assert targets == {_named(unit) for unit in fired}
    # The medium has grown by the pair of every new unit and its maker, a
    # tree, and each new unit has the rate of its maker after the rise.
    assert result.units == tuple(_named(unit) for unit in range(2 + count))
    assert result.medium[0] == (0, 1)
    assert result.medium[1:] == tuple(
        (maker, child) for _when, maker, child in result.births
    )
    assert nx.is_tree(nx.Graph(result.medium))
    assert result.rates == pytest.approx(rate, rel=1e-9)
    # A pair of a maker and its unit holds the full conductance from their
    # first common emission, and the first two units hold none.
    held = {(left, right): value for left, right, value in result.relations}
    assert (0, 1) not in held
    assert held[(0, ("unit", 0))] == pytest.approx(FULL, rel=1e-9)
    assert set(held) <= set(result.medium[1:])
    # The registered stages ran under the live grammar. The second unit
    # emits first: it executes Emission and Silence, and the first one, which
    # does not emit, rises by the derived member of Expansion, then Coherence,
    # then the Coupling that admits the pair. At the next instant the roles
    # are the other way round, and so on in turn: the history of glyphs of a
    # unit keeps its last entries, which are the same at both horizons.
    assert _history(graph, 0)[-5:] == ["VAL", "IL", "UM", "AL", "SHA"]
    assert _history(graph, 1)[-5:] == ["AL", "SHA", "VAL", "IL", "UM"]
    assert graph.nodes[("unit", 0)]["derived_from"] == 0
    assert graph.nodes[("unit", 0)]["derivation_operator"] == "VAL"
    assert graph.nodes[("unit", 0)]["derivation_source_order"] == "post_val"
    # The new unit emits with its maker, and with no pair on which one emits
    # and the other does not it executes no Silence.
    assert _history(graph, ("unit", 0)) == ["AL"] * (1 if count == 2 else 3)
    # Each new unit has a sink of its own, as its maker.
    assert graph.has_edge(("unit", 0), ("sink", ("unit", 0)))
    assert graph[("unit", 0)][("sink", ("unit", 0))]["weight"] == 1.0


def test_two_units_that_emit_as_one_make_nothing_in_the_research_law():
    forms, events, births, _rate = _exact(0.0, 2.4)
    assert births == [] and [fired for _c, fired, _m in events] == [(0, 1)] * 2
    graph = _units(forms)
    result = _law(graph, 2.4)
    assert result.births == () and result.units == (0, 1)
    assert [event.targets for event in result.events] == [(0, 1)] * 2
    assert result.medium == ((0, 1),)
    assert "VAL" not in _history(graph, 0) and "UM" not in _history(graph, 1)


def test_the_run_stops_at_the_units_that_it_is_asked():
    forms, _events, births, _rate = _exact(0.5, 1.2)
    graph = _units(forms)
    result = _law(graph, 6.0, most_units=3)
    assert len(result.units) == 3 and len(result.births) == 1
    assert result.end_time == pytest.approx(births[0][0], abs=1e-6)


def test_births_need_the_exchange_and_a_declared_order():
    forms, _events, _births, _rate = _exact(0.5, 0.2)
    options = dict(
        medium=[(0, 1)],
        full=FULL,
        share=1.0,
        floor=model.FLOOR,
        boost=model.BOOST,
        horizon=0.2,
        step=0.02,
        stage=True,
        rhythm=True,
    )
    with pytest.raises(ValueError, match="births need the exchange"):
        run_floor_resonance(_units(forms), births=lambda maker: "new", **options)
    with pytest.raises(TypeError, match="identity of a new unit"):
        run_floor_resonance(_units(forms), births="new", exchange=RISE, **options)
    with pytest.raises(ValueError, match="source_order"):
        run_floor_resonance(
            _units(forms),
            births=lambda maker: "new",
            exchange=RISE,
            source_order="mid_val",
            **options,
        )
    with pytest.raises(TypeError, match="networkx Graph"):
        _law(nx.DiGraph(), 1.0)
    with pytest.raises(ValueError, match="most_units"):
        _law(_units(forms), 1.0, most_units=0)
