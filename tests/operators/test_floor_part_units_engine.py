"""The steps of a part, executed by the research law.

``remesh_floor_domains`` replaces a graph of floor units by the graph of its
domains, and with the exchange of capacity it gives each domain the steps
that it takes at an emission of another one: as many as each of its units
has pairs of the medium with that domain. ``run_floor_resonance`` then runs
the medium of the domains with those steps: a domain that rises executes the
registered Expansion (VAL) at the rise to its steps, with its form part off,
and then the registered Coherence (IL), and the emitter executes the
registered Silence (SHA), all under live grammar. The exact model of units
with a size, a level of their own and counted pairs gives the expected
instants, rates and relations, and runs no engine code.

Research evidence for the floor rule set; the set is not canonical. The
steps of a domain, its level and the refusal of a cut that is not even are
rules of the research law.
"""

import warnings

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_domain_remesh as remeshed
from tests.operators import _floor_emission_model as model
from tests.operators import _floor_part_units as pu
from tnfr.research.floor_domains import remesh_floor_domains
from tnfr.research.floor_resonance import run_floor_resonance

GATE, RISE, SINK = pu.GATE, pu.RISE, pu.SINK
FULL, SHARE = 0.1, 1.0


@pytest.fixture(scope="module")
def two_and_three():
    """Five units, every pair of which can relate, settled in parts of 2 and 3."""
    system, state, found = pu.settle_on(
        nx.complete_graph(5), FULL, SHARE, ("step", 0.3), 0, windows=1, after=1
    )
    assert found["kind"] == "settled" and found["refusals"] == 0
    return system, state, [tuple(part) for part in found["order"]]


def _engine(system, state):
    graph = remeshed.engine_units(system.intrinsic, state, system.between)
    memory = remeshed.memory_of(system.last - system.clock, system.period)
    medium = [(int(left), int(right)) for left, right in system.pairs]
    return graph, memory, medium


def _law(domains, horizon, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return run_floor_resonance(
            domains.graph,
            medium=domains.medium,
            full=domains.full,
            share=SHARE,
            floor=domains.floors,
            boost=model.BOOST,
            horizon=horizon,
            step=0.02,
            stage=True,
            gate=GATE,
            rhythm=True,
            proportion=True,
            memory=domains.memory,
            exchange=RISE,
            **options,
        )


def _exact(reduced, forms, horizon):
    """Instants of the exact model up to ``horizon``, and its rates then."""
    record, clock, state = [], 0.0, np.array(forms, float)
    rate = reduced.intrinsic.copy()
    while True:
        elapsed, fired, state = reduced.event(state)
        if clock + elapsed > horizon:
            return record, rate
        clock += elapsed
        record.append((clock, tuple(fired)))
        rate = reduced.intrinsic.copy()


@pytest.mark.parametrize(
    "horizon, count", [(1.4, 2), pytest.param(3.6, 6, marks=pytest.mark.slow)]
)
def test_a_medium_of_domains_takes_its_steps_in_the_research_law(
    two_and_three, horizon, count
):
    system, state, parts = two_and_three
    assert [len(part) for part in parts] == [2, 3]
    graph, memory, medium = _engine(system, state)
    domains = remesh_floor_domains(
        graph,
        parts,
        medium=medium,
        full=FULL,
        floor=model.FLOOR,
        boost=model.BOOST,
        memory=memory,
        exchange=True,
    )
    # Each unit of the part of two has three pairs with the part of three,
    # and each unit of that one two pairs with it.
    assert domains.steps == {(0, 1): 3.0, (1, 0): 2.0}
    assert domains.medium == ((0, 1),)
    assert domains.full == pytest.approx({(0, 1): 6 * FULL})
    # The exact model of the parts, from the same remesh.
    reduced, forms, without = pu.remesh(system, state, parts, "own", "mean")
    assert without == []
    assert [domains.floors[index] - SINK for index in (0, 1)] == pytest.approx(
        reduced.levels, rel=1e-9
    )
    assert np.all(reduced.levels > pu.LEVEL)
    assert domains.periods == pytest.approx(reduced.own, rel=1e-9)
    record, rate = _exact(reduced, forms, horizon)
    result = _law(domains, horizon, exchange_steps=domains.steps)
    found = remeshed.instants(result)
    # The same domains emit at the same instants, each alone.
    assert len(found) == len(record) == count
    for (when, emitters), (clock, fired) in zip(found, record):
        assert emitters == fired and len(fired) == 1
        assert when == pytest.approx(clock, abs=1e-6)
    # A domain rises three steps or two at an emission of the other, and
    # lowers as many at its own: the rates are those of the exact model.
    assert result.rates == pytest.approx(rate, rel=1e-9)
    moved = [dict(steps) for _instant, steps in result.exchanges]
    for (_clock, fired), steps in zip(record, moved):
        emitter = fired[0]
        other = 1 - emitter
        assert steps[other] == pytest.approx(domains.steps[(other, emitter)])
        assert steps[emitter] == pytest.approx(-domains.steps[(emitter, other)])
    # No relation is written between the two parts.
    assert result.relations == ()
    # The registered stages ran under the live grammar.
    words = [list(domains.graph.nodes[index]["glyph_history"]) for index in (0, 1)]
    assert all("VAL" in spoken and "SHA" in spoken for spoken in words)


def test_a_remesh_refuses_the_steps_of_an_uneven_cut():
    # A ring of six units in two arcs of three: the unit inside an arc has
    # no pair with the other arc, and its two ends have one.
    ring = nx.cycle_graph(6)
    intrinsic, state = np.ones(6), np.full(6, model.FLOOR + 0.3)
    graph = remeshed.engine_units(intrinsic, state, nx.to_numpy_array(ring) * FULL)
    options = dict(
        medium=list(ring.edges), full=FULL, floor=model.FLOOR, boost=model.BOOST
    )
    arcs = [(0, 1, 2), (3, 4, 5)]
    plain = remesh_floor_domains(graph, arcs, **options)
    assert plain.steps is None
    with pytest.raises(ValueError, match="different steps"):
        remesh_floor_domains(graph, arcs, exchange=True, **options)
    # The units taken two apart are an even cut: each has two pairs with
    # the other part.
    apart = [(0, 2, 4), (1, 3, 5)]
    even = remesh_floor_domains(graph, apart, exchange=True, **options)
    assert even.steps == {(0, 1): 2.0, (1, 0): 2.0}
    with pytest.raises(ValueError, match="steps need the exchange"):
        remesh_floor_domains(graph, apart, steps={(0, 1): 1.0}, **options)
    with pytest.raises(TypeError, match="Boolean"):
        remesh_floor_domains(graph, apart, exchange=1, **options)
    with pytest.raises(ValueError, match="in both orders"):
        remesh_floor_domains(
            graph, apart, exchange=True, steps={(0, 1): 1.0}, **options
        )


def test_the_steps_of_a_remesh_of_a_remesh_are_those_of_the_sets():
    # Six units, every pair of which can relate, in three parts of two, and
    # the parts in two sets: the first two parts and the third.
    whole = nx.complete_graph(6)
    intrinsic, state = np.ones(6), np.full(6, model.FLOOR + 0.3)
    graph = remeshed.engine_units(intrinsic, state, nx.to_numpy_array(whole) * FULL)
    options = dict(floor=model.FLOOR, boost=model.BOOST, exchange=True)
    parts = [(0, 1), (2, 3), (4, 5)]
    first = remesh_floor_domains(
        graph, parts, medium=list(whole.edges), full=FULL, **options
    )
    assert set(first.steps.values()) == {2.0} and len(first.steps) == 6
    second = remesh_floor_domains(
        first.graph,
        [(0, 1), (2,)],
        medium=first.medium,
        full=first.full,
        steps=first.steps,
        floor=first.floors,
        boost=model.BOOST,
        exchange=True,
    )
    direct = remesh_floor_domains(
        graph,
        [(0, 1, 2, 3), (4, 5)],
        medium=list(whole.edges),
        full=FULL,
        **options,
    )
    # A set of four units takes two steps at an emission of the set of two,
    # which takes four.
    assert second.steps == direct.steps == {(0, 1): 2.0, (1, 0): 4.0}
    assert second.full == pytest.approx(direct.full)


def test_the_steps_of_a_pair_need_the_exchange_and_both_orders(two_and_three):
    system, state, parts = two_and_three
    graph, memory, medium = _engine(system, state)
    domains = remesh_floor_domains(
        graph,
        parts,
        medium=medium,
        full=FULL,
        floor=model.FLOOR,
        boost=model.BOOST,
        memory=memory,
        exchange=True,
    )
    options = dict(
        medium=domains.medium,
        full=domains.full,
        share=SHARE,
        floor=domains.floors,
        boost=model.BOOST,
        horizon=0.2,
        step=0.02,
        stage=True,
        rhythm=True,
    )
    with pytest.raises(ValueError, match="exchange on the pairs"):
        run_floor_resonance(domains.graph, exchange_steps=domains.steps, **options)
    with pytest.raises(ValueError, match="exchange on the pairs"):
        run_floor_resonance(
            domains.graph,
            exchange=RISE,
            exchange_on="relations",
            exchange_steps=domains.steps,
            **options,
        )
    with pytest.raises(ValueError, match="in both orders"):
        run_floor_resonance(
            domains.graph, exchange=RISE, exchange_steps={(0, 1): 3.0}, **options
        )
    with pytest.raises(TypeError, match="number of steps"):
        run_floor_resonance(
            domains.graph, exchange=RISE, exchange_steps=[(0, 1)], **options
        )
    with pytest.raises(ValueError, match="no unit is made"):
        run_floor_resonance(
            domains.graph,
            exchange=RISE,
            exchange_steps=domains.steps,
            births=lambda maker: "new",
            **options,
        )
