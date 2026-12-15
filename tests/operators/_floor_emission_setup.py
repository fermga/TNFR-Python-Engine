"""Engine graphs for the floor emission law: units with one held sink each."""

import networkx as nx

from tests.operators._floor_emission_model import BOOST, RAISED, SINK
from tnfr.alias import set_attr
from tnfr.constants import inject_defaults
from tnfr.constants.aliases import ALIAS_EPI, ALIAS_THETA, ALIAS_VF
from tnfr.research.floor_emission import set_capacity_by_total_conductance

FORM_ONLY = {"phase": 0.0, "epi": 1.0, "vf": 0.0, "topo": 0.0}


def build_units(graph, coupling, forms=None, capacity=None, intrinsic=None):
    """Return an engine graph: each unit of ``graph`` joined to its own sink.

    Units keep the node order of ``graph`` and come first. Sinks have zero
    capacity and the form ``SINK``. The default pressure is configured with
    its form term alone and Emission with the model's boost. A number in
    ``intrinsic`` sets every unit capacity to that rate times the total
    conductance of the unit, sink included.
    """
    units = tuple(graph)
    engine = nx.Graph()
    engine.add_nodes_from(units)
    engine.add_nodes_from(("sink", unit) for unit in units)
    for left, right in graph.edges:
        engine.add_edge(left, right, weight=coupling)
    for unit in units:
        engine.add_edge(unit, ("sink", unit), weight=1.0)
    inject_defaults(engine)
    engine.graph.update(
        DNFR_WEIGHTS=dict(FORM_ONLY),
        GLYPH_FACTORS={"AL_boost": BOOST},
        GRAMMAR_REJECTION_MODE="raise",
        RANDOM_SEED=3,
    )
    for place, unit in enumerate(units):
        set_attr(
            engine.nodes[unit], ALIAS_EPI, RAISED if forms is None else forms[place]
        )
        set_attr(
            engine.nodes[unit], ALIAS_VF, 1.0 if capacity is None else capacity[place]
        )
        set_attr(engine.nodes[unit], ALIAS_THETA, 0.0)
        sink = engine.nodes[("sink", unit)]
        set_attr(sink, ALIAS_EPI, SINK)
        set_attr(sink, ALIAS_VF, 0.0)
        set_attr(sink, ALIAS_THETA, 0.0)
    if intrinsic is not None:
        set_capacity_by_total_conductance(engine, dict.fromkeys(units, intrinsic))
    return engine
