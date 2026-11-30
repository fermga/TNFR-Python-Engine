"""Read the declared B-C neighborhood and supplied population summaries."""

from dataclasses import asdict

from tests.operators.test_emission_triple_mutation import B, C
from tnfr.alias import _node_scalar_epi, get_attr
from tnfr.constants.aliases import (
    ALIAS_DNFR,
    ALIAS_EPI_KIND,
    ALIAS_SI,
    ALIAS_THETA,
    ALIAS_VF,
)
from tnfr.dynamics.selectors import (
    _selector_divisors,
    _selector_metric_inputs,
    _selector_normalized_metrics,
)
from tnfr.metrics.sense_index import compute_Si, get_Si_weights
from tnfr.operators.grammar_debt import read_grammar_state
from tnfr.selector import _selector_norms, _selector_thresholds


def observe_local_information(detached_graph):
    """Observe B's cut on a private graph, independently of live preselection."""
    graph = detached_graph
    assert tuple(graph[B]) == (C,)
    history = graph.graph["history"]
    members = {}
    for node in (B, C):
        data = graph.nodes[node]
        members[node] = dict(
            epi=_node_scalar_epi(graph, node),
            epi_kind=get_attr(data, ALIAS_EPI_KIND, strict=True, conv=str),
            phase=get_attr(data, ALIAS_THETA, strict=True),
            capacity=get_attr(data, ALIAS_VF, strict=True),
            pressure=get_attr(data, ALIAS_DNFR, strict=True),
            stored_si=get_attr(data, ALIAS_SI, strict=True),
            grammar=asdict(read_grammar_state(data)),
            inbox=tuple(data.get("_oz_propagation", ())),
            waits={name: history[name][node] for name in ("since_AL", "since_EN")},
        )

    # Preserve the inputs found on the cut before obtaining a fresh reading.
    # Only the actual decision trace establishes what B's batch selector used.
    stored_inputs = _selector_metric_inputs(graph.nodes[B])
    stored_norms = graph.graph.get("_sel_norms")
    compute_Si(graph, inplace=True, n_jobs=1)
    norms = _selector_norms(graph)
    return dict(
        clock=graph.graph["_t"],
        members=members,
        incident_edges=((B, C, graph[B][C]["weight"]),),
        fresh_si={
            node: get_attr(graph.nodes[node], ALIAS_SI, strict=True) for node in (B, C)
        },
        si_weights=get_Si_weights(graph),
        si_maxima=(graph.graph["_vfmax"], graph.graph["_dnfrmax"]),
        selector=dict(
            stored_inputs=stored_inputs,
            stored_norms=stored_norms,
            fresh_inputs=_selector_metric_inputs(graph.nodes[B]),
            fresh_norms=norms,
            fresh_divisors=_selector_divisors(norms),
            fresh_normalized_metrics=_selector_normalized_metrics(
                graph.nodes[B], norms
            ),
            thresholds=dict(_selector_thresholds(graph)),
            lag_limits=(graph.graph["AL_MAX_LAG"], graph.graph["EN_MAX_LAG"]),
        ),
    )
