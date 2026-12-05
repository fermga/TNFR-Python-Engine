"""The Sense Index that the functional-link score of Coupling compares.

The score of a candidate link holds a term ``1 - |Si_source - Si_target|``.
A stored index is a retained observation and is used as stored.  An endpoint
that stores none used to enter the score as zero, so two unmeasured endpoints
compared as equal.  By default the kernel now rebuilds the missing index from
the same stage state, through the shared Si owner and without writing; the
earlier convention is the declared policy ``UM_ABSENT_SI_POLICY="zero"``.
"""

from __future__ import annotations

import math
from copy import deepcopy

import networkx as nx
import pytest

from tnfr.config.defaults_core import CORE_DEFAULTS
from tnfr.errors import TNFRValueError
from tnfr.metrics.sense_index import compute_Si, observe_sense_index
from tnfr.operators._coupling_stage_kernel import propose_coupling_stage
from tnfr.operators.factor_contracts import GlyphFactorValidationError

FACTORS = {"UM_theta_push": 0.25, "UM_vf_sync": 0.5, "UM_dnfr_reduction": 0.5}
# Default Si weights: relative capacity, phase alignment, pressure complement.
ALPHA = math.pi / (math.pi + 1)
BETA = math.pi / (math.pi + 1) ** 2
GAMMA = 1 / (math.pi + 1) ** 2


def _pair(**settings) -> nx.Graph:
    graph = nx.Graph(UM_FUNCTIONAL_LINKS=True, **settings)
    graph.add_node(0, EPI=0.6, nu_f=1.0, theta=0.0, delta_nfr=0.2)
    graph.add_node(1, EPI=0.6, nu_f=2.0, theta=0.4, delta_nfr=-0.3)
    return graph


def _state(graph):
    return deepcopy((dict(graph.nodes(data=True)), tuple(graph.edges), graph.graph))


def _weight(graph) -> float:
    stage = propose_coupling_stage(graph, (0,), FACTORS, potential_partner=1)
    assert len(stage.edges) == 1
    return stage.edges[0].weight


def _score(index_gap: float) -> float:
    # The push leaves a phase gap of 0.3 and the two forms are equal.
    return 0.5 * (1 - 0.3 / math.pi) + 0.25 + 0.25 * (1 - index_gap)


# Isolated nodes have no phase dispersion. Capacity ratios 1/2 and 1,
# pressure ratios 2/3 and 1.
HAND_INDEX = (ALPHA / 2 + BETA + GAMMA / 3, ALPHA + BETA)


def test_the_rebuild_is_the_declared_default() -> None:
    assert CORE_DEFAULTS["UM_ABSENT_SI_POLICY"] == "observe"


def test_the_detached_reader_equals_the_owner_and_writes_nothing() -> None:
    graph = nx.path_graph(5)
    graph.add_edges_from([(0, 4), (1, 3)])
    for index, node in enumerate(graph):
        graph.nodes[node].update(
            nu_f=0.3 + 0.2 * index, delta_nfr=0.05 * (index - 2), theta=0.3 * index
        )
    before = _state(graph)

    observed = observe_sense_index(graph, [3, 0, 3])

    assert _state(graph) == before
    assert list(observed) == [3, 0]
    owner = compute_Si(deepcopy(graph), inplace=False)
    assert observed == pytest.approx({3: owner[3], 0: owner[0]}, abs=1e-15)
    assert observe_sense_index(graph, []) == {}


def test_the_reader_reproduces_a_hand_computed_index() -> None:
    assert observe_sense_index(_pair(), [0, 1]) == pytest.approx(
        dict(enumerate(HAND_INDEX)), abs=1e-15
    )


def test_an_absent_index_is_rebuilt_from_the_stage_state() -> None:
    graph = _pair()
    before = _state(graph)

    weight = _weight(graph)

    assert weight == pytest.approx(_score(HAND_INDEX[1] - HAND_INDEX[0]), abs=1e-15)
    # The proposal stays pure: no index and no cache is written.
    assert _state(graph) == before


def test_the_rebuild_equals_measuring_the_index_first() -> None:
    measured = _pair()
    compute_Si(measured, inplace=True)

    assert _weight(_pair()) == pytest.approx(_weight(measured), abs=1e-15)


def test_a_stored_index_is_used_as_stored_under_either_policy() -> None:
    for policy in ("observe", "zero"):
        graph = _pair(UM_ABSENT_SI_POLICY=policy)
        graph.nodes[0]["Si"] = 0.9
        graph.nodes[1]["Si"] = 0.4

        assert _weight(graph) == pytest.approx(_score(0.5), abs=1e-15)


def test_only_the_missing_endpoint_is_rebuilt() -> None:
    graph = _pair()
    graph.nodes[0]["Si"] = 0.9

    assert _weight(graph) == pytest.approx(_score(abs(0.9 - HAND_INDEX[1])), abs=1e-15)

    # Under the earlier convention the unmeasured partner counts as index
    # zero: the score falls below the default threshold and the pair is refused.
    earlier = _pair(UM_ABSENT_SI_POLICY="zero")
    earlier.nodes[0]["Si"] = 0.9
    assert _score(0.9) < CORE_DEFAULTS["UM_COMPAT_THRESHOLD"]
    with pytest.raises(TNFRValueError, match="final link admission"):
        _weight(earlier)


def test_the_earlier_convention_is_a_declared_policy() -> None:
    # Two unmeasured endpoints compare as equal, whatever their state.
    assert _weight(_pair(UM_ABSENT_SI_POLICY="zero")) == pytest.approx(
        _score(0.0), abs=1e-15
    )
    assert _score(0.0) - _score(HAND_INDEX[1] - HAND_INDEX[0]) > 0.08


@pytest.mark.parametrize("policy", ["Observe", "none", "", 0, None, True])
def test_an_unknown_policy_is_refused_before_any_proposal(policy) -> None:
    graph = _pair(UM_ABSENT_SI_POLICY=policy)
    before = _state(graph)

    with pytest.raises(GlyphFactorValidationError, match="UM_ABSENT_SI_POLICY"):
        _weight(graph)
    assert _state(graph) == before


def test_the_rebuild_reads_the_population_maxima_and_a_stored_index_does_not() -> None:
    # The index is relative to the largest capacity and pressure of the graph,
    # so an unrelated node belongs to the read set of the rebuild.
    graph = _pair()
    graph.add_node(2, EPI=0.1, nu_f=8.0, theta=1.0, delta_nfr=0.0)
    relative = (ALPHA / 8 + BETA + GAMMA / 3, ALPHA / 4 + BETA)
    assert _weight(graph) == pytest.approx(_score(relative[1] - relative[0]), abs=1e-15)

    graph.nodes[2]["nu_f"] = -1.0
    with pytest.raises(ValueError, match="capacity"):
        _weight(graph)

    # A retained observation needs no other node.
    graph.nodes[0]["Si"] = graph.nodes[1]["Si"] = 0.5
    assert _weight(graph) == pytest.approx(_score(0.0), abs=1e-15)
