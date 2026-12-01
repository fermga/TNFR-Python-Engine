"""Synthetic policy and OZ/refresh controls, not retained-source acquisition.

The two-node state and optional quadratic samples are manufactured test inputs.
No retained graph, interval midpoint, trajectory, THOL proposal or child birth
is evaluated. Only the declared synthetic graph receives an actual OZ stage.
"""

from copy import deepcopy
from dataclasses import FrozenInstanceError
from fractions import Fraction as Q
from math import cos, inf, nan, nextafter, pi, sin

import networkx as nx
import pytest

from tnfr.alias import get_attr, set_attr
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_EPI, ALIAS_THETA, ALIAS_VF
from tnfr.constants.canonical import DELTA_PHI_MAX
from tnfr.dynamics.propagation import (
    DissonancePropagationPolicy,
    propagate_dissonance,
    resolve_dissonance_propagation_policy,
)
from tnfr.errors import TNFRValueError
from tnfr.operators import network_stage
from tnfr.operators._oz_config import OZStrictPolicy, resolve_oz_strict_policy
from tnfr.operators.definitions import SelfOrganization
from tnfr.operators.preconditions import OperatorPreconditionError
from tnfr.operators.preconditions.dissonance import validate_dissonance_strict
from tnfr.utils._structural_signature import structural_proof_signature
from tnfr.utils.cache import GRAPH_RUNTIME_CACHE_KEYS

_PRESSURE_CACHE_KEYS = frozenset({"_dnfrmax", "_dnfrmax_node"})
_STAGE_KEYS = frozenset(
    {network_stage.STAGE_SCHEDULE_KEY, network_stage.STAGE_CONTRACT_KEY}
)


def _without(mapping, excluded):
    return {key: value for key, value in mapping.items() if key not in excluded}


def _write_alias(data, aliases):
    """Match the shared setter's first-present key without mutating storage."""
    return next((key for key in aliases if key in data), aliases[0])


def _pressure_preservation_signature(graph, *, final_schedule=False, runtime=False):
    """Sign everything except pressure aliases and explicitly permitted maxima."""
    excluded = _PRESSURE_CACHE_KEYS
    if final_schedule:
        excluded |= _STAGE_KEYS
    if not runtime:
        excluded |= GRAPH_RUNTIME_CACHE_KEYS
    state = (
        tuple(graph._node),
        tuple((node, tuple(neighbors)) for node, neighbors in graph._adj.items()),
        tuple(
            (
                node,
                _write_alias(data, ALIAS_DNFR),
                _write_alias(data, ALIAS_DNFR) in data,
                _without(data, {_write_alias(data, ALIAS_DNFR)}),
            )
            for node, data in graph._node.items()
        ),
        tuple(graph.edges(data=True)),
        _without(graph.graph, excluded),
        getattr(graph, "_last_operator_applied", None),
    )
    # The cache owner is signed directly above; traversing it again would
    # reintroduce the excluded pressure maxima.
    return structural_proof_signature(
        state, opaque_references=(graph.graph,) if runtime else ()
    )


def _synthetic_graph(**settings):
    graph = nx.Graph(
        RANDOM_SEED=23,
        _t=12.0,
        GAMMA={"type": "none"},
        GRAMMAR_REJECTION_MODE="raise",
        VALIDATE_OPERATOR_PRECONDITIONS=True,
    )
    graph.graph.update(settings)
    for node, epi, theta, vf in (
        ("parent", 1 / 2, 1 / 8, 2.0),
        ("synthetic_child", 3 / 8, 0.0, 3.0),
    ):
        graph.add_node(
            node,
            **{
                ALIAS_EPI[0]: epi,
                ALIAS_THETA[0]: theta,
                ALIAS_VF[0]: vf,
                ALIAS_DNFR[0]: sin(1 / 8) / pi,
                "glyph_history": [],
                "epi_history": [epi],
            },
        )
    graph.add_edge("parent", "synthetic_child", weight=3 / 4)
    return graph


@pytest.fixture(autouse=True)
def no_retained_source_trajectory_or_thol(monkeypatch):
    from tnfr.dynamics import integrators

    def forbidden(*args, **kwargs):
        pytest.fail("synthetic OZ controls may not acquire a trajectory or child")

    monkeypatch.setattr(integrators, "rk4_coupled_step", forbidden)
    monkeypatch.setattr(SelfOrganization, "_prepare_execution", forbidden)


def test_policy_defaults_and_signed_override_are_pure_and_immutable():
    settings = {}
    policy = resolve_oz_strict_policy(settings)
    propagation = resolve_dissonance_propagation_policy(settings)
    assert policy == OZStrictPolicy(0.2, 0.8, 0.1, 1)
    assert propagation == DissonancePropagationPolicy(DELTA_PHI_MAX, 0.05)
    assert settings == {}
    with pytest.raises(FrozenInstanceError):
        policy.min_epi = 0.0
    with pytest.raises(FrozenInstanceError):
        propagation.min_propagation = 0.0

    settings = {
        "OZ_MIN_EPI": Q(-1, 4),
        "OZ_MAX_DNFR": Q(1, 2),
        "OZ_MIN_VF": 0,
        "OZ_MIN_DEGREE": 0,
        "OZ_PHASE_THRESHOLD": Q(3, 2),
        "OZ_MIN_PROPAGATION": 0,
    }
    before = deepcopy(settings)
    assert resolve_oz_strict_policy(settings) == OZStrictPolicy(-0.25, 0.5, 0.0, 0)
    assert resolve_dissonance_propagation_policy(settings) == (
        DissonancePropagationPolicy(1.5, 0.0)
    )
    assert settings == before


@pytest.mark.parametrize(
    "key", ("OZ_MIN_EPI", "OZ_MAX_DNFR", "OZ_MIN_VF", "OZ_MIN_DEGREE")
)
@pytest.mark.parametrize("value", (None, True, False, "0.1", nan, inf, -inf))
def test_invalid_strict_policies_reject_equally_in_resolver_and_live_gate(key, value):
    graph = _synthetic_graph(**{key: value})
    for read in (
        lambda: resolve_oz_strict_policy(graph.graph),
        lambda: validate_dissonance_strict(graph, "synthetic_child"),
    ):
        with pytest.raises(OperatorPreconditionError, match=key):
            read()
    assert "_oz_precondition_context" not in graph.nodes["synthetic_child"]


@pytest.mark.parametrize(
    "key,value",
    (
        ("OZ_MAX_DNFR", -0.1),
        ("OZ_MIN_VF", -0.1),
        ("OZ_MIN_DEGREE", -1),
        ("OZ_MIN_DEGREE", 1.0),
        ("OZ_MIN_DEGREE", Q(1)),
        ("OZ_MIN_EPI", Q(1, 10**400)),
    ),
)
def test_strict_policy_domains_preserve_nonnegative_integral_and_materialized_rules(
    key, value
):
    graph = _synthetic_graph(**{key: value})
    with pytest.raises(OperatorPreconditionError, match=key):
        resolve_oz_strict_policy(graph.graph)
    with pytest.raises(OperatorPreconditionError, match=key):
        validate_dissonance_strict(graph, "synthetic_child")


@pytest.mark.parametrize("settings", ({}, {"OZ_MIN_EPI": -0.25}))
def test_strict_boundaries_are_inclusive_and_degree_remains_a_warning(settings):
    graph = _synthetic_graph(**settings)
    policy = resolve_oz_strict_policy(graph.graph)
    child = graph.nodes["synthetic_child"]
    set_attr(child, ALIAS_EPI, policy.min_epi)
    set_attr(child, ALIAS_DNFR, -policy.max_dnfr)
    set_attr(child, ALIAS_VF, policy.min_vf)
    validate_dissonance_strict(graph, "synthetic_child")
    assert child["_oz_precondition_context"]["validation_passed"] is True
    for aliases, rejected in (
        (ALIAS_EPI, nextafter(policy.min_epi, -inf)),
        (ALIAS_DNFR, nextafter(-policy.max_dnfr, -inf)),
        (ALIAS_VF, nextafter(policy.min_vf, -inf)),
    ):
        previous = get_attr(child, aliases)
        set_attr(child, aliases, rejected)
        with pytest.raises(TNFRValueError, match="OZ precondition failed"):
            validate_dissonance_strict(graph, "synthetic_child")
        set_attr(child, aliases, previous)

    graph.graph["OZ_MIN_DEGREE"] = 2
    with pytest.warns(UserWarning, match="low connectivity"):
        validate_dissonance_strict(graph, "synthetic_child")


@pytest.mark.parametrize("key", ("OZ_PHASE_THRESHOLD", "OZ_MIN_PROPAGATION"))
@pytest.mark.parametrize("value", (None, True, False, "0.1", nan, inf, -inf, -0.1))
def test_invalid_propagation_policy_rejects_equally_without_neighbor_updates(
    key, value
):
    graph = _synthetic_graph(**{key: value})
    before = deepcopy(dict(graph.nodes))
    with pytest.raises(TNFRValueError):
        resolve_dissonance_propagation_policy(graph.graph)
    with pytest.raises(TNFRValueError):
        propagate_dissonance(graph, "synthetic_child", 0.1)
    assert dict(graph.nodes) == before


def test_zero_phase_policy_rejects_but_empty_neighborhood_keeps_runtime_abstention():
    graph = _synthetic_graph(OZ_PHASE_THRESHOLD=0.0)
    with pytest.raises(TNFRValueError, match="must be positive"):
        resolve_dissonance_propagation_policy(graph.graph)
    with pytest.raises(TNFRValueError, match="must be positive"):
        propagate_dissonance(graph, "synthetic_child", 0.1)
    graph.remove_edge("parent", "synthetic_child")
    assert propagate_dissonance(graph, "synthetic_child", 0.1) == set()


def _primary_state(graph):
    return (
        tuple(
            (
                node,
                *(
                    get_attr(graph.nodes[node], key)
                    for key in (ALIAS_EPI, ALIAS_THETA, ALIAS_VF)
                ),
            )
            for node in graph
        ),
        tuple(
            (left, right, deepcopy(data))
            for left, right, data in graph.edges(data=True)
        ),
        graph.graph["_t"],
    )


def _pressures(graph):
    return {node: get_attr(graph.nodes[node], ALIAS_DNFR) for node in graph}


def _synthetic_storage(graph):
    parent, child = graph.nodes["parent"], graph.nodes["synthetic_child"]
    difference = get_attr(parent, ALIAS_EPI) - get_attr(child, ALIAS_EPI)
    angle = get_attr(parent, ALIAS_THETA) - get_attr(child, ALIAS_THETA)
    return 0.5 * graph.edges["parent", "synthetic_child"][
        "weight"
    ] * difference**2 + (1.0 - cos(angle))
