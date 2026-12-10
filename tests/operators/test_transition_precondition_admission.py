"""Direct NAV admission shares the public/staged policy and rejects invalid evidence."""

import warnings
from copy import deepcopy
from fractions import Fraction as Q

import networkx as nx
import pytest

from tnfr.operators.definitions import Transition
from tnfr.operators.metrics import transition_metrics
from tnfr.operators.network_stage import execute_pointwise_stage
from tnfr.operators.preconditions import OperatorPreconditionError, validate_transition


def _graph():
    graph = nx.Graph()
    graph.add_node(0, EPI=0.5, nu_f=1.0, delta_nfr=0.0, theta=0.0, glyph_history=["AL"])
    graph.graph["VALIDATE_OPERATOR_PRECONDITIONS"] = True
    graph.graph["GRAMMAR_REJECTION_MODE"] = "raise"
    return graph


def _apply(graph, route):
    if route == "validator":
        validate_transition(graph, 0)
    elif route == "public":
        Transition()(graph, 0)
    else:
        execute_pointwise_stage(graph, Transition(), (0,))


@pytest.mark.parametrize("route", ("validator", "public", "stage"))
@pytest.mark.parametrize(
    "key", ("NAV_MIN_VF", "NAV_MAX_DNFR", "NAV_MIN_EPI_FROM_LATENCY")
)
@pytest.mark.parametrize("value", (float("nan"), float("inf"), True, -1, Q(1, 10**400)))
def test_invalid_policy_rejected_without_state_or_warning(route, key, value):
    graph = _graph()
    graph.graph[key] = value
    before = deepcopy(graph)
    with warnings.catch_warnings(record=True) as captured:
        with pytest.raises(OperatorPreconditionError, match=key):
            _apply(graph, route)
    assert not captured
    assert nx.utils.graphs_equal(graph, before)


@pytest.mark.parametrize("route", ("validator", "public", "stage"))
@pytest.mark.parametrize("value", (1, "false", None))
def test_invalid_optional_sequence_flag_has_same_boundary(route, value):
    graph = _graph()
    graph.graph["NAV_STRICT_SEQUENCE_CHECK"] = value
    before = deepcopy(graph)
    with pytest.raises(OperatorPreconditionError, match="NAV_STRICT_SEQUENCE_CHECK"):
        _apply(graph, route)
    assert nx.utils.graphs_equal(graph, before)


@pytest.mark.parametrize("key", ("nu_f", "delta_nfr", "EPI"))
@pytest.mark.parametrize("value", (float("nan"), float("inf"), True, Q(1, 10**400)))
def test_direct_reader_rejects_invalid_consumed_state(key, value):
    graph = _graph()
    graph.nodes[0][key] = value
    before = deepcopy(graph)
    error = ValueError if key == "EPI" else OperatorPreconditionError
    with pytest.raises(error):
        validate_transition(graph, 0)
    assert nx.utils.graphs_equal(graph, before)


def test_direct_reader_does_not_fall_through_invalid_authoritative_alias():
    graph = _graph()
    graph.nodes[0].update(EPI=float("nan"), epi=0.5)
    with pytest.raises(ValueError):
        validate_transition(graph, 0)


def test_inclusive_policy_boundaries_and_signed_pressure_remain_valid():
    for pressure in (-1.0, 1.0):
        graph = _graph()
        graph.nodes[0].update(nu_f=0.01, delta_nfr=pressure)
        before = deepcopy(graph)
        validate_transition(graph, 0)
        assert nx.utils.graphs_equal(graph, before)
    graph.nodes[0]["delta_nfr"] = 1.01
    with pytest.raises(OperatorPreconditionError, match="too high"):
        validate_transition(graph, 0)


def test_predecessor_policy_is_advisory_and_consumes_only_enabled_history():
    graph = _graph()
    graph.nodes[0]["glyph_history"] = ["OZ"]
    with warnings.catch_warnings(record=True) as captured:
        validate_transition(graph, 0)
    assert not captured
    graph.graph["NAV_STRICT_SEQUENCE_CHECK"] = True
    before = deepcopy(graph)
    with pytest.warns(UserWarning, match="NAV applied after"):
        validate_transition(graph, 0)
    assert nx.utils.graphs_equal(graph, before)
    graph.nodes[0]["glyph_history"] = None
    with pytest.raises(OperatorPreconditionError, match="glyph_history"):
        validate_transition(graph, 0)


def test_latency_flag_is_not_coerced_by_truthiness():
    graph = _graph()
    graph.nodes[0]["latent"] = "false"
    with pytest.raises(OperatorPreconditionError, match="latent"):
        validate_transition(graph, 0)


@pytest.mark.parametrize(
    "route", ("public", "stage", "detect", "transform", "latency", "metrics")
)
@pytest.mark.parametrize(
    "value",
    (
        True,
        "0.75",
        Q(1, 10**400),
        {"continuous": [0.5, 0.75], "discrete": [], "grid": [0, 1]},
    ),
)
def test_nav_cannot_scalarize_invalid_form_before_compatibility_actions(route, value):
    graph = _graph()
    graph.nodes[0].update(EPI=value, epi=0.75, latent=True, preserved_epi=0.75)
    before = deepcopy(graph)
    operator = Transition()
    with pytest.raises(ValueError, match="EPI"):
        if route in ("public", "stage"):
            _apply(graph, route)
        elif route == "detect":
            operator._detect_regime(graph, 0)
        elif route == "transform":
            operator._apply_structural_transition(graph, 0, "latent")
        elif route == "latency":
            operator._handle_latency_transition(graph, 0)
        else:
            transition_metrics(graph, 0, 0.0, 1.0, 0.0)
    assert nx.utils.graphs_equal(graph, before)


def test_nav_metrics_classify_zero_baseline_and_preserve_signed_ratios():
    graph = _graph()
    graph.nodes[0].update(EPI=0.75, delta_nfr=-2e-12)
    observed = transition_metrics(graph, 0, -1e-12, 1.0, 0.0, 0.0)
    assert observed["regime_origin"] == "active"
    assert (
        observed["regime_destination"]
        == Transition()._detect_regime(graph, 0)
        == "resonant"
    )
    assert observed["epi_preservation"] is None
    assert observed["dnfr_damping_ratio"] == 2.0
    graph.nodes[0]["EPI"] = -0.75
    observed = transition_metrics(graph, 0, 0.0, 0.0, 0.0, -0.5)
    assert observed["epi_preservation"] == 1.5
    assert observed["vf_scaling_factor"] is None
    assert observed["dnfr_damping_ratio"] is None


def test_nav_preserves_uniform_signed_form_and_unrepresentable_ratio_is_unavailable():
    graph = _graph()
    graph.nodes[0]["EPI"] = {
        "continuous": [-0.75, -0.75],
        "discrete": [-0.75],
        "grid": [0, 1],
    }
    assert Transition()._detect_regime(graph, 0) == "active"
    observed = transition_metrics(graph, 0, 0.0, 1.0, 0.0, -0.75)
    assert observed["epi_preservation"] == 1.0
    observed = transition_metrics(graph, 0, 0.0, 1.0, 0.0, 5e-324)
    assert observed["epi_preservation"] is None


@pytest.mark.parametrize("route", ("public", "stage"))
def test_nav_observation_uses_only_latency_closed_by_this_event(route):
    graph = _graph()
    graph.graph["COLLECT_OPERATOR_METRICS"] = True
    graph.nodes[0].update(latent=True, silence_duration=7.0, preserved_epi=0.5)
    _apply(graph, route)
    assert graph.nodes[0]["silence_duration"] == 7.0
    assert graph.graph["operator_metrics"][-1]["latency_duration"] is None

    graph.nodes[0].update(latent=True, latency_start_time="2020-01-01T00:00:00+00:00")
    _apply(graph, route)
    seconds = graph.nodes[0]["silence_duration"]
    assert seconds > 7.0
    assert graph.graph["operator_metrics"][-1]["latency_duration"] == seconds

    _apply(graph, route)
    assert graph.nodes[0]["silence_duration"] == seconds
    assert graph.graph["operator_metrics"][-1]["latency_duration"] is None


def _native_graph():
    from tnfr.config import inject_defaults

    graph = nx.empty_graph(1)
    inject_defaults(graph)
    graph.graph.update(
        GRAMMAR_CANON={"enabled": True},
        GRAMMAR_REJECTION_MODE="raise",
        VALIDATE_OPERATOR_PRECONDITIONS=True,
        NAV_RANDOM=False,
        RANDOM_SEED=17,
        SELECTOR_THRESHOLDS={"si_hi": 0.8, "si_lo": 0.2, "dnfr_hi": 0.5},
        GLYPH_SELECTOR_MARGIN=0.0,
        AL_MAX_LAG=100,
        EN_MAX_LAG=100,
    )
    graph.nodes[0].update(
        EPI=0.5, nu_f=1.0, delta_nfr=0.25, theta=0.0, Si=0.5, glyph_history=["AL", "IL"]
    )
    return graph


@pytest.mark.parametrize("route", ["glyph", "native", "public", "stage"])
@pytest.mark.parametrize(
    "key,value",
    [
        ("nu_f", True),
        ("nu_f", -1),
        ("nu_f", "1"),
        ("nu_f", float("inf")),
        ("nu_f", Q(1, 10**400)),
        ("delta_nfr", True),
        ("delta_nfr", "0.25"),
        ("delta_nfr", Q(1, 10**400)),
    ],
)
def test_requested_transition_rejects_invalid_raw_coordinate(route, key, value):
    from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_VF
    from tnfr.dynamics.selectors import apply_native_operator_batch
    from tnfr.operators import apply_glyph

    graph = _native_graph()
    data = graph.nodes[0]
    aliases = ALIAS_DNFR if key == "delta_nfr" else ALIAS_VF
    data[aliases[1]] = 1.0
    data[key] = value
    word = list(data["glyph_history"])
    observations = []
    before = deepcopy(data)
    metadata_keys = tuple(graph.graph)
    with pytest.raises((OperatorPreconditionError, ValueError, TypeError)):
        if route == "native":
            apply_native_operator_batch(
                graph, graph.graph.get("history", {}), decision_trace=observations
            )
        elif route == "glyph":
            apply_glyph(graph, 0, "NAV")
        else:
            _apply(graph, route)
    assert data["glyph_history"] == word and data["delta_nfr"] == before["delta_nfr"]
    assert data.get("_rng_jitter_progress") == before.get("_rng_jitter_progress")
    if route == "native":
        assert observations and observations[0].applied_glyph is None
    else:
        assert data == before
        if route == "glyph":
            assert tuple(graph.graph) == metadata_keys


@pytest.mark.parametrize("capacity", [0.0, 1.0])
@pytest.mark.parametrize("random_mode", [False, True])
def test_native_and_direct_transition_share_signed_seeded_arithmetic(
    capacity, random_mode
):
    from tnfr.dynamics.selectors import apply_native_operator_batch
    from tnfr.operators import apply_glyph

    native = _native_graph()
    native.nodes[0].update(nu_f=capacity, delta_nfr=-0.25)
    native.graph["NAV_RANDOM"] = random_mode
    direct = deepcopy(native)
    trace = []
    apply_native_operator_batch(
        native, native.graph.get("history", {}), decision_trace=trace
    )
    apply_glyph(direct, 0, "NAV")
    assert trace[0].applied_glyph == "NAV"
    assert native.nodes[0]["delta_nfr"] == direct.nodes[0]["delta_nfr"]


def test_unwrapped_node_protocol_rejects_before_random_draw(monkeypatch):
    from types import SimpleNamespace

    from tnfr import operators
    from tnfr.errors import TNFRValueError

    node = SimpleNamespace(graph={"NAV_RANDOM": True}, dnfr=-0.25, vf=True)

    def unexpected(*args):
        pytest.fail("NAV attempted a random draw with invalid capacity")

    monkeypatch.setattr(operators, "random_jitter", unexpected)
    with pytest.raises(TNFRValueError, match="nu_f state"):
        operators._op_NAV(node, {"NAV_eta": 0.5, "NAV_jitter": 0.2})
    assert node.dnfr == -0.25
