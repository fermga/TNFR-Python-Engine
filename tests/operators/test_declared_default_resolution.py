"""A declared default is the only number an operator parameter falls back to.

A graph without injected defaults therefore reads the same policies as a graph
that carries them. The acceleration thresholds of Dissonance, Mutation and
Self-organization resolve in one order, and every reader of one operator's
threshold resolves the same value on the same graph. These are selected
policies; none of the numbers is derived from the nodal equation.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Mapping
from pathlib import Path

import networkx as nx
import pytest

import tnfr
from tnfr.config import inject_defaults
from tnfr.config.defaults import DEFAULTS
from tnfr.config.defaults_core import CORE_DEFAULTS
from tnfr.constants.aliases import ALIAS_D2EPI
from tnfr.dynamics.bifurcation import compute_bifurcation_score
from tnfr.operators._mutation_stage_kernel import propose_mutation_network_stage
from tnfr.operators._thol_config import resolve_bifurcation_threshold
from tnfr.operators.factor_contracts import _resolve_dissonance_noise_sigma
from tnfr.operators.metrics_basic import dissonance_metrics
from tnfr.operators.metrics_structural import expansion_metrics, mutation_metrics
from tnfr.operators.preconditions import OperatorPreconditionError, validate_dissonance

SHARED = "BIFURCATION_THRESHOLD_TAU"
THRESHOLDS = (
    ("OZ_BIFURCATION_THRESHOLD", "Dissonance"),
    ("ZHIR_BIFURCATION_THRESHOLD", "Mutation"),
    ("THOL_BIFURCATION_THRESHOLD", "Self-organization"),
)


def _signed_literal(node: ast.expr) -> float | None:
    """Value of a numeric literal with an optional sign, otherwise ``None``."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _signed_literal(node.operand)
        if value is None:
            return None
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    return None


def competing_fallbacks(
    source: str, declared: Mapping[str, object]
) -> list[tuple[int, str, float]]:
    """Reads ``mapping.get("KEY", number)`` whose number is not KEY's default."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "get"
            and len(node.args) == 2
        ):
            continue
        key, fallback = node.args
        if not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
            continue
        default = declared.get(key.value)
        if type(default) not in (int, float):
            continue
        value = _signed_literal(fallback)
        if value is not None and value != default:
            found.append((node.lineno, key.value, value))
    return found


def test_the_scan_separates_a_competing_number_from_the_declared_one():
    declared = {"WIDTH": 0.25, "LIMIT": 3, "FLAG": True, "NAME": "x"}
    source = "\n".join(
        (
            'a = graph.get("WIDTH", 0.1)',
            'b = graph.get("WIDTH", 0.25)',
            'c = graph.get("WIDTH", DEFAULTS["WIDTH"])',
            'd = graph.get("LIMIT", -3)',
            'e = graph.get("LIMIT", 3.0)',
            'f = graph.get("FLAG", 0)',
            'g = graph.get("NAME", 2)',
            'h = graph.get("UNDECLARED", 7)',
            'i = graph.get("WIDTH")',
        )
    )
    assert competing_fallbacks(source, declared) == [
        (1, "WIDTH", 0.1),
        (4, "LIMIT", -3.0),
    ]


def test_no_engine_read_falls_back_to_a_number_other_than_its_declared_default():
    root = Path(tnfr.__file__).resolve().parent
    found = [
        f"{path.relative_to(root).as_posix()}:{line} reads {key} with {value!r}, "
        f"declared {DEFAULTS[key]!r}"
        for path in sorted(root.rglob("*.py"))
        for line, key, value in competing_fallbacks(
            path.read_text(encoding="utf-8"), DEFAULTS
        )
    ]
    assert found == []


def test_dissonance_noise_width_without_the_key_is_the_declared_one():
    carried = nx.Graph()
    inject_defaults(carried)
    declared = CORE_DEFAULTS["OZ_SIGMA"]
    assert declared == pytest.approx(1 / (4 * math.pi))
    assert _resolve_dissonance_noise_sigma({}) == declared
    assert _resolve_dissonance_noise_sigma(carried.graph) == declared
    assert _resolve_dissonance_noise_sigma({"OZ_SIGMA": 0.25}) == 0.25


def _expansion_graph(**settings):
    # Stored acceleration 0.27 and neighbour coherence 2/3 lie strictly between
    # the declared thresholds and the numbers 0.3 and 0.5 once read inline.
    graph = nx.path_graph(2)
    graph.graph.update(settings)
    for node in graph:
        graph.nodes[node].update(EPI=1.125, nu_f=1.125, theta=0.0, delta_nfr=0.1)
    graph.nodes[1]["delta_nfr"] = 0.5
    graph.nodes[0][ALIAS_D2EPI[0]] = 0.27
    return graph


@pytest.mark.parametrize("carry_defaults", (False, True))
def test_expansion_policies_do_not_depend_on_injected_defaults(carry_defaults):
    assert CORE_DEFAULTS["VAL_BIFURCATION_THRESHOLD"] < 0.27 < 0.3
    assert 0.5 < 2 / 3 < CORE_DEFAULTS["VAL_MIN_COHERENCE"]
    graph = _expansion_graph()
    if carry_defaults:
        inject_defaults(graph)
    metrics = expansion_metrics(graph, 0, 1.0, 1.0)
    assert (
        metrics["bifurcation_threshold"] == CORE_DEFAULTS["VAL_BIFURCATION_THRESHOLD"]
    )
    assert metrics["bifurcation_risk"] is True
    assert metrics["coherence_local"] == pytest.approx(2 / 3)
    assert metrics["coherence_above_threshold"] is False


def test_expansion_policies_follow_an_explicit_graph_value():
    graph = _expansion_graph(VAL_BIFURCATION_THRESHOLD=0.3, VAL_MIN_COHERENCE=0.5)
    metrics = expansion_metrics(graph, 0, 1.0, 1.0)
    assert metrics["bifurcation_threshold"] == 0.3
    assert metrics["bifurcation_risk"] is False
    assert metrics["coherence_above_threshold"] is True


def test_declaring_the_two_advisory_thresholds_kept_their_value():
    # Mutation and Dissonance read 0.5 inline before the keys were declared.
    assert CORE_DEFAULTS["ZHIR_BIFURCATION_THRESHOLD"] == 0.5
    assert CORE_DEFAULTS["OZ_BIFURCATION_THRESHOLD"] == 0.5


@pytest.mark.parametrize("key,operator", THRESHOLDS)
def test_one_order_resolves_each_acceleration_threshold(key, operator):
    others = {name: 0.9 for name, _operator in THRESHOLDS if name != key}

    def resolve(settings, requested=None):
        return resolve_bifurcation_threshold(
            {**others, **settings}, key, requested, operator=operator
        )

    assert resolve({}) == CORE_DEFAULTS[key]
    assert resolve({key: 0.4}) == 0.4
    assert resolve({SHARED: 0.3, key: 0.4}) == 0.3
    assert resolve({SHARED: None, key: 0.4}) == 0.4
    assert resolve({SHARED: 0.3, key: 0.4}, 0.2) == 0.2
    assert resolve({SHARED: 0.3}, 0.0) == 0.0
    # A source that is not reached is not read.
    assert resolve({SHARED: 0.3, key: math.nan}) == 0.3
    assert resolve({SHARED: math.nan, key: "unused"}, 0.2) == 0.2
    # A reached invalid source never falls through to the next one.
    for settings, requested in (
        ({key: -0.1}, None),
        ({key: None}, None),
        ({SHARED: True, key: 0.4}, None),
        ({SHARED: "0.3", key: 0.4}, None),
        ({key: 0.4}, math.inf),
    ):
        with pytest.raises(OperatorPreconditionError, match="tau") as error:
            resolve(settings, requested)
        assert error.value.operator == operator


READER_CASES = (
    # settings as (shared override, operator key), expected source of the value
    ((), "declared"),
    ((("own", "low"),), "low"),
    ((("shared", "high"),), "high"),
    ((("shared", "high"), ("own", "low")), "high"),
    ((("shared", None), ("own", "low")), "low"),
)


def _reader_settings(case, key, low, high):
    values = {"low": low, "high": high, None: None}
    return {
        (SHARED if source == "shared" else key): values[value] for source, value in case
    }


@pytest.mark.parametrize("case,source", READER_CASES)
def test_mutation_stage_and_metrics_read_one_threshold(case, source):
    key = "ZHIR_BIFURCATION_THRESHOLD"
    # The three legacy samples give the acceleration magnitude 0.05.
    low, high = 0.04, 0.06
    expected = {"declared": CORE_DEFAULTS[key], "low": low, "high": high}[source]
    graph = nx.Graph(ZHIR_THRESHOLD_XI=0.1, **_reader_settings(case, key, low, high))
    graph.add_node(
        0,
        EPI=0.25,
        nu_f=1.0,
        delta_nfr=0.2,
        theta=0.1,
        EPI_kind="wave",
        epi_history=[0.0, 0.1, 0.25],
        glyph_history=["IL", "OZ"],
    )

    proposal = propose_mutation_network_stage(
        graph, 0, {"ZHIR_theta_shift_factor": 0.5}
    )
    metrics = mutation_metrics(graph, 0, theta_before=0.1, epi_before=0.25)

    assert proposal.acceleration_magnitude == pytest.approx(0.05)
    assert proposal.tau == metrics["bifurcation_threshold_tau"] == expected
    crossed = source == "low"
    assert proposal.bifurcation_potential is crossed
    assert metrics["bifurcation_potential"] is crossed


@pytest.mark.parametrize("case,source", READER_CASES)
def test_dissonance_precondition_and_metrics_read_one_threshold(case, source):
    key = "OZ_BIFURCATION_THRESHOLD"
    # The three legacy samples give the acceleration 0.3.
    low, high = 0.2, 0.6
    expected = {"declared": CORE_DEFAULTS[key], "low": low, "high": high}[source]

    def graph():
        built = nx.path_graph(2)
        built.graph.update(_reader_settings(case, key, low, high))
        for node in built:
            built.nodes[node].update(
                EPI=0.5,
                nu_f=1.0,
                delta_nfr=0.3,
                theta=0.0,
                epi_history=[0.0, 0.1, 0.5],
            )
        return built

    checked = graph()
    validate_dissonance(checked, 0)
    assert checked.nodes[0][ALIAS_D2EPI[0]] == pytest.approx(0.3)
    assert checked.nodes[0]["_bifurcation_ready"] is (source == "low")

    metrics = dissonance_metrics(graph(), 0, 0.3, 0.0)
    assert metrics["d2epi"] == pytest.approx(0.3)
    scores = {
        tau: compute_bifurcation_score(
            d2epi=metrics["d2epi"], dnfr=0.3, vf=1.0, epi=0.5, tau=tau
        )
        for tau in (CORE_DEFAULTS[key], low, high)
    }
    assert len(set(scores.values())) == 3
    assert metrics["bifurcation_score"] == scores[expected]


@pytest.mark.parametrize(
    "history,sign",
    (([0.0, 0.1, 0.5], 1.0), ([0.9, 0.8, 0.4], -1.0)),
)
def test_dissonance_readiness_compares_the_acceleration_magnitude(history, sign):
    # Mutation, Self-organization and the cascade diagnostic compare the
    # magnitude; a deceleration of the same size crosses the threshold too.
    graph = nx.path_graph(2)
    graph.graph["OZ_BIFURCATION_THRESHOLD"] = 0.2
    for node in graph:
        graph.nodes[node].update(
            EPI=history[-1],
            nu_f=1.0,
            delta_nfr=0.3,
            theta=0.0,
            epi_history=list(history),
        )

    validate_dissonance(graph, 0)

    assert graph.nodes[0][ALIAS_D2EPI[0]] == pytest.approx(sign * 0.3)
    assert graph.nodes[0]["_bifurcation_ready"] is True
    graph.graph["OZ_BIFURCATION_THRESHOLD"] = 0.4
    validate_dissonance(graph, 0)
    assert graph.nodes[0]["_bifurcation_ready"] is False
