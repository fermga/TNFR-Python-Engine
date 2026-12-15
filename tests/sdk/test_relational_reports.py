"""Dispatch admission and exact projection of the shared relational exporter.

Reports come from the native tangent owner on two-node supports. No
trajectory, scientific producer or research owner runs.
"""

import json
import subprocess
import sys
from dataclasses import dataclass, fields
from fractions import Fraction as Q

import networkx as nx
import numpy as np
import pytest

from tnfr.dynamics.relational import RelationalExchangeModel
from tnfr.sdk import Network, relational_report_to_dict
from tnfr.sdk.relational_reports import _project


def _report(nodes=("a", "b")):
    graph = nx.Graph()
    graph.add_edge(*nodes)
    for node in graph:
        graph.nodes[node].update(EPI=0.0, theta=0.0, nu_f=1.0)
    return Network(graph).relational_uniform_tangent(RelationalExchangeModel(1.0))


@dataclass(frozen=True)
class _Inner:
    ratio: Q
    labels: tuple


@dataclass(frozen=True)
class _Outer:
    inner: _Inner
    rows: tuple
    flag: bool
    count: int
    name: str
    missing: None
    measure: float


class _Integer(int):
    """A scalar subclass: equality with an int is not exact admission."""


class _Lookalike:
    """Expose an export method without being a supported report."""

    def to_dict(self):
        return {"schema": "tnfr.relational-report.v1", "report": {}}


def test_envelope_names_the_concrete_type_and_is_a_detached_json_value():
    report = _report()
    payload = relational_report_to_dict(report)
    assert set(payload) == {"schema", "report_type", "report"}
    assert payload["schema"] == "tnfr.relational-report.v1"
    assert payload["report_type"] == "RelationalUniformTangent"
    assert set(payload["report"]) == {field.name for field in fields(report)}
    # A JSON round trip changes nothing: no tuple, fraction or object is left.
    assert json.loads(json.dumps(payload, allow_nan=False)) == payload
    payload["report"]["field"]["nodes"][0] = "changed"
    assert report.field.nodes == ("a", "b")
    assert relational_report_to_dict(report)["report"]["field"]["nodes"] == ["a", "b"]


def test_projection_keeps_exact_fractions_order_and_scalar_types():
    value = _Outer(
        inner=_Inner(Q(-3, 6), (("n", 1), "m")),
        rows=((Q(1, 3), 2), ()),
        flag=False,
        count=10**40,
        name="x",
        missing=None,
        measure=0.1,
    )
    projected = _project(value)
    assert projected == {
        "inner": {
            "ratio": {"numerator": -1, "denominator": 2},
            "labels": [["n", 1], "m"],
        },
        "rows": [[{"numerator": 1, "denominator": 3}, 2], []],
        "flag": False,
        "count": 10**40,
        "name": "x",
        "missing": None,
        "measure": 0.1,
    }
    assert projected["flag"] is False and type(projected["count"]) is int
    assert list(projected) == [field.name for field in fields(value)]


@pytest.mark.parametrize("value", (float("nan"), float("inf"), -float("inf")))
def test_projection_rejects_nonfinite_floats(value):
    with pytest.raises(ValueError, match="nonfinite"):
        _project(value)
    with pytest.raises(ValueError, match="nonfinite"):
        _project(_Inner(Q(1), (0.5, (value,))))


@pytest.mark.parametrize(
    "value",
    (
        [1, 2],
        {"a": 1},
        {1},
        frozenset({1}),
        b"x",
        1 + 2j,
        object(),
        _Integer(3),
        np.float64(0.5),
        _Inner,
    ),
    ids=(
        "list",
        "mapping",
        "set",
        "frozenset",
        "bytes",
        "complex",
        "object",
        "int-subclass",
        "numpy-scalar",
        "dataclass-type",
    ),
)
def test_projection_rejects_values_outside_the_exact_json_subset(value):
    with pytest.raises(TypeError, match="unsupported relational report value"):
        _project(value)
    with pytest.raises(TypeError, match="unsupported relational report value"):
        _project(_Inner(Q(1), ("kept", (value,))))


def test_dispatch_rejects_lookalikes_and_admits_real_subclasses():
    report = _report()
    values = {field.name: getattr(report, field.name) for field in fields(report)}

    @dataclass(frozen=True)
    class RelationalUniformTangent:
        field: object

    for impostor in (
        _Lookalike(),
        RelationalUniformTangent(report.field),
        values,
        None,
    ):
        with pytest.raises(TypeError, match="expected a relational"):
            relational_report_to_dict(impostor)

    class Variant(type(report)):
        pass

    payload = relational_report_to_dict(Variant(**values))
    assert payload["report_type"] == "Variant"
    assert payload["report"] == relational_report_to_dict(report)["report"]


@pytest.mark.parametrize(
    "nodes,expected",
    (
        (((0, "a"), (1, "b")), [[0, "a"], [1, "b"]]),
        ((True, 2), [True, 2]),
        ((1.5, "x"), [1.5, "x"]),
    ),
    ids=("tuples", "boolean-and-integer", "float-and-text"),
)
def test_json_scalar_and_tuple_node_labels_keep_their_order(nodes, expected):
    payload = relational_report_to_dict(_report(nodes))
    assert payload["report"]["field"]["nodes"] == expected
    assert json.loads(json.dumps(payload, allow_nan=False)) == payload


@pytest.mark.parametrize(
    "label",
    (object(), frozenset({1}), b"x", 1 + 2j, float("inf"), ("a", object())),
    ids=("object", "frozenset", "bytes", "complex", "infinity", "nested-object"),
)
def test_opaque_node_labels_are_rejected_instead_of_serialized(label):
    with pytest.raises(TypeError, match="node labels"):
        relational_report_to_dict(_report((label, 0)))


_COLD_PROBE = """
import sys

import tnfr.sdk.relational_reports as exporter

owners = (
    "tnfr.physics.relational_capture",
    "tnfr.physics.relational_cycle_memory",
    "tnfr.physics.relational_memory_contact",
    "tnfr.physics.relational_transit",
)
assert not [name for name in owners if name in sys.modules]

import networkx as nx

from tnfr.dynamics.relational import RelationalExchangeModel
from tnfr.sdk import Network

graph = nx.Graph()
graph.add_edge("a", "b")
for node in graph:
    graph.nodes[node].update(EPI=0.0, theta=0.0, nu_f=1.0)
report = Network(graph).relational_uniform_tangent(RelationalExchangeModel(1.0))
payload = exporter.relational_report_to_dict(report)
assert payload["report_type"] == "RelationalUniformTangent"
assert [name for name in owners if name in sys.modules] == list(owners)
assert not [name for name in sys.modules if name.startswith("tnfr.research")]
"""


def test_report_owners_load_on_first_export_and_research_owners_never(
    source_tree_environment,
):
    completed = subprocess.run(
        [sys.executable, "-c", _COLD_PROBE],
        capture_output=True,
        text=True,
        env=source_tree_environment,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
