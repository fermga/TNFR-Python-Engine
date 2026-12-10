"""The diagnostic callback consumes affinity history in its declared format."""

import math
from sys import float_info

import networkx as nx
import numpy as np
import pytest

from tnfr.constants import inject_defaults
from tnfr.glyph_history import ensure_history
from tnfr.metrics import diagnosis


def _callback_result(weights, phases, *, pure_python, monkeypatch):
    graph = nx.path_graph(len(phases))
    inject_defaults(graph)
    nx.set_node_attributes(graph, dict(enumerate(phases)), "theta")
    if pure_python:
        monkeypatch.setattr(diagnosis, "np", None)
    history = ensure_history(graph)
    if weights is None:
        graph.graph["COHERENCE"]["enabled"] = False
    else:
        history["W_sparse"] = [weights]
    diagnosis.register_diagnosis_callbacks(graph)
    callback = graph.graph["callbacks"]["after_step"]["diagnosis_step"].func
    callback(graph, {})
    return [history["nodal_diag"][-1][node]["R_local"] for node in graph]


@pytest.mark.parametrize("pure_python", [False, True])
@pytest.mark.parametrize(
    ("weights", "expected"),
    [
        ([(0, 1, 1.0), (0, 2, 1.0), (1, 2, 1.0)], [0, 1, 0]),
        ([(0, 1, 2.0), (0, 1, 1.0), (0, 2, 1.0)], [0.5, 0, 0]),
        ([], [0, 0, 0]),
        (None, [1, 0, 1]),
    ],
)
def test_directed_sparse_weights_duplicates_and_missing_affinity(
    weights, expected, pure_python, monkeypatch
):
    result = _callback_result(
        weights, [0, 0, math.pi], pure_python=pure_python, monkeypatch=monkeypatch
    )
    assert result == pytest.approx(expected, abs=1e-15)


@pytest.mark.parametrize("pure_python", [False, True])
@pytest.mark.parametrize("weight", [float_info.max, math.ulp(0.0)])
@pytest.mark.parametrize("format_", ["sparse", "dense", "array"])
def test_common_extreme_weights_preserve_the_angle(
    weight, format_, pure_python, monkeypatch
):
    dense = [[0.0, weight, weight], [0.0] * 3, [0.0] * 3]
    weights = {
        "dense": dense,
        "array": np.array(dense),
        "sparse": [(0, 1, weight), (0, 2, weight)],
    }[format_]
    result = _callback_result(
        weights,
        [0, math.pi / 6, -math.pi / 6],
        pure_python=pure_python,
        monkeypatch=monkeypatch,
    )
    assert result == pytest.approx([math.sqrt(3) / 2, 0, 0])


@pytest.mark.parametrize("pure_python", [False, True])
@pytest.mark.parametrize(
    ("weights", "message"),
    [
        ([(0, 1, 1.0), (2, 2, -1.0)], "finite and nonnegative"),
        ([(0, 1, 1.0), (2, 3, 1.0)], "index is out of range"),
        ([[math.nan, 1.0, 0.0], [0.0] * 3, [0.0] * 3], "finite and nonnegative"),
    ],
)
def test_callback_rejects_invalid_affinity_even_on_the_diagonal(
    weights, message, pure_python, monkeypatch
):
    with pytest.raises(ValueError, match=message):
        _callback_result(
            weights, [0, 0, math.pi], pure_python=pure_python, monkeypatch=monkeypatch
        )


def test_ordinary_dense_three_by_three_uses_vectorized_reduction(monkeypatch):
    calls = []
    reduce = diagnosis._weighted_phase_sync_vectorized

    def counted(matrix, cos_vals, sin_vals):
        calls.append(matrix.shape)
        return reduce(matrix, cos_vals, sin_vals)

    monkeypatch.setattr(diagnosis, "_weighted_phase_sync_vectorized", counted)
    weights = [[5.0, 2.0, 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    result = _callback_result(
        weights, [0, 0, math.pi], pure_python=False, monkeypatch=monkeypatch
    )
    assert calls == [(3, 3)]
    assert result == pytest.approx([1 / 3, 1, 0])
    assert weights[0][0] == 5.0
