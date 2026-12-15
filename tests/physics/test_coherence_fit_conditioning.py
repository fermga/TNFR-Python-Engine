"""Separate represented distance-bin variation from numerical rank loss."""

import json
import math
from dataclasses import asdict

import networkx as nx
import pytest

from tnfr.physics import canonical


@pytest.mark.parametrize("vectorized", (False, True))
@pytest.mark.parametrize(
    ("products", "slope_in_steps"),
    [
        ((1 / 8, 1 / 4, 1 / 2, 1), math.log(2)),
        ((1, 1 / 2, 1 / 4, 1 / 8), -math.log(2)),
        ((1 / 2, 1 / 4, 1 / 4, 1 / 2), 0.0),
    ],
)
def test_adjacent_binary64_distances_resolve_decay_growth_and_zero_slope(
    products, slope_in_steps, vectorized, monkeypatch
):
    monkeypatch.setattr(canonical, "_VECTORIZATION_AVAILABLE", vectorized)
    graph = nx.DiGraph()
    graph.add_node(0, delta_nfr=0)
    spacing = math.ulp(1.0)
    for k, q in enumerate(products):
        for _ in range(3):
            leaf = len(graph)
            graph.add_node(leaf, delta_nfr=1 / q - 1)
            graph.add_edge(0, leaf, weight=1.0, length=1 + k * spacing)

    profile = canonical.observe_coherence_profile(graph)
    fit = profile.fit
    estimate = canonical.estimate_coherence_length_with_provenance(graph)
    assert tuple(row.product_mean for row in profile.bins) == products
    assert fit.distance_offset == 1.0
    assert fit.distance_scale == 1 + 3 * spacing
    assert fit.design_rank == 2
    assert fit.slope == pytest.approx(slope_in_steps / spacing, rel=5e-15, abs=0)
    if slope_in_steps < 0:
        assert fit.available and estimate.fit_available
        assert estimate.method == "autocorrelation_fit"
        assert estimate.value == fit.value
        assert fit.value == pytest.approx(spacing / math.log(2), rel=5e-15, abs=0)
    else:
        assert fit.status == "nonnegative_or_nonfinite_slope"
        assert fit.value is None and not estimate.fit_available
        assert estimate.method == "unavailable" and math.isnan(estimate.value)
    json.dumps(asdict(fit), allow_nan=False)
