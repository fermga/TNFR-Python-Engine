"""EPI memory samples values, and seeded topology replays in graph order."""

import json
import math
import os
import subprocess
import sys
from itertools import combinations

import networkx as nx
import pytest

from tnfr.dynamics.remesh_history import append_remesh_epi_history_snapshot as sample
from tnfr.errors import TNFRValueError
from tnfr.mathematics import BEPIElement
from tnfr.operators.remesh import apply_network_remesh, apply_topological_remesh


@pytest.mark.parametrize("mapping", [False, True])
def test_sample_commits_detached_signed_coordinates_before_delayed_jump(mapping):
    element = BEPIElement([0.25, 0.25], [0.25, 0.25], [0.0, 1.0])
    raw = (
        {
            "continuous": element.f_continuous,
            "discrete": element.a_discrete,
            "grid": element.x_grid,
        }
        if mapping
        else element
    )
    graph = nx.Graph(
        REMESH_TAU_LOCAL=1,
        REMESH_TAU_GLOBAL=1,
        REMESH_ALPHA=1.0,
        REMESH_ALPHA_HARD=True,
        EPI_MIN=-1.0,
        EPI_MAX=1.0,
    )
    graph.add_node("node", EPI=raw)
    first = sample(graph)
    graph.nodes["node"]["EPI"] = 0.75
    sample(graph)
    element.a_discrete[:] = -0.5
    element.f_continuous[:] = -0.5
    assert first.snapshot_items == (("node", 0.25),)
    with pytest.raises(TypeError):
        first.snapshot_items[0][1] = 0.5
    assert graph.graph["_epi_hist"][0]["node"] == 0.25
    apply_network_remesh(graph)
    assert graph.nodes["node"]["EPI"] == 0.25


@pytest.mark.parametrize(
    "source",
    [
        -0.0,
        BEPIElement([-0.0, -0.0], [-0.0, -0.0], [0.0, 1.0]),
        {"continuous": [-0.0, -0.0], "discrete": [-0.0, -0.0], "grid": [0.0, 1.0]},
    ],
)
def test_stored_sign_of_zero(source):
    graph = nx.Graph()
    if isinstance(source, BEPIElement):
        # BEPI construction has its own zero canonicalization. Capture the
        # actual signed coordinates present in these caller-owned buffers.
        source.f_continuous.real[:] = -0.0
        source.a_discrete.real[:] = -0.0
    graph.add_node(0, EPI=source)
    receipt = sample(graph)
    assert math.copysign(1.0, receipt.snapshot_items[0][1]) == -1.0
    assert math.copysign(1.0, graph.graph["_epi_hist"][-1][0]) == -1.0


def test_sample_validates_full_row_before_eviction_and_tracks_new_support():
    graph = nx.Graph(REMESH_TAU_LOCAL=1, REMESH_TAU_GLOBAL=1)
    key = object()
    graph.add_node(key, EPI=-0.0)
    receipt = sample(graph)
    assert receipt.snapshot_items[0][0] is key
    assert math.copysign(1.0, receipt.snapshot_items[0][1]) == -1.0
    history = graph.graph["_epi_hist"]
    row = history[-1]
    graph.add_node("later", EPI=BEPIElement([0.25, 0.5], [0.25, 0.25], [0.0, 1.0]))
    with pytest.raises(TNFRValueError, match="uniform-real"):
        sample(graph)
    assert graph.graph["_epi_hist"] is history and history[-1] is row
    graph.nodes["later"]["EPI"] = 0.5
    assert [id(k) for k, v in sample(graph).snapshot_items] == [id(k) for k in graph]
    with pytest.raises(TNFRValueError, match="support"):
        apply_network_remesh(graph)
    for _ in range(history.maxlen):
        last = sample(graph)
    assert last.oldest_snapshot_evicted
    apply_network_remesh(graph)
    assert graph.nodes["later"]["EPI"] == 0.5


@pytest.mark.parametrize(
    "values",
    [
        (0.0, 0.125, 0.25, 0.375),
        (0.125, 0.0, 0.125, 0.25),
        (float(2**55), 0.0, 1.0, 0.5),
    ],
)
def test_scalar_mst_matches_kruskal_edges_order_and_binary64_weight(values):
    labels = [1, "b", ("c",), 0]
    graph = nx.Graph()
    graph.add_nodes_from((n, {"EPI": v}) for n, v in zip(labels, values))
    reference = nx.Graph()
    reference.add_nodes_from(range(len(labels)))
    reference.add_weighted_edges_from(
        (i, j, abs(values[i] - values[j]))
        for i, j in combinations(range(len(labels)), 2)
    )
    positions = dict(zip(labels, range(len(labels))))
    expected = sorted(
        (min(i, j), max(i, j))
        for i, j in nx.minimum_spanning_edges(reference, data=False)
    )
    apply_topological_remesh(graph, mode="mst", seed=17)
    actual = [(positions[i], positions[j]) for i, j in graph.edges]
    assert actual == expected
    assert sum(abs(values[i] - values[j]) for i, j in actual) == sum(
        reference[i][j]["weight"] for i, j in expected
    )


def test_mixed_labels_replay_in_fresh_hash_seed_processes():
    # Only immutable synthetic unit paths. One fresh process per hash seed.
    script = """
import json, networkx as nx
from tnfr.operators.remesh import apply_topological_remesh
labels = ['a',2,'c',(1,),'e','f','g','h']
rows=[]
for mode in ('knn','community'):
 for equal in (False,True):
  for probability in (0.,1.):
   for explicit in (False,True):
    g=nx.path_graph(labels)
    for i,n in enumerate(g):g.nodes[n]['EPI']=0. if equal else i/8
    g.graph['RANDOM_SEED']=17
    apply_topological_remesh(g,mode=mode,k=1,p_rewire=probability,seed=17 if explicit else None)
    rows.append([list(g.edges),[d.get('members') for n,d in g.nodes(data=True)]])
print(json.dumps(rows))
"""

    def run(seed):
        return json.loads(
            subprocess.check_output(
                [sys.executable, "-X", "utf8", "-B", "-c", script],
                env={**os.environ, "PYTHONHASHSEED": str(seed)},
            )
        )

    first = run(1)
    assert first == run(2)
    assert first[::2] == first[1::2]
