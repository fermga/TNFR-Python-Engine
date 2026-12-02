"""The σ snapshot registered on the after-step callback bus.

The bus calls every callback as ``func(G, ctx)``.  A snapshot function whose
second parameter is a time would receive the step context there and fail on
every step, leaving the σ history and the glyph rose empty without stopping
the run.
"""

from __future__ import annotations

import networkx as nx

from tnfr.constants import inject_defaults
from tnfr.dynamics import step
from tnfr.glyph_history import ensure_history
from tnfr.sense import push_sigma_snapshot, register_sigma_callback
from tnfr.utils.callbacks import CallbackEvent, callback_manager


def _graph() -> nx.Graph:
    graph = nx.path_graph(3)
    inject_defaults(graph)
    for node in graph:
        graph.nodes[node].update(EPI=0.2, nu_f=1.0, theta=0.1 * node, delta_nfr=0.0)
    return graph


def test_the_bus_records_one_snapshot_at_the_graph_clock() -> None:
    graph = _graph()
    graph.graph["_t"] = 0.5
    graph.graph["CALLBACKS_STRICT"] = True
    register_sigma_callback(graph)

    callback_manager.invoke_callbacks(graph, CallbackEvent.AFTER_STEP, {"step": 7})

    history = ensure_history(graph)
    assert [sample["t"] for sample in history["sigma_global"]] == [0.5]
    assert [sample["t"] for sample in history["sigma_counts"]] == [0.5]
    assert not graph.graph.get("_callback_errors")


def test_the_bus_and_a_direct_call_record_the_same_sample() -> None:
    by_bus, direct = _graph(), _graph()
    register_sigma_callback(by_bus)

    callback_manager.invoke_callbacks(by_bus, CallbackEvent.AFTER_STEP, {"step": 1})
    push_sigma_snapshot(direct)

    assert (
        ensure_history(by_bus)["sigma_global"] == ensure_history(direct)["sigma_global"]
    )


def test_a_runtime_step_fills_the_sigma_history() -> None:
    graph = _graph()
    graph.graph["CALLBACKS_STRICT"] = True
    register_sigma_callback(graph)

    step(graph)
    step(graph)

    history = ensure_history(graph)
    assert len(history["sigma_global"]) == 2
    assert len(history["sigma_counts"]) == 2
    times = [sample["t"] for sample in history["sigma_global"]]
    assert times == sorted(times) and times[0] < times[1]
    assert times[-1] == graph.graph["_t"]
