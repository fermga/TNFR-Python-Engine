"""Delegation contract of the distributed FFT backend shim.

Every dispatcher here is a local callable: no worker, queue or remote service
runs. A recording fallback keeps the delegation checks independent of the
spectral results themselves.
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np
import pytest

from tnfr.dynamics.advanced_fft_arithmetic import (
    FFTArithmeticResult,
    SpectralState,
    TNFRAdvancedFFTEngine,
)
from tnfr.dynamics.distributed_fft import (
    DistributedFFTConfig,
    DistributedFFTEngine,
    annotate_dispatcher,
)


def _graph() -> nx.Graph:
    graph = nx.Graph()
    graph.add_weighted_edges_from(((0, 1, 2.0), (1, 2, 0.5), (1, 3, 3.0)))
    for node, epi in enumerate((1.2, -0.3, 0.8, -1.1)):
        graph.nodes[node]["EPI"] = epi
        graph.nodes[node]["nu_f"] = 0.5 + 0.1 * node
    return graph


class _RecordingFallback:
    """Stand in for the local engine and remember each delegated call."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any, dict[str, Any]]] = []
        self.state, self.product = object(), object()

    def get_spectral_state(self, graph: Any, **options: Any) -> Any:
        self.calls.append(("get_spectral_state", graph, options))
        return self.state

    def spectral_convolution(self, graph: Any, **options: Any) -> Any:
        self.calls.append(("spectral_convolution", graph, options))
        return self.product


@pytest.fixture(scope="module")
def remote_results() -> tuple[SpectralState, FFTArithmeticResult]:
    local, graph = TNFRAdvancedFFTEngine(), _graph()
    signal = np.array((1.0, -0.2, 0.4, 1.5))
    return (
        local.get_spectral_state(graph),
        local.spectral_convolution(graph, signal, signal),
    )


def test_without_a_dispatcher_every_call_reaches_the_local_engine() -> None:
    fallback, graph = _RecordingFallback(), _graph()
    engine = DistributedFFTEngine(fallback_engine=fallback)
    first, second = np.ones(4), np.arange(4.0)

    assert engine.get_spectral_state(graph, force_recompute=True) is fallback.state
    assert (
        engine.spectral_convolution(graph, first, second, operation="divide")
        is fallback.product
    )
    assert fallback.calls == [
        ("get_spectral_state", graph, {"force_recompute": True}),
        (
            "spectral_convolution",
            graph,
            {"signal1": first, "signal2": second, "operation": "divide"},
        ),
    ]
    assert engine.get_dispatcher_telemetry() is None
    assert engine.get_capabilities().extra["has_dispatcher"] is False


def test_a_typed_remote_answer_is_returned_without_local_work(remote_results) -> None:
    state, product = remote_results
    fallback, graph, requests = _RecordingFallback(), _graph(), []

    def dispatcher(action: str, payload: dict[str, Any]) -> Any:
        requests.append((action, payload))
        return state if action == "get_spectral_state" else product

    engine = DistributedFFTEngine(dispatcher, fallback_engine=fallback)
    signal = np.ones(4)

    assert engine.get_spectral_state(graph) is state
    assert engine.spectral_convolution(graph, signal) is product
    assert fallback.calls == []
    assert requests == [
        ("get_spectral_state", {"graph": graph, "force_recompute": False}),
        (
            "spectral_convolution",
            {
                "graph": graph,
                "signal1": signal,
                "signal2": None,
                "operation": "multiply",
            },
        ),
    ]


@pytest.mark.parametrize("failure", ("wrong_type", "swapped_type", "raises"))
def test_an_unusable_remote_answer_falls_back_to_the_local_engine(
    failure: str, remote_results
) -> None:
    state, product = remote_results
    fallback, graph = _RecordingFallback(), _graph()

    def dispatcher(action: str, payload: dict[str, Any]) -> Any:
        if failure == "raises":
            raise ConnectionError("worker unavailable")
        if failure == "wrong_type":
            return {"eigenvalues": [0.0]}
        # A result of the other operation is not an answer to this one.
        return product if action == "get_spectral_state" else state

    engine = DistributedFFTEngine(dispatcher, fallback_engine=fallback)

    assert engine.get_spectral_state(graph) is fallback.state
    assert engine.spectral_convolution(graph) is fallback.product
    assert [name for name, _, _ in fallback.calls] == [
        "get_spectral_state",
        "spectral_convolution",
    ]


def test_capabilities_describe_the_shim_without_exposing_its_credential() -> None:
    config = DistributedFFTConfig(
        description="local probe", endpoint="tcp://probe", auth_token="s3cret-token"
    )
    engine = DistributedFFTEngine(
        lambda action, payload: None,
        config=config,
        fallback_engine=_RecordingFallback(),
    )
    capabilities = engine.get_capabilities()

    assert capabilities.backend_name == "tnfr.distributed_fft"
    assert capabilities.supports_distributed is True
    assert capabilities.extra["has_dispatcher"] is True
    assert capabilities.extra["endpoint"] == "tcp://probe"
    assert capabilities.extra["description"] == "local probe"
    assert "s3cret-token" not in repr(capabilities)


class _BoundDispatcher:
    def dispatch(self, action: str, payload: dict[str, Any]) -> Any:
        return None


def test_dispatcher_metadata_is_copied_and_explicit_telemetry_wins() -> None:
    def dispatcher(action: str, payload: dict[str, Any]) -> Any:
        return None

    fallback = _RecordingFallback()
    assert (
        DistributedFFTEngine(
            dispatcher, fallback_engine=fallback
        ).get_dispatcher_telemetry()
        is None
    )

    metadata = {"kind": "local", 7: "non-text key"}
    annotate_dispatcher(dispatcher, metadata)
    metadata["kind"] = "changed after annotation"
    engine = DistributedFFTEngine(dispatcher, fallback_engine=fallback)
    reported = engine.get_dispatcher_telemetry()
    assert reported == {"kind": "local", "7": "non-text key"}
    reported["kind"] = "edited by the reader"
    assert engine.get_dispatcher_telemetry() == {"kind": "local", "7": "non-text key"}
    assert engine.get_capabilities().extra["dispatcher"] == {
        "kind": "local",
        "7": "non-text key",
    }

    # A bound method cannot carry attributes; its function does.
    bound = _BoundDispatcher().dispatch
    annotate_dispatcher(bound, {"kind": "bound"})
    assert DistributedFFTEngine(
        bound, fallback_engine=fallback
    ).get_dispatcher_telemetry() == {"kind": "bound"}

    explicit = DistributedFFTEngine(
        dispatcher, fallback_engine=fallback, telemetry={"kind": "explicit"}
    )
    assert explicit.get_dispatcher_telemetry() == {"kind": "explicit"}
