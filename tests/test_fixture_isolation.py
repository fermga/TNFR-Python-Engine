"""Regressions for process state retained between pytest cases."""

import networkx as nx

from tests.conftest import _reset_all_state
from tnfr import rng
from tnfr.utils import cache


def test_reset_restores_rng_caching_and_graph_capacity_selection():
    rng.set_cache_maxsize(0)
    assert not rng.cache_enabled()

    _reset_all_state()

    assert rng.cache_enabled()
    assert not rng.cache_enabled(nx.Graph(JITTER_CACHE_SIZE=0))


def test_reset_closes_the_previous_global_cache_layers(monkeypatch):
    class TrackedLayer(cache.MappingCacheLayer):
        closed = False

        def close(self):
            self.closed = True

    resource = TrackedLayer()
    opened = []

    def open_layer(spec):
        opened.append(spec["path"])
        return resource

    monkeypatch.setattr(cache, "_build_shelve_layer", open_layer)
    cache.configure_global_cache_layers(shelve={"path": "fixture-resource"})
    previous = cache.build_cache_manager()
    assert opened == ["fixture-resource"] and not resource.closed

    _reset_all_state()

    assert resource.closed
    assert cache.build_cache_manager() is not previous
    assert opened == ["fixture-resource"]
