"""SDK seed, copy and initialization contracts are local to each experiment."""

import logging
import random
import threading
from copy import deepcopy
from fractions import Fraction
from types import MappingProxyType

import networkx as nx
import pytest

from tnfr.alias import get_attr
from tnfr.constants.aliases import ALIAS_EPI, ALIAS_THETA, ALIAS_VF
from tnfr.node import NodeNX
from tnfr.sdk import fluent
from tnfr.sdk._state import copy_graph_state
from tnfr.sdk.builders import TNFRExperimentBuilder as Builders
from tnfr.sdk.fluent import NetworkConfig, TNFRNetwork
from tnfr.utils.cache import GRAPH_RUNTIME_CACHE_KEYS


def _template(name):
    def run(**kwargs):
        from tnfr.sdk.templates import TNFRTemplates

        return getattr(TNFRTemplates, name)(**kwargs)

    return run


def _triad(graph):
    return [
        tuple(get_attr(data, alias) for alias in (ALIAS_EPI, ALIAS_VF, ALIAS_THETA))
        for _, data in graph.nodes(data=True)
    ]


@pytest.mark.parametrize(
    "factory,kwargs",
    [
        (Builders.small_world_study, {"nodes": 6, "steps": 0}),
        (Builders.synchronization_study, {"nodes": 6, "steps": 0}),
        (Builders.creativity_emergence, {"nodes": 6, "steps": 0}),
        (_template("social_network_simulation"), {"people": 6, "simulation_steps": 0}),
        (_template("neural_network_model"), {"neurons": 6, "activation_cycles": 0}),
        (_template("ecosystem_dynamics"), {"species": 6, "evolution_steps": 0}),
        (_template("creative_process_model"), {"ideas": 6, "development_cycles": 0}),
        (_template("organizational_network"), {"agents": 6, "coordination_steps": 0}),
    ],
)
def test_builder_seed_controls_actual_triad_and_topology(factory, kwargs):
    first = factory(**kwargs, random_seed=0)
    second = factory(**kwargs, random_seed=0)
    assert _triad(first.graph) == _triad(second.graph)
    assert set(first.graph.edges()) == set(second.graph.edges())


def test_creativity_builder_stores_mutation_intensity_in_glyph_factors():
    result = Builders.creativity_emergence(
        nodes=6, mutation_intensity=0.25, steps=0, random_seed=7
    )

    assert result.graph.graph["GLYPH_FACTORS"]["ZHIR_theta_shift_factor"] == 0.25
    assert "ZHIR_theta_shift_factor" not in result.graph.graph


def test_creativity_builder_reports_fresh_network_mutation_abstention(monkeypatch):
    original = TNFRNetwork.add_nodes

    def coherent_nodes(self, *args, **kwargs):
        kwargs["phase_range"] = (0.0, 0.0)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(TNFRNetwork, "add_nodes", coherent_nodes)
    result = Builders.creativity_emergence(
        nodes=6, mutation_intensity=0.25, steps=1, random_seed=7
    )

    assert result.mutation_workflows[0]["status"] == "mutation_abstained"
    assert result.mutation_workflows[0]["reason"] == "missing_history"
    assert all(
        "ZHIR" not in data["glyph_history"] for _, data in result.graph.nodes(data=True)
    )


def test_topology_comparison_starts_with_identical_nodes():
    results = Builders.compare_topologies(node_count=6, steps=0, random_seed=5)
    assert _triad(results["random"].graph) == _triad(results["ring"].graph)
    assert _triad(results["ring"].graph) == _triad(results["small_world"].graph)


def test_coupling_comparison_starts_with_identical_nodes():
    results = Builders.phase_transition_study(
        nodes=6,
        steps_per_level=0,
        coupling_levels=3,
        random_seed=5,
    )
    triads = [_triad(result.graph) for result in results.values()]
    assert triads[0] == triads[1] == triads[2]


@pytest.mark.parametrize("endpoint", ["initial_coupling", "final_coupling"])
@pytest.mark.parametrize("value", [True, Fraction(1, 10**400), -0.1, 1.1])
def test_coupling_sweep_admits_endpoints_before_creating_networks(
    monkeypatch, endpoint, value
):
    def unexpected_network(*args, **kwargs):
        pytest.fail("invalid preparation must reject before constructing a network")

    monkeypatch.setattr("tnfr.sdk.builders.TNFRNetwork", unexpected_network)
    with pytest.raises(ValueError, match="probability"):
        Builders.phase_transition_study(**{endpoint: value}, steps_per_level=0)


@pytest.mark.parametrize("parameter", ["coupling_levels", "steps_per_level"])
@pytest.mark.parametrize("value", [True, 1.5, -1])
def test_coupling_sweep_rejects_noninteger_counts(parameter, value):
    with pytest.raises(ValueError, match=parameter):
        Builders.phase_transition_study(**{parameter: value})


def test_fallback_network_rng_does_not_reseed_or_consume_global_random(monkeypatch):
    monkeypatch.setattr(fluent, "_HAS_NUMPY", False)
    before = random.getstate()
    TNFRNetwork(config=NetworkConfig(random_seed=0)).add_nodes(4).connect_nodes(0.5)
    assert random.getstate() == before


def test_fallback_rng_streams_are_independent_when_interleaved(monkeypatch):
    monkeypatch.setattr(fluent, "_HAS_NUMPY", False)
    reference = TNFRNetwork(config=NetworkConfig(random_seed=7)).add_nodes(4)
    actual = TNFRNetwork(config=NetworkConfig(random_seed=7)).add_nodes(2)
    TNFRNetwork(config=NetworkConfig(random_seed=9)).add_nodes(3)
    actual.add_nodes(2)
    assert _triad(reference.graph) == _triad(actual.graph)


@pytest.mark.parametrize("numpy_available", [True, False])
@pytest.mark.parametrize("seed", [True, "1", 1.5, -1, 2**32])
def test_fluent_seed_domain_is_independent_of_numpy_availability(
    monkeypatch, numpy_available, seed
):
    monkeypatch.setattr(fluent, "_HAS_NUMPY", numpy_available)
    with pytest.raises(ValueError, match="[Ss][Ee][Ee][Dd]"):
        TNFRNetwork(config=NetworkConfig(random_seed=seed))


@pytest.mark.parametrize("seed", [True, "1", 1.5, -1, 2**32])
def test_per_call_seed_rejects_before_nodes_or_rng_change(seed):
    network = TNFRNetwork(config=NetworkConfig(random_seed=3)).add_nodes(2)
    before = deepcopy(dict(network.graph.nodes(data=True)))
    state = network._rng.get_state()
    with pytest.raises(ValueError, match="[Ss][Ee][Ee][Dd]"):
        network.add_nodes(2, random_seed=seed)
    assert dict(network.graph.nodes(data=True)) == before
    assert network._rng.get_state()[2:] == state[2:]
    assert (network._rng.get_state()[1] == state[1]).all()


def test_network_owns_configuration_through_clone_and_export(tmp_path):
    from tnfr.sdk.utils import export_to_json, import_from_json

    source = NetworkConfig(
        random_seed=3, validate_invariants="false", default_vf_range=[0.5, 0.75]
    )
    actual = TNFRNetwork(config=source).add_nodes(2)
    expected = TNFRNetwork(config=deepcopy(source)).add_nodes(2)
    source.random_seed = 99
    source.validate_invariants = True
    source.default_vf_range = [10, 11]
    actual.add_nodes(1)
    expected.add_nodes(1)
    assert _triad(actual.graph) == _triad(expected.graph)
    cloned = actual.clone()
    actual.add_nodes(1)
    cloned.add_nodes(1)
    assert _triad(actual.graph) == _triad(cloned.graph)
    destination = tmp_path / "network.json"
    export_to_json(actual, destination)
    saved = import_from_json(destination)
    assert saved["config"]["random_seed"] == 3
    assert saved["config"]["validate_invariants"] is False
    assert saved["config"]["vf_range"] == [0.5, 0.75]


def test_mutated_configuration_is_readmitted_when_a_network_consumes_it():
    config = NetworkConfig(random_seed=3)
    config.random_seed = True
    with pytest.raises(ValueError, match="SEED"):
        TNFRNetwork(config=config)


@pytest.mark.parametrize(
    "field,value",
    [
        ("random_seed", True),
        ("validate_invariants", "not-a-boolean"),
        ("auto_stabilization", "not-a-boolean"),
    ],
)
def test_configuration_subclass_cannot_skip_engine_field_admission(field, value):
    class CustomConfig(NetworkConfig):
        def __post_init__(self):
            pass

    source = CustomConfig(**{field: value})
    with pytest.raises((TypeError, ValueError)):
        TNFRNetwork(config=source)
    assert getattr(source, field) == value


def test_configuration_subclass_is_copied_and_canonically_normalized():
    class CustomConfig(NetworkConfig):
        def __post_init__(self):
            self.extra = ["retained"]

    source = CustomConfig(
        random_seed=3, validate_invariants="false", auto_stabilization="false"
    )
    network = TNFRNetwork(config=source).add_nodes(2)
    cloned = network.clone()
    assert network._config.validate_invariants is False
    assert network._config.auto_stabilization is False
    assert cloned._config.validate_invariants is False
    assert type(network._config) is NetworkConfig
    assert type(cloned._config) is NetworkConfig
    assert not hasattr(network._config, "extra")
    assert source.validate_invariants == "false"
    assert source.auto_stabilization == "false"


@pytest.mark.parametrize("hook_result", ["coerced", "aliased"])
def test_configuration_copy_hook_cannot_replace_original_admission(hook_result):
    calls = []

    class CustomConfig(NetworkConfig):
        def __post_init__(self):
            pass

        def __deepcopy__(self, memo):
            calls.append(hook_result)
            return NetworkConfig(random_seed=1) if hook_result == "coerced" else self

    source = CustomConfig(random_seed=True)
    with pytest.raises(ValueError, match="SEED"):
        TNFRNetwork(config=source)
    assert calls == []
    assert source.random_seed is True


def test_configuration_copy_hooks_cannot_alias_or_rewrite_owned_recipe():
    class CustomConfig(NetworkConfig):
        def __post_init__(self):
            pass

        def __deepcopy__(self, memo):
            return self

    source = CustomConfig(random_seed=3, default_vf_range=[0.5, 0.75])
    actual = TNFRNetwork(config=source).add_nodes(2)
    expected = TNFRNetwork(config=NetworkConfig(random_seed=3)).add_nodes(
        2, vf_range=(0.5, 0.75)
    )
    source.random_seed = 99
    source.default_vf_range[:] = [10, 11]
    cloned = actual.clone()
    actual.add_nodes(2)
    cloned.add_nodes(2)
    expected.add_nodes(2, vf_range=(0.5, 0.75))
    assert _triad(actual.graph) == _triad(expected.graph) == _triad(cloned.graph)
    assert actual._config.random_seed == 3
    assert actual._config.default_vf_range == (0.5, 0.75)


@pytest.mark.parametrize("graph_type", [nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph])
def test_clone_retains_graph_kind_and_parallel_edge_keys(graph_type):
    graph = graph_type()
    graph.add_edge("left", "right", weight=2)
    if graph.is_multigraph():
        graph.add_edge("left", "right", key="second", weight=3)
    network = TNFRNetwork()
    network._graph = graph
    cloned = network.clone()
    assert type(cloned.graph) is graph_type
    assert nx.utils.graphs_equal(cloned.graph, graph)


def test_clone_detaches_nested_node_edge_and_configuration_values():
    network = TNFRNetwork(config=NetworkConfig(random_seed=7)).add_nodes(2)
    network.graph.nodes["node_0"]["nested"] = {"child": [1]}
    network.graph.add_edge("node_0", "node_1", nested={"weight": [2]})
    cloned = network.clone()
    cloned.graph.nodes["node_0"]["nested"]["child"].append(3)
    cloned.graph.edges["node_0", "node_1"]["nested"]["weight"].append(4)
    cloned._config.default_epi_range = (0.4, 0.5)
    assert network.graph.nodes["node_0"]["nested"] == {"child": [1]}
    assert network.graph.edges["node_0", "node_1"]["nested"] == {"weight": [2]}
    assert network._config.default_epi_range == (0.1, 0.9)


def test_copy_graph_state_preserves_external_resources_and_detaches_mutable_data():
    graph = nx.MultiGraph()
    lock = threading.Lock()
    logger = logging.getLogger("tnfr.tests.sdk-copy-resource")
    proxy = MappingProxyType({"mode": "none", "parameters": (0.0, None)})
    graph.graph["resources"] = {"nested": [lock, logger, proxy]}
    graph.add_edge("left", "right", key="parallel", payload={"values": [1]})

    copied = copy_graph_state(graph)

    copied_resources = copied.graph["resources"]["nested"]
    assert copied_resources[0] is lock
    assert copied_resources[1] is logger
    assert copied_resources[2] is proxy
    assert type(copied) is nx.MultiGraph
    assert copied.has_edge("left", "right", key="parallel")
    copied.edges["left", "right", "parallel"]["payload"]["values"].append(2)
    assert graph.edges["left", "right", "parallel"]["payload"] == {"values": [1]}


@pytest.mark.parametrize(
    "graph_type", [nx.Graph, nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph]
)
@pytest.mark.parametrize("via_view", [False, True])
def test_copy_rebinds_aliases_and_cycles_across_attribute_roots(graph_type, via_view):
    graph = graph_type()
    graph.add_edge("a", "b")
    graph.add_node("hidden")
    source = graph.subgraph(("a", "b")) if via_view else graph
    edge_id = ("a", "b", 0) if graph.is_multigraph() else ("a", "b")
    node, edge = source.nodes["a"], source.edges[edge_id]
    source.graph["first"] = node
    source.graph["edge"] = edge
    node.update(self=node, edge=edge, owner=source)
    edge["ring"] = [source.graph, node, edge]
    # Reaching the source metadata through the ring must still skip caches.
    key = next(iter(GRAPH_RUNTIME_CACHE_KEYS))
    source.graph[key] = MappingProxyType({"mutable": []})
    lock = threading.Lock()
    node["resource"] = lock

    copied = copy_graph_state(source)

    target_node, target_edge = copied.nodes["a"], copied.edges[edge_id]
    assert set(copied) == set(source)
    assert nx.is_frozen(copied) is False
    assert copied.graph["first"] is target_node
    assert copied.graph["edge"] is target_edge
    assert target_node["self"] is target_node
    assert target_node["edge"] is target_edge
    assert target_node["owner"] is copied
    assert target_node["resource"] is lock
    assert target_edge["ring"][0] is copied.graph
    assert target_edge["ring"][1] is target_node
    assert target_edge["ring"][2] is target_edge
    assert key not in copied.graph and key in source.graph
    target_edge["ring"].append(4)
    assert len(edge["ring"]) == 3


def test_copy_detaches_an_edge_attribute_factory_shared_across_graph_instances():
    class SharedEdgeGraph(nx.Graph):
        shared = {}

        def edge_attr_dict_factory(self):
            return self.shared

    graph = SharedEdgeGraph()
    graph.add_edges_from(((0, 1), (1, 2)))
    graph.edges[0, 1]["witness"] = graph.nodes[0]
    copied = copy_graph_state(graph)
    assert copied.edges[0, 1] is copied.edges[1, 2]
    assert copied.edges[0, 1] is not graph.edges[0, 1]
    assert copied.edges[0, 1]["witness"] is copied.nodes[0]
    assert graph.edges[0, 1]["witness"] is graph.nodes[0]


def test_copy_graph_state_discards_warmed_node_cache_and_rebinds_adapter():
    graph = nx.path_graph(("left", "right"))
    original_adapter = NodeNX.from_graph(graph, "left")
    assert not GRAPH_RUNTIME_CACHE_KEYS.isdisjoint(graph.graph)

    copied = copy_graph_state(graph)

    assert GRAPH_RUNTIME_CACHE_KEYS.isdisjoint(copied.graph)
    assert NodeNX.from_graph(graph, "left") is original_adapter
    copied_adapter = NodeNX.from_graph(copied, "left")
    assert copied_adapter is not original_adapter
    assert copied_adapter.G is copied


def test_copy_graph_state_does_not_inspect_opaque_node_or_edge_key_members():
    class TrapValuesDict(dict):
        def values(self):
            raise AssertionError("virtual values must not run during graph copy")

    class CustomMultiGraph(nx.MultiGraph):
        node_dict_factory = TrapValuesDict

    class IdentityPart:
        def __init__(self) -> None:
            self.proxy = MappingProxyType({"mutable": []})

    part = IdentityPart()
    node = (part,)
    edge_key = (IdentityPart(),)
    graph = CustomMultiGraph()
    graph.add_node(node, payload=[1])
    graph.add_edge("left", "right", key=edge_key, payload=[2])
    graph.graph["node_reference"] = node
    graph.edges["left", "right", edge_key]["key_reference"] = edge_key

    copied = copy_graph_state(graph)

    assert type(copied) is CustomMultiGraph
    assert any(candidate is node for candidate in copied)
    assert next(iter(copied["left"]["right"])) is edge_key
    assert copied.graph["node_reference"] is node
    assert copied.edges["left", "right", edge_key]["key_reference"] is edge_key
    copied.nodes[node]["payload"].append(3)
    copied.edges["left", "right", edge_key]["payload"].append(4)
    assert graph.nodes[node]["payload"] == [1]
    assert graph.edges["left", "right", edge_key]["payload"] == [2]


def test_copy_graph_state_rebinds_python_method_to_copied_receiver():
    class Worker:
        def __init__(self) -> None:
            self.state: list[str] = []
            self.lock = threading.Lock()

        def run(self) -> None:
            self.state.append("called")

    worker = Worker()
    graph = nx.Graph()
    graph.graph["handler"] = worker.run

    copied = copy_graph_state(graph)
    copied_python_method = copied.graph["handler"]

    assert copied_python_method.__self__ is not worker
    assert copied_python_method.__self__.lock is worker.lock
    copied_python_method()
    assert worker.state == []
    assert copied_python_method.__self__.state == ["called"]


def test_clone_continues_the_current_rng_state_independently():
    network = TNFRNetwork(config=NetworkConfig(random_seed=7)).add_nodes(3)
    cloned = network.clone()
    network.add_nodes(2)
    cloned.add_nodes(2)
    assert _triad(network.graph) == _triad(cloned.graph)


def test_measured_and_cloned_evolved_graphs_detach_history_and_runtime_adapters():
    from tnfr.operators.definitions import Coherence

    network = TNFRNetwork(config=NetworkConfig(random_seed=0)).add_nodes(6)
    network.connect_nodes(connection_pattern="ring")
    network.apply_sequence(["emission", "coherence", "silence"])
    result = network.measure()
    cloned = network.clone()
    recorded = list(result.graph.nodes["node_0"]["glyph_history"])
    original = list(network.graph.nodes["node_0"]["glyph_history"])
    Coherence()(cloned.graph, "node_0")
    assert list(network.graph.nodes["node_0"]["glyph_history"]) == original
    Coherence()(network.graph, "node_0")
    assert list(result.graph.nodes["node_0"]["glyph_history"]) == recorded
    assert result.graph is not network.graph


@pytest.mark.parametrize("numpy_available", [False, True])
def test_per_operation_seed_does_not_advance_network_rng(monkeypatch, numpy_available):
    monkeypatch.setattr(fluent, "_HAS_NUMPY", numpy_available)
    actual = TNFRNetwork(config=NetworkConfig(random_seed=2))
    reference = TNFRNetwork(config=NetworkConfig(random_seed=2))
    actual.add_nodes(2, random_seed=9)
    actual.add_nodes(2)
    reference.add_nodes(2)
    assert _triad(actual.graph)[-2:] == _triad(reference.graph)


def test_clone_preserves_opaque_node_identity():
    class Node:
        def __deepcopy__(self, memo):
            raise AssertionError("node identity must not be copied")

    node = Node()
    network = TNFRNetwork()
    network._graph = nx.Graph()
    network.graph.add_node(node, values=[1])
    cloned = network.clone()
    assert next(iter(cloned.graph)) is node
    cloned.graph.nodes[node]["values"].append(2)
    assert network.graph.nodes[node]["values"] == [1]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"count": -1},
        {"count": 1.5},
        {"count": True},
        {"count": 2, "epi_range": (float("nan"), 1)},
        {"count": 2, "vf_range": (2, 1)},
    ],
)
def test_invalid_node_generation_leaves_existing_state_and_rng_unchanged(kwargs):
    network = TNFRNetwork(config=NetworkConfig(random_seed=7)).add_nodes(2)
    before = deepcopy(dict(network.graph.nodes(data=True)))
    counter = network._node_counter
    rng_state = deepcopy(network._rng.get_state())
    with pytest.raises((ValueError, TypeError)):
        network.add_nodes(**kwargs)
    assert dict(network.graph.nodes(data=True)) == before
    assert network._node_counter == counter
    assert network._rng.get_state()[2:] == rng_state[2:]


@pytest.mark.parametrize("sweep", [False, True])
def test_omitted_comparison_seed_replays_the_common_preparation(sweep):
    state = random.getstate()
    if sweep:
        arms = Builders.phase_transition_study(
            nodes=6,
            initial_coupling=0.0,
            final_coupling=1.0,
            coupling_levels=2,
            steps_per_level=0,
        )
        assert [arm.graph.number_of_edges() for arm in arms.values()] == [0, 15]
        assert [arm.graph.graph["edge_probability"] for arm in arms.values()] == [
            0.0,
            1.0,
        ]
    else:
        arms = Builders.compare_topologies(node_count=6, steps=0)
    seeds = {arm.graph.graph["preparation_seed"] for arm in arms.values()}
    assert len(seeds) == 1
    seed = seeds.pop()
    assert isinstance(seed, int)
    control = TNFRNetwork(config=NetworkConfig(random_seed=seed)).add_nodes(6)
    assert all(_triad(arm.graph) == _triad(control.graph) for arm in arms.values())
    assert random.getstate() == state


def test_fluent_separates_preparation_and_execution_seeds():
    first = TNFRNetwork(config=NetworkConfig(random_seed=37)).add_nodes(4)
    second = TNFRNetwork(
        config=NetworkConfig(random_seed=37, execution_seed=541)
    ).add_nodes(4)
    assert _triad(first.graph) == _triad(second.graph)
    assert first.export_to_dict()["config"]["execution_seed"] == 0
    report = second.export_to_dict()["config"]
    assert report["preparation_seed"] == 37 and report["execution_seed"] == 541
    assert second.graph.graph["RANDOM_SEED"] == 541


@pytest.mark.parametrize("count", [None, 0, 6])
@pytest.mark.parametrize("raw", [float("nan"), float("inf"), True, "0.5", -0.1, 1.1])
def test_adaptive_target_fails_before_observation_or_dispatch(monkeypatch, count, raw):
    network = TNFRNetwork()
    if count is not None:
        network.add_nodes(count)
    monkeypatch.setattr(
        fluent, "compute_coherence", lambda *_: pytest.fail("unexpected observation")
    )
    with pytest.raises((TypeError, ValueError), match="target_coherence"):
        network.apply_adaptive_sequence(target_coherence=raw)


@pytest.mark.parametrize("network", [TNFRNetwork(), TNFRNetwork().add_nodes(0)])
def test_valid_adaptive_target_retains_empty_graph_error(network):
    with pytest.raises(ValueError, match="No nodes"):
        network.apply_adaptive_sequence(target_coherence=0.5)


def test_fluent_records_local_seed_and_mixed_batches_without_changing_draws():
    network = TNFRNetwork(config=NetworkConfig(random_seed=37, execution_seed=None))
    network.add_nodes(0, random_seed=11)
    network.add_nodes(2, random_seed=13)
    first = network.export_to_dict()["config"]
    assert first["random_seed"] == 37 and first["preparation_seed"] == 13
    assert first["execution_seed"] is network.graph.graph["RANDOM_SEED"] is None
    reference = TNFRNetwork(config=NetworkConfig(random_seed=13)).add_nodes(2)
    assert _triad(network.graph) == _triad(reference.graph)
    network.add_nodes(2).add_nodes(1, random_seed=13)
    assert _triad(network.graph)[-1] == _triad(reference.graph)[0]
    config = network.export_to_dict()["config"]
    assert config["preparation_seed"] is None
    assert config["node_preparations"] == [
        {"count": 2, "seed": 13, "stream": "call"},
        {"count": 2, "seed": 37, "stream": "network"},
        {"count": 1, "seed": 13, "stream": "call"},
    ]
    config["node_preparations"].clear()
    assert len(network.graph.graph["node_preparations"]) == 3


def test_empty_comparisons_do_not_draw_preparation_entropy(monkeypatch):
    from tnfr.sdk import builders

    monkeypatch.setattr(builders, "randbits", lambda _: pytest.fail("no seed consumer"))
    assert Builders.compare_topologies(topologies=[]) == {}
    assert Builders.phase_transition_study(coupling_levels=0) == {}


@pytest.mark.parametrize("legacy_seed", [None, 17, 29])
def test_cloned_preexisting_graph_keeps_only_known_nodal_provenance(legacy_seed):
    from tnfr.structural import create_nfr

    network = TNFRNetwork(config=NetworkConfig(random_seed=37))
    graph, _ = create_nfr("external", epi=0.25, vf=0.5, theta=0.0)
    if legacy_seed is not None:
        graph.graph["preparation_seed"] = legacy_seed
    network._graph = graph
    copy = network.clone()
    assert copy.export_to_dict()["config"]["preparation_seed"] == legacy_seed
    copy.add_nodes(1, random_seed=17)
    report = copy.export_to_dict()["config"]
    assert report["preparation_seed"] == (17 if legacy_seed == 17 else None)
    assert report["node_preparations"] == [
        {"count": 1, "seed": legacy_seed, "stream": "unrecorded"},
        {"count": 1, "seed": 17, "stream": "call"},
    ]
    assert "node_preparations" not in graph.graph
    copied_again = copy.clone()
    copied_again.graph.graph["node_preparations"].clear()
    assert len(copy.graph.graph["node_preparations"]) == 2
