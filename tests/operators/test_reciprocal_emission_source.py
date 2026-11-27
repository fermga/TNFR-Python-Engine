"""Own held rates supply finite-duration Emission after a reciprocal prefix."""

import networkx as nx
import pytest

from tnfr.alias import get_attr
from tnfr.config import inject_defaults
from tnfr.constants.aliases import (
    ALIAS_D2EPI,
    ALIAS_DEPI,
    ALIAS_DNFR,
    ALIAS_EPI,
    ALIAS_EPI_KIND,
    ALIAS_THETA,
    ALIAS_VF,
)
from tnfr.operators import Coherence, Contraction, Coupling, Resonance
from tnfr.operators.emission_episode import execute_emission_episode
from tnfr.operators.grammar_debt import read_grammar_state
from tnfr.operators.network_stage import (
    TWO_PHASE_JACOBI,
    execute_coupling_stage,
    execute_neighbor_stage,
    execute_pointwise_stage,
)
from tnfr.types import require_finite_real_scalar_epi
from tnfr.utils._structural_signature import structural_proof_signature

PAIR = ("A", "B")
PREFIX = ("RA", "NUL", "UM", "IL")


def _values(graph, aliases):
    return tuple(
        get_attr(graph.nodes[node], aliases, strict=True, conv=lambda value: value)
        for node in PAIR
    )


def _forms(graph):
    return tuple(require_finite_real_scalar_epi(x) for x in _values(graph, ALIAS_EPI))


def _context(graph, word):
    window = graph.graph["GLYPH_HYSTERESIS_WINDOW"]
    for node in PAIR:
        state = read_grammar_state(graph.nodes[node])
        assert state.history == word[-window:]
        assert state.operator_step == len(word)
        assert state.prior_coherence and state.u2_debt == 0
    assert tuple(graph.edges(data=True)) == (("A", "B", {"weight": 1.0}),)
    assert _values(graph, ALIAS_THETA) == (0.0, 0.0)


def _assert_stage(stage, glyph):
    assert (stage.schedule, stage.glyph, stage.nodes_processed) == (
        TWO_PHASE_JACOBI,
        glyph,
        len(PAIR),
    )


def _pointwise(graph, operator, **options):
    stage = execute_pointwise_stage(
        graph, operator, PAIR, require_exact_operator=True, **options
    )
    _assert_stage(stage, operator.glyph.value)


def _source(peer_pressure):
    graph = nx.Graph()
    for node, form, capacity, pressure in (
        ("A", 3 / 8, 1 / 2, 1 / 16),
        ("B", 5 / 16, 1.0, peer_pressure),
    ):
        graph.add_node(
            node,
            **{
                ALIAS_EPI[0]: form,
                ALIAS_VF[0]: capacity,
                ALIAS_DNFR[0]: 2 * pressure,
                ALIAS_THETA[0]: 0.0,
                ALIAS_EPI_KIND[0]: "form",
                ALIAS_DEPI[0]: 0.0,
                ALIAS_D2EPI[0]: 0.0,
            },
        )
    graph.add_edge(*PAIR, weight=1.0)
    inject_defaults(graph)
    graph.graph.update(
        _t=0.0,
        DT_MIN=0.0,
        INTEGRATOR_METHOD="euler",
        GAMMA={"type": "none"},
        use_extended_dynamics=False,
        RANDOM_SEED=79,
        GRAMMAR_CANON={"enabled": True},
        GRAMMAR_REJECTION_MODE="raise",
        VALIDATE_OPERATOR_PRECONDITIONS=True,
        EDGE_AWARE_ENABLED=True,
        CLIP_MODE="hard",
        EPI_MIN=-1.0,
        EPI_MAX=1.0,
        UM_BIDIRECTIONAL=True,
        UM_FUNCTIONAL_LINKS=False,
        UM_SYNC_VF=True,
        UM_STABILIZE_DNFR=True,
    )
    factors = graph.graph["GLYPH_FACTORS"]
    factors.pop("NUL_densification_factor", None)
    factors.update(
        RA_epi_diff=0.5,
        RA_vf_amplification=1.0,
        RA_phase_coupling=0.25,
        NUL_scale=0.5,
        UM_theta_push=0.5,
        UM_vf_sync=0.25,
        UM_dnfr_reduction=0.25,
        IL_dnfr_factor=0.5,
        AL_boost=0.125,
    )
    _pointwise(graph, Coherence(), phase_locking_coefficient=0.0)
    assert _values(graph, ALIAS_DNFR) == (1 / 16, peer_pressure)
    _context(graph, ("IL",))
    return graph


def _prefix(graph):
    _assert_stage(execute_neighbor_stage(graph, Resonance(), PAIR), "RA")
    _pointwise(graph, Contraction())
    _assert_stage(
        execute_coupling_stage(graph, Coupling(), PAIR, preserve_relations=True), "UM"
    )
    _pointwise(graph, Coherence(), phase_locking_coefficient=0.25)


def _episode(graph, duration):
    return execute_emission_episode(
        graph, PAIR, duration=duration, method="euler", n_jobs=1
    )


def _checkpoint(graph):
    return structural_proof_signature(
        (
            graph.graph,
            tuple(graph.nodes(data=True)),
            tuple(graph.edges(data=True)),
            graph._last_operator_applied,
        ),
        opaque_references=(graph,),
    )


def test_two_returns_use_each_members_own_rate_and_episode_clock():
    graph = _source(1 / 8)
    rows = (
        (
            11 / 64,
            (5 / 8, 7 / 8),
            (3 / 64, 3 / 32),
            (15 / 512, 21 / 256),
            (103 / 512, 65 / 256),
        ),
        (
            233 / 2048,
            (11 / 16, 13 / 16),
            (9 / 256, 9 / 128),
            (99 / 4096, 117 / 2048),
            (565 / 4096, 350 / 2048),
        ),
    )
    word = ("IL",)
    for start, (base, capacities, pressures, rates, endpoints) in enumerate(rows):
        _prefix(graph)
        word += PREFIX
        _context(graph, word)
        assert _forms(graph) == (base, base)
        assert _values(graph, ALIAS_VF) == capacities
        assert _values(graph, ALIAS_DNFR) == pressures
        assert graph.graph["_t"] == start
        episode = _episode(graph, 1.0)
        assert episode.targets == episode.nodes == PAIR
        assert (episode.start_time, episode.final_time) == (start, start + 1)
        assert episode.exact_rates == episode.effective_boosts == rates
        assert episode.exact_epi_before == (base, base)
        assert episode.exact_epi_after == _forms(graph) == endpoints
        flow = episode.flow_result
        assert flow.all_positive_flow_intervals_binary64_held_pressure_identified
        assert flow.positive_flow_interval_indices == (0,)
        assert flow.pressure_refresh_callback_invocations == 0
        assert graph.graph["_t"] == start + 1
        assert _values(graph, ALIAS_VF) == capacities
        assert _values(graph, ALIAS_DNFR) == pressures
        word += ("AL",)
        _context(graph, word)
        for node, endpoint in zip(PAIR, endpoints, strict=True):
            data = graph.nodes[node]
            assert data["_structural_lineage"]["activation_count"] == start + 1
            # The second episode's left endpoint follows same-time form jumps.
            assert tuple(data["epi_time_history"]) == (
                (start, base),
                (start + 1, endpoint),
            )


@pytest.mark.parametrize(
    "peer_pressure,duration,error",
    [
        (-1 / 8, 1.0, "targets require positive held form rate"),
        (1 / 8, 4.0, r"AL precondition failed: EPI=0\.500 >= 0\.500"),
    ],
    ids=["second-rate-negative", "second-endpoint-at-latent-ceiling"],
)
def test_inadmissible_joint_episode_preserves_its_completed_prefix(
    peer_pressure, duration, error
):
    graph = _source(peer_pressure)
    _prefix(graph)
    word = ("IL",) + PREFIX
    _context(graph, word)
    assert _forms(graph) == (11 / 64, 11 / 64)
    assert _values(graph, ALIAS_VF) == (5 / 8, 7 / 8)
    assert _values(graph, ALIAS_DNFR) == (3 / 64, 3 * peer_pressure / 4)
    before = _checkpoint(graph)
    with pytest.raises(ValueError, match=error):
        _episode(graph, duration)
    assert _checkpoint(graph) == before
    assert graph.graph["_t"] == 0
    _context(graph, word)
    for node in PAIR:
        assert "epi_time_history" not in graph.nodes[node]
        assert "_structural_lineage" not in graph.nodes[node]
