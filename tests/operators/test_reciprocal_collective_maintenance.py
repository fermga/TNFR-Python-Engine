"""Reciprocal maintenance with both members targeted at every canonical stage."""

import math

import networkx as nx
import pytest

from tnfr.alias import get_attr
from tnfr.config import inject_defaults
from tnfr.constants.aliases import (
    ALIAS_DNFR,
    ALIAS_EMISSION_TIMESTAMP,
    ALIAS_EPI,
    ALIAS_EPI_KIND,
    ALIAS_SOURCE_GLYPH,
    ALIAS_THETA,
    ALIAS_VF,
)
from tnfr.errors import TNFRValueError
from tnfr.operators import Coherence, Contraction, Coupling, Emission, Resonance
from tnfr.operators.grammar_debt import read_grammar_state
from tnfr.operators.network_stage import (
    TWO_PHASE_JACOBI,
    execute_coupling_stage,
    execute_neighbor_stage,
    execute_pointwise_stage,
)
from tnfr.types import require_finite_real_scalar_epi
from tnfr.utils import angle_diff
from tnfr.utils._structural_signature import structural_proof_signature

PAIR = ("A", "B")
PREFIX = ("RA", "NUL", "UM", "IL")
PRESSURES = (3 / 16, -1 / 8)
ABS_TOL = 2e-14


def _values(graph, aliases):
    return tuple(
        get_attr(graph.nodes[n], aliases, strict=True, conv=lambda value: value)
        for n in PAIR
    )


def _forms(graph):
    return tuple(require_finite_real_scalar_epi(x) for x in _values(graph, ALIAS_EPI))


def _assert_context(graph, history):
    assert tuple(graph.nodes) == PAIR
    assert tuple(graph.edges(data=True)) == (("A", "B", {"weight": 1.0}),)
    assert graph.graph["_t"] == 0.0
    assert _values(graph, ALIAS_EPI_KIND) == ("form", "form")
    assert _values(graph, ALIAS_SOURCE_GLYPH) == (history[-1], history[-1])
    window = graph.graph["GLYPH_HYSTERESIS_WINDOW"]
    for member in PAIR:
        context = read_grammar_state(graph.nodes[member])
        assert context.history == history[-window:]
        assert context.operator_step == len(history)
        assert context.prior_coherence and context.u2_debt == 0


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


def _source(capacities):
    graph = nx.Graph()
    for i, member in enumerate(PAIR):
        graph.add_node(
            member,
            **{
                ALIAS_EPI[0]: (3 / 8, 1 / 4)[i],
                ALIAS_VF[0]: capacities[i],
                ALIAS_DNFR[0]: 2 * PRESSURES[i],
                ALIAS_THETA[0]: (1 / 4, 0.0)[i],
                ALIAS_EPI_KIND[0]: "form",
            },
        )
    graph.add_edge(*PAIR, weight=1.0)
    inject_defaults(graph)
    graph.graph.update(
        _t=0.0,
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
    _assert_context(graph, ("IL",))
    assert _forms(graph) == (3 / 8, 1 / 4)
    assert _values(graph, ALIAS_VF) == capacities
    assert _values(graph, ALIAS_THETA) == (1 / 4, 0)
    assert _values(graph, ALIAS_DNFR) == PRESSURES
    return graph


def _checkpoint(graph):
    return structural_proof_signature(
        (
            graph.graph,
            tuple(graph.nodes(data=True)),
            tuple(graph.edges(data=True)),
            hasattr(graph, "_last_operator_applied"),
            getattr(graph, "_last_operator_applied", None),
        ),
        opaque_references=(graph,),
    )


def _assert_phases(graph, gap):
    # All these preparations have circular midpoint 1/8 on the acute chart.
    expected = (1 / 8 + gap / 2, 1 / 8 - gap / 2)
    for phase, ideal in zip(_values(graph, ALIAS_THETA), expected):
        assert abs(angle_diff(phase, ideal)) <= ABS_TOL


def _approx(values):
    return pytest.approx(values, rel=0, abs=ABS_TOL)


def _prefix(graph, history, *, mean_form, gap):
    capacities = _values(graph, ALIAS_VF)
    pressures = _values(graph, ALIAS_DNFR)
    _assert_stage(execute_neighbor_stage(graph, Resonance(), PAIR), "RA")
    _assert_context(graph, history + PREFIX[:1])
    assert _forms(graph) == (mean_form,) * 2
    assert _values(graph, ALIAS_VF) == tuple(2 * c for c in capacities)
    assert _values(graph, ALIAS_DNFR) == pressures
    _assert_phases(graph, gap / 2)

    _pointwise(graph, Contraction())
    _assert_context(graph, history + PREFIX[:2])
    assert _forms(graph) == (mean_form / 2,) * 2
    assert _values(graph, ALIAS_VF) == capacities
    assert _values(graph, ALIAS_DNFR) == tuple(2 * p for p in pressures)
    _assert_phases(graph, gap / 2)

    _assert_stage(
        execute_coupling_stage(graph, Coupling(), PAIR, preserve_relations=True), "UM"
    )
    _assert_context(graph, history + PREFIX[:3])
    mixed = tuple((3 * c + other) / 4 for c, other in zip(capacities, capacities[::-1]))
    pressure_factor = 3 / 4 + abs(gap) / (16 * math.pi)
    assert _forms(graph) == (mean_form / 2,) * 2
    assert _values(graph, ALIAS_VF) == mixed
    assert _values(graph, ALIAS_DNFR) == _approx(
        [2 * p * pressure_factor for p in pressures]
    )
    _assert_phases(graph, gap / 4)

    _pointwise(graph, Coherence(), phase_locking_coefficient=0.25)
    _assert_context(graph, history + PREFIX)
    assert _forms(graph) == (mean_form / 2,) * 2
    assert _values(graph, ALIAS_VF) == mixed
    assert _values(graph, ALIAS_DNFR) == _approx(
        [p * pressure_factor for p in pressures]
    )
    _assert_phases(graph, gap / 8)


@pytest.mark.parametrize(
    "initial,first,second",
    [
        ((1 / 2, 1), (5 / 8, 7 / 8), (11 / 16, 13 / 16)),
        ((3 / 4, 1), (13 / 16, 15 / 16), (27 / 32, 29 / 32)),
    ],
)
def test_uniform_emission_maintains_form_at_two_distinct_capacity_means(
    initial, first, second
):
    graph = _source(initial)
    history = ("IL",)
    origins = ()
    gain = 1.0
    for count, (mean_form, capacity, gap, returned_form) in enumerate(
        ((5 / 16, first, 1 / 4, 9 / 32), (9 / 32, second, 1 / 32, 17 / 64)), start=1
    ):
        _prefix(graph, history, mean_form=mean_form, gap=gap)
        _pointwise(graph, Emission())
        history += PREFIX + ("AL",)
        _assert_context(graph, history)
        assert _forms(graph) == (returned_form,) * 2
        assert _values(graph, ALIAS_VF) == capacity
        assert sum(capacity) == sum(initial)
        _assert_phases(graph, gap / 8)
        gain *= 3 / 4 + gap / (16 * math.pi)
        assert _values(graph, ALIAS_DNFR) == _approx([p * gain for p in PRESSURES])
        stamps = _values(graph, ALIAS_EMISSION_TIMESTAMP)
        if count == 1:
            origins = stamps
        assert stamps == origins
        for member, origin in zip(PAIR, origins):
            data = graph.nodes[member]
            assert data["_emission_activated"] is True
            assert data["_emission_origin"] == origin
            assert data["_structural_lineage"]["origin"] == origin
            assert data["_structural_lineage"]["activation_count"] == count


def test_omitting_emission_reaches_the_resonance_form_floor():
    graph = _source((1 / 2, 1))
    history = ("IL",)
    for mean_form, gap, result in ((5 / 16, 1 / 4, 5 / 32), (5 / 32, 1 / 32, 5 / 64)):
        _prefix(graph, history, mean_form=mean_form, gap=gap)
        history += PREFIX
        assert _forms(graph) == (result,) * 2
    assert _values(graph, ALIAS_VF) == (11 / 16, 13 / 16)
    checkpoint = _checkpoint(graph)
    with pytest.raises(TNFRValueError, match="RA requires coherent source with EPI"):
        execute_neighbor_stage(graph, Resonance(), PAIR)
    assert _checkpoint(graph) == checkpoint
    _assert_context(graph, history)


def test_one_member_below_basal_capacity_rejects_joint_emission():
    graph = _source((1, 1 / 4))
    _prefix(graph, ("IL",), mean_form=5 / 16, gap=1 / 4)
    assert _values(graph, ALIAS_VF) == (13 / 16, 7 / 16)
    checkpoint = _checkpoint(graph)
    with pytest.raises(
        TNFRValueError, match="Structural frequency too low for emission"
    ):
        _pointwise(graph, Emission())
    assert _checkpoint(graph) == checkpoint
    _assert_context(graph, ("IL",) + PREFIX)
    for member in PAIR:
        assert "_structural_lineage" not in graph.nodes[member]
        assert "_emission_origin" not in graph.nodes[member]
