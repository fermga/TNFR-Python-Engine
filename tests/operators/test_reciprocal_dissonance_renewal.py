"""Pressure renewal by local and propagated Dissonance before held Emission."""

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
from tnfr.operators import Coherence, Contraction, Coupling, Dissonance, Resonance
from tnfr.operators.emission_episode import execute_emission_episode
from tnfr.operators.grammar_debt import read_grammar_state
from tnfr.operators.network_stage import (
    TWO_PHASE_JACOBI,
    execute_coupling_stage,
    execute_dissonance_stage,
    execute_neighbor_stage,
    execute_pointwise_stage,
)
from tnfr.operators.preconditions import OperatorPreconditionError
from tnfr.types import require_finite_real_scalar_epi
from tnfr.utils._structural_signature import structural_proof_signature

PAIR = ("A", "B")
WORD = ("RA", "OZ", "NUL", "UM", "IL", "AL")
BOX_FORMS = (3 / 8, 21 / 64)
BOX_PRESSURES = (21 / 64, 3 / 8)
OTHER_FORMS = (3 / 8, 1 / 4)


def _close(values):
    return pytest.approx(values, rel=0.0, abs=2e-15)


def _values(graph, aliases):
    return tuple(
        get_attr(graph.nodes[node], aliases, strict=True, conv=lambda value: value)
        for node in PAIR
    )


def _forms(graph):
    return tuple(require_finite_real_scalar_epi(x) for x in _values(graph, ALIAS_EPI))


def _stage(result, glyph):
    assert (result.schedule, result.glyph, result.nodes_processed) == (
        TWO_PHASE_JACOBI,
        glyph,
        len(PAIR),
    )


def _pointwise(graph, operator, **options):
    result = execute_pointwise_stage(
        graph, operator, PAIR, require_exact_operator=True, **options
    )
    _stage(result, operator.glyph.value)


def _context(graph, word, debt):
    window = graph.graph["GLYPH_HYSTERESIS_WINDOW"]
    for node in PAIR:
        state = read_grammar_state(graph.nodes[node])
        assert state.history == word[-window:]
        assert (state.operator_step, state.prior_coherence, state.u2_debt) == (
            len(word),
            True,
            debt,
        )
    assert _values(graph, ALIAS_THETA) == (0.0, 0.0)
    assert tuple(graph.edges(data=True)) == (("A", "B", {"weight": 1.0}),)


def _prepare(forms, pressures, capacity, threshold=None, *, initial_clock=0.0):
    graph = nx.Graph()
    for node, form, pressure in zip(PAIR, forms, pressures, strict=True):
        graph.add_node(
            node,
            **{
                ALIAS_EPI[0]: form,
                ALIAS_DNFR[0]: 2 * pressure,
                ALIAS_VF[0]: capacity,
                ALIAS_THETA[0]: 0.0,
                ALIAS_EPI_KIND[0]: "form",
                ALIAS_DEPI[0]: 0.0,
                ALIAS_D2EPI[0]: 0.0,
            },
        )
    graph.add_edge(*PAIR, weight=1.0)
    inject_defaults(graph)
    graph.graph.update(
        _t=initial_clock,
        DT_MIN=0.0,
        INTEGRATOR_METHOD="euler",
        GAMMA={"type": "none"},
        use_extended_dynamics=False,
        RANDOM_SEED=83,
        GRAMMAR_CANON={"enabled": True},
        GRAMMAR_REJECTION_MODE="raise",
        VALIDATE_OPERATOR_PRECONDITIONS=True,
        EDGE_AWARE_ENABLED=True,
        CLIP_MODE="hard",
        EPI_MIN=-1.0,
        EPI_MAX=1.0,
        OZ_NOISE_MODE=False,
        UM_BIDIRECTIONAL=True,
        UM_FUNCTIONAL_LINKS=False,
        UM_SYNC_VF=True,
        UM_STABILIZE_DNFR=True,
    )
    if threshold is not None:
        graph.graph["OZ_MIN_PROPAGATION"] = threshold
    else:
        assert graph.graph.get("OZ_MIN_PROPAGATION", 0.05) == 0.05
    factors = graph.graph["GLYPH_FACTORS"]
    factors.pop("NUL_densification_factor", None)
    factors.update(
        RA_epi_diff=0.5,
        RA_vf_amplification=1.0,
        RA_phase_coupling=0.25,
        OZ_dnfr_factor=7 / 6,
        NUL_scale=0.5,
        UM_theta_push=0.5,
        UM_vf_sync=0.25,
        UM_dnfr_reduction=0.25,
        IL_dnfr_factor=0.5,
        AL_boost=0.125,
    )
    _pointwise(graph, Coherence(), phase_locking_coefficient=0.0)
    assert _values(graph, ALIAS_DNFR) == pressures
    _context(graph, ("IL",), 0)
    return graph


def _resonate(graph, forms, pressures, capacity, word):
    _stage(execute_neighbor_stage(graph, Resonance(), PAIR), "RA")
    mean = sum(forms) / 2
    assert _forms(graph) == _close((mean, mean))
    assert _values(graph, ALIAS_DNFR) == _close(pressures)
    assert _values(graph, ALIAS_VF) == (2 * capacity,) * 2
    _context(graph, word + ("RA",), 0)
    return mean


def _oz(graph, pressures, word, propagate, sends, local):
    prior_events = len(graph.graph.get("_oz_propagation_events", ()))
    prior_incoming = [len(graph.nodes[n].get("_oz_propagation", ())) for n in PAIR]
    _stage(
        execute_dissonance_stage(
            graph,
            Dissonance(),
            PAIR,
            propagate_to_network=propagate,
            propagation_mode="phase_weighted",
        ),
        "OZ",
    )
    _context(graph, word + ("RA", "OZ"), 1)
    increments = tuple(abs(x - p) for x, p in zip(local, pressures, strict=True))
    events = graph.graph.get("_oz_propagation_events", ())[prior_events:]
    assert len(events) == (2 if propagate else 0)
    merged = []
    for i, node in enumerate(PAIR):
        j = 1 - i
        if propagate:
            assert events[i]["source"] == node
            assert events[i]["magnitude"] == _close(increments[i])
            assert events[i]["affected_nodes"] == ([PAIR[j]] if sends[i] else [])
        arrivals = graph.nodes[node].get("_oz_propagation", ())[prior_incoming[i] :]
        assert len(arrivals) == int(sends[j])
        if sends[j]:
            event = arrivals[0]
            assert event["from_node"] == PAIR[j]
            assert event["phase_weight"] == event["coupling_weight"] == 1
            assert event["magnitude"] == _close(increments[j])
        merged.append(local[i] + (increments[j] if sends[j] else 0))
    assert _values(graph, ALIAS_DNFR) == _close(merged)
    return merged


def _prefix(graph, forms, pressures, capacity, word, *, propagate, sends):
    mean = _resonate(graph, forms, pressures, capacity, word)
    local = tuple(7 * p / 6 for p in pressures)
    merged = _oz(graph, pressures, word, propagate, sends, local)
    _pointwise(graph, Contraction())
    _context(graph, word + WORD[:3], 1)
    assert _values(graph, ALIAS_DNFR) == _close(tuple(2 * p for p in merged))
    _stage(
        execute_coupling_stage(graph, Coupling(), PAIR, preserve_relations=True), "UM"
    )
    _context(graph, word + WORD[:4], 1)
    assert _values(graph, ALIAS_DNFR) == _close(tuple(1.5 * p for p in merged))
    _pointwise(graph, Coherence(), phase_locking_coefficient=0.25)
    _context(graph, word + WORD[:5], 0)
    returned = tuple(3 * p / 4 for p in merged)
    assert _forms(graph) == _close((mean / 2,) * 2)
    assert _values(graph, ALIAS_DNFR) == _close(returned)
    assert _values(graph, ALIAS_VF) == (capacity,) * 2
    return mean / 2, returned


def _episode(graph):
    return execute_emission_episode(graph, PAIR, duration=1, method="euler", n_jobs=1)


def _complete(graph, base, pressures, capacity, word, start):
    assert graph.graph["_t"] == start
    episode = _episode(graph)
    rates = tuple(capacity * p for p in pressures)
    forms = tuple(base + r for r in rates)
    assert episode.nodes == episode.targets == PAIR
    assert (episode.start_time, episode.final_time) == (start, start + 1)
    assert graph.graph["_t"] == start + 1
    assert episode.exact_rates == _close(rates)
    assert episode.effective_boosts == _close(rates)
    assert episode.exact_epi_before == _close((base,) * 2)
    assert episode.exact_epi_after == _close(forms)
    assert _forms(graph) == _close(forms)
    assert _values(graph, ALIAS_DNFR) == _close(pressures)
    flow = episode.flow_result
    assert flow.all_positive_flow_intervals_binary64_held_pressure_identified
    assert flow.positive_flow_interval_indices == (0,)
    assert flow.pressure_refresh_callback_invocations == 0
    _context(graph, word + WORD, 0)
    for node in PAIR:
        assert graph.nodes[node]["_structural_lineage"]["activation_count"] == start + 1
    return forms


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


@pytest.mark.parametrize("propagate", [True, False], ids=["propagated", "local-only"])
def test_renewal_or_first_refused_dissonance(propagate):
    forms, pressures = BOX_FORMS, BOX_PRESSURES
    graph = _prepare(forms, pressures, 0.5)
    word = ("IL",)
    for start in range(2 if propagate else 6):
        base, pressures = _prefix(
            graph,
            forms,
            pressures,
            0.5,
            word,
            propagate=propagate,
            sends=(propagate, propagate),
        )
        forms = _complete(graph, base, pressures, 0.5, word, start)
        word += WORD
        scale = 1 if propagate else (7 / 8) ** (start + 1)
        assert sum(_values(graph, ALIAS_DNFR)) / 2 == _close(45 / 128 * scale)
        if propagate:
            assert sum(_forms(graph)) / 2 == _close(45 / 128)
            assert pressures[1] - pressures[0] == _close(
                3 / 64 * (3 / 4) ** (start + 1)
            )
    if propagate:
        assert _forms(graph) == _close((1413 / 4096, 1467 / 4096))
    else:
        mean = _resonate(graph, forms, pressures, 0.5, word)
        assert mean == _close(12291705 / 67108864)
        before = _checkpoint(graph)
        with pytest.raises(
            OperatorPreconditionError, match="Configured EPI floor not met"
        ) as error:
            execute_dissonance_stage(
                graph, Dissonance(), PAIR, propagate_to_network=False
            )
        assert error.value.operator == "Dissonance"
        assert _checkpoint(graph) == before
        _context(graph, word + ("RA",), 0)
        assert graph.graph["_t"] == 6


@pytest.mark.parametrize(
    "threshold,sends,returned",
    [
        (1 / 64, (True, True), (27 / 256, 45 / 256)),
        (3 / 128, (False, True), (27 / 256, 21 / 128)),
    ],
    ids=["equality-transmits", "one-sided"],
)
def test_threshold_selects_each_oz_source(threshold, sends, returned):
    pressures = (3 / 32, 3 / 16)
    graph = _prepare(OTHER_FORMS, pressures, 1.0, threshold)
    word = ("IL",)
    base, pressures = _prefix(
        graph, OTHER_FORMS, pressures, 1.0, word, propagate=True, sends=sends
    )
    assert graph.graph["_oz_propagation_events"][0]["magnitude"] == 1 / 64
    assert _values(graph, ALIAS_DNFR) == returned
    _complete(graph, base, pressures, 1.0, word, 0)


@pytest.mark.parametrize("propagate", [True, False], ids=["rescued", "local-refusal"])
def test_signed_source_requires_received_pressure_for_joint_emission(propagate):
    pressures = (-3 / 128, 3 / 16)
    graph = _prepare(OTHER_FORMS, pressures, 1.0, 1 / 64)
    word = ("IL",)
    base, pressures = _prefix(
        graph,
        OTHER_FORMS,
        pressures,
        1.0,
        word,
        propagate=propagate,
        sends=(False, propagate),
    )
    if propagate:
        forms = _complete(graph, base, pressures, 1.0, word, 0)
        assert forms == (163 / 1024, 41 / 128)
    else:
        before = _checkpoint(graph)
        with pytest.raises(ValueError, match="targets require positive held form rate"):
            _episode(graph)
        assert _checkpoint(graph) == before
        _context(graph, word + WORD[:5], 0)
        assert graph.graph["_t"] == 0


def test_near_zero_seed_sends_its_actual_change():
    pressures = (-(2**-30), 3 / 16)
    graph = _prepare(OTHER_FORMS, pressures, 1.0, 1 / 64)
    word = ("IL",)
    _resonate(graph, OTHER_FORMS, pressures, 1.0, word)
    _oz(graph, pressures, word, True, (True, True), (0.1, 7 / 32))
    assert graph.graph["_oz_propagation_events"][0]["magnitude"] == 0.1 + 2**-30
    assert graph.graph["_t"] == 0
