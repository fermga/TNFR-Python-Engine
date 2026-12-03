"""A wound ring that loses one relation: Sense Index and default base choice.

These controls read the diagnostic and the default selector's base choice on
idealized rings, and the stored index of one retained record. No glyph, stage,
batch or grammar executes. The expected values are closed forms in the
documented default weights and cuts, written here as independent literals and
not read back from the functions under test.

Each reading after ``graph.remove_edge`` relies on the graph-owned cache
invalidation that ``tests/test_cache_ownership_and_invalidation.py`` owns. The
detached reader keeps no cache, and every cached reading is compared with it.
"""

import json
import math
from xml.etree import ElementTree

import networkx as nx
import pytest

from tests.operators.test_acquired_triangle_evidence import (
    CUTS,
    A,
    B,
    C,
    _authenticated,
)
from tnfr.alias import get_attr
from tnfr.config.defaults_core import SELECTOR_THRESHOLD_DEFAULTS
from tnfr.constants.aliases import ALIAS_SI
from tnfr.dynamics.selectors import DefaultGlyphSelector
from tnfr.metrics import sense_index

ALPHA = math.pi / (math.pi + 1.0)
BETA = math.pi / (math.pi + 1.0) ** 2
GAMMA = 1.0 / (math.pi + 1.0) ** 2
SI_HI, SI_LO, DNFR_HI = 0.5, 0.25, 0.133
OUTSIDE = "outside"
RING_SIZES = [5, 6, 7, 8]
# Each index is a sum of three terms of order one: a few units in the last
# place cover the rounding of the two readers and of the closed forms.
ROUNDING = 1e-15


def _ring(n, capacities, pressures):
    graph = nx.cycle_graph(n)
    for node in graph:
        graph.nodes[node].update(
            EPI=0.3,
            theta=2.0 * math.pi * node / n,
            nu_f=capacities[node],
            delta_nfr=pressures[node],
        )
    return graph


def _population(n, relative_capacity, relative_pressure=0.1):
    """Equal ring members plus one outside node that holds both maxima.

    The outside node only supplies the two population maxima of the index. Its
    phase and form are not a preparation for a Coupling stage.
    """
    graph = _ring(n, [relative_capacity] * n, [relative_pressure] * n)
    graph.add_node(OUTSIDE, EPI=0.3, theta=0.0, nu_f=1.0, delta_nfr=1.0)
    return graph


def _band_floor(relative_pressure):
    """Relative capacity at which an aligned member reaches the Coherence cut."""
    return (SI_HI - BETA - GAMMA * (1.0 - relative_pressure)) / ALPHA


def _band_width(n):
    return 2.0 / (n * (math.pi + 1.0))


def _base_choices(graph, n):
    """Stored index, checked against the cache-free reader, then base choices."""
    sense_index.compute_Si(graph, inplace=True)
    detached = sense_index.observe_sense_index(graph, tuple(graph))
    for node in graph:
        stored = get_attr(graph.nodes[node], ALIAS_SI)
        assert stored == pytest.approx(detached[node], abs=ROUNDING, rel=0)
    selector = DefaultGlyphSelector()
    unprepared = tuple(selector(graph, node) for node in range(n))
    selector.prepare(graph, tuple(graph))
    assert tuple(selector(graph, node) for node in range(n)) == unprepared
    return unprepared


def test_default_weights_and_cuts_are_the_documented_literals():
    assert sense_index.get_Si_weights(nx.Graph()) == pytest.approx(
        (ALPHA, BETA, GAMMA), abs=2e-16, rel=0
    )
    assert SELECTOR_THRESHOLD_DEFAULTS["si_hi"] == SI_HI
    assert SELECTOR_THRESHOLD_DEFAULTS["si_lo"] == SI_LO
    assert SELECTOR_THRESHOLD_DEFAULTS["dnfr_hi"] == DNFR_HI


@pytest.mark.parametrize("n", RING_SIZES)
@pytest.mark.parametrize("first", [-1, 1])
@pytest.mark.parametrize("scalar", [False, True])
def test_a_lost_relation_lowers_the_index_at_its_two_endpoints_only(
    n, first, scalar, monkeypatch
):
    if scalar:
        monkeypatch.setattr(sense_index, "np", None)
    capacities = [0.2 + 0.05 * node for node in range(n)]
    pressures = [0.03 * (node + 1) for node in range(n)]
    graph = _ring(n, capacities, pressures)
    members = tuple(graph)
    endpoints = (first % n, (first + 1) % n)

    intact = sense_index.observe_sense_index(graph, members)
    intact_bulk = sense_index.compute_Si(graph, inplace=False)
    for node in members:
        closed_form = (
            ALPHA * capacities[node] / max(capacities)
            + BETA
            + GAMMA * (1.0 - pressures[node] / max(pressures))
        )
        assert intact[node] == pytest.approx(closed_form, abs=ROUNDING, rel=0)
        assert intact_bulk[node] == pytest.approx(closed_form, abs=ROUNDING, rel=0)

    graph.remove_edge(*endpoints)
    cut = sense_index.observe_sense_index(graph, members)
    cut_bulk = sense_index.compute_Si(graph, inplace=False)
    for node in members:
        if node in endpoints:
            drop = BETA * 2.0 / n
            assert intact[node] - cut[node] == pytest.approx(drop, abs=ROUNDING, rel=0)
        else:
            # Same neighbors, same maxima: the detached reading is unchanged.
            drop = 0.0
            assert cut[node] == intact[node]
        assert intact_bulk[node] - cut_bulk[node] == pytest.approx(
            drop, abs=ROUNDING, rel=0
        )


def test_three_members_are_outside_the_identity():
    """With three members the neighbors oppose the member and the index rises."""
    graph = _ring(3, [0.2, 0.25, 0.3], [0.03, 0.06, 0.09])
    members = tuple(graph)
    intact = sense_index.observe_sense_index(graph, members)
    graph.remove_edge(0, 2)
    cut = sense_index.observe_sense_index(graph, members)
    assert cut[1] == intact[1]
    for node in (0, 2):
        assert cut[node] - intact[node] == pytest.approx(
            BETA / 3.0, abs=ROUNDING, rel=0
        )


@pytest.mark.parametrize("n", RING_SIZES)
@pytest.mark.parametrize("position", [0.05, 0.5, 0.95])
def test_inside_the_band_only_the_two_endpoints_change_base_choice(n, position):
    graph = _population(n, _band_floor(0.1) + position * _band_width(n))
    assert _base_choices(graph, n) == ("IL",) * n
    graph.remove_edge(0, n - 1)
    assert _base_choices(graph, n) == ("RA",) + ("IL",) * (n - 2) + ("RA",)


@pytest.mark.parametrize("n", RING_SIZES)
def test_below_the_band_members_choose_resonance_whether_or_not_intact(n):
    graph = _population(n, _band_floor(0.1) - 0.05)
    assert _base_choices(graph, n) == ("RA",) * n
    graph.remove_edge(0, n - 1)
    assert _base_choices(graph, n) == ("RA",) * n


@pytest.mark.parametrize("n", RING_SIZES)
def test_far_below_the_band_the_endpoints_fall_to_the_low_branch(n):
    # Intact index 0.281; a loss takes the endpoints to or below the lower cut.
    graph = _population(n, 0.06)
    assert _base_choices(graph, n) == ("RA",) * n
    graph.remove_edge(0, n - 1)
    assert _base_choices(graph, n) == ("ZHIR",) + ("RA",) * (n - 2) + ("ZHIR",)


@pytest.mark.parametrize("n", RING_SIZES)
@pytest.mark.parametrize("equal_capacities", [False, True])
def test_above_the_band_no_member_answers_the_loss(n, equal_capacities):
    capacity = 1.0 if equal_capacities else _band_floor(0.1) + 1.05 * _band_width(n)
    graph = _population(n, capacity)
    assert _base_choices(graph, n) == ("IL",) * n
    graph.remove_edge(0, n - 1)
    assert _base_choices(graph, n) == ("IL",) * n


@pytest.mark.parametrize(("relative_pressure", "answer"), [(0.13, "RA"), (0.14, "NAV")])
def test_resonance_at_the_endpoints_needs_low_relative_pressure(
    relative_pressure, answer
):
    n = 6
    capacity = _band_floor(relative_pressure) + 0.5 * _band_width(n)
    graph = _population(n, capacity, relative_pressure)
    assert _base_choices(graph, n) == ("IL",) * n
    graph.remove_edge(0, n - 1)
    assert _base_choices(graph, n) == (answer,) + ("IL",) * (n - 2) + (answer,)


@pytest.mark.parametrize("n", RING_SIZES)
def test_the_holder_of_the_capacity_maximum_does_not_answer(n):
    graph = _population(n, _band_floor(0.1) + 0.5 * _band_width(n))
    graph.nodes[0]["nu_f"] = 1.0
    assert _base_choices(graph, n) == ("IL",) * n
    graph.remove_edge(0, 1)
    assert _base_choices(graph, n) == ("IL", "RA") + ("IL",) * (n - 2)


@pytest.mark.parametrize("n", [6, 7])
def test_a_member_holding_only_the_pressure_maximum_chooses_transition(n):
    """Its index has no pressure term, so its Coherence cut asks more capacity."""
    cut = (SI_HI - BETA) / ALPHA
    assert (
        _band_floor(0.1) < cut - 0.01 < cut + 0.005 < _band_floor(0.1) + _band_width(6)
    )
    for capacity, choice in ((cut - 0.01, "NAV"), (cut + 0.005, "IL")):
        graph = _population(n, capacity)
        graph.nodes[OUTSIDE]["delta_nfr"] = 0.1
        graph.nodes[0]["delta_nfr"] = 1.0
        assert _base_choices(graph, n) == (choice,) + ("IL",) * (n - 1)
        # A loss at one of its relations: Transition, never Resonance.
        graph.remove_edge(0, 1)
        assert _base_choices(graph, n)[0] == "NAV"


def test_retained_triangle_record_shows_the_endpoint_locality():
    """Read-only: stored indices and form changes of the four-support record."""
    (case,) = ElementTree.fromstring(_authenticated("result.xml")).findall(
        ".//testcase"
    )
    arms = {
        item.attrib["name"]: json.loads(item.attrib["value"])
        for item in case.findall("./properties/property")
        if item.attrib["name"] in CUTS
    }
    assert list(arms) == list(CUTS)
    intact = arms["intact"]["native_cuts"][0]["stored_si"]
    changes = []
    for name, removed in CUTS.items():
        arm = arms[name]
        assert arm["response"]["visits"] == [[A, "RA"], [B, "IL"], [C, "RA"]]
        before = arm["native_cuts"][0]["state"]["state"]
        after = arm["native_cuts"][-1]["state"]["state"]
        assert before[A]["epi"] != after[A]["epi"]
        assert before[C]["epi"] != after[C]["epi"]
        assert before[B]["epi"] == after[B]["epi"]
        stored = arm["native_cuts"][0]["stored_si"]
        assert 0.29 < stored[A] < 0.38 and 0.29 < stored[C] < 0.38
        for node in (A, B, C):
            if node in removed:
                assert stored[node] != intact[node]
                changes.append(stored[node] - intact[node])
            else:
                assert stored[node] == intact[node]
    assert len(changes) == 6
    assert -0.0076 < min(changes) and max(changes) < 0.0074
    assert min(changes) < 0.0 < max(changes)
