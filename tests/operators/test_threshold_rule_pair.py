"""A local threshold rule on the default form row: one unit and a pair.

The model keeps form, capacity and conductances. Between events each form
follows the default form row with its form term alone. A node of zero
capacity is a held source. When the form of a unit reaches its threshold it
is translated by minus the threshold. Nothing else is read or written.

The tests tie the flow to the engine's default pressure, then check the
derived period of one unit, the derived growth of a small firing lead of two
equal units and the observed alternation and locking range. The event rule
lives in this module: no engine operator, selector or grammar rule runs.
"""

import math

import networkx as nx
import numpy as np
import pytest

from tnfr.alias import get_attr, set_attr
from tnfr.constants import inject_defaults
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_EPI, ALIAS_THETA, ALIAS_VF
from tnfr.dynamics.dnfr import default_compute_delta_nfr
from tnfr.dynamics.integrators import update_epi_via_nodal_equation

THRESHOLD = 1.0


class Pair:
    """Two units, each on a held source, joined by one relation.

    ``coupling`` is the conductance between the units over the conductance
    to a source. Rates are capacity times the form weight.
    """

    def __init__(self, coupling, source, rates=(1.0, 1.0)):
        drive, pull = 1.0 / (1.0 + coupling), coupling / (1.0 + coupling)
        first, second = rates
        generator = np.array(
            [
                [-first * (drive + pull), first * pull],
                [second * pull, -second * (drive + pull)],
            ]
        )
        forcing = np.array([first * drive * source, second * drive * source])
        self.fixed = np.linalg.solve(generator, -forcing)
        self.values, self.vectors = np.linalg.eig(generator)
        self.inverse = np.linalg.inv(self.vectors)

    def flow(self, state, time):
        modes = self.inverse @ (state - self.fixed)
        return (self.vectors @ (modes * np.exp(self.values * time))).real + self.fixed

    def event(self, state):
        """Advance to the first threshold crossing and translate that form."""
        late = 0.05
        while max(self.flow(state, late)) < THRESHOLD:
            late *= 2.0
        early = 0.0
        for _ in range(70):
            middle = 0.5 * (early + late)
            if max(self.flow(state, middle)) >= THRESHOLD:
                late = middle
            else:
                early = middle
        after = self.flow(state, late)
        unit = int(np.argmax(after))
        after[unit] -= THRESHOLD
        return late, unit, after

    def run(self, state, events):
        state = np.array(state, dtype=float)
        clock, record = 0.0, []
        for _ in range(events):
            elapsed, unit, state = self.event(state)
            clock += elapsed
            record.append((clock, unit, state.copy()))
        return record

    def next_lead(self, lead):
        """Lead of the first unit at two successive resets of the second."""
        record = self.run((lead, 0.0), 2)
        assert [unit for _clock, unit, _state in record] == [0, 1]
        return record[-1][2][0] - record[-1][2][1]


def growth(coupling, ratio):
    """Derived factor of a small lead per cycle; ``ratio`` is X over x*."""
    return (
        (1.0 + coupling * ratio)
        * (1.0 - ratio) ** (2.0 * coupling + 1.0)
        / (1.0 - ratio - coupling * ratio)
    )


def test_the_flow_is_the_default_pressure_with_its_form_term_alone():
    """Sources are zero-capacity nodes; the engine holds them and pulls units."""
    level, to_source, between = 2.0, 1.5, 0.6
    forms = {"s1": level, "s2": level, "u1": 0.3, "u2": 0.7}
    capacity = {"s1": 0.0, "s2": 0.0, "u1": 0.8, "u2": 0.8}
    graph = nx.Graph()
    graph.add_nodes_from(forms)
    graph.add_edge("s1", "u1", weight=to_source)
    graph.add_edge("s2", "u2", weight=to_source)
    graph.add_edge("u1", "u2", weight=between)
    inject_defaults(graph)
    graph.graph["DNFR_WEIGHTS"] = {"phase": 0.0, "epi": 1.0, "vf": 0.0, "topo": 0.0}
    for node in graph:
        set_attr(graph.nodes[node], ALIAS_EPI, forms[node])
        set_attr(graph.nodes[node], ALIAS_VF, capacity[node])
        set_attr(graph.nodes[node], ALIAS_THETA, 0.0)

    default_compute_delta_nfr(graph)
    total = to_source + between
    expected = {
        "u1": (to_source * level + between * forms["u2"]) / total - forms["u1"],
        "u2": (to_source * level + between * forms["u1"]) / total - forms["u2"],
    }
    for node, value in expected.items():
        assert get_attr(graph.nodes[node], ALIAS_DNFR, 0.0) == pytest.approx(value)

    update_epi_via_nodal_equation(graph, dt=0.125, method="euler")
    for node in ("s1", "s2"):
        assert get_attr(graph.nodes[node], ALIAS_EPI, 0.0) == level
    for node, value in expected.items():
        assert get_attr(graph.nodes[node], ALIAS_EPI, 0.0) == pytest.approx(
            forms[node] + 0.125 * capacity[node] * value
        )


@pytest.mark.parametrize("source", [1.25, 2.0, 5.0])
@pytest.mark.parametrize("rate", [0.5, 1.0, 3.0])
def test_one_unit_fires_at_a_rate_proportional_to_its_capacity(source, rate):
    alone = Pair(0.0, source, rates=(rate, rate))
    elapsed, _unit, after = alone.event(np.array([0.0, -5.0]))
    assert after[0] == pytest.approx(0.0, abs=1e-12)
    assert elapsed == pytest.approx(math.log(source / (source - THRESHOLD)) / rate)


@pytest.mark.parametrize(
    "coupling, source",
    [(0.05, 2.0), (0.5, 2.0), (0.9, 2.0), (0.3, 1.5), (2.0, 5.0)],
)
def test_a_small_lead_of_two_equal_units_grows_by_the_derived_factor(coupling, source):
    ratio = THRESHOLD / source
    assert coupling * ratio < 1.0 - ratio
    pair = Pair(coupling, source)
    lead = 1e-7
    measured = pair.next_lead(lead) / lead
    assert measured == pytest.approx(growth(coupling, ratio), rel=1e-4)
    assert measured > 1.0

    # Together the two units fire at the period of one unit times 1 + coupling.
    together = pair.run((0.0, 0.0), 1)[0][0]
    assert together == pytest.approx((1.0 + coupling) * math.log(1.0 / (1.0 - ratio)))


def test_the_derived_factor_exceeds_one_on_the_admissible_domain():
    for ratio in np.linspace(0.02, 0.98, 49):
        limit = (1.0 - ratio) / ratio
        for share in np.linspace(0.01, 0.99, 50):
            assert growth(share * limit, ratio) > 1.0


@pytest.mark.parametrize("coupling", [0.5, 0.9])
def test_two_equal_units_settle_into_alternation(coupling):
    pair = Pair(coupling, 2.0)
    settled = []
    for start in (0.02, 0.5, 0.98):
        lead = start
        for _ in range(600):
            lead = pair.next_lead(lead)
        settled.append(lead)
    assert max(settled) - min(settled) < 1e-9

    record = pair.run((settled[0], 0.0), 4)
    period = record[3][0] - record[1][0]
    assert (record[2][0] - record[1][0]) / period == pytest.approx(0.5, abs=1e-9)
    assert period > (1.0 + coupling) * math.log(2.0)

    step = 1e-6
    slope = (pair.next_lead(settled[0] + step) - pair.next_lead(settled[0] - step)) / (
        2.0 * step
    )
    assert 0.0 < slope < 1.0


def _fires_equally(coupling, detuning):
    record = Pair(coupling, 2.0, rates=(1.0 + detuning, 1.0)).run((0.5, 0.0), 1600)
    tail = record[800:]
    first = sum(1 for _clock, unit, _state in tail if unit == 0)
    return abs(2 * first - len(tail)) <= 1


def test_unequal_units_lock_only_above_a_coupling_that_grows_with_detuning():
    assert _fires_equally(0.9, 0.03)
    assert not _fires_equally(0.9, 0.12)
    assert not _fires_equally(0.2, 0.03)
    assert _fires_equally(0.2, 0.002)
