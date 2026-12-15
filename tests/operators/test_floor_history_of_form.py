"""The registered operators that read the history of form, on the floor rule set.

Recursivity (REMESH) mixes a form with two of its own past values and
Mutation (ZHIR) opens on a rise of form. Neither has a history to read in
the set, whose law keeps none. These tests give them one and record what
follows.

The statements on a unit alone are derived: the echo is blind to a history
sampled by the angle of the unit, and with a clock matched to the period a
kick settles at a derived share. The pair is a finite observation.
"""

import math
import warnings

import networkx as nx
import numpy as np
import pytest

from tests.operators import _floor_emission_model as model
from tests.operators._floor_echo_model import EchoModel
from tnfr.alias import get_attr, set_attr
from tnfr.constants.aliases import ALIAS_EPI, ALIAS_THETA, ALIAS_VF
from tnfr.constants.canonical import EN_MIX_FACTOR
from tnfr.dynamics.dnfr import default_compute_delta_nfr
from tnfr.dynamics.remesh_history import append_remesh_epi_history_snapshot
from tnfr.operators.coherence import Coherence
from tnfr.operators.emission import Emission
from tnfr.operators.expansion import Expansion
from tnfr.operators.grammar_types import StructuralGrammarError
from tnfr.operators.mutation import Mutation
from tnfr.operators.network_stage import execute_pointwise_stage
from tnfr.operators.preconditions import OperatorPreconditionError
from tnfr.operators.remesh import apply_network_remesh
from tnfr.research.floor_emission import prepare_floor_units

FALL = math.log(2.0)
ALONE = nx.empty_graph(1)
RAISED = np.array([model.RAISED])


def _lasting_shift(every, amount, interval=FALL / 4.0):
    """Shift of the last emission time that a kick leaves, with this echo."""

    def last_emission(kick):
        unit = EchoModel(
            ALONE, 0.0, interval=interval, every=every, intrinsic=1.0, offset=0.07
        )
        record, _state = unit.advance(RAISED, 40.0 * FALL, kick=kick)
        return record[-1][0]

    return last_emission((12.35 * FALL, 0, amount)) - last_emission(None)


def _engine_unit(form=model.RAISED):
    return prepare_floor_units(
        ALONE, coupling=0.0, sink=model.SINK, forms=(form,), boost=model.BOOST
    )


def _stage(graph, operator, node=0):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return execute_pointwise_stage(
            graph,
            operator(),
            (node,),
            compute_delta_nfr=default_compute_delta_nfr,
            require_exact_operator=True,
        )


def test_a_history_sampled_by_the_angle_of_a_unit_hides_a_kick_from_the_echo():
    """The form of a unit at a given angle is one number, whatever happened."""
    graph = _engine_unit()
    span = model.RAISED - model.SINK
    at_angle = [
        model.SINK + span * 0.5 ** ((quarter % 4) / 4.0) for quarter in range(9)
    ]
    # Nine samples at successive quarter turns, taken before or after any kick.
    for form in at_angle:
        set_attr(graph.nodes[0], ALIAS_EPI, form)
        append_remesh_epi_history_snapshot(graph)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = apply_network_remesh(graph)
    assert result.applied
    assert get_attr(graph.nodes[0], ALIAS_EPI, 0.0) == pytest.approx(
        at_angle[-1], abs=1e-12
    )


@pytest.mark.parametrize("every, share", [(4, 4.0 / 9.0), (1, 1.0 / 6.0)])
@pytest.mark.parametrize("amount", [0.02, -0.02])
def test_with_a_matched_clock_a_kick_of_a_unit_alone_settles_at_a_derived_share(
    amount, every, share
):
    """One echo a period leaves four ninths of a kick and one a sample a sixth."""
    alpha = 0.5
    if every == 4:
        assert share == pytest.approx(1.0 / (1.0 + 3.0 * alpha - alpha**2))
    kept = _lasting_shift(every, amount) / _lasting_shift(0, amount)
    assert kept == pytest.approx(share, abs=0.012)


def test_a_clock_that_does_not_match_the_period_makes_the_rhythm_irregular():
    def spread(scale):
        unit = EchoModel(ALONE, 0.0, interval=scale * FALL / 4.0, intrinsic=1.0)
        record, _state = unit.advance(RAISED, 200.0 * FALL)
        return float(np.diff([clock for clock, _units in record][-13:]).std())

    assert spread(1.0) < 1e-9
    for scale in (0.9, 1.1, 1.25):
        assert spread(scale) > 0.1 * FALL


def test_the_echo_slows_the_return_of_the_lag_of_a_pair_with_reception():
    """Eight cycles after a kick the lag is further from its rest with the echo."""
    pair, start = nx.path_graph(2), model.FLOOR + model.BOOST * np.array([0.3, 0.8])
    settle = EchoModel(
        pair, 0.3, interval=1.0, every=0, mix=EN_MIX_FACTOR, intrinsic=1.0
    )
    record, settled = settle.advance(start, 80.0)
    period = float(
        np.diff([clock for clock, units in record if 0 in units][-5:]).mean()
    )

    def error(every):
        system = EchoModel(
            pair,
            0.3,
            interval=period / 4.0,
            every=every,
            mix=EN_MIX_FACTOR,
            intrinsic=1.0,
        )
        record, _state = system.advance(
            settled, 30.0 * period, kick=(10.3 * period, 0, 0.04)
        )
        first = np.array([clock for clock, units in record if 0 in units])
        second = np.array([clock for clock, units in record if 1 in units])
        size = min(len(first), len(second))
        lag = ((second[:size] - first[:size]) / period) % 1.0
        return abs(lag[18] - 0.5)

    assert error(0) < 1e-4
    assert error(4) > 10.0 * error(0)


def _with_rise(graph, clock=1.0):
    """Give unit 0 a timestamped history that ends at its live form after a rise."""
    form = get_attr(graph.nodes[0], ALIAS_EPI, 0.0)
    graph.graph["_t"] = clock
    graph.nodes[0]["epi_time_history"] = [
        (clock - 0.1, form - model.BOOST),
        (clock, form),
    ]


def test_mutation_opens_on_a_rise_of_form_and_moves_only_the_stored_phase():
    """Its grammar context is the one the exchange of capacity already gives."""
    graph = _engine_unit(model.FLOOR)
    graph.graph["EDGE_AWARE_ENABLED"] = False
    _stage(graph, Emission)
    _with_rise(graph)
    with pytest.raises(StructuralGrammarError, match="has no handler"):
        _stage(graph, Mutation)

    _stage(graph, Coherence)
    _stage(graph, Expansion)
    _with_rise(graph)
    data = graph.nodes[0]
    before = tuple(get_attr(data, alias, 0.0) for alias in (ALIAS_EPI, ALIAS_VF))
    phase = get_attr(data, ALIAS_THETA, 0.0)
    _stage(graph, Mutation)
    assert (
        tuple(get_attr(data, alias, 0.0) for alias in (ALIAS_EPI, ALIAS_VF)) == before
    )
    assert get_attr(data, ALIAS_THETA, 0.0) != phase


def test_mutation_is_refused_while_the_form_of_a_unit_falls():
    graph = _engine_unit(model.FLOOR)
    graph.graph["EDGE_AWARE_ENABLED"] = False
    for operator in (Emission, Coherence, Expansion):
        _stage(graph, operator)
    form = get_attr(graph.nodes[0], ALIAS_EPI, 0.0)
    graph.graph["_t"] = 1.0
    graph.nodes[0]["epi_time_history"] = [(0.9, form + 0.05), (1.0, form)]
    with pytest.raises(OperatorPreconditionError, match="dEPI/dt"):
        _stage(graph, Mutation)
