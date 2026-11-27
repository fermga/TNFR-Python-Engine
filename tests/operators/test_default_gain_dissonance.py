"""Repeat a pressure-triggered joint OZ using the engine's configured default gain."""

import math

import pytest

from tests.operators import test_pressure_requested_dissonance as decision
from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tnfr.constants.aliases import ALIAS_DNFR
from tnfr.errors import TNFRValueError
from tnfr.operators import Resonance, execute_pressure_requested_dissonance
from tnfr.operators.factor_contracts import resolve_runtime_operator_factors
from tnfr.operators.network_stage import execute_neighbor_stage
from tnfr.types import Glyph

MEAN = 205 / 512
PAIR = renewal.PAIR
# S = both omit, E = both request, A = A alone requests the joint stage.
VOTES = {"S": (False, False), "E": (True, True), "A": (True, False)}


def _prepare(mean, half_difference, neutral):
    pressures = (mean - half_difference, mean + half_difference)
    forms = (mean, mean)
    graph = renewal._prepare(forms, pressures, 0.5)
    factors = graph.graph["GLYPH_FACTORS"]
    if not neutral:
        # Remove only the preceding fixture's override. OZ resolves its
        # ordinary configured default at execution, without a fitted value.
        del factors["OZ_dnfr_factor"]
    resolved = resolve_runtime_operator_factors(factors, Glyph.OZ, graph.graph)
    gain = 7 / 6 if neutral else (math.pi + 1) / math.pi
    assert resolved["OZ_dnfr_factor"] == gain
    return graph, forms, pressures, gain


def _verify_opportunity(graph, pressures, mark, word, gain):
    old_counts = [len(graph.nodes[n].get("_oz_propagation", ())) for n in PAIR]
    before = renewal._checkpoint(graph) if mark == "S" else None
    result = execute_pressure_requested_dissonance(graph, PAIR, request_below=0.4)
    assert result.targets == PAIR and result.request_below == 0.4
    assert result.pressures == renewal._close(pressures)
    assert result.requests == VOTES[mark]
    if mark == "S":
        assert result.stage_result is None
        assert renewal._checkpoint(graph) == before
        renewal._context(graph, word, 0)
        return word, 0

    renewal._stage(result.stage_result, "OZ")
    word += ("OZ",)
    renewal._context(graph, word, 1)
    for i, recipient in enumerate(PAIR):
        j = 1 - i
        arrivals = graph.nodes[recipient]["_oz_propagation"][old_counts[i] :]
        assert len(arrivals) == 1
        assert arrivals[0]["from_node"] == PAIR[j]
        assert arrivals[0]["magnitude"] == renewal._close((gain - 1) * pressures[j])
    return word, 1


def _trajectory(mean, half_difference, neutral, marks):
    graph, forms, pressures, gain = _prepare(mean, half_difference, neutral)
    word = ("IL",)
    executions = 0
    growth = 0.75 * (2 * gain - 1)
    for completed, mark in enumerate(marks, start=1):
        entering_mean = renewal._resonate(graph, forms, pressures, 0.5, word)
        word, debt = _verify_opportunity(graph, pressures, mark, word + ("RA",), gain)
        executions += int(mark != "S")
        omissions = completed - executions
        # The frozen word predicts the mean from cumulative counts. Both
        # actions contract the signed half-difference by 3/4.
        new_mean = mean * growth**executions * 0.75**omissions
        new_difference = half_difference * 0.75**completed
        pressures = (new_mean - new_difference, new_mean + new_difference)
        forms = tuple((entering_mean + p) / 2 for p in pressures)
        word = decision._complete_round(
            graph, word, debt, completed - 1, entering_mean / 2, forms, pressures
        )
    return graph


@pytest.mark.parametrize(
    "half_difference,neutral,marks",
    [
        (0.0, False, "SEESESEESESE"),
        (1 / 512, False, "ASESESEESESE"),
        (0.0, True, "SEEEEEEEEEEE"),
    ],
    ids=("uniform-default", "split-default", "uniform-neutral"),
)
def test_default_gain_recurrence(half_difference, neutral, marks):
    _trajectory(MEAN, half_difference, neutral, marks)


def test_wide_pressure_difference_refuses_next_resonance():
    # The former neutral-gain split still emits once. Its stronger member
    # now exceeds RA's pressure ceiling before the second round.
    graph = _trajectory(13 / 32, 1 / 32, False, "A")
    p_a, p_b = renewal._values(graph, ALIAS_DNFR)
    assert p_a < 0.5 < p_b
    forms = renewal._forms(graph)
    assert min(forms) > 0.1 and max(forms) < 0.5
    before = renewal._checkpoint(graph)
    with pytest.raises(
        TNFRValueError, match="RA requires controlled dissonance"
    ) as error:
        execute_neighbor_stage(graph, Resonance(), PAIR)
    assert error.value.context == {"dnfr": p_b, "max_dissonance": 0.5}
    assert renewal._checkpoint(graph) == before
    assert graph.graph["_t"] == 1
