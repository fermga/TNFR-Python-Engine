"""Round-section predictions for the aligned pair and their boundaries."""

import json
import math
from fractions import Fraction

import pytest

from tests.operators import test_pressure_requested_dissonance as supplied
from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_VF
from tnfr.glyph_history import push_glyph
from tnfr.operators import execute_resonance_with_dissonance_decision
from tnfr.operators.grammar_debt import read_grammar_state
from tnfr.operators.grammar_types import StructuralGrammarError

PAIR = renewal.PAIR
MEAN_FORM = 3 / 8
MEAN_PRESSURE = 205 / 512
SPREAD = 1 / 512
FLAT_FORMS = (MEAN_FORM, MEAN_FORM)
SPLIT_FORMS = (11 / 32, 13 / 32)
SPLIT_PRESSURES = (MEAN_PRESSURE - SPREAD, MEAN_PRESSURE + SPREAD)
CUT = 0.4
Q = 3 / 4


def _prepare(forms, pressures):
    graph = renewal._prepare(forms, pressures, capacity=0.5)
    # The preparation helper normally supplies a neutralizing gain.
    del graph.graph["GLYPH_FACTORS"]["OZ_dnfr_factor"]
    return graph


def _projection(forms, pressures):
    low, high = sorted(pressures)
    return (sum(forms) / 2, (low + high) / 2, (high - low) / 2)


def test_unlabeled_round_return_and_addressed_votes(record_property):
    controls = (
        ("uniform", FLAT_FORMS, (MEAN_PRESSURE,) * 2, (False, False)),
        ("split", SPLIT_FORMS, SPLIT_PRESSURES, (True, False)),
        ("port-swap", SPLIT_FORMS[::-1], SPLIT_PRESSURES[::-1], (False, True)),
        ("flat-form-split", FLAT_FORMS, SPLIT_PRESSURES, (True, False)),
    )
    # Floating evaluations of the ideal coefficients; compare endpoints with
    # an absolute budget. All four initial projections here are exact dyadics.
    gain = (math.pi + 1) / math.pi
    growth = Q * (2 * gain - 1)
    observed = {}
    for name, forms, pressures, votes in controls:
        graph = _prepare(forms, pressures)
        entry = _projection(renewal._forms(graph), renewal._values(graph, ALIAS_DNFR))
        mu, mean, spread = entry
        assert entry == (MEAN_FORM, MEAN_PRESSURE, 0 if name == "uniform" else SPREAD)
        result = execute_resonance_with_dissonance_decision(
            graph, PAIR, request_below=CUT
        )
        renewal._stage(result.resonance, "RA")
        decision = result.decision
        assert decision.targets == PAIR and decision.pressures == pressures
        assert decision.requests == votes
        assert renewal._forms(graph) == (mu, mu)
        assert renewal._values(graph, ALIAS_VF) == (1, 1)
        assert graph.graph["_t"] == 0
        executed = any(votes)
        word = ("IL", "RA")
        if executed:
            renewal._stage(decision.stage_result, "OZ")
            word += ("OZ",)
        else:
            assert decision.stage_result is None
        renewal._context(graph, word, int(executed))

        next_mean = (growth if executed else Q) * mean
        next_spread = Q * spread
        next_pressures = tuple(next_mean + Q * (p - mean) for p in pressures)
        next_forms = tuple((mu + p) / 2 for p in next_pressures)
        supplied._complete_round(
            graph, word, int(executed), 0, mu / 2, next_forms, next_pressures
        )
        assert renewal._values(graph, ALIAS_VF) == (0.5, 0.5)
        projected = _projection(
            renewal._forms(graph), renewal._values(graph, ALIAS_DNFR)
        )
        assert projected == renewal._close(
            ((mu + next_mean) / 2, next_mean, next_spread)
        )
        observed[name] = {
            "entry": entry,
            "votes": decision.requests,
            "successor": projected,
        }

    split = observed["split"]["successor"]
    assert observed["port-swap"]["successor"] == renewal._close(split)
    assert observed["flat-form-split"]["successor"] == renewal._close(split)
    assert observed["uniform"]["successor"][1] < split[1]
    record_property("rounds", json.dumps(observed))


def test_rounded_coordinates_collide_at_strict_request_cut(record_property):
    unit = 2**-54
    lower = (CUT - unit, CUT)
    upper = (CUT, CUT + unit)
    # The exact means of the represented inputs straddle the represented cut.
    exact_cut = Fraction.from_float(CUT)
    exact_means = tuple(
        sum(map(Fraction.from_float, pair)) / 2 for pair in (lower, upper)
    )
    assert exact_means == (
        exact_cut - Fraction(1, 2**55),
        exact_cut + Fraction(1, 2**55),
    )

    observed = []
    for pressures, votes in ((lower, (True, False)), (upper, (False, False))):
        graph = _prepare(FLAT_FORMS, pressures)
        entry = _projection(renewal._forms(graph), renewal._values(graph, ALIAS_DNFR))
        assert entry == (MEAN_FORM, CUT, unit / 2)
        result = execute_resonance_with_dissonance_decision(
            graph, PAIR, request_below=CUT
        )
        renewal._stage(result.resonance, "RA")
        assert (
            result.decision.pressures == pressures and result.decision.requests == votes
        )
        if any(votes):
            renewal._stage(result.decision.stage_result, "OZ")
        else:
            assert result.decision.stage_result is None
        assert graph.graph["_t"] == 0
        observed.append(
            {
                "entry": entry,
                "pressures": result.decision.pressures,
                "votes": result.decision.requests,
            }
        )
    record_property("rounded_boundary", json.dumps(observed))


def test_joint_dissonance_needs_each_members_grammar_context(record_property):
    graph = _prepare(SPLIT_FORMS, SPLIT_PRESSURES)
    # Supply an alternative own trace, without claiming that this fixture
    # acquired its starting coordinates through those two Expansion events.
    peer = graph.nodes[PAIR[1]]
    for _ in range(2):
        push_glyph(peer, "VAL", graph.graph["GLYPH_HYSTERESIS_WINDOW"])
    assert read_grammar_state(peer).u2_debt == 2
    assert _projection(renewal._forms(graph), renewal._values(graph, ALIAS_DNFR)) == (
        MEAN_FORM,
        MEAN_PRESSURE,
        SPREAD,
    )

    with pytest.raises(
        StructuralGrammarError, match="Convergence violation"
    ) as failure:
        execute_resonance_with_dissonance_decision(graph, PAIR, request_below=CUT)
    assert (failure.value.candidate, failure.value.rule) == ("OZ", "U2")
    states = [read_grammar_state(graph.nodes[node]) for node in PAIR]
    assert [s.history for s in states] == [("IL", "RA"), ("IL", "VAL", "VAL", "RA")]
    assert [s.u2_debt for s in states] == [0, 2]
    assert renewal._forms(graph) == (MEAN_FORM, MEAN_FORM)
    assert renewal._values(graph, ALIAS_DNFR) == SPLIT_PRESSURES
    assert renewal._values(graph, ALIAS_VF) == (1, 1)
    assert graph.graph["_t"] == 0
    record_property(
        "refusal",
        json.dumps(
            {
                "rule": failure.value.rule,
                "histories": [s.history for s in states],
                "debts": [s.u2_debt for s in states],
            }
        ),
    )
