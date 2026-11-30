"""Read the directed §37 cut at matched times through one supplied EN on C.

These are constructed read states. Both retain the recorded OZ in A's word;
the field intervention suppresses only its pressure write and its affine
consequence for A's form. Each independently prepared graph receives one EN.
"""

import json
import math
from fractions import Fraction

import networkx as nx
import pytest

from tnfr.alias import get_attr
from tnfr.constants import inject_defaults
from tnfr.constants.aliases import ALIAS_EPI
from tnfr.operators import (
    ReceptionCompatibilityPolicy,
    execute_eligible_reception_stage,
)
from tnfr.operators.grammar_debt import (
    read_grammar_state,
    reset_grammar_state_from_history,
)

CUT_TIME = Fraction(5, 4) + Fraction(212782943470959, 562949953421312)
C_FORM = 0.19420428116025998
C_CAPACITY = 1 + 1 / (8 * math.pi)
C_PRESSURE = 1 / 64
OZ_GAIN = (math.pi + 1) / math.pi
EN_MIX = 1 / (1 + math.pi)
C_WORD = ("AL", "IL", "AL", "RA", "AL")


def _read_state(elapsed, a_pressure):
    graph = nx.Graph()
    graph.add_weighted_edges_from([("A", "B", 1.0), ("A", "C", 1.0), ("B", "C", 1.0)])
    inject_defaults(graph)
    graph.graph.update(
        _t=float(CUT_TIME + Fraction(elapsed)),
        RANDOM_SEED=43,
        GRAMMAR_CANON={"enabled": True},
        GRAMMAR_REJECTION_MODE="raise",
        VALIDATE_OPERATOR_PRECONDITIONS=True,
        CLIP_MODE="hard",
        EPI_MIN=-1.0,
        EPI_MAX=1.0,
    )
    window = graph.graph["GLYPH_HYSTERESIS_WINDOW"]
    # Evaluate the represented nodal expression at the requested offset once.
    # No AL stage, time integration, new selector decision or OZ is performed.
    for node, form, capacity, phase, pressure, word in (
        (
            "A",
            0.2 + (0.5 * a_pressure) * elapsed,
            0.5,
            2 * math.pi / 3,
            a_pressure,
            ("AL", "IL", "OZ", "IL", "AL", "EN", "AL", "OZ"),
        ),
        ("B", 1 / 8, 6.0, 0.0, 0.0, ("AL", "IL")),
        (
            "C",
            C_FORM + (C_CAPACITY * C_PRESSURE) * elapsed,
            C_CAPACITY,
            0.0,
            C_PRESSURE,
            C_WORD,
        ),
    ):
        graph.nodes[node].update(
            EPI=form,
            nu_f=capacity,
            theta=phase,
            delta_nfr=pressure,
            epi_kind="form",
            glyph_history=list(word[-window:]),
        )
        reset_grammar_state_from_history(graph.nodes[node])
    return graph


@pytest.mark.parametrize("elapsed", (0.0, 1 / 32), ids=("at-cut", "matched-later"))
def test_supplied_en_reads_post_oz_source_form_at_common_time(elapsed, record_property):
    outputs = []
    policy = ReceptionCompatibilityPolicy(math.pi, 3 / 4)
    for a_pressure in (1 / 8, OZ_GAIN / 8):
        graph = _read_state(elapsed, a_pressure)
        assert graph.graph["GLYPH_FACTORS"]["EN_mix"] == EN_MIX
        clock = graph.graph["_t"]
        receiver = read_grammar_state(graph.nodes["C"])
        assert receiver.history == C_WORD and receiver.u2_debt == 0
        assert read_grammar_state(graph.nodes["A"]).u2_debt == 1
        a_form = 0.2 + (0.5 * a_pressure) * elapsed
        c_form = C_FORM + (C_CAPACITY * C_PRESSURE) * elapsed
        expected = (1 - EN_MIX) * c_form + EN_MIX * a_form

        result = execute_eligible_reception_stage(
            graph,
            "C",
            policy,
            execution_kwargs={"validate_preconditions": True, "track_sources": False},
        )
        assert result.executed and result.compatibility.node == "C"
        assert set(result.compatibility.candidates) == {"A", "B"}
        assert result.compatibility.selected_sources == ("A",)
        stage = result.stage_result
        assert stage.glyph == "EN" and stage.nodes_processed == 1
        (reading,) = stage.reception_observations
        assert reading.node == "C" and reading.source_nodes == ("A",)
        assert reading.source_selection_origin == "compatibility_policy"
        assert reading.neighbor_epi_values == (a_form,)
        assert (reading.target_epi_before, reading.target_epi_after) == (
            c_form,
            expected,
        )
        assert get_attr(graph.nodes["C"], ALIAS_EPI, strict=True) == expected
        assert get_attr(graph.nodes["A"], ALIAS_EPI, strict=True) == a_form
        assert graph.nodes["C"]["delta_nfr"] == C_PRESSURE
        assert graph.graph["_t"] == clock == float(CUT_TIME + Fraction(elapsed))
        after = read_grammar_state(graph.nodes["C"])
        assert (
            after.history == (*C_WORD, "EN")
            and after.operator_step == receiver.operator_step + 1
        )
        outputs.append(reading.target_epi_after)

    difference = outputs[1] - outputs[0]
    predicted = EN_MIX * (OZ_GAIN - 1) * elapsed / 16
    if elapsed == 0:
        assert difference == 0
    else:
        assert difference > 0
        assert difference == pytest.approx(predicted, rel=0, abs=4 * math.ulp(C_FORM))
    record_property(
        "supplied_post_oz_en",
        json.dumps(
            {
                "elapsed": elapsed,
                "clock": str(CUT_TIME + Fraction(elapsed)),
                "suppressed_write_output": outputs[0],
                "retained_write_output": outputs[1],
                "observed_difference": difference,
                "predicted_difference": predicted,
            }
        ),
    )
