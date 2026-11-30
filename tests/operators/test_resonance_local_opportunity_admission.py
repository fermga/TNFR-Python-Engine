"""Admission and commit boundaries for one local Resonance opportunity."""

import pytest

from tests.operators.test_resonance_local_opportunity import (
    CLOCK,
    HORIZON,
    INITIAL,
    _pair,
    _word,
)
from tnfr.errors import TNFRValueError
from tnfr.operators import execute_resonance_local_opportunity


@pytest.mark.parametrize(
    ("fault", "error", "reason"),
    [
        ("aliased", ValueError, "distinct lag memory"),
        ("missing", ValueError, "graph-owned AL and EN"),
        ("boolean", TypeError, "since_AL must be a nonnegative integer"),
    ],
)
def test_invalid_wait_memory_rejects_before_the_first_emission(fault, error, reason):
    graph = _pair()
    memory = graph.graph["history"]
    if fault == "aliased":
        memory["since_EN"] = memory["since_AL"]
    elif fault == "missing":
        del memory["since_AL"]
    else:
        memory["since_AL"]["A"] = True

    with pytest.raises(error, match=reason):
        execute_resonance_local_opportunity(graph, horizon=HORIZON)

    assert graph.graph["_t"] == 1
    assert all(_word(graph, n) == INITIAL for n in graph)
    assert all("_structural_lineage" not in graph.nodes[n] for n in graph)
    assert not graph.graph.get("ra_metrics")
    if fault == "missing":
        assert "since_AL" not in memory


def test_missing_member_entries_count_as_zero_without_creating_a_peer_wait():
    graph = _pair()
    memory = graph.graph["history"]
    memory["since_AL"].clear()
    memory["since_EN"].clear()
    result = execute_resonance_local_opportunity(graph, horizon=HORIZON)
    assert result.owner == "C" and result.crossing.resonance.glyph == "RA"
    assert memory["since_AL"] == {"C": 1} and memory["since_EN"] == {}


def test_credit_past_limit_keeps_committed_resonance_without_a_wait_reset():
    graph = _pair()
    memory = graph.graph["history"]
    memory["since_AL"]["C"] = 2
    with pytest.raises(ValueError, match="exceed AL_MAX_LAG"):
        execute_resonance_local_opportunity(graph, horizon=HORIZON)

    assert graph.graph["_t"] == CLOCK
    assert _word(graph, "A") == (*INITIAL, "AL")
    assert _word(graph, "C") == (*INITIAL, "AL", "RA")
    assert memory["since_AL"] == {"A": 0, "C": 2}
    assert memory["since_EN"] == {"A": 0, "C": 0}


def test_selected_resonance_must_pass_its_live_precondition_to_earn_credit():
    graph = _pair()
    graph.graph["RA_MAX_DISSONANCE"] = 1 / 64
    with pytest.raises(TNFRValueError, match="RA requires controlled dissonance"):
        execute_resonance_local_opportunity(graph, horizon=HORIZON)

    assert graph.graph["_t"] == CLOCK
    assert all(_word(graph, n) == (*INITIAL, "AL") for n in graph)
    assert not graph.graph.get("ra_metrics")
    for key in ("since_AL", "since_EN"):
        assert graph.graph["history"][key] == {"A": 0, "C": 0}
