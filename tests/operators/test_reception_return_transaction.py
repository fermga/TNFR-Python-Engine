"""Transaction boundaries of the first measured window of a Reception return."""

import pytest

from tests.operators import test_local_reception_identification as identification
from tests.operators import test_native_reception_crossing as crossing
from tests.operators import test_reciprocal_dissonance_renewal as renewal
from tnfr.alias import set_attr
from tnfr.constants.aliases import ALIAS_DNFR, ALIAS_SI, ALIAS_VF
from tnfr.metrics.sense_index import get_Si_weights
from tnfr.operators import execute_native_reception_return, reception_return


def _pair():
    graph = identification._prepare(
        a_capacity=5 / 8, a_form=3 / 16, b_form=3 / 16, b_pressure=1 / 16
    )
    for node in crossing.PAIR:
        set_attr(graph.nodes[node], ALIAS_SI, 0.0)
    return graph


def test_initial_admission_failure_restores_measurement(monkeypatch):
    graph = _pair()
    before = renewal._checkpoint(graph)
    refresh = reception_return.compute_Si
    measured = []

    def observe_measurement(target, **kwargs):
        result = refresh(target, **kwargs)
        measured.append(renewal._values(target, ALIAS_SI))
        return result

    monkeypatch.setattr(reception_return, "compute_Si", observe_measurement)
    with pytest.raises(ValueError, match="Emission episode duration must be positive"):
        execute_native_reception_return(graph, crossing.POLICY, initial_duration=0)
    (readings,) = measured
    assert all(value > 0 for value in readings)
    assert renewal._values(graph, ALIAS_SI) == (0.0, 0.0)
    assert renewal._checkpoint(graph) == before


def test_first_reception_failure_keeps_measured_native_prefix():
    graph = _pair()
    graph.graph["EPI_SATURATION_MAX"] = 7 / 16
    with pytest.raises(ValueError, match="EN precondition failed: EPI"):
        execute_native_reception_return(graph, crossing.POLICY, initial_duration=1)
    a, b = crossing.PAIR
    assert graph.graph["_t"] == 1
    alpha, beta, gamma = get_Si_weights(graph)
    assert renewal._values(graph, ALIAS_SI) == renewal._close(
        (alpha * 5 / 32 + beta + gamma * 15 / 16, alpha + beta)
    )
    assert renewal._forms(graph) == (1285 / 4096, 7 / 16)
    assert renewal._values(graph, ALIAS_VF) == (5 / 4, 4)
    assert renewal._values(graph, ALIAS_DNFR) == (1 / 256, 1 / 32)
    assert crossing._state(graph, a).history == ("IL", "AL", "RA")
    assert crossing._state(graph, b).history == ("IL", "AL", "IL")
    assert graph.nodes[b]["epi_time_history"][-1] == (1, 7 / 16)
    assert graph.graph["history"]["since_EN"] == {a: 1, b: 1}
