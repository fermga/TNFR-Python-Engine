"""Option admission and rollback of a failed direct Reception at recovery."""

from types import SimpleNamespace

import pytest

from tests.operators import test_native_reception_crossing as crossing
from tests.operators import test_reception_return_timing as timing
from tests.operators import test_reciprocal_dissonance_renewal as pair
from tnfr.operators import execute_native_reception_return, reception_return


@pytest.mark.parametrize(
    ("action", "deliver", "message"),
    [
        ("unknown", False, "recovery_action must be"),
        ("observe", True, "requires a native recovery action"),
        ("receive", True, "requires a native recovery action"),
    ],
)
def test_invalid_recovery_options_are_rejected_before_graph_access(
    action, deliver, message
):
    with pytest.raises(ValueError, match=message):
        execute_native_reception_return(
            object(),
            crossing.POLICY,
            initial_duration=1,
            recovery_action=action,
            receive_changed_resonance=deliver,
        )


def test_direct_reception_failure_restores_first_committed_read(monkeypatch):
    a, b = crossing.PAIR
    graph = timing._pair(a_form=1 / 8, b_form=1 / 4, a_capacity=5 / 4)
    graph.graph["_t"] = 2.0
    graph.graph["history"]["since_AL"] = {a: 0, b: 0}
    strict_read = reception_return.execute_eligible_reception_stage
    first_checkpoint = []

    # Supply a genuine strict first EN and its clock, bypassing native selection.
    # Only the crossing wrapper is synthetic. Both ENs and the recovery AL run.
    def first_window(target, policy, **kwargs):
        reception = strict_read(
            target, b, policy, execution_kwargs={"track_sources": False}
        )
        assert reception.executed and pair._forms(target) == (1 / 8, 3 / 16)
        assert crossing._state(target, b).history == ("IL", "EN")
        first_checkpoint.append(pair._checkpoint(target))
        episode = SimpleNamespace(nodes=(a, b), final_time=target.graph["_t"])
        window = SimpleNamespace(source_result=SimpleNamespace(episode_result=episode))
        return SimpleNamespace(window=window, reception=reception)

    def fail_after_direct_write(target, *args, **kwargs):
        direct = strict_read(target, *args, **kwargs)
        assert direct.executed and target.graph["_t"] == 2 + 1 / 4
        assert crossing._state(target, b).history == ("IL", "EN", "AL", "EN")
        (read,) = direct.stage_result.reception_observations
        assert read.source_nodes == (a,)
        assert read.target_epi_after == pair._forms(target)[1] < read.target_epi_before
        raise RuntimeError("fault after direct Reception write")

    monkeypatch.setattr(
        reception_return,
        "execute_native_emission_with_reception_crossing",
        first_window,
    )
    monkeypatch.setattr(
        reception_return, "execute_eligible_reception_stage", fail_after_direct_write
    )
    with pytest.raises(RuntimeError, match="fault after direct Reception write"):
        execute_native_reception_return(
            graph, crossing.POLICY, initial_duration=1, recovery_action="receive"
        )
    assert first_checkpoint == [pair._checkpoint(graph)]
    assert graph.graph["_t"] == 2 and pair._forms(graph) == (1 / 8, 3 / 16)
    assert crossing._state(graph, b).history == ("IL", "EN")
