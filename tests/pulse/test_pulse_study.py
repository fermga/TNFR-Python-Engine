"""A declared run of the pulse law, its report and its example.

The report of a study holds plain values that the readers give. It is held
here to the exact model of the set, which runs no engine code, and to what
the rules of the law say of two units that start a tenth of a turn apart at
a declared full conductance of a tenth. The example runs the full
conductance of the set, and is held to the study of its own declaration.
"""

import json
import math
from pathlib import Path

import networkx as nx
import pytest

import tnfr.pulse as pulse
from tests.example_protocol_helpers import load_example
from tests.operators import _floor_emission_model as model
from tests.operators import _floor_proportions as prop
from tests.operators._floor_pressure_sweep import EVENTS_RATIO as RATIO
from tnfr.pulse.study import EXECUTIONS, TOPOLOGIES, PulseStudy, run_pulse_study

EXAMPLE = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "01_foundations"
    / "pulse_two_units.py"
)
MODEL_SINK = model.RAISED - model.BOOST / RATIO


@pytest.fixture(scope="module")
def declared():
    study = PulseStudy(units=2, horizon=4.2, full=0.1, share=1.0, stages=(0.0, 0.1))
    return study, run_pulse_study(study)


def test_the_report_of_a_study_follows_the_exact_model(declared):
    study, found = declared
    report = found["report"]
    assert found["study"] == study.to_dict()
    assert report["numbers"] == {
        "full": 0.1,
        "share": 1.0,
        "rise": pulse.REGISTERED_RISE,
    }
    assert (report["units"], report["pairs"]) == ([0, 1], [[0, 1]])

    support = nx.path_graph(2)
    nx.set_edge_attributes(support, 0.0, "weight")
    exact = prop.ProportionExchangeModel(
        support,
        full=0.1,
        step=1.0,
        intrinsic=[1.0, 1.0],
        ratio=RATIO,
        band=pulse.QUARTER_TURN,
        rhythm=True,
        reading="pairs",
    )
    forms = [
        MODEL_SINK + model.BOOST * pulse.form_at_stage(stage) for stage in (0.0, 0.1)
    ]
    record, _state = exact.run(forms, 5)
    # The second unit emits first and alone, then the first, then both as one.
    assert [targets for _clock, targets in record] == [
        (1,),
        (0,),
        (0, 1),
        (0, 1),
        (0, 1),
    ]
    for unit in (0, 1):
        expected = [clock for clock, targets in record if unit in targets]
        assert report["emissions"][str(unit)] == pytest.approx(expected, abs=1e-6)
    assert report["rates"] == {"0": pytest.approx(1.0), "1": pytest.approx(1.0)}
    assert report["relations"] == [[0, 1, pytest.approx(exact.between[0, 1], abs=5e-6)]]


def test_the_report_of_a_study_says_what_the_two_units_did(declared):
    _study, found = declared
    report = found["report"]
    # One part, which holds its whole relation.
    assert report["parts"] == {"since": pytest.approx(2.1), "cut": [[0, 1]]}
    assert report["coherence"]["medium"] == pytest.approx(1.0, abs=1e-6)
    assert report["coherence"]["inside"] == [pytest.approx(1.0, abs=1e-6)]
    assert report["coherence"]["between"] is None
    # The unit ahead is lowered at its first emission and raised at that of
    # the other, which is raised first and lowered at its own.
    assert report["words"] == {
        "0": "VAL IL AL SHA AL AL AL",
        "1": "AL SHA VAL IL AL AL AL",
    }
    for unit in ("0", "1"):
        balance = report["balance"][unit]
        assert balance["emissions"] == len(report["emissions"][unit]) == 4
        assert balance["by_events"] == pytest.approx(4 * pulse.BOOST, abs=1e-12)
        assert balance["change"] == pytest.approx(
            balance["by_events"] + balance["by_flow"], abs=1e-12
        )
        assert report["frequencies"][unit] == pytest.approx(1.0, abs=2e-3)
        assert 0.0 < report["stages"][unit] < 0.4
    # Plain values: the report is its own image through JSON.
    assert json.loads(json.dumps(found, allow_nan=False)) == found


@pytest.mark.parametrize(
    "units, topology, pairs",
    [
        (1, "complete", ()),
        (3, "complete", ((0, 1), (0, 2), (1, 2))),
        (4, "ring", ((0, 1), (1, 2), (2, 3), (0, 3))),
        (2, "ring", ((0, 1),)),
        (4, "path", ((0, 1), (1, 2), (2, 3))),
        (4, "none", ()),
    ],
)
def test_the_pairs_of_a_declared_topology(units, topology, pairs):
    study = PulseStudy(units=units, horizon=1.0, full=0.1, share=1.0, topology=topology)
    assert study.pairs() == pairs
    rates, forms = study.start()
    assert rates == dict.fromkeys(range(units), 1.0)
    assert forms == {
        unit: pytest.approx(pulse.RAISED * math.exp(-unit / units))
        for unit in range(units)
    }


def test_a_declaration_is_admitted():
    assert TOPOLOGIES == ("complete", "ring", "path", "none")
    with pytest.raises(ValueError, match="one unit or more"):
        PulseStudy(units=0, horizon=1.0, full=0.1, share=1.0)
    with pytest.raises(TypeError, match="integer"):
        PulseStudy(units=2.0, horizon=1.0, full=0.1, share=1.0)
    with pytest.raises(ValueError, match="topology"):
        PulseStudy(units=2, horizon=1.0, full=0.1, share=1.0, topology="star")
    with pytest.raises(ValueError, match="rates needs one value per unit"):
        PulseStudy(units=2, horizon=1.0, full=0.1, share=1.0, rates=(1.0,))
    with pytest.raises(ValueError, match="horizon"):
        PulseStudy(units=2, horizon=0.0, full=0.1, share=1.0)
    with pytest.raises(ValueError, match=r"\(0, 1\]"):
        run_pulse_study(PulseStudy(units=2, horizon=1.0, full=0.1, share=1.5))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        run_pulse_study(
            PulseStudy(units=2, horizon=1.0, full=0.1, share=1.0, stages=(0.0, 1.5))
        )
    with pytest.raises(TypeError, match="PulseStudy"):
        run_pulse_study({"units": 2})


def test_the_example_reports_the_same_run(capsys):
    found = run_pulse_study(
        PulseStudy(
            units=2,
            horizon=4.2,
            full=pulse.FULL_CONDUCTANCE,
            share=1.0,
            stages=(0.0, 0.2),
        )
    )
    assert found["report"]["numbers"]["full"] == pulse.FULL_CONDUCTANCE
    example = load_example(EXAMPLE)
    report = example.pulse_two_units()
    # The example executes the registered stages and the study the closed
    # form: the step of the flow of the first sets them apart.
    for unit, twin in (("a", "0"), ("b", "1")):
        assert report["emissions"][unit] == pytest.approx(
            found["report"]["emissions"][twin], abs=1e-6
        )
        assert report["words"][unit] == found["report"]["words"][twin]
    exact = example.pulse_two_units("exact")
    for unit, twin in (("a", "0"), ("b", "1")):
        assert exact["emissions"][unit] == found["report"]["emissions"][twin]
    assert 0.0 < example.apart(report, exact) < 1e-7
    assert report["coherence"]["at_start"] == 0.0
    assert report["parts"]["cut"] == [["a", "b"]]

    example.main()
    assert capsys.readouterr().out.splitlines() == [
        "Emissions of a: [0.92, 1.8, 2.81, 3.81]",
        "Emissions of b: [0.8, 1.8, 2.81, 3.81]",
        "Parts at the end: [['a', 'b']]",
        "Coherence of the medium: 0.00 -> 1.00",
        "Word of a: VAL IL AL SHA AL AL AL",
        "Word of b: AL SHA VAL IL AL AL AL",
        "In closed form: the same emissions, parts and words (emissions within 5e-09)",
    ]


def test_a_study_declares_how_the_law_runs():
    """In closed form unless it asks for the registered stages."""
    exact = PulseStudy(units=2, horizon=1.2, full=0.1, share=1.0, stages=(0.0, 0.1))
    staged = PulseStudy(
        units=2,
        horizon=1.2,
        full=0.1,
        share=1.0,
        stages=(0.0, 0.1),
        execution="stages",
    )
    assert EXECUTIONS == ("exact", "stages") and exact.execution == "exact"
    assert exact.to_dict()["step"] is None and staged.to_dict()["step"] == 0.02
    first, second = run_pulse_study(exact), run_pulse_study(staged)
    assert first["study"]["execution"] == "exact"
    assert second["study"]["execution"] == "stages"
    for unit in ("0", "1"):
        assert len(first["report"]["emissions"][unit]) == 1
        assert first["report"]["emissions"][unit] == pytest.approx(
            second["report"]["emissions"][unit], abs=1e-6
        )
    assert first["report"]["words"] == second["report"]["words"]
    ((left, right, relation),) = first["report"]["relations"]
    ((other_left, other_right, twin),) = second["report"]["relations"]
    assert (left, right) == (other_left, other_right) == (0, 1)
    assert relation == pytest.approx(twin, abs=1e-6)
    with pytest.raises(ValueError, match="execution must be one of"):
        PulseStudy(units=2, horizon=1.0, full=0.1, share=1.0, execution="fast")
