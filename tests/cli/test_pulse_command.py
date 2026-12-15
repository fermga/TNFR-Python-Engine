"""The command that runs the reference law of the canon.

``tnfr pulse`` declares one run of the pulse law on a small medium and
emits its report. These checks hold the command to the SDK study that it
adapts, and its error boundaries.
"""

from __future__ import annotations

import json

import pytest

import tnfr.pulse as pulse
from tnfr.cli import main
from tnfr.pulse.study import PulseStudy, run_pulse_study

ARGUMENTS = [
    "pulse",
    "--units",
    "2",
    "--full",
    "0.1",
    "--share",
    "1",
    "--stages",
    "0,0.1",
    "--horizon",
    "2.2",
]


def _reject_nonfinite_json(token):
    raise AssertionError(f"Non-standard JSON constant in CLI output: {token}")


def _status(arguments):
    try:
        return main(arguments)
    except SystemExit as error:
        return error.code


@pytest.fixture(scope="module")
def expected():
    study = PulseStudy(units=2, horizon=2.2, full=0.1, share=1.0, stages=(0.0, 0.1))
    return run_pulse_study(study)


def test_the_command_emits_the_report_of_the_declared_study(expected, capsys):
    assert _status(ARGUMENTS) == 0
    captured = capsys.readouterr()
    found = json.loads(captured.out, parse_constant=_reject_nonfinite_json)
    assert found == json.loads(json.dumps(expected))
    report = found["report"]
    assert report["law"] == "pulse"
    # The unit ahead emits first, the other follows early, then both as one.
    assert [len(report["emissions"][unit]) for unit in ("0", "1")] == [2, 2]
    assert report["emissions"]["1"][0] < report["emissions"]["0"][0] < 1.0
    assert report["emissions"]["0"][1] == report["emissions"]["1"][1]
    assert report["words"] == {"0": "VAL IL AL SHA AL", "1": "AL SHA VAL IL AL"}


def test_the_command_saves_its_report(expected, tmp_path, capsys):
    target = tmp_path / "pulse.json"
    assert _status([*ARGUMENTS, "--output", str(target)]) == 0
    assert capsys.readouterr().out == ""
    saved = json.loads(target.read_text(encoding="utf-8"))
    assert saved == json.loads(json.dumps(expected))


@pytest.mark.parametrize(
    "arguments",
    [
        ["pulse", "--units", "2", "--full", "0.1", "--horizon", "1"],
        ["pulse", "--units", "2", "--full", "0.1", "--share", "1"],
        ["pulse", "--units", "2", "--full", "nan", "--share", "1", "--horizon", "1"],
        [
            "pulse",
            "--units",
            "2",
            "--full",
            "0.1",
            "--share",
            "1",
            "--horizon",
            "1",
            "--pairs",
            "star",
        ],
    ],
)
def test_the_command_needs_its_supplied_numbers(arguments, capsys):
    """The share and the horizon have no default."""
    assert _status(arguments) == 2
    assert capsys.readouterr().out == ""


def test_the_command_runs_the_full_conductance_of_the_set_unless_declared(capsys):
    arguments = ["pulse", "--units", "2", "--share", "1", "--stages", "0,0.2"]
    assert _status([*arguments, "--horizon", "2.2"]) == 0
    found = json.loads(capsys.readouterr().out, parse_constant=_reject_nonfinite_json)
    study = PulseStudy(
        units=2,
        horizon=2.2,
        full=pulse.FULL_CONDUCTANCE,
        share=1.0,
        stages=(0.0, 0.2),
    )
    assert found == json.loads(json.dumps(run_pulse_study(study)))
    assert found["report"]["numbers"]["full"] == pulse.FULL_CONDUCTANCE
    # A declared full conductance is run as declared.
    assert _status([*arguments, "--horizon", "2.2", "--full", "0.1"]) == 0
    other = json.loads(capsys.readouterr().out, parse_constant=_reject_nonfinite_json)
    assert other["report"]["numbers"]["full"] == 0.1


@pytest.mark.parametrize(
    "extra, message",
    [
        (["--rates", "1"], "rates needs one value per unit"),
        (["--share", "2"], "share must lie in (0, 1]"),
        (["--stages", "0,1.5"], "stage must lie in [0, 1]"),
        (["--rise", "1"], "rise must be greater than one"),
    ],
)
def test_the_command_reports_a_refused_declaration(extra, message, capsys):
    arguments = [
        "pulse",
        "--units",
        "2",
        "--full",
        "0.1",
        "--share",
        "1",
        "--horizon",
        "1",
    ]
    assert _status([*arguments, *extra]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and message in captured.err
