"""CLI wiring uses stand-in inspection; no frozen code or flow is run.

The drift control compares synthetic bytes with a temporary working tree.
"""

import importlib.util
from pathlib import Path

import pytest

from tnfr.research.frozen_source import FrozenSourceInspection, working_source_drift
from tnfr.utils.io import json_loads


def test_drift_ignores_checkout_line_endings_and_names_every_other_change(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src/crlf_checkout.py").write_bytes(b"a = 1\r\nb = 2\r\n")
    (tmp_path / "src/lf_checkout.py").write_bytes(b"a = 1\nb = 2\n")
    (tmp_path / "src/reformatted.py").write_bytes(b"a = 1\n\nb = 2\n")
    (tmp_path / "src/trailing_space.py").write_bytes(b"a = 1 \nb = 2\n")
    archived = b"a = 1\nb = 2\n"
    members = {
        "src/crlf_checkout.py": archived,
        "src/lf_checkout.py": archived.replace(b"\n", b"\r\n"),
        "src/reformatted.py": archived,
        "src/trailing_space.py": archived,
        "src/missing.py": archived,
    }
    assert working_source_drift(tmp_path, members) == (
        "src/missing.py",
        "src/reformatted.py",
        "src/trailing_space.py",
    )
    with pytest.raises(ValueError, match="unsafe"):
        working_source_drift(tmp_path, {"../outside.py": archived})
    with pytest.raises(TypeError, match="bytes"):
        working_source_drift(tmp_path, {"src/lf_checkout.py": "a = 1\n"})


def test_inspection_is_default_and_destination_is_explicit(
    monkeypatch, capsys, tmp_path
):
    path = Path(__file__).resolve().parents[2] / "scripts/restore_frozen_source.py"
    spec = importlib.util.spec_from_file_location("restore_frozen_source_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    calls = []
    report = FrozenSourceInspection(
        "a" * 40, "control.freeze.json", "b" * 64, 3, 1, "evaluate.py", ()
    )

    def inspect(*args):
        calls.append(("inspect", args))
        return report

    def restore(*args):
        calls.append(("restore", args))
        return report

    monkeypatch.setattr(module, "inspect_frozen_source", inspect)
    monkeypatch.setattr(module, "restore_frozen_source", restore)
    assert module.main(["--receipt", report.receipt_path]) == 0
    assert calls == [("inspect", (module.ROOT, report.receipt_path))]
    assert json_loads(capsys.readouterr().out)["operation"] == "inspect"
    destination = tmp_path / "new"
    assert (
        module.main(
            ["--receipt", report.receipt_path, "--destination", str(destination)]
        )
        == 0
    )
    assert calls[-1] == ("restore", (module.ROOT, report.receipt_path, destination))
    assert json_loads(capsys.readouterr().out)["operation"] == "restore"
