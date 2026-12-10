"""Source-drift control on synthetic bytes and a temporary working tree.

No archive is opened and no retained record is read.
"""

import pytest

from tnfr.research.frozen_source import working_source_drift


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


def test_drift_reads_no_file_outside_the_declared_root(tmp_path):
    root = tmp_path / "tree"
    (root / "src").mkdir(parents=True)
    (tmp_path / "outside.py").write_bytes(b"a = 1\n")
    (root / "src/inside.py").write_bytes(b"a = 1\n")
    for name in ("/outside.py", "src/../../outside.py", "src\\inside.py"):
        with pytest.raises(ValueError):
            working_source_drift(root, {name: b"a = 1\n"})
    assert working_source_drift(root, {"src/inside.py": b"a = 1\n"}) == ()
    assert working_source_drift(root, {}) == ()
