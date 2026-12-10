"""File-path admission used by the engine readers, writers and cache layers.

Every case runs under a temporary directory; nothing outside it is read or
written.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from tnfr import security
from tnfr.errors import TNFRValueError
from tnfr.security import PathTraversalError, resolve_safe_path, validate_file_path


def test_the_package_exposes_only_path_admission():
    assert sorted(security.__all__) == [
        "PathTraversalError",
        "resolve_safe_path",
        "validate_file_path",
    ]
    # Readers catch ValueError: a traversal must not escape that handler.
    assert issubclass(PathTraversalError, TNFRValueError)
    assert issubclass(PathTraversalError, ValueError)


@pytest.mark.parametrize(
    "path", ("data/export.csv", "config.JSON", Path("nested") / "a.b" / "file")
)
def test_plain_relative_paths_are_returned_unchanged(path):
    assert validate_file_path(path) == Path(path)


@pytest.mark.parametrize(
    "path", ("../outside.json", "inside/../../outside.json", Path("a") / ".." / "b")
)
def test_parent_components_are_traversal_even_when_they_would_stay_inside(path):
    with pytest.raises(PathTraversalError):
        validate_file_path(path)
    with pytest.raises(PathTraversalError):
        validate_file_path(path, allow_absolute=True)


@pytest.mark.parametrize(
    "path",
    ("", "bad\x00name.json", "~/secrets.json", "line\nbreak.json", "carriage\rreturn"),
    ids=("empty", "null-byte", "home", "newline", "carriage-return"),
)
def test_malformed_paths_are_rejected_without_being_a_traversal(path):
    with pytest.raises(TNFRValueError) as caught:
        validate_file_path(path, allow_absolute=True)
    assert not isinstance(caught.value, PathTraversalError)


def test_absolute_paths_need_explicit_permission(tmp_path):
    target = tmp_path / "state.json"
    with pytest.raises(TNFRValueError, match="Absolute paths not allowed"):
        validate_file_path(target)
    assert validate_file_path(target, allow_absolute=True) == target


def test_extension_lists_are_compared_without_case():
    allowed = (".json", ".YAML")
    assert validate_file_path("a.JSON", allowed_extensions=allowed) == Path("a.JSON")
    assert validate_file_path("b.yaml", allowed_extensions=allowed) == Path("b.yaml")
    for path in ("c.toml", "no_extension", "archive.json.gz"):
        with pytest.raises(TNFRValueError, match="not allowed"):
            validate_file_path(path, allowed_extensions=allowed)


def test_resolution_stays_inside_the_base_directory(tmp_path):
    base = tmp_path / "base"
    (base / "sub").mkdir(parents=True)
    inside = base / "sub" / "state.json"
    inside.write_text("{}", encoding="utf-8")
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")

    assert resolve_safe_path("sub/state.json", base) == inside.resolve()
    assert resolve_safe_path(inside, base, must_exist=True) == inside.resolve()
    assert resolve_safe_path("sub/new.json", base) == (base / "sub/new.json").resolve()

    with pytest.raises(PathTraversalError, match="escapes base directory"):
        resolve_safe_path(outside, base)
    with pytest.raises(PathTraversalError):
        resolve_safe_path("../outside.json", base)
    with pytest.raises(TNFRValueError, match="does not exist"):
        resolve_safe_path("sub/new.json", base, must_exist=True)
    with pytest.raises(TNFRValueError, match="not allowed"):
        resolve_safe_path("sub/state.json", base, allowed_extensions=(".yaml",))
    for path, directory in (("", base), ("sub/state.json", "")):
        with pytest.raises(TNFRValueError, match="cannot be empty"):
            resolve_safe_path(path, directory)


def test_a_link_that_leaves_the_base_directory_is_a_traversal(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    secret = tmp_path / "secret.json"
    secret.write_text("{}", encoding="utf-8")
    link = base / "link.json"
    try:
        link.symlink_to(secret)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"symbolic links are unavailable here: {exc}")
    with pytest.raises(PathTraversalError):
        resolve_safe_path("link.json", base)
