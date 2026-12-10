"""Version owners move together, one step at a time, on a copied checkout.

The controls run on copies of the real owner files. They create no commit,
tag or release and never touch the working tree.
"""

import ast
import json
import shutil
from datetime import date
from pathlib import Path

import pytest

from scripts import bump_version as bump

try:  # The standard TOML parser exists from Python 3.11 on.
    import tomllib
except ModuleNotFoundError:
    tomllib = None

ROOT = Path(__file__).resolve().parents[2]
OWNERS = (
    "pyproject.toml",
    "src/tnfr/_version.py",
    "CITATION.cff",
    ".zenodo.json",
    "README.md",
    "ARCHITECTURE.md",
    "AGENTS.md",
    ".github/agents/my-agent.md",
)
# Recorded release order of the project, oldest first.
HISTORY = (
    "0.0.1",
    "0.0.2",
    "0.0.3",
    "0.0.3.1",
    "0.0.3.2",
    "0.0.3.3",
    "0.0.3.4",
    "0.0.3.5",
    "0.0.3.6",
    "0.0.3.7",
    "0.0.3.8",
    "0.0.3.9",
    "0.0.4",
)


@pytest.fixture
def checkout(tmp_path):
    for relative in OWNERS:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    return tmp_path


def _snapshot(root):
    return {relative: (root / relative).read_bytes() for relative in OWNERS}


def _declared(root):
    # An independent TOML reading where the interpreter provides one. Python
    # 3.10 falls back to the tool's reader; the other owners are still read
    # independently below.
    if tomllib is None:
        return bump.current_version(root)
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    return project["project"]["version"]


def _raised(version, by=1):
    parts = [int(part) for part in version.split(".")]
    return ".".join(map(str, (*parts[:-1], parts[-1] + by)))


def test_every_owner_moves_to_the_next_version_and_its_date(checkout):
    old = _declared(checkout)
    target = _raised(old)
    before = _snapshot(checkout)
    assert bump.main(["--next", "--date", "2031-02-03", "--root", str(checkout)]) == 0

    assert _declared(checkout) == target
    module = ast.parse((checkout / "src/tnfr/_version.py").read_text(encoding="utf-8"))
    assert [
        node.value.value for node in module.body if isinstance(node, ast.Assign)
    ] == [target]
    citation = (checkout / "CITATION.cff").read_text(encoding="utf-8").splitlines()
    assert f'version: "{target}"' in citation
    assert 'date-released: "2031-02-03"' in citation
    assert (
        f'url: "https://github.com/fermga/TNFR-Python-Engine/releases/tag/v{target}"'
        in citation
    )
    archive = json.loads((checkout / ".zenodo.json").read_text(encoding="utf-8"))
    assert archive["version"] == target
    assert archive["publication_date"] == "2031-02-03"
    assert [
        item["identifier"]
        for item in archive["related_identifiers"]
        if "pypi.org" in item["identifier"]
    ] == [f"https://pypi.org/project/tnfr/{target}/"]
    for link in (f"/releases/tag/v{target}", f"/tree/v{target}", f"/blob/v{target}/"):
        assert link in archive["description"]
    for relative in ("README.md", "ARCHITECTURE.md", "AGENTS.md"):
        text = (checkout / relative).read_text(encoding="utf-8")
        assert f"Python Engine {target}" in text
    after = _snapshot(checkout)
    assert after["AGENTS.md"] == after[".github/agents/my-agent.md"]
    for relative in OWNERS:
        text = after[relative].decode("utf-8")
        assert f"v{old}" not in text and f"Engine {old}" not in text, relative
        # Only the version and the date changed: line structure is intact.
        assert after[relative].count(b"\r\n") == before[relative].count(b"\r\n")
        assert after[relative].count(b"\n") == before[relative].count(b"\n")
    assert sorted(
        path.relative_to(checkout).as_posix()
        for path in checkout.rglob("*")
        if path.is_file()
    ) == sorted(OWNERS)


def test_one_step_raises_only_the_last_component():
    assert bump.successor("0.0.4") == "0.0.5"
    assert bump.successor("0.0.9") == "0.0.10"
    assert bump.successor("1.2.3") == "1.2.4"
    assert bump.successor("0.0.3.9") == "0.0.3.10"
    # The comparison used to refuse an earlier target agrees with the order
    # in which the recorded releases, of three and four components, came out.
    for previous, following in zip(HISTORY, HISTORY[1:]):
        assert bump._order(bump.parse_version(previous)) < bump._order(
            bump.parse_version(following)
        ), (previous, following)
    assert bump.successor(HISTORY[-1]) not in HISTORY


@pytest.mark.parametrize(
    "value",
    ("v0.0.5", "0.0", "0.0.5.1.2", "0.0.5rc1", "0.0.05", "0.0.5 ", "", "0.0.-1", None),
)
def test_malformed_release_numbers_are_rejected(value):
    with pytest.raises(ValueError, match="release number"):
        bump.parse_version(value)


@pytest.mark.parametrize(
    "kind", ("same", "earlier", "two-steps", "new-level", "minor", "major")
)
def test_only_the_next_step_is_admitted_without_an_explicit_jump(checkout, kind):
    old = _declared(checkout)
    parts = bump.parse_version(old)
    target = {
        "same": old,
        "earlier": ".".join(map(str, (*parts[:2], max(parts[2] - 1, 0)))),
        "two-steps": _raised(old, 2),
        "new-level": f"{old}.1" if len(parts) == 3 else _raised(old, 3),
        "minor": f"{parts[0]}.{parts[1] + 1}.0",
        "major": f"{parts[0] + 1}.0.0",
    }[kind]
    before = _snapshot(checkout)
    assert bump.main([target, "--root", str(checkout)]) == 1
    assert _snapshot(checkout) == before
    if kind in ("same", "earlier"):
        with pytest.raises(ValueError, match="does not come after"):
            bump.plan(checkout, target, date(2031, 2, 3), allow_jump=True)
    else:
        with pytest.raises(ValueError, match="not one step after"):
            bump.plan(checkout, target, date(2031, 2, 3))
        assert bump.main([target, "--allow-jump", "--root", str(checkout)]) == 0
        assert _declared(checkout) == target


@pytest.mark.parametrize(
    "relative,damage",
    (
        ("README.md", "missing"),
        ("ARCHITECTURE.md", "repeated"),
        ("CITATION.cff", "leftover"),
        (".github/agents/my-agent.md", "drift"),
    ),
)
def test_an_unexpected_owner_leaves_every_file_unchanged(checkout, relative, damage):
    old = _declared(checkout)
    path = checkout / relative
    text = path.read_bytes().decode("utf-8")
    marker = f"Python Engine {old}"
    if damage == "missing":
        text = text.replace(marker, "Python Engine")
    elif damage == "repeated":
        text = text.replace(marker, f"{marker} and {marker}")
    elif damage == "leftover":
        text += f"# Compared with {old} in an earlier note.\n"
    else:
        text += "A line the canonical instructions do not have.\n"
    path.write_bytes(text.encode("utf-8"))
    before = _snapshot(checkout)
    with pytest.raises(ValueError):
        bump.plan(checkout, _raised(old), date(2031, 2, 3))
    assert bump.main(["--next", "--root", str(checkout)]) == 1
    assert _snapshot(checkout) == before


def test_listing_and_dry_run_write_nothing(checkout, capsys):
    old = _declared(checkout)
    before = _snapshot(checkout)
    assert bump.main(["--root", str(checkout)]) == 0
    listing = capsys.readouterr().out.splitlines()
    assert listing == [f"Current version: {old}", f"Next version: {_raised(old)}"]
    assert bump.main(["--next", "--dry-run", "--root", str(checkout)]) == 0
    report = capsys.readouterr().out
    assert "Would move" in report and all(name in report for name in OWNERS)
    assert _snapshot(checkout) == before
    assert bump.main(["--next", "--date", "tomorrow", "--root", str(checkout)]) == 1
    assert "Version not changed" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        bump.main([_raised(old), "--next", "--root", str(checkout)])
    assert _snapshot(checkout) == before
