"""Documentation corruption must fail even when Python assertions are disabled.

Only declared temporary documents are modified. The child processes import the
real checker and contract registry, then point its filesystem reads at a sandbox.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

CHECKER = Path(__file__).resolve().parents[2] / "scripts" / "check_documentation.py"
CHILD_CHECK = """
import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("documentation_under_test", sys.argv[1])
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)
checker.REPO_ROOT = Path(sys.argv[2])
getattr(checker, sys.argv[3])()
"""


def test_documentation_uses_checkout_when_source_path_already_follows_installed_package(
    tmp_path,
):
    stale = tmp_path / "installed" / "tnfr"
    stale.mkdir(parents=True)
    (stale / "__init__.py").write_text(
        'raise RuntimeError("obsolete installed TNFR imported")\n', encoding="utf-8"
    )
    child = """
import importlib.util
import sys
from pathlib import Path

checker_path = Path(sys.argv[1])
source = checker_path.parent.parent / "src"
sys.path[:0] = [sys.argv[2], str(source)]
spec = importlib.util.spec_from_file_location("checkout_checker", checker_path)
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)
checker.render_contract_table()
import tnfr
if Path(tnfr.__file__).resolve() != (source / "tnfr" / "__init__.py").resolve():
    raise RuntimeError("documentation did not use the requested checkout")
"""
    result = subprocess.run(
        [sys.executable, "-c", child, str(CHECKER), str(stale.parent)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )

    assert result.returncode == 0, result.stderr


@pytest.fixture
def documented_workspace(tmp_path):
    spec = importlib.util.spec_from_file_location("documentation_fixture", CHECKER)
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    contracts = tmp_path / "docs" / "API_CONTRACTS.md"
    contracts.parent.mkdir()
    contracts.write_text(
        "# Declared test contracts\n\n"
        + checker.CONTRACT_START
        + "\n\n"
        + checker.render_contract_table()
        + "\n\n"
        + checker.CONTRACT_END
        + "\n\nUnrelated explanatory prose.\n",
        encoding="utf-8",
    )
    canonical = b"# Declared canonical test instructions\n"
    (tmp_path / "AGENTS.md").write_bytes(canonical)
    mirror = tmp_path / ".github" / "agents" / "my-agent.md"
    mirror.parent.mkdir(parents=True)
    mirror.write_bytes(canonical)
    return tmp_path, checker


def _run_check(workspace, check, *, optimized=True):
    command = [sys.executable]
    if optimized:
        command.append("-O")
    command.extend(["-c", CHILD_CHECK, str(CHECKER), str(workspace), check])
    return subprocess.run(
        command,
        cwd=workspace,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )


def _write_grammar_view(workspace, checker):
    path = workspace / "theory" / "UNIFIED_GRAMMAR_RULES.md"
    path.parent.mkdir(exist_ok=True)
    path.write_text(
        "# Grammar\n\nPreserved introduction.\n\n"
        + checker.GRAMMAR_START
        + "\n\n"
        + checker.render_grammar_roles_table()
        + "\n\n"
        + checker.GRAMMAR_END
        + "\n\nPreserved conclusion.\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def grammar_workspace(documented_workspace, monkeypatch):
    workspace, checker = documented_workspace
    monkeypatch.setattr(checker, "REPO_ROOT", workspace)
    return _write_grammar_view(workspace, checker), checker


def test_grammar_view_tracks_role_owner_and_preserves_explanatory_prose(
    grammar_workspace, monkeypatch
):
    from dataclasses import replace

    from tnfr.operators.grammar_canon import OPERATOR_ROLES, GrammarRole

    path, checker = grammar_workspace
    original = path.read_text(encoding="utf-8")
    checker.check_grammar_view()
    contraction = OPERATOR_ROLES["contraction"]
    monkeypatch.setitem(
        OPERATOR_ROLES,
        "contraction",
        replace(contraction, roles=contraction.roles | {GrammarRole.CLOSURE}),
    )
    with pytest.raises(RuntimeError, match="grammar role view drifted"):
        checker.check_grammar_view()
    checker.update_grammar_view()
    checker.check_grammar_view()
    revised = path.read_text(encoding="utf-8")
    closure = next(
        line for line in revised.splitlines() if line.startswith("| closure |")
    )
    assert "`contraction` (NUL)" in closure
    before_start, before_end = checker.grammar_region(original)
    after_start, after_end = checker.grammar_region(revised)
    assert original[:before_start] == revised[:after_start]
    assert original[before_end:] == revised[after_end:]


def test_grammar_view_rejects_changed_role_under_optimization(grammar_workspace):
    path, checker = grammar_workspace
    assert _run_check(path.parent.parent, "check_grammar_view").returncode == 0
    document = path.read_text(encoding="utf-8")
    path.write_text(
        document.replace("`recursivity` (REMESH)", "`contraction` (NUL)", 1),
        encoding="utf-8",
    )
    result = _run_check(path.parent.parent, "check_grammar_view")
    assert result.returncode != 0
    assert "grammar role view drifted" in result.stderr


@pytest.mark.parametrize("check", ("check_grammar_view", "update_grammar_view"))
@pytest.mark.parametrize("corruption", ("missing", "duplicate", "reversed"))
def test_grammar_view_rejects_ambiguous_region_before_writing(
    grammar_workspace, check, corruption
):
    path, checker = grammar_workspace
    document = path.read_text(encoding="utf-8")
    if corruption == "missing":
        document = document.replace(checker.GRAMMAR_END, "")
    elif corruption == "duplicate":
        document += checker.GRAMMAR_START
    else:
        document = document.replace(checker.GRAMMAR_START, "PLACEHOLDER", 1)
        document = document.replace(checker.GRAMMAR_END, checker.GRAMMAR_START, 1)
        document = document.replace("PLACEHOLDER", checker.GRAMMAR_END, 1)
    path.write_text(document, encoding="utf-8")
    result = _run_check(path.parent.parent, check)
    assert result.returncode != 0
    assert "markers are reversed" in result.stderr or "exactly one" in result.stderr
    assert path.read_text(encoding="utf-8") == document


@pytest.fixture
def publication_workspace(tmp_path):
    """Supply independent metadata, without reading the release under preparation."""
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nversion = "9.8.7"\n', encoding="utf-8"
    )
    (tmp_path / ".zenodo.json").write_text(
        json.dumps(
            {
                "version": "9.8.7",
                "publication_date": "2026-01-02",
                "description": (
                    '<p><a href="https://github.com/fermga/TNFR-Python-Engine/'
                    'releases/tag/v9.8.7">Release</a> '
                    '<a href="https://github.com/fermga/TNFR-Python-Engine/'
                    'tree/v9.8.7">Source</a> '
                    '<a href="https://pypi.org/project/tnfr/9.8.7/">Package</a></p>'
                ),
                "related_identifiers": [
                    {"identifier": "https://pypi.org/project/tnfr/9.8.7/"}
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (tmp_path / "CITATION.cff").write_text(
        'version: "9.8.7"\ndate-released: "2026-01-02"\n'
        'url: "https://github.com/fermga/TNFR-Python-Engine/releases/tag/v9.8.7"\n',
        encoding="utf-8",
    )
    fallback = tmp_path / "src" / "tnfr" / "_version.py"
    fallback.parent.mkdir(parents=True)
    fallback.write_text('__version__ = "9.8.7"\n', encoding="utf-8")
    return tmp_path


def test_consistent_publication_metadata_passes_with_optimization(
    publication_workspace,
):
    result = _run_check(publication_workspace, "check_publication_metadata")

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "insertion, expected",
    (
        ('"version": "contradictory",', "keys collide"),
        ('"ver\\u0073ion": "contradictory",', "keys collide"),
        ('"unused": NaN,', "must be finite"),
        ('"unused": 1e-9999,', "underflows"),
    ),
)
def test_publication_metadata_reuses_strict_json_admission(
    publication_workspace,
    insertion,
    expected,
):
    path = publication_workspace / ".zenodo.json"
    original = path.read_text(encoding="utf-8")
    corrupted = original.replace("{", "{" + insertion, 1)
    path.write_text(corrupted, encoding="utf-8")

    result = _run_check(publication_workspace, "check_publication_metadata")

    assert result.returncode != 0
    assert expected in result.stderr
    assert path.read_text(encoding="utf-8") == corrupted


DESCRIBED = "An engine for declared test objects: forms, clocks and events."
LISTED = ("TNFR", "Declared Test Objects", "self-organization")


def _write_listings(workspace, *, description=DESCRIBED, keywords=LISTED):
    """Write four independent listings that repeat one description and list."""
    entries = "".join(f'  "{keyword}",\n' for keyword in keywords)
    (workspace / "pyproject.toml").write_text(
        "[project]\n"
        'name = "example"\n'
        f'description = "{description}"\n'
        f"keywords = [\n{entries}]\n"
        "\n[project.urls]\n"
        'Documentation = "https://example.org/docs/"\n',
        encoding="utf-8",
    )
    (workspace / ".zenodo.json").write_text(
        json.dumps({"keywords": list(keywords)}) + "\n", encoding="utf-8"
    )
    (workspace / "CITATION.cff").write_text(
        'title: "Example"\nkeywords:\n'
        + "".join(f'  - "{keyword}"\n' for keyword in keywords)
        + 'abstract: "Text."\n',
        encoding="utf-8",
    )
    (workspace / "mkdocs.yml").write_text(
        f'site_name: Example\nsite_description: "{description}"\n', encoding="utf-8"
    )


def test_one_description_and_keyword_list_pass_with_optimization(tmp_path):
    _write_listings(tmp_path)

    result = _run_check(tmp_path, "check_descriptive_metadata")

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    "relative, old, new, expected",
    (
        (".zenodo.json", '"TNFR", ', "", "Zenodo keywords differ"),
        (
            ".zenodo.json",
            '"TNFR", "Declared Test Objects"',
            '"Declared Test Objects", "TNFR"',
            "Zenodo keywords differ",
        ),
        ("CITATION.cff", '  - "TNFR"\n', "", "citation keywords differ"),
        (
            "CITATION.cff",
            '"self-organization"',
            "emergence",
            "citation keywords differ",
        ),
        ("mkdocs.yml", "forms, clocks", "forms", "site description differs"),
        ("mkdocs.yml", f'"{DESCRIBED}"', "Unquoted text", "site description differs"),
        ("pyproject.toml", '  "TNFR",\n', '  "TNFR",\n  "TNFR",\n', "repeat an entry"),
        ("pyproject.toml", '"self-organization"', '"###"', "repository topic"),
        ("pyproject.toml", '"self-organization"', "'single'", "double-quoted"),
        ("pyproject.toml", "forms, clocks", "forms,  " + "x" * 340, "at most 350"),
    ),
)
def test_listings_that_drift_from_the_project_are_refused(
    tmp_path, relative, old, new, expected
):
    _write_listings(tmp_path)
    path = tmp_path / relative
    original = path.read_text(encoding="utf-8")
    assert original.count(old) == 1
    path.write_text(original.replace(old, new), encoding="utf-8")

    result = _run_check(tmp_path, "check_descriptive_metadata")

    assert result.returncode != 0
    assert expected in result.stderr


def test_keywords_beyond_the_topic_limit_are_refused(tmp_path):
    _write_listings(tmp_path, keywords=tuple(f"keyword {n}" for n in range(21)))

    result = _run_check(tmp_path, "check_descriptive_metadata")

    assert result.returncode != 0
    assert "at most 20 distinct repository topics" in result.stderr


@pytest.fixture
def quickstart_workspace(documented_workspace, monkeypatch):
    workspace, checker = documented_workspace
    path = workspace / "README.md"
    path.write_bytes((CHECKER.parent.parent / "README.md").read_bytes())
    monkeypatch.setattr(checker, "REPO_ROOT", workspace)
    return path, checker


def test_quickstart_executes_only_its_section_and_preserves_the_document(
    quickstart_workspace,
):
    path, checker = quickstart_workspace
    original = path.read_text(encoding="utf-8")
    outside = '\n```python\nraise RuntimeError("outside Quick start")\n```\n'
    contents = outside + original + outside
    path.write_text(contents, encoding="utf-8")
    checker._check_readme_quickstart()
    assert path.read_text(encoding="utf-8") == contents


def test_changed_real_quickstart_is_not_replaced_by_the_old_hardcoded_example(
    quickstart_workspace,
):
    path, checker = quickstart_workspace
    original = path.read_text(encoding="utf-8")
    changed = original.replace(
        "```python\n", '```python\nprint("Unexpected quick-start output")\n', 1
    )
    assert changed != original
    path.write_text(changed, encoding="utf-8")
    with pytest.raises(RuntimeError, match="Quick start output has drifted"):
        checker._check_readme_quickstart()


def test_quickstart_compares_its_own_output_block_not_matching_text_elsewhere(
    quickstart_workspace,
):
    path, checker = quickstart_workspace
    original = path.read_text(encoding="utf-8")
    changed = original.replace("```text\n", "```text\nUnexpected expected output\n", 1)
    assert changed != original
    # The old expected output remains elsewhere, outside the selected section.
    unrelated = original.replace("## Quick start", "## Earlier example")
    path.write_text(
        changed + "\n## Unrelated retained text\n" + unrelated, encoding="utf-8"
    )
    with pytest.raises(RuntimeError, match="Quick start output has drifted"):
        checker._check_readme_quickstart()


@pytest.mark.parametrize(
    "old, new, expected",
    (
        ("## Quick start", "## Removed example", "one Quick start section"),
        (
            "## Quick start",
            "## Quick start\n\n## Quick start",
            "one Quick start section",
        ),
        ("```python", "```illustration", "one python block"),
        ("```python", "```python\npass\n```\n\n```python", "one python block"),
        ("```text", "```illustration", "one text block"),
        ("```text", "```text\nold\n```\n\n```text", "one text block"),
        (
            "```python\n",
            "```python\nfrom tnfr.sdk import NONEXISTENT_AUDIT_API\n",
            "cannot import name",
        ),
    ),
)
def test_quickstart_missing_ambiguous_or_broken_code_fails_under_optimization(
    quickstart_workspace,
    old,
    new,
    expected,
):
    path, _ = quickstart_workspace
    original = path.read_text(encoding="utf-8")
    corrupted = original.replace(old, new, 1)
    assert corrupted != original
    path.write_text(corrupted, encoding="utf-8")
    result = _run_check(path.parent, "_check_readme_quickstart")
    assert result.returncode != 0
    assert expected in result.stderr
    assert path.read_text(encoding="utf-8") == corrupted


def test_publication_links_accept_single_quoted_html_attributes(publication_workspace):
    path = publication_workspace / ".zenodo.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata["description"] = metadata["description"].replace('"', "'")
    path.write_text(json.dumps(metadata), encoding="utf-8")

    result = _run_check(publication_workspace, "check_publication_metadata")

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("corruption", ("overescaped", "text", "comment", "duplicate"))
def test_zenodo_requires_real_unambiguous_html_links_with_optimization(
    publication_workspace, corruption
):
    path = publication_workspace / ".zenodo.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    description = metadata["description"]
    if corruption == "overescaped":
        description = description.replace('"', '\\"')
    elif corruption == "text":
        description = description.replace("<a href=", "<span data-href=")
        description = description.replace("</a>", "</span>")
    elif corruption == "comment":
        description = "<!-- " + description + " -->"
    else:
        description = description.replace("<a href=", '<a href="wrong" href=', 1)
    metadata["description"] = description
    corrupted = json.dumps(metadata)
    path.write_text(corrupted, encoding="utf-8")

    result = _run_check(publication_workspace, "check_publication_metadata")

    assert result.returncode != 0
    assert "Zenodo description" in result.stderr
    assert path.read_text(encoding="utf-8") == corrupted


@pytest.mark.parametrize(
    "stale_target",
    (
        "https://github.com/fermga/TNFR-Python-Engine/releases/tag/v9.8.6",
        "https://github.com/fermga/TNFR-Python-Engine/tree/v9.8.6",
        "https://github.com/fermga/TNFR-Python-Engine/blob/v9.8.6/theory/README.md",
        "https://pypi.org/project/tnfr/9.8.6/",
    ),
)
def test_zenodo_rejects_stale_links_even_beside_current_links(
    publication_workspace, stale_target
):
    path = publication_workspace / ".zenodo.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata["description"] += f'<a href="{stale_target}">Stale publication</a>'
    corrupted = json.dumps(metadata)
    path.write_text(corrupted, encoding="utf-8")

    result = _run_check(publication_workspace, "check_publication_metadata")

    assert result.returncode != 0
    assert "description links to a different publication version" in result.stderr
    assert path.read_text(encoding="utf-8") == corrupted


@pytest.mark.parametrize(
    "identifiers", ([], [{"identifier": "https://pypi.org/project/tnfr/9.8.6/"}])
)
def test_zenodo_related_package_must_match_version(publication_workspace, identifiers):
    path = publication_workspace / ".zenodo.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata["related_identifiers"] = identifiers
    corrupted = json.dumps(metadata)
    path.write_text(corrupted, encoding="utf-8")

    result = _run_check(publication_workspace, "check_publication_metadata")

    assert result.returncode != 0
    assert "related PyPI identifier differs from project version" in result.stderr
    assert path.read_text(encoding="utf-8") == corrupted


@pytest.mark.parametrize(
    ("relative", "expected"),
    (
        (".zenodo.json", "Zenodo version differs from project"),
        ("CITATION.cff", "citation version differs from publication metadata"),
    ),
)
def test_publication_version_drift_fails_with_optimization(
    publication_workspace, relative, expected
):
    path = publication_workspace / relative
    corrupted = path.read_text(encoding="utf-8").replace("9.8.7", "9.8.6", 1)
    path.write_text(corrupted, encoding="utf-8")

    result = _run_check(publication_workspace, "check_publication_metadata")

    assert result.returncode != 0
    assert expected in result.stderr
    assert path.read_text(encoding="utf-8") == corrupted


@pytest.mark.parametrize("fallback", ('__version__ = "9.8.6"\n', "# Missing version\n"))
def test_missing_or_stale_source_fallback_fails_with_optimization(
    publication_workspace, fallback
):
    path = publication_workspace / "src" / "tnfr" / "_version.py"
    path.write_text(fallback, encoding="utf-8")

    result = _run_check(publication_workspace, "check_publication_metadata")

    assert result.returncode != 0
    assert "source fallback version differs from project" in result.stderr
    assert path.read_text(encoding="utf-8") == fallback


@pytest.mark.parametrize("check", ("check_agent_mirror", "check_contract_view"))
def test_valid_temporary_documents_pass_with_optimization(documented_workspace, check):
    workspace, _ = documented_workspace

    result = _run_check(workspace, check)

    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("optimized", (False, True))
def test_changed_postcondition_fails_with_operator_identity_preserved(
    documented_workspace, optimized
):
    workspace, _ = documented_workspace
    path = workspace / "docs" / "API_CONTRACTS.md"
    text = path.read_text(encoding="utf-8")
    row = next(line for line in text.splitlines() if line.startswith("| Emission |"))
    identity, _ = row.rsplit(" | ", 1)
    corrupt_row = identity + " | Arbitrary deletion of every graph node is permitted. |"
    path.write_text(text.replace(row, corrupt_row, 1), encoding="utf-8")

    result = _run_check(workspace, "check_contract_view", optimized=optimized)

    assert corrupt_row.rsplit(" | ", 1)[0] == identity
    assert result.returncode != 0
    assert "operator contract view drifted" in result.stderr
    assert path.read_text(encoding="utf-8") == text.replace(row, corrupt_row, 1)


@pytest.mark.parametrize("check", ("check_contract_view", "update_contract_view"))
@pytest.mark.parametrize("corruption", ("duplicate_start", "duplicate_end", "reversed"))
def test_ambiguous_or_reversed_markers_fail_before_writing(
    documented_workspace, check, corruption
):
    workspace, checker = documented_workspace
    path = workspace / "docs" / "API_CONTRACTS.md"
    text = path.read_text(encoding="utf-8")
    start, end = checker.CONTRACT_START, checker.CONTRACT_END
    if corruption == "duplicate_start":
        text += "\n" + start
    elif corruption == "duplicate_end":
        text += "\n" + end
    else:
        text = text.replace(start, "PLACEHOLDER", 1).replace(end, start, 1)
        text = text.replace("PLACEHOLDER", end, 1)
    path.write_text(text, encoding="utf-8")

    result = _run_check(workspace, check)

    assert result.returncode != 0
    expected = "markers are reversed" if corruption == "reversed" else "exactly one"
    assert expected in result.stderr
    assert path.read_text(encoding="utf-8") == text


def test_agent_mirror_drift_fails_with_optimization(documented_workspace):
    workspace, _ = documented_workspace
    canonical = (workspace / "AGENTS.md").read_bytes()
    mirror = workspace / ".github" / "agents" / "my-agent.md"
    mirror.write_bytes(canonical + b"Contradictory mirror-only instruction.\n")

    result = _run_check(workspace, "check_agent_mirror")

    assert result.returncode != 0
    assert "canonical agent mirror has drifted" in result.stderr
    assert (workspace / "AGENTS.md").read_bytes() == canonical


@pytest.fixture
def reference_workspace(tmp_path, monkeypatch):
    path = CHECKER.with_name("verify_internal_references.py")
    spec = importlib.util.spec_from_file_location("reference_checker_fixture", path)
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    monkeypatch.setattr(checker, "REPO_ROOT", tmp_path)
    examples = tmp_path / "examples"
    examples.mkdir()
    return tmp_path, examples, checker


def test_missing_search_root_does_not_hide_valid_selected_references(
    reference_workspace,
):
    _, examples, checker = reference_workspace
    (examples / "guide.md").write_text(
        "# Guide\n[This guide](#guide)\n", encoding="utf-8"
    )

    references, failures = checker.verify(iter(("examples", "missing-owner.md")))

    assert references == 1
    assert failures == ["missing search root: missing-owner.md"]


def test_reference_cli_rejects_missing_search_directory(
    reference_workspace, monkeypatch, capsys
):
    _, _, checker = reference_workspace
    monkeypatch.setattr(
        sys, "argv", ["verify_internal_references.py", "--ci", "--dirs", "missing"]
    )

    assert checker.main() == 1
    output = capsys.readouterr().out
    assert "missing search root: missing" in output
    assert "All internal Markdown targets and fragments are valid" not in output


def test_documentation_links_include_own_repository_urls_and_reference_style(
    reference_workspace,
):
    workspace, examples, checker = reference_workspace
    theory = workspace / "theory"
    theory.mkdir()
    (theory / "Pressure Form.md").write_text(
        "# Pressure and form\n\n## Capacity\n", encoding="utf-8"
    )
    (examples / "guide.md").write_text(
        "# User guide\n\n"
        "[Local chapter](../theory/Pressure%20Form.md#pressure-and-form)\n\n"
        "[Repository chapter](https://github.com/fermga/TNFR-Python-Engine/"
        "blob/main/theory/Pressure%20Form.md#capacity)\n\n"
        "[Capacity details][capacity]\n\n"
        '[capacity]: ../theory/Pressure%20Form.md#capacity "Capacity definition"\n',
        encoding="utf-8",
    )

    references, failures = checker.verify(["."])

    assert references == 3
    assert failures == []


@pytest.mark.parametrize(
    "math",
    (
        "\\[\n\\left[a\\right](T)\n[not-a-reference]: absent-math.md\n\\]",
        r"\(\left[a\right](T)\)",
        r"\\\[\left[a\right](T)\\\]",
        r"\\\(\left[a\right](T)\\\)",
        r"$$[algebra](T)$$",
        r"$[algebra](T)$",
    ),
)
def test_math_wrappers_hide_algebra_but_leave_real_links_checked(
    reference_workspace, math
):
    _, examples, checker = reference_workspace
    (examples / "target.md").write_text("# Real target\n", encoding="utf-8")
    (examples / "guide.md").write_text(
        "[Valid](target.md#real-target)\n\n" + math + "\n\n[Broken](absent-prose.md)\n",
        encoding="utf-8",
    )

    references, failures = checker.verify(["."])

    assert references == 2
    assert len(failures) == 1
    assert "absent-prose.md" in failures[0]


@pytest.mark.parametrize(
    "prose",
    (
        r"\[ [Ordinary](missing.md)",
        r"[Ordinary](missing.md) \]",
        r"\( [Ordinary](missing.md)",
        r"[Ordinary](missing.md) \)",
        r"\\[ [Ordinary](missing.md) \\]",
        r"\\( [Ordinary](missing.md) \\)",
        r"\[ [Ordinary](missing.md) \\]",
        r"\\[ [Ordinary](missing.md) \]",
        r"\[ [Ordinary](missing.md) \)",
        r"\[ [Ordinary](missing.md) \( [Algebra](T) \)",
    ),
)
def test_unmatched_or_escaped_tex_wrappers_do_not_hide_links(
    reference_workspace, prose
):
    _, examples, checker = reference_workspace
    (examples / "target.md").write_text("# Target\n", encoding="utf-8")
    (examples / "guide.md").write_text(
        prose + "\n\n[Outside](target.md)\n", encoding="utf-8"
    )

    references, failures = checker.verify(["."])

    assert references == 2
    assert len(failures) == 1
    assert "missing.md" in failures[0]


def test_fenced_markdown_examples_do_not_create_live_references(reference_workspace):
    _, examples, checker = reference_workspace
    (examples / "target.md").write_text("# Real target\n", encoding="utf-8")
    (examples / "guide.md").write_text(
        "# Guide\n\n[Real](target.md#real-target)\n\n"
        "````markdown\n[Not a link](missing-backtick.md)\n"
        "```\n[not-a-reference]: missing-reference.md\n````\n\n"
        "~~~markdown\n[Not a link](missing-tilde.md#missing)\n~~~\n\n"
        "`[Inline example](missing-inline.md)`\n",
        encoding="utf-8",
    )

    references, failures = checker.verify(["."])

    assert references == 1
    assert failures == []


@pytest.mark.parametrize(
    "original, expected",
    [
        (
            "Before `multi\n[example](docs/)` after\n",
            "Before `multi\n[example](docs/)` after\n",
        ),
        (r"Escaped \` [real](docs/) \`", r"Escaped \` [real](docs/README.md) \`"),
        (
            "``[example](docs/) `inner` `` [live](docs/)",
            "``[example](docs/) `inner` `` [live](docs/README.md)",
        ),
        (
            "`[example](docs/)\\` [live](docs/)",
            "`[example](docs/)\\` [live](docs/README.md)",
        ),
    ],
)
def test_prose_rewriting_preserves_code_span_boundaries(original, expected):
    from scripts.verify_internal_references import rewrite_markdown_prose

    assert (
        rewrite_markdown_prose(
            original, lambda text: text.replace("(docs/)", "(docs/README.md)")
        )
        == expected
    )


def test_unmatched_backticks_cannot_hide_links_in_another_paragraph(
    reference_workspace,
):
    _, examples, checker = reference_workspace
    original = "Unmatched `\n\n[real](absent.md)\n\nAnother `\n"
    (examples / "guide.md").write_text(original, encoding="utf-8")

    rewritten = checker.rewrite_markdown_prose(
        original, lambda text: text.replace("absent.md", "replacement.md")
    )
    references, failures = checker.verify(["."])

    assert "[real](replacement.md)" in rewritten
    assert references == 1
    assert len(failures) == 1
    assert "absent.md" in failures[0]


@pytest.mark.parametrize("fragment", ("real-topic", "absent"))
def test_directory_fragments_follow_the_index_used_by_site_staging(
    reference_workspace, fragment
):
    workspace, examples, checker = reference_workspace
    docs = workspace / "docs"
    docs.mkdir()
    (docs / "README.md").write_text("# Real topic\n", encoding="utf-8")
    (examples / "guide.md").write_text(
        f"[Directory index](../docs/#{fragment})\n", encoding="utf-8"
    )

    references, failures = checker.verify(["."])

    assert references == 1
    assert bool(failures) == (fragment == "absent")
    if failures:
        assert failures[0].startswith("missing fragment:")


@pytest.fixture
def staging_workspace(tmp_path, monkeypatch):
    from scripts import prepare_docs as staging

    monkeypatch.setattr(staging, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(staging, "STAGE_DIR", tmp_path / "build" / "docs-source")
    for relative in staging.ROOT_FILES:
        (tmp_path / relative).write_text("placeholder\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Home\n", encoding="utf-8")
    return staging, tmp_path


@pytest.mark.parametrize("container", ("output", "results"))
def test_staging_exclusions_are_relative_to_checkout(tmp_path, monkeypatch, container):
    from scripts import prepare_docs as staging

    workspace = tmp_path / container / "checkout"
    workspace.mkdir(parents=True)
    monkeypatch.setattr(staging, "REPO_ROOT", workspace)
    monkeypatch.setattr(staging, "STAGE_DIR", workspace / "build" / "docs-source")
    for relative in staging.ROOT_FILES:
        (workspace / relative).write_text("placeholder\n", encoding="utf-8")
    (workspace / "README.md").write_text("# Home\n", encoding="utf-8")
    sources = {
        "docs/owner.md": b"# Maintained owner\n",
        "docs/assets/evidence.json": b'{"retained":"source bytes"}\r\n',
        "docs/output/generated.json": b'{"generated":true}\n',
        "examples/results/generated.md": b"# Local output\n",
    }
    for relative, payload in sources.items():
        path = workspace / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)

    output = staging.prepare()

    for relative in ("docs/owner.md", "docs/assets/evidence.json"):
        assert (output / relative).read_bytes() == sources[relative]
    assert not (output / "docs/output").exists()
    assert not (output / "examples/results").exists()
    assert all(
        (workspace / relative).read_bytes() == payload
        for relative, payload in sources.items()
    )


def test_git_staging_keeps_tracked_evidence_and_untracked_sources_but_not_ignored_files(
    staging_workspace, monkeypatch
):
    staging, workspace = staging_workspace
    git = shutil.which("git")
    if git is None:
        pytest.skip("Git is required for checkout-inventory coverage")
    subprocess.run([git, "init", "--quiet", str(workspace)], check=True)
    (workspace / ".gitignore").write_text(
        "build/\ndocs/assets/*.json\ndocs/assets/generated.steps/\n",
        encoding="utf-8",
    )
    sources = {
        "docs/assets/retained \u00e9.json": b'{"frozen":"exact source bytes"}\r\n',
        "docs/assets/generated.json": b'{"unretained":true}\n',
        "docs/assets/generated.steps/step-1.json": b'{"temporary":1}\n',
        "docs/new_owner.md": b"# New owner\n[Home](../README.md#home)\n",
        "docs/assets/source.zip": b"retained untracked archive bytes",
        "docs/unsupported.bin": b"outside positive extension rules",
    }
    for relative, payload in sources.items():
        path = workspace / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    subprocess.run(
        [
            git,
            "-C",
            str(workspace),
            "add",
            "-f",
            "--",
            "docs/assets/retained \u00e9.json",
        ],
        check=True,
    )
    original_run = subprocess.run
    inventory_calls = []

    def run_inventory(*args, **kwargs):
        inventory_calls.append(args[0])
        return original_run(*args, **kwargs)

    monkeypatch.setattr(staging.subprocess, "run", run_inventory)
    output = staging.prepare()

    assert len(inventory_calls) == 1
    assert inventory_calls[0][-5:] == [
        "ls-files",
        "--cached",
        "--others",
        "--exclude-standard",
        "-z",
    ]
    assert (output / "docs/assets/retained \u00e9.json").read_bytes() == sources[
        "docs/assets/retained \u00e9.json"
    ]
    assert (output / "docs/assets/source.zip").read_bytes() == sources[
        "docs/assets/source.zip"
    ]
    assert "[Home](../index.md#home)" in (output / "docs/new_owner.md").read_text()
    assert not (output / "docs/assets/generated.json").exists()
    assert not (output / "docs/assets/generated.steps").exists()
    assert not (output / "docs/unsupported.bin").exists()
    assert all(
        (workspace / name).read_bytes() == data for name, data in sources.items()
    )


def test_source_archive_staging_uses_positive_rules_without_git(
    staging_workspace, monkeypatch
):
    staging, workspace = staging_workspace
    (workspace / ".gitignore").write_text("docs/assets/*.json\n", encoding="utf-8")
    evidence = workspace / "docs/assets/retained.json"
    evidence.parent.mkdir(parents=True)
    evidence.write_bytes(b'{"archived":true}\r\n')
    (evidence.parent / "excluded.bin").write_bytes(b"not a declared site input")

    def unexpected_git_query(*args, **kwargs):
        raise AssertionError("An extracted source tree does not need Git")

    monkeypatch.setattr(staging.subprocess, "run", unexpected_git_query)
    output = staging.prepare()

    assert (output / "docs/assets/retained.json").read_bytes() == evidence.read_bytes()
    assert not (output / "docs/assets/excluded.bin").exists()


def test_staging_shares_payloads_but_never_writes_through_to_sources(
    staging_workspace,
):
    staging, workspace = staging_workspace
    archive = workspace / "docs/assets/evidence.zip"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b"retained archive bytes")
    page = workspace / "docs/page.md"
    page_source = b"# Page\n[Home](../README.md#home)\n[Archive](assets/evidence.zip)\n"
    page.write_bytes(page_source)

    output = staging.prepare()

    staged_archive = output / "docs/assets/evidence.zip"
    staged_page = output / "docs/page.md"
    assert staged_archive.read_bytes() == b"retained archive bytes"
    assert "[Home](../index.md#home)" in staged_page.read_text(encoding="utf-8")
    assert not staged_page.samefile(page)
    assert page.read_bytes() == page_source
    if staged_archive.samefile(archive):
        staging._replace_staged(staged_archive, b"replacement")
        assert staged_archive.read_bytes() == b"replacement"
        assert archive.read_bytes() == b"retained archive bytes"
        staging.prepare()
        assert archive.read_bytes() == b"retained archive bytes"


def test_staging_copies_when_hard_links_are_unavailable(staging_workspace, monkeypatch):
    staging, workspace = staging_workspace
    archive = workspace / "docs/assets/evidence.json"
    archive.parent.mkdir(parents=True)
    archive.write_bytes(b'{"retained":true}\r\n')

    def no_links(*args, **kwargs):
        raise OSError("hard links unsupported")

    monkeypatch.setattr(staging.os, "link", no_links)
    output = staging.prepare()

    staged = output / "docs/assets/evidence.json"
    assert staged.read_bytes() == archive.read_bytes()
    assert not staged.samefile(archive)


@pytest.mark.parametrize(
    "error",
    (FileNotFoundError("git unavailable"), subprocess.CalledProcessError(128, "git")),
)
def test_failed_checkout_inventory_preserves_existing_stage(
    staging_workspace, monkeypatch, error
):
    staging, workspace = staging_workspace
    (workspace / ".git").mkdir()
    prior = staging.STAGE_DIR / "prior.json"
    prior.parent.mkdir(parents=True)
    prior.write_bytes(b'{"existing":"stage"}\n')

    def failed_inventory(*args, **kwargs):
        raise error

    monkeypatch.setattr(staging.subprocess, "run", failed_inventory)
    with pytest.raises(
        RuntimeError, match="Cannot inventory Git documentation sources"
    ):
        staging.prepare()
    assert prior.read_bytes() == b'{"existing":"stage"}\n'


def test_staging_preserves_inline_and_reference_link_destinations(
    tmp_path, monkeypatch
):
    path = CHECKER.with_name("prepare_docs.py")
    spec = importlib.util.spec_from_file_location("staging_under_test", path)
    staging = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(staging)
    monkeypatch.setattr(staging, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(staging, "STAGE_DIR", tmp_path / "build" / "docs-source")
    for relative in staging.ROOT_FILES:
        (tmp_path / relative).write_text("placeholder\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Home\n", encoding="utf-8")
    examples = tmp_path / "examples"
    examples.mkdir()
    original = (
        "[Inline](../README.md#home)\n[Reference][home]\n"
        '[home]: <../README.md#home> "Home title"\n'
        "[Subdirectory](../docs/)\n[Source folder](../src/tnfr/)\n"
        "`[Inline example](../README.md#home)`\n"
        "````markdown\n[Code example](../README.md#home)\n"
        "```\n[example]: ../README.md#home\n````\n"
        "~~~markdown\n[Other example](../docs/)\n~~~\n"
    )
    (examples / "guide.md").write_text(original, encoding="utf-8")
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "README.md").write_text("# Documentation\n", encoding="utf-8")
    typing_guide = Path("typings/README.md")
    (tmp_path / typing_guide).parent.mkdir()
    guide_title = "# Type declarations\n"
    (tmp_path / typing_guide).write_text(guide_title, encoding="utf-8")
    testing_link = f"[Type declarations]({typing_guide.as_posix()})\n"
    (tmp_path / "TESTING.md").write_text(testing_link, encoding="utf-8")
    (tmp_path / "src" / "tnfr").mkdir(parents=True)

    output = staging.prepare()

    rendered = (output / "examples" / "guide.md").read_text(encoding="utf-8")
    assert "[Inline](../index.md#home)" in rendered
    assert '[home]: <../index.md#home> "Home title"' in rendered
    assert "[Subdirectory](../docs/README.md)" in rendered
    assert "https://github.com/fermga/TNFR-Python-Engine/tree/main/src/tnfr" in rendered
    assert "`[Inline example](../README.md#home)`" in rendered
    assert (
        "````markdown\n[Code example](../README.md#home)\n"
        "```\n[example]: ../README.md#home\n````\n"
    ) in rendered
    assert "~~~markdown\n[Other example](../docs/)\n~~~\n" in rendered
    assert (output / "index.md").is_file()
    assert not (output / "README.md").exists()
    assert (output / "TESTING.md").read_text(encoding="utf-8") == testing_link
    assert (output / typing_guide).read_text(encoding="utf-8") == guide_title
    assert (examples / "guide.md").read_text(encoding="utf-8") == original


def test_frozen_markdown_capture_keeps_bytes_and_archive_without_excluding_live_docs(
    reference_workspace, monkeypatch
):
    from scripts import prepare_docs as staging

    workspace, _, checker = reference_workspace
    monkeypatch.setattr(staging, "REPO_ROOT", workspace)
    monkeypatch.setattr(staging, "STAGE_DIR", workspace / "build" / "docs-source")
    for relative in staging.ROOT_FILES:
        (workspace / relative).write_text("placeholder\n", encoding="utf-8")
    (workspace / "README.md").write_text("# Home\n", encoding="utf-8")

    captured = Path("docs/assets/localized_mobile_interaction/protocol-proof.md")
    frozen = workspace / captured
    frozen.parent.mkdir(parents=True)
    frozen_bytes = b"# Frozen protocol\r\n[Historical](original-relative-path.md)\r\n"
    frozen.write_bytes(frozen_bytes)
    maintained = (
        captured.with_name("guide.md"),
        Path("docs/assets/another_case/protocol-proof.md"),
        Path("theory/nodal/LOCALIZED_MOBILE_INTERACTION.md"),
    )
    for relative in maintained:
        document = workspace / relative
        document.parent.mkdir(parents=True, exist_ok=True)
        document.write_text(
            "# Live owner\n[Broken live link](missing.md)\n", encoding="utf-8"
        )
    archive = frozen.with_name("source.zip")
    with zipfile.ZipFile(archive, "w") as stream:
        stream.writestr("protocol-proof.md", frozen_bytes)
    archive_bytes = archive.read_bytes()

    references, failures = checker.verify(["docs", "theory"])
    assert references == len(maintained)
    assert len(failures) == len(maintained)
    for relative in maintained:
        assert any(
            relative.as_posix() in failure.replace("\\", "/") for failure in failures
        )
    assert checker.verify([captured.as_posix()]) == (0, [])

    output = staging.prepare()
    assert not (output / captured).exists()
    assert all((output / relative).is_file() for relative in maintained)
    staged_archive = output / archive.relative_to(workspace)
    assert staged_archive.read_bytes() == archive_bytes
    with zipfile.ZipFile(staged_archive) as stream:
        assert stream.read("protocol-proof.md") == frozen_bytes
    assert frozen.read_bytes() == frozen_bytes
    assert archive.read_bytes() == archive_bytes


def test_staged_adjacent_display_math_renders_without_a_false_link(
    tmp_path, monkeypatch
):
    markdown = pytest.importorskip("markdown")
    pytest.importorskip("pymdownx.arithmatex")
    from scripts import prepare_docs as staging

    monkeypatch.setattr(staging, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(staging, "STAGE_DIR", tmp_path / "build" / "docs-source")
    for relative in staging.ROOT_FILES:
        (tmp_path / relative).write_text("placeholder\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Home\n", encoding="utf-8")
    examples = tmp_path / "examples"
    examples.mkdir()
    (examples / "target.md").write_text("# Live target\n", encoding="utf-8")
    display = "\\[\nD=\\gamma^3\\ell\\left[\nu_1-u_2\n\\right](T).\n\\]\n"
    original = "Prose immediately before.\n" + display + "After [Live](target.md).\n"
    source = examples / "guide.md"
    canonical = original.replace("\n", "\r\n").encode("utf-8")
    source.write_bytes(canonical)

    output = staging.prepare()

    staged = (output / "examples" / "guide.md").read_text(encoding="utf-8")
    assert (
        staged
        == "Prose immediately before.\n\n" + display + "\nAfter [Live](target.md).\n"
    )
    assert staging._separate_display_math(staged) == staged
    assert source.read_bytes() == canonical
    rendered = markdown.markdown(
        staged,
        extensions=["pymdownx.arithmatex"],
        extension_configs={"pymdownx.arithmatex": {"generic": True}},
    )
    assert '<div class="arithmatex">' in rendered
    assert 'href="T"' not in rendered
    assert 'href="target.md"' in rendered
    assert r"\right](T)" in rendered


@pytest.mark.parametrize(
    "unchanged",
    (
        "```tex\n\\[\na\n\\]\n```\n",
        "~~~tex\n\\[\na\n\\]\n~~~\n",
        "`multiline example\n\\[\na\n\\]\n`\n",
        "`code`\\[\na\n\\]\nAfter\n",
        "Before\n\\[\na\n\\]`code`\nAfter\n",
        "    \\[\n    a\n    \\]\n",
        "\tBefore\n\t\\[\n\ta\n\t\\]\n\tAfter\n",
        " \tBefore\n \t\\[\n \ta\n \t\\]\n \tAfter\n",
        "\\\\[\na\n\\\\]\n",
        "Before\n\\[\na\nUnclosed display\n",
        "Before\na\n\\]\nUnopened display\n",
        r"Inline \(a\) and inline \[b\] remain unchanged.",
    ),
)
def test_display_staging_preserves_code_inline_escaped_and_unmatched_text(unchanged):
    from scripts.prepare_docs import _separate_display_math

    assert _separate_display_math(unchanged) == unchanged


def test_display_staging_adds_only_missing_boundaries_between_matched_blocks():
    from scripts.prepare_docs import _separate_display_math

    first, second = "\\[\na\n\\]\n", "\\[\nb\n\\]\n"
    original = "Before\n" + first + second + "After\n"
    expected = "Before\n\n" + first + "\n" + second + "\nAfter\n"
    assert _separate_display_math(original) == expected
    assert _separate_display_math(expected) == expected
    assert first in expected and second in expected


@pytest.mark.parametrize(
    "link, expected_failure",
    (
        ("[Missing file](absent.md)", "missing target"),
        (
            "[Missing heading](https://github.com/fermga/TNFR-Python-Engine/"
            "blob/main/examples/target.md#absent)",
            "missing fragment",
        ),
        (
            "[Code heading][code]\n\n[code]: target.md#only-in-code",
            "missing fragment",
        ),
    ),
)
def test_live_missing_targets_and_fragments_are_rejected(
    reference_workspace, link, expected_failure
):
    _, examples, checker = reference_workspace
    (examples / "target.md").write_text(
        "# Real heading\n\n```markdown\n## Only in code\n```\n",
        encoding="utf-8",
    )
    (examples / "guide.md").write_text("# Guide\n\n" + link + "\n", encoding="utf-8")

    references, failures = checker.verify(["."])

    assert references == 1
    assert len(failures) == 1
    assert failures[0].startswith(expected_failure + ":")
    assert "guide.md" in failures[0]


def _populate_catalog(workspace, checker, directory):
    folder = workspace / directory
    excluded = folder / ("research/archive" if directory == "theory" else "assets")
    (folder / "nodal").mkdir(parents=True)
    excluded.mkdir(parents=True)
    (folder / "FOUNDATION.md").write_text("# Foundation\n", encoding="utf-8")
    (folder / "nodal" / "CLOSURE.md").write_text("# Closure\n", encoding="utf-8")
    (excluded / "HISTORICAL.md").write_text("# Historical result\n", encoding="utf-8")
    start = getattr(checker, directory.upper() + "_CATALOG_START")
    end = getattr(checker, directory.upper() + "_CATALOG_END")
    contract_row = (
        "| [Contracts](API_CONTRACTS.md) | Registry |\n" if directory == "docs" else ""
    )
    (folder / "README.md").write_text(
        "# Owner index\n\n"
        "[Quick foundation link](FOUNDATION.md)\n" + start + "\n\n## Foundations\n\n"
        "| Document | Scope |\n| --- | --- |\n"
        "| [Foundation](FOUNDATION.md#foundation) | Definition |\n"
        "| [Closure](nodal/CLOSURE.md) | Conditional theorem |\n\n"
        + contract_row
        + end
        + f"\n\n[Excluded owner]({excluded.relative_to(folder).as_posix()}/HISTORICAL.md)\n",
        encoding="utf-8",
    )


@pytest.fixture
def theory_catalog_workspace(documented_workspace, monkeypatch):
    workspace, checker = documented_workspace
    monkeypatch.setattr(checker, "REPO_ROOT", workspace)
    _populate_catalog(workspace, checker, "theory")
    return workspace, checker


@pytest.fixture
def docs_catalog_workspace(documented_workspace, monkeypatch):
    workspace, checker = documented_workspace
    monkeypatch.setattr(checker, "REPO_ROOT", workspace)
    _populate_catalog(workspace, checker, "docs")
    return workspace, checker


@pytest.mark.parametrize(
    "relative",
    (
        "theory/nodal/CLOSURE.md",
        "docs/nodal/CLOSURE.md",
        "theory/README.md",
        "docs/README.md",
    ),
)
def test_documentation_size_rejects_oversized_owners_under_optimization(
    documented_workspace, monkeypatch, relative
):
    workspace, checker = documented_workspace
    monkeypatch.setattr(checker, "REPO_ROOT", workspace)
    for directory in ("theory", "docs"):
        _populate_catalog(workspace, checker, directory)
    owner = workspace / relative
    limit = checker.MAX_DOCUMENTATION_OWNER_BYTES
    head, line = b"# Maintained owner\n", b"Content.\n"
    lines, rest = divmod(limit - len(head), len(line))
    exact = head + line * lines + b"x" * rest
    assert len(exact) == limit
    # CRLF on disk is larger than the budget; the normalized reading cost is not.
    owner.write_bytes(exact.replace(b"\n", b"\r\n"))
    assert owner.stat().st_size > limit
    checker.check_documentation_size()
    with owner.open("ab") as document:
        document.write(b"y")
    before = owner.read_bytes()

    result = _run_check(workspace, "check_documentation_size")

    assert result.returncode != 0
    assert relative in result.stderr
    assert f"{limit + 1} bytes (limit {limit})" in result.stderr
    assert (
        "split by model and responsibility and preserve frozen evidence"
        in result.stderr
    )
    assert owner.read_bytes() == before


def test_documentation_size_preserves_excluded_archive_and_evidence(
    documented_workspace, monkeypatch
):
    workspace, checker = documented_workspace
    monkeypatch.setattr(checker, "REPO_ROOT", workspace)
    for directory in ("theory", "docs"):
        _populate_catalog(workspace, checker, directory)
    paths = (
        workspace / "theory/research/archive/HISTORICAL.md",
        workspace / "docs/assets/HISTORICAL.md",
    )
    frozen = b"Retained source-bound evidence.\n" * 5000
    for path in paths:
        path.write_bytes(frozen)

    checker.check_documentation_size()

    assert all(path.read_bytes() == frozen for path in paths)


def test_current_documentation_owners_fit_the_size_limit(documented_workspace):
    _, checker = documented_workspace
    checker.check_documentation_size()


def test_theory_catalog_covers_nested_owners_without_counting_quick_links_or_archive(
    theory_catalog_workspace,
):
    workspace, checker = theory_catalog_workspace
    before = (workspace / "theory" / "README.md").read_bytes()
    checker.check_theory_catalog()
    assert (workspace / "theory" / "README.md").read_bytes() == before


@pytest.mark.parametrize(
    "link, expected",
    (
        ("[Repeated foundation](./FOUNDATION.md#another-fragment)", "duplicate"),
        ("[Deleted owner](nodal/DELETED.md)", "unknown or archived"),
        ("[Historical](research/archive/HISTORICAL.md)", "unknown or archived"),
        ("[Technical contract](../docs/API_CONTRACTS.md)", "unknown or archived"),
    ),
)
def test_theory_catalog_rejects_duplicate_stale_archive_and_nonowner_entries(
    theory_catalog_workspace, link, expected
):
    workspace, checker = theory_catalog_workspace
    index = workspace / "theory" / "README.md"
    index.write_text(
        index.read_text(encoding="utf-8").replace(
            checker.THEORY_CATALOG_END,
            "| " + link + " | Extra primary entry |\n" + checker.THEORY_CATALOG_END,
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match=expected + " primary theory documents"):
        checker.check_theory_catalog()


def test_theory_catalog_requires_a_primary_entry_despite_a_quick_link(
    theory_catalog_workspace,
):
    workspace, checker = theory_catalog_workspace
    index = workspace / "theory" / "README.md"
    index.write_text(
        index.read_text(encoding="utf-8").replace(
            "| [Foundation](FOUNDATION.md#foundation) | Definition |\n", ""
        ),
        encoding="utf-8",
    )
    with pytest.raises(
        RuntimeError, match="missing primary theory documents.*FOUNDATION"
    ):
        checker.check_theory_catalog()


def test_new_theory_owner_cannot_be_lost_even_with_python_optimization(
    theory_catalog_workspace,
):
    workspace, _ = theory_catalog_workspace
    (workspace / "theory" / "nodal" / "NEW_RESULT.md").write_text(
        "# New conditional result\n", encoding="utf-8"
    )
    result = _run_check(workspace, "check_theory_catalog", optimized=True)
    assert result.returncode != 0
    assert "missing primary theory documents" in result.stderr
    assert "NEW_RESULT.md" in result.stderr


def test_theory_catalog_ignores_fenced_illustrations_and_external_links(
    theory_catalog_workspace,
):
    workspace, checker = theory_catalog_workspace
    index = workspace / "theory" / "README.md"
    index.write_text(
        index.read_text(encoding="utf-8").replace(
            checker.THEORY_CATALOG_END,
            "```markdown\n[Not a primary entry](ABSENT.md)\n```\n"
            "[External example](https://example.org/OTHER.md)\n"
            + checker.THEORY_CATALOG_END,
        ),
        encoding="utf-8",
    )
    checker.check_theory_catalog()


@pytest.mark.parametrize("corruption", ("missing", "duplicate", "reversed"))
def test_theory_catalog_requires_one_ordered_region(
    theory_catalog_workspace, corruption
):
    workspace, checker = theory_catalog_workspace
    index = workspace / "theory" / "README.md"
    document = index.read_text(encoding="utf-8")
    if corruption == "missing":
        document = document.replace(checker.THEORY_CATALOG_END, "")
    elif corruption == "duplicate":
        document += checker.THEORY_CATALOG_START
    else:
        document = document.replace(checker.THEORY_CATALOG_START, "temporary-start")
        document = document.replace(
            checker.THEORY_CATALOG_END, checker.THEORY_CATALOG_START
        )
        document = document.replace("temporary-start", checker.THEORY_CATALOG_END)
    index.write_text(document, encoding="utf-8")
    with pytest.raises(RuntimeError, match="catalog region|markers are reversed"):
        checker.check_theory_catalog()


def _populate_navigation(workspace, checker, directory):
    start = getattr(checker, directory.upper() + "_NAVIGATION_START")
    end = getattr(checker, directory.upper() + "_NAVIGATION_END")
    (workspace / "mkdocs.yml").write_text(
        "custom: !!python/name:example.callback\nnav:\n"
        "  - Home: index.md\n"
        + start
        + "\n  - Obsolete tree: obsolete.md\n"
        + end
        + "\n      - Historical archive: theory/research/archive/README.md\n"
        "  - Examples: examples/README.md\n",
        encoding="utf-8",
    )


@pytest.fixture
def theory_navigation_workspace(theory_catalog_workspace):
    workspace, checker = theory_catalog_workspace
    _populate_navigation(workspace, checker, "theory")
    return workspace, checker


@pytest.fixture
def docs_navigation_workspace(docs_catalog_workspace):
    workspace, checker = docs_catalog_workspace
    _populate_navigation(workspace, checker, "docs")
    return workspace, checker


@pytest.fixture(params=["theory", "docs"])
def catalog_navigation_workspace(request):
    workspace, checker = request.getfixturevalue(
        request.param + "_navigation_workspace"
    )
    return workspace, checker, request.param


def test_catalog_navigation_generation_is_idempotent_and_preserves_ancillary_yaml(
    catalog_navigation_workspace,
):
    workspace, checker, directory = catalog_navigation_workspace
    path = workspace / "mkdocs.yml"
    index = workspace / directory / "README.md"
    original_index = index.read_bytes()
    before = path.read_text(encoding="utf-8")
    start, end = getattr(checker, f"{directory}_navigation_region")(before)
    getattr(checker, f"update_{directory}_navigation")()
    generated = path.read_text(encoding="utf-8")
    assert generated.startswith(before[:start])
    assert generated.endswith(before[end:])
    assert '      - "Foundations":\n' in generated
    assert f'          - "Foundation": {directory}/FOUNDATION.md\n' in generated
    assert f'          - "Closure": {directory}/nodal/CLOSURE.md\n' in generated
    assert "#foundation" not in generated
    assert "Quick foundation" not in generated
    getattr(checker, f"check_{directory}_navigation")()
    getattr(checker, f"update_{directory}_navigation")()
    assert path.read_text(encoding="utf-8") == generated
    assert index.read_bytes() == original_index


@pytest.mark.parametrize(
    "old, new, expected_label",
    (
        ("## Foundations", '## State: "definitions"', 'State: "definitions"'),
        (
            "[Foundation](FOUNDATION.md#foundation)",
            '[Form: "EPI"](FOUNDATION.md#foundation)',
            'Form: "EPI"',
        ),
    ),
)
def test_catalog_title_or_group_change_rejects_stale_nav_and_generates_safe_yaml_labels(
    catalog_navigation_workspace, old, new, expected_label
):
    import json

    workspace, checker, directory = catalog_navigation_workspace
    getattr(checker, f"update_{directory}_navigation")()
    index = workspace / directory / "README.md"
    index.write_text(
        index.read_text(encoding="utf-8").replace(old, new), encoding="utf-8"
    )
    getattr(checker, f"check_{directory}_catalog")()
    with pytest.raises(RuntimeError, match=directory + " navigation drifted"):
        getattr(checker, f"check_{directory}_navigation")()
    getattr(checker, f"update_{directory}_navigation")()
    getattr(checker, f"check_{directory}_navigation")()
    label = json.dumps(expected_label, ensure_ascii=False)
    assert "- " + label + ":" in (workspace / "mkdocs.yml").read_text(encoding="utf-8")


def test_catalog_and_navigation_share_only_the_first_link_of_primary_rows(
    catalog_navigation_workspace,
):
    workspace, checker, directory = catalog_navigation_workspace
    index = workspace / directory / "README.md"
    index.write_text(
        index.read_text(encoding="utf-8")
        .replace("| Definition |", "| See [closure](nodal/CLOSURE.md) |")
        .replace(
            getattr(checker, directory.upper() + "_CATALOG_END"),
            "| No primary link | [Context only](ABSENT.md) |\n"
            + getattr(checker, directory.upper() + "_CATALOG_END"),
        )
        + "\n## Unrelated reading route\n| [Extra title](FOUNDATION.md) | Context |\n",
        encoding="utf-8",
    )
    getattr(checker, f"check_{directory}_catalog")()
    rendered = getattr(checker, f"render_{directory}_navigation")()
    assert rendered.count(f"{directory}/FOUNDATION.md") == 1
    assert rendered.count(f"{directory}/nodal/CLOSURE.md") == 1
    assert "Extra title" not in rendered
    assert "Unrelated reading route" not in rendered


@pytest.mark.parametrize("corruption", ("missing", "indented", "reversed"))
def test_generated_navigation_requires_ordered_column_zero_markers(
    catalog_navigation_workspace, corruption
):
    workspace, checker, directory = catalog_navigation_workspace
    path = workspace / "mkdocs.yml"
    document = path.read_text(encoding="utf-8")
    if corruption == "missing":
        document = document.replace(
            getattr(checker, directory.upper() + "_NAVIGATION_START"), ""
        )
    elif corruption == "indented":
        document = document.replace(
            getattr(checker, directory.upper() + "_NAVIGATION_START"),
            "  " + getattr(checker, directory.upper() + "_NAVIGATION_START"),
        )
    else:
        document = document.replace(
            getattr(checker, directory.upper() + "_NAVIGATION_START"), "temporary-start"
        )
        document = document.replace(
            getattr(checker, directory.upper() + "_NAVIGATION_END"),
            getattr(checker, directory.upper() + "_NAVIGATION_START"),
        )
        document = document.replace(
            "temporary-start", getattr(checker, directory.upper() + "_NAVIGATION_END")
        )
    path.write_text(document, encoding="utf-8")
    with pytest.raises(RuntimeError, match="column zero|markers are reversed"):
        getattr(checker, f"update_{directory}_navigation")()
    assert path.read_text(encoding="utf-8") == document


def test_write_generated_updates_both_registry_contracts_and_catalog_navigation(
    theory_navigation_workspace, monkeypatch, capsys
):
    workspace, checker = theory_navigation_workspace
    grammar_path = _write_grammar_view(workspace, checker)
    grammar_path.write_text(
        grammar_path.read_text(encoding="utf-8").replace(
            "`recursivity` (REMESH)", "obsolete", 1
        ),
        encoding="utf-8",
    )
    index = workspace / "theory" / "README.md"
    index.write_text(
        index.read_text(encoding="utf-8").replace(
            checker.THEORY_CATALOG_END,
            "| [Grammar](UNIFIED_GRAMMAR_RULES.md) | Roles |\n"
            + checker.THEORY_CATALOG_END,
        ),
        encoding="utf-8",
    )
    _populate_catalog(workspace, checker, "docs")
    navigation = workspace / "mkdocs.yml"
    navigation.write_text(
        navigation.read_text(encoding="utf-8")
        + checker.DOCS_NAVIGATION_START
        + "\n  - Old docs: obsolete.md\n"
        + checker.DOCS_NAVIGATION_END
        + "\n",
        encoding="utf-8",
    )
    contracts = workspace / "docs" / "API_CONTRACTS.md"
    document = contracts.read_text(encoding="utf-8")
    start, end = checker.contract_region(document)
    contracts.write_text(
        document[:start] + "\nobsolete\n" + document[end:], encoding="utf-8"
    )
    for check in (
        "check_research_prerequisites",
        "check_versions_and_retired_claims",
        "check_publication_metadata",
        "check_descriptive_metadata",
        "check_documented_examples",
        "check_build_inputs",
        "check_glossary",
        "update_glossary_index",
    ):
        monkeypatch.setattr(checker, check, lambda: None)
    monkeypatch.setattr(sys, "argv", [str(CHECKER), "--write-generated"])
    assert checker.main() == 0
    checker.check_contract_view()
    checker.check_grammar_view()
    checker.check_theory_navigation()
    checker.check_docs_catalog()
    checker.check_docs_navigation()
    assert "Documentation integrity checks passed" in capsys.readouterr().out


@pytest.mark.parametrize(
    "link, expected",
    (
        ("[Repeated](./FOUNDATION.md#foundation)", "duplicate"),
        ("[Stale](contracts/REMOVED.md)", "unknown or excluded"),
        ("[Asset](assets/HISTORICAL.md)", "unknown or excluded"),
        ("[Outside](../AGENTS.md)", "unknown or excluded"),
    ),
)
def test_docs_catalog_rejects_nonowners_and_duplicate_rows(
    docs_catalog_workspace, link, expected
):
    workspace, checker = docs_catalog_workspace
    index = workspace / "docs" / "README.md"
    index.write_text(
        index.read_text(encoding="utf-8").replace(
            checker.DOCS_CATALOG_END,
            f"| {link} | Extra row |\n" + checker.DOCS_CATALOG_END,
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match=expected + " primary docs documents"):
        checker.check_docs_catalog()


def test_new_docs_owner_requires_a_primary_catalog_entry_under_optimization(
    docs_catalog_workspace,
):
    workspace, _ = docs_catalog_workspace
    chapter = workspace / "docs" / "contracts" / "NEW_CONTRACT.md"
    chapter.parent.mkdir()
    chapter.write_text("# New admission contract\n", encoding="utf-8")
    result = _run_check(workspace, "check_docs_catalog", optimized=True)
    assert result.returncode != 0
    assert "missing primary docs documents" in result.stderr
    assert "NEW_CONTRACT.md" in result.stderr


def test_retired_claim_check_covers_nested_docs_without_a_retired_path_manifest(
    docs_catalog_workspace,
):
    workspace, checker = docs_catalog_workspace
    (workspace / "pyproject.toml").write_text('version = "9.8.7"\n', encoding="utf-8")
    for relative in (
        "README.md",
        "ARCHITECTURE.md",
        "AGENTS.md",
        ".github/WORKFLOWS.md",
        "theory/README.md",
    ):
        path = workspace / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("# Reference 9.8.7\n", encoding="utf-8")
    checker.check_versions_and_retired_claims()
    nested = workspace / "docs" / "nodal" / "CLOSURE.md"
    nested.write_text("# complete system observability\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="retired claim.*CLOSURE.md"):
        checker.check_versions_and_retired_claims()
