#!/usr/bin/env python3
"""Check executable and single-source assumptions in TNFR documentation."""

from __future__ import annotations

import argparse
import ast
import importlib.util
import io
import json
import re
import sys
from collections import Counter
from contextlib import redirect_stdout
from datetime import date
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SRC = REPO_ROOT / "src"
# The path may already follow site-packages (for example through PYTHONPATH).
# Documentation must consume this checkout, never an older installed release.
if str(SRC) in sys.path:
    sys.path.remove(str(SRC))
sys.path.insert(0, str(SRC))

from scripts.research_book import (
    BOOK_PATH,
    chapter_id,
    compatibility_view_drift,
    documents,
    front,
    generated_view_matches,
    is_modular,
    read_book,
    read_document,
    render_program,
    write_book,
    write_compatibility_views,
    write_document,
)


def require(condition: bool, message: str) -> None:
    """Keep documentation gates active even under Python optimization."""
    if not condition:
        raise RuntimeError(message)


def _project_version() -> str:
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE)
    if match is None:
        raise AssertionError("project version missing from pyproject.toml")
    return match.group(1)


def check_agent_mirror() -> None:
    canonical = (REPO_ROOT / "AGENTS.md").read_bytes()
    mirror = (REPO_ROOT / ".github/agents/my-agent.md").read_bytes()
    require(canonical == mirror, "canonical agent mirror has drifted")


def check_versions_and_retired_claims() -> None:
    version = _project_version()
    for relative in ("README.md", "ARCHITECTURE.md", "AGENTS.md"):
        text = (REPO_ROOT / relative).read_text(encoding="utf-8")
        require(version in text, f"{relative} does not identify version {version}")

    current_docs = (
        "README.md",
        "ARCHITECTURE.md",
        "docs/README.md",
        ".github/WORKFLOWS.md",
        "theory/README.md",
        *(
            path.relative_to(REPO_ROOT.resolve()).as_posix()
            for path in sorted(_catalog_paths("docs"))
        ),
    )
    retired = (
        "1,633 tests",
        "2,448 tests",
        "all possible coherent transformations",
        "complete system observability",
        "complete integrability",
        "Grammar Inevitability",
    )
    for relative in current_docs:
        text = (REPO_ROOT / relative).read_text(encoding="utf-8")
        for phrase in retired:
            require(phrase not in text, f"retired claim in {relative}: {phrase}")


class _PublicationLinks(HTMLParser):
    """Read real anchor targets; literal URLs and escaped HTML are not links."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.hrefs: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag != "a":
            return
        targets = [value for name, value in attrs if name == "href"]
        if not targets:
            return
        require(
            len(targets) == 1 and isinstance(targets[0], str) and bool(targets[0]),
            "Zenodo description has an invalid or ambiguous anchor href",
        )
        self.hrefs.append(targets[0])


def check_publication_metadata() -> None:
    """Keep distribution, citation and archive metadata on the reviewed version."""
    from tnfr.utils.io import json_loads

    version = _project_version()
    citation = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    archive = json_loads((REPO_ROOT / ".zenodo.json").read_bytes())
    require(archive["version"] == version, "Zenodo version differs from project")
    for key, expected in (
        ("version", version),
        ("date-released", archive["publication_date"]),
    ):
        match = re.search(rf'^{key}:\s*"([^\"]+)"\s*$', citation, re.MULTILINE)
        require(
            match is not None and match.group(1) == expected,
            f"citation {key} differs from publication metadata",
        )
    date.fromisoformat(archive["publication_date"])
    tree = ast.parse((REPO_ROOT / "src/tnfr/_version.py").read_text(encoding="utf-8"))
    fallback = next(
        (
            node.value.value
            for node in tree.body
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name) and target.id == "__version__"
                for target in node.targets
            )
            and isinstance(node.value, ast.Constant)
        ),
        None,
    )
    require(fallback == version, "source fallback version differs from project")
    require(
        f"releases/tag/v{version}" in citation, "citation lacks the exact release URL"
    )
    repository = "https://github.com/fermga/TNFR-Python-Engine"
    pypi_project = "https://pypi.org/project/tnfr/"
    release_url = f"{repository}/releases/tag/v{version}"
    source_url = f"{repository}/tree/v{version}"
    pypi_url = f"{pypi_project}{version}/"
    description = archive.get("description")
    require(isinstance(description, str), "Zenodo description must contain HTML links")
    links = _PublicationLinks()
    links.feed(description)
    links.close()
    for label, expected in (
        ("release", release_url),
        ("versioned source", source_url),
        ("PyPI", pypi_url),
    ):
        require(
            expected in links.hrefs,
            f"Zenodo description lacks a valid {label} href for project version",
        )
    for target in links.hrefs:
        if target.startswith(f"{repository}/releases/tag/"):
            valid = target == release_url
        elif target.startswith(f"{repository}/tree/"):
            valid = target == source_url or target.startswith(source_url + "/")
        elif target.startswith(f"{repository}/blob/v"):
            valid = target.startswith(f"{repository}/blob/v{version}/")
        elif target.startswith(pypi_project):
            valid = target == pypi_url
        else:
            continue
        require(valid, "Zenodo description links to a different publication version")
    identifiers = archive.get("related_identifiers", [])
    require(
        isinstance(identifiers, list)
        and all(isinstance(item, dict) for item in identifiers),
        "Zenodo related identifiers must be a list of records",
    )
    pypi_identifiers = [
        item["identifier"]
        for item in identifiers
        if isinstance(item.get("identifier"), str)
        and item["identifier"].startswith(pypi_project)
    ]
    require(
        pypi_identifiers == [pypi_url],
        "Zenodo related PyPI identifier differs from project version",
    )


def check_descriptive_metadata() -> None:
    """Keep one description and one keyword list across the public listings.

    The package description and keywords of ``pyproject.toml`` are the source.
    The archive and the citation repeat the keywords, the documentation site
    repeats the description and the repository topics derive from the
    keywords, so the texts must also fit what the repository host admits.
    """
    from scripts import sync_repository_about as about
    from tnfr.utils.io import json_loads

    try:
        declared = about.declared(REPO_ROOT)
        keywords = list(about.project_keywords(REPO_ROOT))
    except ValueError as exc:
        raise RuntimeError(str(exc)) from exc
    archive = json_loads((REPO_ROOT / ".zenodo.json").read_bytes())
    require(
        archive.get("keywords") == keywords,
        "Zenodo keywords differ from the project keywords",
    )
    citation = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    block = re.search(r"(?m)^keywords:[ \t]*\n((?:[ \t]+-[^\n]*(?:\n|\Z))+)", citation)
    entries = block.group(1).splitlines() if block else []
    cited = [
        match.group(1)
        for match in (
            re.fullmatch(r'[ \t]+-[ \t]+"([^"\\]*)"[ \t]*', line) for line in entries
        )
        if match is not None
    ]
    require(
        bool(entries) and len(cited) == len(entries) and cited == keywords,
        "citation keywords differ from the project keywords",
    )
    site = (REPO_ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    described = re.findall(r'(?m)^site_description:[ \t]*"([^"\\\n]*)"[ \t]*$', site)
    require(
        described == [declared.description],
        "site description differs from the project description",
    )


CONTRACT_START = "<!-- BEGIN GENERATED OPERATOR CONTRACTS -->"
CONTRACT_END = "<!-- END GENERATED OPERATOR CONTRACTS -->"
GRAMMAR_START = "<!-- BEGIN GENERATED GRAMMAR ROLES -->"
GRAMMAR_END = "<!-- END GENERATED GRAMMAR ROLES -->"
THEORY_CATALOG_START = "<!-- BEGIN THEORY CATALOG -->"
THEORY_CATALOG_END = "<!-- END THEORY CATALOG -->"
THEORY_NAVIGATION_START = "# BEGIN GENERATED THEORY NAVIGATION"
THEORY_NAVIGATION_END = "# END GENERATED THEORY NAVIGATION"
DOCS_CATALOG_START = "<!-- BEGIN DOCS CATALOG -->"
DOCS_CATALOG_END = "<!-- END DOCS CATALOG -->"
DOCS_NAVIGATION_START = "# BEGIN GENERATED DOCS NAVIGATION"
DOCS_NAVIGATION_END = "# END GENERATED DOCS NAVIGATION"
# Reading-cost budgets in UTF-8 bytes, with line endings normalized so that a
# checkout setting cannot change the verdict. A physical-line count is gamed by
# long lines and does not measure what a reader or an agent has to load.
MAX_DOCUMENTATION_OWNER_BYTES = 256 * 1024
# The program is read in full before every task, so its budget is smaller.
MAX_RESEARCH_PROGRAM_BYTES = 64 * 1024
RESEARCH_BOOK = BOOK_PATH


def _catalog_entries(
    directory: str, catalog_start: str, catalog_end: str
) -> list[tuple[str, str, Path]]:
    """Read H2 groups and the first inline link of each primary table row."""
    index = REPO_ROOT / directory / "README.md"
    document = index.read_text(encoding="utf-8")
    require(
        document.count(catalog_start) == 1 and document.count(catalog_end) == 1,
        f"{directory} index must have exactly one primary catalog region",
    )
    start = document.index(catalog_start) + len(catalog_start)
    end = document.index(catalog_end)
    require(start < end, f"{directory} catalog markers are reversed")

    # Load the existing syntax reader independently of cwd and import mode.
    # Tests may redirect REPO_ROOT without copying the actual script modules.
    reference_path = Path(__file__).with_name("verify_internal_references.py")
    spec = importlib.util.spec_from_file_location(
        "documentation_catalog_references", reference_path
    )
    require(
        spec is not None and spec.loader is not None, "reference checker is unavailable"
    )
    references = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(references)
    region = references._without_fenced_code(document[start:end])
    entries = []
    group = None
    for line in region.splitlines():
        heading = re.match(r"^##[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$", line)
        if heading:
            group = heading.group(1)
            continue
        first_cell = re.match(r"^\s*\|((?:\\.|[^|])*)\|", line)
        links = references.LINK_PATTERN.findall(first_cell[1]) if first_cell else []
        if not links:
            continue
        label, raw = links[0]
        target = urlsplit(references._target(raw))
        if target.scheme or target.netloc:
            continue
        relative = unquote(target.path)
        if not relative.lower().endswith(".md"):
            continue
        require(
            group is not None,
            f"primary {directory} documents require an H2 catalog group",
        )
        entries.append((group, label, (index.parent / relative).resolve()))
    return entries


def _catalog_paths(directory: str) -> set[Path]:
    index = REPO_ROOT / directory / "README.md"
    folder = index.parent.resolve()
    excluded = folder / ("research/archive" if directory == "theory" else "assets")
    candidates = set(folder.rglob("*.md")) | {
        REPO_ROOT / relative
        for relative in documents(REPO_ROOT)
        if relative.endswith(".md")
    }
    return {
        path.resolve()
        for path in candidates
        if path.resolve().is_relative_to(folder)
        and path.resolve() != index.resolve()
        and not path.resolve().is_relative_to(excluded)
    }


def _reading_bytes(data: bytes) -> int:
    return len(data.replace(b"\r\n", b"\n"))


def check_documentation_size() -> None:
    """Bound the reading cost of the program and of each maintained owner."""
    if is_modular(REPO_ROOT):
        program_bytes = _reading_bytes((REPO_ROOT / RESEARCH_BOOK).read_bytes())
        require(
            program_bytes <= MAX_RESEARCH_PROGRAM_BYTES,
            f"{RESEARCH_BOOK} has {program_bytes} bytes "
            f"(limit {MAX_RESEARCH_PROGRAM_BYTES}); "
            "keep the current program compact and technical results in their chapters",
        )
    for directory in ("theory", "docs"):
        owners = _catalog_paths(directory) | {
            (REPO_ROOT / directory / "README.md").resolve()
        }
        for path in sorted(owners):
            relative = path.relative_to(REPO_ROOT.resolve()).as_posix()
            document = (
                front(REPO_ROOT)
                if relative == RESEARCH_BOOK
                else read_document(REPO_ROOT, path)
            )
            owner_bytes = _reading_bytes(document.encode("utf-8"))
            require(
                owner_bytes <= MAX_DOCUMENTATION_OWNER_BYTES,
                f"{relative} has {owner_bytes} bytes "
                f"(limit {MAX_DOCUMENTATION_OWNER_BYTES}); "
                "split by model and responsibility and preserve frozen evidence",
            )


def _check_catalog(directory: str, entries: list[tuple[str, str, Path]]) -> None:
    counts = Counter(path for _, _, path in entries)
    expected = _catalog_paths(directory)

    def names(paths) -> str:
        return ", ".join(
            sorted(
                (
                    str(path.relative_to(REPO_ROOT.resolve()))
                    if path.is_relative_to(REPO_ROOT.resolve())
                    else str(path)
                )
                for path in paths
            )
        )

    unknown = set(counts) - expected
    unknown_kind = (
        "unknown or archived" if directory == "theory" else "unknown or excluded"
    )
    require(
        not unknown, f"{unknown_kind} primary {directory} documents: " + names(unknown)
    )
    missing = expected - set(counts)
    require(not missing, f"missing primary {directory} documents: " + names(missing))
    duplicates = {path for path, count in counts.items() if count != 1}
    require(
        not duplicates, f"duplicate primary {directory} documents: " + names(duplicates)
    )


def _theory_catalog_entries() -> list[tuple[str, str, Path]]:
    if (REPO_ROOT / RESEARCH_BOOK).is_file():
        book = read_book(REPO_ROOT)
        entries = [
            (
                "Research program",
                "TNFR research program",
                (REPO_ROOT / RESEARCH_BOOK).resolve(),
            )
        ]
        entries.extend(
            (chapter.group, chapter.title, (REPO_ROOT / chapter.path).resolve())
            for chapter in book.chapters
        )
        entries.extend(
            ("Published guide routes", alias.title, (REPO_ROOT / alias.path).resolve())
            for alias in book.aliases
            if alias.path.startswith("theory/") and alias.path.endswith(".md")
        )
        return entries
    return _catalog_entries("theory", THEORY_CATALOG_START, THEORY_CATALOG_END)


def theory_catalog_region(document: str) -> tuple[int, int]:
    """Locate the generated catalog while retaining the index's published IDs."""
    return _generated_region(
        document, THEORY_CATALOG_START, THEORY_CATALOG_END, "theory catalog"
    )


def render_theory_catalog() -> str:
    """Render the book metadata as links usable in the physical repository."""
    book = read_book(REPO_ROOT)
    chapter_paths = {chapter.path for chapter in book.chapters}
    modular = is_modular(REPO_ROOT)

    def label(value: str) -> str:
        return (
            escape(value, quote=False)
            .replace("\\", "&#92;")
            .replace("|", "&#124;")
            .replace("[", "&#91;")
            .replace("]", "&#93;")
            .replace("`", "&#96;")
            .replace("\r", " ")
            .replace("\n", " ")
        )

    rows = []
    previous_group = None
    for group, title, path in _theory_catalog_entries():
        if group != previous_group:
            if rows:
                rows.append("")
            rows.extend(
                [f"## {label(group)}", "", "| Chapter | Source |", "| --- | --- |"]
            )
            previous_group = group
        relative = path.relative_to(REPO_ROOT.resolve()).as_posix()
        target = Path(RESEARCH_BOOK).name
        if relative == RESEARCH_BOOK:
            scope = (
                "Objective, current decision and chapter routes"
                if modular
                else "Objective, current decision and complete theory"
            )
        elif relative in chapter_paths:
            target = (
                Path(relative).relative_to("theory").as_posix()
                if modular
                else target + "#" + chapter_id(relative)
            )
            scope = "Maintained technical chapter" if modular else "Sourcebook chapter"
        else:
            target += "#research-current-question"
            scope = "Generated link to the current program"
        rows.append(f"| [{label(title)}]({target}) | {scope} |")
    return "\n".join(rows)


def update_theory_catalog() -> None:
    """Regenerate only the book catalog, preserving surrounding bytes and IDs."""
    if not (REPO_ROOT / RESEARCH_BOOK).is_file():
        return
    path = REPO_ROOT / "theory/README.md"
    original = path.read_bytes()
    document = original.decode("utf-8")
    start, end = theory_catalog_region(document)
    if is_modular(REPO_ROOT):
        # Keep the editor-visible compatibility links in the physical program
        # synchronized with the same metadata used by the site and catalog.
        write_book(REPO_ROOT, read_book(REPO_ROOT))
        write_compatibility_views(REPO_ROOT)
    rendered = render_theory_catalog()
    if document[start:end].replace("\r\n", "\n").strip("\n") == rendered:
        return
    newline = "\r\n" if b"\r\n" in original else "\n"
    region = newline * 2 + rendered.replace("\n", newline) + newline * 2
    path.write_bytes((document[:start] + region + document[end:]).encode("utf-8"))


def _docs_catalog_entries() -> list[tuple[str, str, Path]]:
    return _catalog_entries("docs", DOCS_CATALOG_START, DOCS_CATALOG_END)


def check_theory_catalog() -> None:
    """Require one primary row per maintained theory owner, excluding archives."""
    if (REPO_ROOT / RESEARCH_BOOK).is_file():
        if is_modular(REPO_ROOT):
            require(
                generated_view_matches(
                    (REPO_ROOT / RESEARCH_BOOK).read_bytes(),
                    render_program(read_book(REPO_ROOT)),
                ),
                "program chapter routes drifted; run "
                "scripts/check_documentation.py --write-generated",
            )
            drift = compatibility_view_drift(REPO_ROOT)
            require(
                not drift,
                "generated compatibility views drifted: "
                + ", ".join(drift)
                + "; run scripts/check_documentation.py --write-generated",
            )
        document = (REPO_ROOT / "theory/README.md").read_text(encoding="utf-8")
        start, end = theory_catalog_region(document)
        require(
            document[start:end].strip("\n") == render_theory_catalog(),
            "theory catalog drifted; run scripts/check_documentation.py --write-generated",
        )
    _check_catalog("theory", _theory_catalog_entries())


def check_docs_catalog() -> None:
    """Require one primary row per maintained docs owner, excluding assets.

    Coverage derives from the recursive source tree. Link and fragment validation
    remains with verify_internal_references.py; no second owner manifest is added.
    """
    _check_catalog("docs", _docs_catalog_entries())


def _render_catalog_navigation(
    directory: str, title: str, index_title: str, entries: list[tuple[str, str, Path]]
) -> str:

    def quote(value: str) -> str:
        return json.dumps(value, ensure_ascii=False)

    rows = [
        "  - " + quote(title) + ":",
        "      - " + quote(index_title) + f": {directory}/README.md",
    ]
    previous_group = None
    for group, label, path in entries:
        if group != previous_group:
            rows.append("      - " + quote(group) + ":")
            previous_group = group
        rows.append(
            "          - "
            + quote(label)
            + ": "
            + path.relative_to(REPO_ROOT.resolve()).as_posix()
        )
    return "\n".join(rows)


def render_theory_navigation() -> str:
    """Derive the MkDocs theory tree from its sole maintained owner catalog."""
    check_theory_catalog()
    return _render_catalog_navigation(
        "theory",
        "Theory and research",
        "Reading routes and implementation map",
        _theory_catalog_entries(),
    )


def render_docs_navigation() -> str:
    """Derive the technical documentation tree from docs/README.md."""
    check_docs_catalog()
    return _render_catalog_navigation(
        "docs", "Technical documentation", "Documentation map", _docs_catalog_entries()
    )


def _navigation_region(
    document: str, directory: str, navigation_start: str, navigation_end: str
) -> tuple[int, int]:
    starts = list(
        re.finditer("^" + re.escape(navigation_start) + "$", document, re.MULTILINE)
    )
    ends = list(
        re.finditer("^" + re.escape(navigation_end) + "$", document, re.MULTILINE)
    )
    require(
        len(starts) == 1 and len(ends) == 1,
        f"MkDocs must have exactly one generated {directory} navigation region at column zero",
    )
    start, end = starts[0].end(), ends[0].start()
    require(start < end, f"{directory} navigation markers are reversed")
    return start, end


def theory_navigation_region(document: str) -> tuple[int, int]:
    return _navigation_region(
        document, "theory", THEORY_NAVIGATION_START, THEORY_NAVIGATION_END
    )


def docs_navigation_region(document: str) -> tuple[int, int]:
    return _navigation_region(
        document, "docs", DOCS_NAVIGATION_START, DOCS_NAVIGATION_END
    )


def _update_navigation(region_reader, renderer) -> None:
    path = REPO_ROOT / "mkdocs.yml"
    document = path.read_text(encoding="utf-8")
    start, end = region_reader(document)
    rendered = renderer()
    path.write_text(
        document[:start] + "\n" + rendered + "\n" + document[end:], encoding="utf-8"
    )


def _check_navigation(directory: str, region_reader, renderer) -> None:
    document = (REPO_ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    start, end = region_reader(document)
    require(
        document[start:end].strip("\n") == renderer(),
        f"{directory} navigation drifted; run scripts/check_documentation.py --write-generated",
    )


def update_theory_navigation() -> None:
    _update_navigation(theory_navigation_region, render_theory_navigation)


def check_theory_navigation() -> None:
    _check_navigation("theory", theory_navigation_region, render_theory_navigation)


def update_docs_navigation() -> None:
    _update_navigation(docs_navigation_region, render_docs_navigation)


def check_docs_navigation() -> None:
    _check_navigation("docs", docs_navigation_region, render_docs_navigation)


def _glossary_checker():
    """Load the prose-only checker independently of cwd and a redirected root."""
    path = Path(__file__).with_name("check_glossary.py")
    spec = importlib.util.spec_from_file_location("documentation_glossary", path)
    require(
        spec is not None and spec.loader is not None, "glossary checker is unavailable"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_glossary() -> None:
    """Validate the sole concept register and its generated index."""
    _glossary_checker().check_glossary(REPO_ROOT)


def update_glossary_index() -> None:
    """Regenerate only the glossary index from validated concept declarations."""
    _glossary_checker().update_concept_index(REPO_ROOT)


def _markdown_cell(value: str) -> str:
    return value.replace("\\", "\\\\").replace("|", "&#124;").replace("\n", " ")


def render_contract_table() -> str:
    """Render registry metadata, not an independently maintained contract list."""
    from tnfr.operators.operator_contracts import iter_contracts

    contracts = tuple(iter_contracts())
    require(len(contracts) == 13, "review the documented operator catalog size")

    rows = [
        "| Operator | Token | Glyph | Primary channel | Scale | Context | Registered postcondition |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for c in contracts:
        name = (
            "Self-organization"
            if c.english_name == "SelfOrganization"
            else c.english_name
        )
        values = (
            name,
            c.name,
            c.glyph,
            c.primary_channel.value,
            c.scale.value,
            c.context.value,
            c.postcondition,
        )
        rows.append("| " + " | ".join(_markdown_cell(v) for v in values) + " |")
    return "\n".join(rows)


def _generated_region(
    document: str, start_marker: str, end_marker: str, label: str
) -> tuple[int, int]:
    require(
        document.count(start_marker) == 1 and document.count(end_marker) == 1,
        f"{label} table must have exactly one generated region",
    )
    start = document.index(start_marker) + len(start_marker)
    end = document.index(end_marker)
    require(start < end, f"{label} table markers are reversed")
    return start, end


def contract_region(document: str) -> tuple[int, int]:
    return _generated_region(document, CONTRACT_START, CONTRACT_END, "operator")


def grammar_region(document: str) -> tuple[int, int]:
    return _generated_region(document, GRAMMAR_START, GRAMMAR_END, "grammar")


def render_grammar_roles_table() -> str:
    """Project the shared role registry without introducing another role catalog."""
    from tnfr.operators.grammar_canon import (
        CANONICAL_ORDER,
        OPERATOR_ROLES,
        ROLE_TO_URULE,
        GrammarRole,
    )
    from tnfr.operators.operator_contracts import contract_for

    rows = ["| Role | Operators | Rule |", "| --- | --- | --- |"]
    for role in GrammarRole:
        members = []
        for token in CANONICAL_ORDER:
            if OPERATOR_ROLES[token].has(role):
                contract = contract_for(token)
                members.append(f"`{contract.name}` ({contract.glyph})")
        values = (role.value, ", ".join(members), ROLE_TO_URULE[role])
        rows.append("| " + " | ".join(_markdown_cell(v) for v in values) + " |")
    return "\n".join(rows)


def update_grammar_view() -> None:
    path = REPO_ROOT / "theory/UNIFIED_GRAMMAR_RULES.md"
    document = read_document(REPO_ROOT, path)
    start, end = grammar_region(document)
    write_document(
        REPO_ROOT,
        path,
        document[:start]
        + "\n\n"
        + render_grammar_roles_table()
        + "\n\n"
        + document[end:],
    )


def check_grammar_view() -> None:
    document = read_document(REPO_ROOT, "theory/UNIFIED_GRAMMAR_RULES.md")
    start, end = grammar_region(document)
    require(
        document[start:end].strip() == render_grammar_roles_table(),
        "grammar role view drifted; run scripts/check_documentation.py --write-generated",
    )


def update_contract_view() -> None:
    path = REPO_ROOT / "docs/API_CONTRACTS.md"
    document = path.read_text(encoding="utf-8")
    start, end = contract_region(document)
    path.write_text(
        document[:start] + "\n\n" + render_contract_table() + "\n\n" + document[end:],
        encoding="utf-8",
    )


def check_contract_view() -> None:
    document = (REPO_ROOT / "docs/API_CONTRACTS.md").read_text(encoding="utf-8")
    start, end = contract_region(document)
    require(
        document[start:end].strip() == render_contract_table(),
        "operator contract view drifted; run scripts/check_documentation.py --write-generated",
    )


def _check_readme_quickstart() -> None:
    """Execute the checkout's actual SDK quick start and compare its own output."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    sections = re.findall(
        r"^## Quick start[ \t]*\n(.*?)(?=^## |\Z)", readme, re.MULTILINE | re.DOTALL
    )
    require(len(sections) == 1, "README requires one Quick start section")
    blocks = {}
    for language in ("python", "text"):
        matches = re.findall(
            rf"^```{language}[ \t]*\n(.*?)^```[ \t]*$",
            sections[0],
            re.MULTILINE | re.DOTALL,
        )
        require(len(matches) == 1, f"README Quick start requires one {language} block")
        blocks[language] = matches[0]

    code = compile(blocks["python"], "README Quick start", "exec")
    output = io.StringIO()
    namespace = {"__name__": "__readme_quickstart__"}
    with redirect_stdout(output):
        exec(code, namespace)
    require(
        output.getvalue().strip() == blocks["text"].strip(),
        "README Quick start output has drifted",
    )


def check_documented_examples() -> None:
    from tnfr.operators.definitions import Coherence, Emission, Silence
    from tnfr.sdk.fluent import NetworkConfig, TNFRNetwork
    from tnfr.structural import create_nfr, run_sequence

    _check_readme_quickstart()

    graph, node = create_nfr("documentation-seed", epi=0.1, vf=1.0, theta=0.0)
    run_sequence(graph, node, [Emission(), Coherence(), Silence()])

    config = NetworkConfig(random_seed=7, default_epi_range=(0.1, 0.5))
    result = (
        TNFRNetwork("experiment", config)
        .add_nodes(20, phase_range=(0.0, 0.1))
        .connect_nodes(connection_pattern="ring")
        .apply_sequence(["emission", "coherence", "silence"])
        .measure()
    )
    require(
        0.0 <= result.coherence <= 1.0,
        "documented fluent example coherence out of range",
    )


def check_build_inputs() -> None:
    for relative in (
        "mkdocs.yml",
        "scripts/prepare_docs.py",
        "scripts/verify_internal_references.py",
        "scripts/check_glossary.py",
        "scripts/research_book.py",
    ):
        require(
            (REPO_ROOT / relative).is_file(), f"missing documentation input: {relative}"
        )


def check_research_prerequisites() -> None:
    """Keep the declared research activity within its reviewed prerequisites."""
    from scripts.check_research_prerequisites import validate_prerequisites

    validate_prerequisites(REPO_ROOT)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write-generated",
        action="store_true",
        help="Refresh operator contracts, grammar roles, book catalog, theory/docs navigation and the concept-card index",
    )
    args = parser.parse_args()
    # Deny premature physical work before generated writes or example execution.
    check_research_prerequisites()
    print("OK check_research_prerequisites")
    if args.write_generated:
        update_glossary_index()
        update_contract_view()
        update_grammar_view()
        update_theory_catalog()
        update_theory_navigation()
        update_docs_navigation()
    checks = (
        check_agent_mirror,
        check_versions_and_retired_claims,
        check_publication_metadata,
        check_descriptive_metadata,
        check_contract_view,
        check_grammar_view,
        check_documentation_size,
        check_theory_catalog,
        check_theory_navigation,
        check_docs_catalog,
        check_docs_navigation,
        check_glossary,
        check_documented_examples,
        check_build_inputs,
    )
    for check in checks:
        check()
        print(f"OK {check.__name__}")
    print("Documentation integrity checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
