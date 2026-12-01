"""List public names that only retired modules defined and kept text still cites.

A chapter or guide can describe a function by name without linking its module,
and a test can import a name lazily. This tool collects the public top-level
names of every retired `src/tnfr` module (read from the recovery commit),
drops the names that still occur anywhere in the kept `src/tnfr` tree, and
searches maintained Markdown and Python outside `src` for the rest.

    python -B .cleanup/dangling_names.py

Read-only apart from `.cleanup/dangling_names.txt`.
"""

from __future__ import annotations

import ast
import re
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECOVERY = "4160b01ccd293ff710b42ac6c50017b49211db22"
SKIP_PREFIXES = (
    "docs/assets/",
    "artifacts/",
    ".cleanup/",
    "bibliografia/",
    "build/",
    "site/",
)
SKIP_FILES = {"CLEANUP_PLAN.md", "theory/research/archive/README.md"}
WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def git(*args: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(ROOT), *args], check=True, capture_output=True
    ).stdout


def distinctive(name: str) -> bool:
    """Keep identifiers that cannot be ordinary prose words."""
    if name.startswith("_") or len(name) < 6:
        return False
    return "_" in name or (name != name.lower() and name != name.upper())


def public_names(source: str) -> set[str]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return {name for name in names if distinctive(name)}


def main() -> int:
    retired = [
        line.strip()
        for line in (ROOT / ".cleanup/retired_paths.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    retired_src = [
        path
        for path in retired
        if path.startswith("src/tnfr/")
        and path.endswith(".py")
        and not (ROOT / path).exists()
    ]
    head_paths = set(
        git("ls-tree", "-r", "--name-only", RECOVERY, "--", "src/tnfr")
        .decode("utf-8")
        .splitlines()
    )
    owners: dict[str, set[str]] = defaultdict(set)
    for path in retired_src:
        if path not in head_paths:
            continue
        source = git("show", f"{RECOVERY}:{path}").decode("utf-8", errors="replace")
        for name in public_names(source):
            owners[name].add(path)

    existing = [
        name
        for name in git(
            "ls-files", "--cached", "--others", "--exclude-standard", "-z"
        )
        .decode("utf-8")
        .split("\0")
        if name and (ROOT / name).is_file()
    ]
    kept_words: set[str] = set()
    for name in existing:
        if name.startswith("src/tnfr/") and name.endswith((".py", ".pyi")):
            text = (ROOT / name).read_text(encoding="utf-8", errors="replace")
            kept_words.update(WORD.findall(text))
    dangling = {name: paths for name, paths in owners.items() if name not in kept_words}

    findings: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for name in existing:
        if name in SKIP_FILES or name.startswith(SKIP_PREFIXES):
            continue
        if name.startswith("src/tnfr/"):
            continue
        if not name.endswith((".md", ".py", ".pyi", ".toml", ".yml", ".yaml", ".txt")):
            continue
        try:
            text = (ROOT / name).read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for number, line in enumerate(text.splitlines(), 1):
            if RECOVERY in line:
                continue
            for word in set(WORD.findall(line)):
                if word in dangling:
                    findings[name][word].append(number)

    report = []
    total = 0
    for name in sorted(findings):
        report.append(name)
        for word in sorted(findings[name]):
            lines = findings[name][word]
            total += len(lines)
            shown = ", ".join(map(str, lines[:8])) + (" ..." if len(lines) > 8 else "")
            owner = sorted(dangling[word])[0]
            report.append(f"  {word}  (lines {shown})  <- {owner}")
    (ROOT / ".cleanup/dangling_names.txt").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(
        f"retired modules read: {len(retired_src)}; dangling public names: "
        f"{len(dangling)}; citations: {total} in {len(findings)} files"
    )
    for name in sorted(findings, key=lambda n: (-len(findings[n]), n)):
        print(f"  {len(findings[name]):4d} names  {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
