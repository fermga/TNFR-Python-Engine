"""List mentions of retired paths that the link checker cannot see.

`scripts/verify_internal_references.py` validates Markdown links. It does not
read paths written in backticks, in shell examples, in Python strings or in
configuration files. This tool searches every maintained text file for the
paths recorded in `.cleanup/retired_paths.txt` (and for the dotted names of
retired modules) and reports the mentions that are not permalinks to the
recovery commit.

    python -B .cleanup/stale_mentions.py            # summary and report file
    python -B .cleanup/stale_mentions.py --verbose  # every mention on stdout

Read-only apart from `.cleanup/stale_mentions.txt`.
"""

from __future__ import annotations

import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECOVERY = "4160b01ccd293ff710b42ac6c50017b49211db22"
TEXT_SUFFIXES = {
    ".md",
    ".py",
    ".pyi",
    ".toml",
    ".yml",
    ".yaml",
    ".cfg",
    ".ini",
    ".txt",
    ".in",
    ".cff",
    ".json",
    ".sh",
    ".ps1",
    ".js",
}
TEXT_NAMES = {"Makefile", ".gitattributes", ".gitignore", ".env.example"}
# Frozen evidence names its historical sources on purpose; the recovery record
# lists what was retired; the cleanup tooling is temporary.
SKIP_PREFIXES = (
    "docs/assets/",
    "artifacts/",
    ".cleanup/",
    "bibliografia/",
    "build/",
    "site/",
)
SKIP_FILES = {"CLEANUP_PLAN.md", "theory/research/archive/README.md"}
TOKEN = re.compile(r"[A-Za-z0-9_.\-/\\]+")


def existing_files() -> list[str]:
    """Every tracked or untracked-unignored file that exists on disk."""
    out = subprocess.run(
        [
            "git",
            "-C",
            str(ROOT),
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "-z",
        ],
        check=True,
        capture_output=True,
    ).stdout
    names = []
    for raw in out.split(b"\0"):
        if raw:
            name = raw.decode("utf-8")
            if (ROOT / name).is_file():
                names.append(name)
    return sorted(names)


def maintained_files(existing: list[str]) -> list[str]:
    names = []
    for name in existing:
        if name in SKIP_FILES or name.startswith(SKIP_PREFIXES):
            continue
        path = ROOT / name
        if path.suffix.lower() in TEXT_SUFFIXES or path.name in TEXT_NAMES:
            names.append(name)
    return names


def main() -> int:
    verbose = "--verbose" in sys.argv[1:]
    retired = [
        line.strip().replace("\\", "/")
        for line in (ROOT / ".cleanup/retired_paths.txt").read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]
    retired = sorted({p for p in retired if not (ROOT / p).exists()})
    retired_set = set(retired)
    existing = existing_files()
    files = maintained_files(existing)
    existing_basenames = {Path(name).name for name in existing}
    existing_set = set(existing)

    def partial_exists(fragment: str) -> bool:
        """Whether an existing file also ends with this partial path."""
        return any(
            name == fragment or name.endswith("/" + fragment) for name in existing_set
        )

    by_basename: dict[str, list[str]] = defaultdict(list)
    for path in retired:
        by_basename[path.rsplit("/", 1)[-1]].append(path)

    retired_dirs: set[str] = set()
    for path in retired:
        parts = path.split("/")[:-1]
        for depth in range(1, len(parts) + 1):
            candidate = "/".join(parts[:depth])
            if not (ROOT / candidate).exists():
                retired_dirs.add(candidate)

    modules: dict[str, str] = {}
    for path in retired:
        if path.startswith("src/tnfr/") and path.endswith(".py"):
            dotted = path[len("src/") : -len(".py")].replace("/", ".")
            if dotted.endswith(".__init__"):
                dotted = dotted[: -len(".__init__")]
            modules[dotted] = path
    module_pattern = (
        re.compile(
            r"(?<![A-Za-z0-9_.])("
            + "|".join(re.escape(m) for m in sorted(modules, key=len, reverse=True))
            + r")(?![A-Za-z0-9_])"
        )
        if modules
        else None
    )

    findings: dict[str, list[tuple[int, str, str, str]]] = defaultdict(list)
    for name in files:
        try:
            text = (ROOT / name).read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        lines = text.splitlines()
        for number, line in enumerate(lines, 1):
            # A mention is covered when a permalink to the same target sits on
            # the same line or next to it (link text, wrapped links).
            window = "\n".join(lines[max(0, number - 3) : number + 2])
            seen: set[tuple[str, str]] = set()
            for match in TOKEN.finditer(line):
                token = match.group(0).replace("\\", "/").strip(".")
                if "/" not in token and "." not in token:
                    continue
                kind = None
                target = None
                stripped = token
                while stripped.startswith(("../", "./")):
                    stripped = stripped.split("/", 1)[1]
                stripped = stripped.rstrip("/")
                base = stripped.rsplit("/", 1)[-1]
                if stripped in retired_set:
                    kind, target = "path", stripped
                elif base in by_basename:
                    for path in by_basename[base]:
                        if stripped.endswith("/" + path):
                            kind, target = "path", path
                            break
                        if (
                            "/" in stripped
                            and path.endswith("/" + stripped)
                            and not partial_exists(stripped)
                        ):
                            kind, target = "partial", path
                            break
                    else:
                        if "/" not in stripped and base not in existing_basenames:
                            kind, target = "basename", by_basename[base][0]
                if kind is None and "/" in token:
                    for directory in (stripped,):
                        if directory in retired_dirs:
                            kind, target = "directory", directory
                        else:
                            for candidate in retired_dirs:
                                if directory.endswith("/" + candidate) and (
                                    "/" in candidate
                                ):
                                    kind, target = "directory", candidate
                                    break
                if kind is None:
                    continue
                prefix = line[: match.start()] + match.group(0)
                if f"blob/{RECOVERY}/" in prefix or f"tree/{RECOVERY}/" in prefix:
                    continue
                if (
                    f"blob/{RECOVERY}/{target}" in window
                    or f"tree/{RECOVERY}/{target}" in window
                ):
                    continue
                key = (kind, target)
                if key in seen:
                    continue
                seen.add(key)
                findings[name].append((number, kind, token, target))
            if module_pattern is not None:
                for match in module_pattern.finditer(line):
                    dotted = match.group(1)
                    key = ("module", dotted)
                    if key in seen:
                        continue
                    seen.add(key)
                    findings[name].append((number, "module", dotted, modules[dotted]))

    report = []
    total = 0
    for name in sorted(findings):
        rows = findings[name]
        total += len(rows)
        report.append(f"{name}  ({len(rows)})")
        for number, kind, token, target in rows:
            report.append(f"  {number}: [{kind}] {token} -> {target}")
    (ROOT / ".cleanup/stale_mentions.txt").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print(f"retired paths: {len(retired)}; maintained text files: {len(files)}")
    print(f"mentions outside permalinks: {total} in {len(findings)} files")
    for name in sorted(findings, key=lambda n: (-len(findings[n]), n)):
        print(f"  {len(findings[name]):4d}  {name}")
    if verbose:
        print("\n".join(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
