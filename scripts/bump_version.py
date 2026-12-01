#!/usr/bin/env python3
"""Move every version owner to one release number.

Run without arguments to print the current number and the next one. Run with
``--next``, or with that number, to rewrite the owners that the documentation
gate cross-checks. The tool edits text only: it creates no commit, tag or
release, and it does not write the release-specific prose of the citation
abstract or of the archive description.
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MIRROR = ".github/agents/my-agent.md"
PROSE_OWNERS = (
    "CITATION.cff (abstract)",
    ".zenodo.json (description)",
)

_NUMBER = re.compile(r"(?:0|[1-9]\d*)(?:\.(?:0|[1-9]\d*)){2,3}")
_DAY = r"\d{4}-\d{2}-\d{2}"
_Rule = tuple[str, str, int | None]


def parse_version(text: object) -> tuple[int, ...]:
    """Admit a release number of three or four components, without affixes."""
    if not isinstance(text, str) or _NUMBER.fullmatch(text) is None:
        raise ValueError("expected a release number such as 0.0.5")
    return tuple(int(part) for part in text.split("."))


def _order(parts: tuple[int, ...]) -> tuple[int, ...]:
    return parts + (0,) * (4 - len(parts))


def successor(current: str) -> str:
    """Return the release number one step after ``current``.

    One step raises the last component by one: 0.0.4 is followed by 0.0.5.
    The four-component numbers 0.0.3.1 to 0.0.3.9 belong to an earlier
    numbering that is not continued; any other target is a deliberate jump.
    """
    parts = parse_version(current)
    return ".".join(map(str, (*parts[:-1], parts[-1] + 1)))


def current_version(root: Path) -> str:
    """Read the declared project version, the owner every other one follows."""
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if match is None:
        raise ValueError("project version missing from pyproject.toml")
    parse_version(match.group(1))
    return match.group(1)


def _token(version: str) -> str:
    # The whole number, never a slice of a longer dotted number.
    return rf"(?<![\d.]){re.escape(version)}(?!\.?\d)"


def _rules(old: str, new: str, day: str) -> dict[str, tuple[_Rule, ...]]:
    token = _token(old)
    heading: _Rule = (rf"(Python Engine ){token}", rf"\g<1>{new}", 1)
    return {
        "pyproject.toml": (
            (rf'(?m)^(version\s*=\s*"){token}(")', rf"\g<1>{new}\g<2>", 1),
        ),
        "src/tnfr/_version.py": (
            (rf'(?m)^(__version__\s*=\s*"){token}(")', rf"\g<1>{new}\g<2>", 1),
        ),
        "CITATION.cff": (
            (rf'(?m)^(version:\s*"){token}(")', rf"\g<1>{new}\g<2>", 1),
            (rf'(?m)^(date-released:\s*"){_DAY}(")', rf"\g<1>{day}\g<2>", 1),
            (rf"(releases/tag/v){token}", rf"\g<1>{new}", 1),
        ),
        ".zenodo.json": (
            (rf'("publication_date":\s*"){_DAY}(")', rf"\g<1>{day}\g<2>", 1),
            (token, new, None),
        ),
        "README.md": (heading,),
        "ARCHITECTURE.md": (heading,),
        "AGENTS.md": (heading,),
        MIRROR: (heading,),
    }


def plan(
    root: Path, new: str, day: date, *, allow_jump: bool = False
) -> dict[str, bytes]:
    """Compute the new bytes of every owner, or raise without changing a file.

    The target must come after the current version, and one step after it
    unless ``allow_jump`` is set. Every marker must occur exactly as often as
    this tool expects, no owner may keep the old number, the instruction
    mirror must stay identical and the archive links must name the target.
    Line endings are those of each file.
    """
    old = current_version(root)
    if _order(parse_version(new)) <= _order(parse_version(old)):
        raise ValueError(f"{new} does not come after the current version {old}")
    if not allow_jump and new != successor(old):
        raise ValueError(
            f"{new} is not one step after {old}; expected {successor(old)}, "
            "or pass --allow-jump for a deliberate jump"
        )
    if not isinstance(day, date):
        raise TypeError("the release date must be a date")
    stamp = day.isoformat()
    remaining = re.compile(_token(old))
    changed: dict[str, bytes] = {}
    for relative, rules in _rules(old, new, stamp).items():
        text = (root / relative).read_bytes().decode("utf-8")
        for pattern, replacement, expected in rules:
            text, count = re.subn(pattern, replacement, text)
            if count == 0 or (expected is not None and count != expected):
                raise ValueError(
                    f"{relative}: expected {expected or 'at least one'} version "
                    f"marker, found {count}; review the file by hand"
                )
        if remaining.search(text) is not None:
            raise ValueError(f"{relative} still mentions {old}; review that mention")
        changed[relative] = text.encode("utf-8")
    if changed["AGENTS.md"] != changed[MIRROR]:
        raise ValueError("AGENTS.md and its mirror differ; align them first")
    archive = changed[".zenodo.json"].decode("utf-8")
    for link in (
        f"releases/tag/v{new}",
        f"tree/v{new}",
        f"pypi.org/project/tnfr/{new}/",
    ):
        if link not in archive:
            raise ValueError(f".zenodo.json lacks the link {link}")
    return changed


def apply(root: Path, changed: dict[str, bytes]) -> None:
    """Write the planned owners; ``plan`` has already admitted every one."""
    for relative, data in changed.items():
        (root / relative).write_bytes(data)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("version", nargs="?", help="target release number")
    parser.add_argument(
        "--next", action="store_true", help="move to the next release number"
    )
    parser.add_argument("--date", help="release date, YYYY-MM-DD (default: today)")
    parser.add_argument(
        "--allow-jump", action="store_true", help="admit more than one step"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="list the owners; write nothing"
    )
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.next and args.version is not None:
        parser.error("give a version or --next, not both")
    try:
        old = current_version(root)
        if args.version is None and not args.next:
            print(f"Current version: {old}")
            print(f"Next version: {successor(old)}")
            return 0
        target = successor(old) if args.next else args.version
        day = date.fromisoformat(args.date) if args.date else date.today()
        changed = plan(root, target, day, allow_jump=args.allow_jump)
    except (OSError, TypeError, ValueError) as exc:
        print(f"Version not changed: {exc}", file=sys.stderr)
        return 1
    verb = "Would move" if args.dry_run else "Moved"
    if not args.dry_run:
        apply(root, changed)
    print(f"{verb} {old} to {target}, dated {day.isoformat()}:")
    for relative in changed:
        print(f"  {relative}")
    print("Write by hand what this release contains: " + "; ".join(PROSE_OWNERS) + ".")
    print("Then run: python scripts/check_documentation.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
