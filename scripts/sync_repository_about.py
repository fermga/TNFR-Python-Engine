#!/usr/bin/env python3
"""Keep the repository's About box on the texts the project declares.

    python scripts/sync_repository_about.py            # compare only
    python scripts/sync_repository_about.py --apply    # update GitHub

The description is the package description of ``pyproject.toml``, the website
is its documentation address and the topics are its keywords written as
topics. The package index, the citation file, the archive record and the
documentation site carry the same texts, so one edit in the tree reaches every
listing: the index and the archive with the next release, this box when the
tool applies it. Standard library only; requests go through the ``gh`` client
of the signed-in maintainer.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
# Limits that GitHub applies to the About box.
MAX_DESCRIPTION = 350
MAX_TOPICS = 20
Runner = Callable[[Sequence[str]], str]
_TOPIC = re.compile(r"[a-z0-9][a-z0-9-]{0,49}")
_STRING = r'"([^"\\\n]*)"'


@dataclass(frozen=True)
class About:
    """The public texts of the About box."""

    description: str
    homepage: str
    topics: tuple[str, ...]


def _gh(arguments: Sequence[str]) -> str:
    completed = subprocess.run(
        ["gh", *arguments],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return completed.stdout


def _table(root: Path, name: str) -> str:
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(rf"(?ms)^\[{re.escape(name)}\][ \t]*$(.*?)(?=^\[|\Z)", text)
    if match is None:
        raise ValueError(f"pyproject.toml lacks the [{name}] table")
    return match.group(1)


def _single(key: str, table: str) -> str:
    found = re.findall(rf"(?m)^{key}[ \t]*=[ \t]*{_STRING}[ \t]*$", table)
    if len(found) != 1:
        raise ValueError(
            f"pyproject.toml must declare {key} once, as a double-quoted "
            "string without escapes"
        )
    return found[0]


def project_description(root: Path) -> str:
    """Read the one-line package description that every listing repeats."""
    value = _single("description", _table(root, "project"))
    if not value or value != value.strip() or len(value) > MAX_DESCRIPTION:
        raise ValueError(
            "the description must be a trimmed line of at most "
            f"{MAX_DESCRIPTION} characters"
        )
    return value


def project_keywords(root: Path) -> tuple[str, ...]:
    """Read the keywords shared by the index, the citation and the archive."""
    blocks = re.findall(
        r"(?ms)^keywords[ \t]*=[ \t]*\[(.*?)\]", _table(root, "project")
    )
    if len(blocks) != 1:
        raise ValueError("pyproject.toml must declare the keywords once, as a list")
    keywords = tuple(re.findall(_STRING, blocks[0]))
    if not keywords or re.sub(_STRING, "", blocks[0]).strip(", \t\n"):
        raise ValueError("the keywords must be double-quoted strings without escapes")
    if len(set(keywords)) != len(keywords):
        raise ValueError("the keywords repeat an entry")
    return keywords


def project_homepage(root: Path) -> str:
    """Read the documentation address shown as the repository website."""
    value = _single("Documentation", _table(root, "project.urls"))
    if not value.startswith("https://"):
        raise ValueError("the documentation address must be an https address")
    return value


def topic(keyword: str) -> str:
    """Write one keyword as a repository topic: lower case, hyphen-separated."""
    slug = ""
    if isinstance(keyword, str) and keyword.isascii():
        slug = re.sub(r"[^a-z0-9]+", "-", keyword.lower()).strip("-")
    if _TOPIC.fullmatch(slug) is None:
        raise ValueError(f"the keyword {keyword!r} does not form a repository topic")
    return slug


def declared(root: Path) -> About:
    """Read the texts the tree declares, or raise when GitHub cannot hold them."""
    topics = tuple(topic(keyword) for keyword in project_keywords(root))
    if len(topics) > MAX_TOPICS or len(set(topics)) != len(topics):
        raise ValueError(
            f"the keywords must form at most {MAX_TOPICS} distinct repository topics"
        )
    return About(project_description(root), project_homepage(root), topics)


def published(run: Runner) -> About:
    """Read the About box as GitHub shows it now."""
    answer = json.loads(
        run(["repo", "view", "--json", "description,homepageUrl,repositoryTopics"])
    )
    topics = tuple(str(item["name"]) for item in answer.get("repositoryTopics") or ())
    return About(
        str(answer.get("description") or ""),
        str(answer.get("homepageUrl") or ""),
        topics,
    )


def _topic_changes(wanted: About, current: About) -> tuple[list[str], list[str]]:
    added = [name for name in wanted.topics if name not in current.topics]
    removed = sorted(set(current.topics) - set(wanted.topics))
    return added, removed


def differences(wanted: About, current: About) -> list[str]:
    """Describe what an update would change; an empty list means nothing."""
    lines = []
    if wanted.description != current.description:
        lines.append(
            f"description: {current.description!r} becomes {wanted.description!r}"
        )
    if wanted.homepage != current.homepage:
        lines.append(f"website: {current.homepage!r} becomes {wanted.homepage!r}")
    added, removed = _topic_changes(wanted, current)
    if added:
        lines.append("topics to add: " + ", ".join(added))
    if removed:
        lines.append("topics to remove: " + ", ".join(removed))
    return lines


def apply(run: Runner, wanted: About, current: About) -> bool:
    """Send one request with only what differs; return whether one was sent."""
    arguments = ["repo", "edit"]
    if wanted.description != current.description:
        arguments += ["--description", wanted.description]
    if wanted.homepage != current.homepage:
        arguments += ["--homepage", wanted.homepage]
    added, removed = _topic_changes(wanted, current)
    if added:
        arguments += ["--add-topic", ",".join(added)]
    if removed:
        arguments += ["--remove-topic", ",".join(removed)]
    if len(arguments) == 2:
        return False
    run(arguments)
    return True


def synchronize(
    root: Path,
    *,
    write: bool,
    run: Runner | None = None,
    report: Callable[[str], None] = print,
) -> bool:
    """Compare and, with ``write``, update; return whether the box matches.

    The declared texts are admitted before any request. After an update the
    box is read again: a difference that remains is an error, not a success.
    """
    if run is None:
        run = _gh
    wanted = declared(root)
    current = published(run)
    changes = differences(wanted, current)
    if not changes:
        return True
    for line in changes:
        report(line)
    if not write:
        return False
    apply(run, wanted, current)
    remaining = differences(wanted, published(run))
    if remaining:
        raise ValueError("GitHub did not keep the update: " + "; ".join(remaining))
    return True


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--apply", action="store_true", help="update the About box on GitHub"
    )
    args = parser.parse_args(argv)
    try:
        matches = synchronize(REPO_ROOT, write=args.apply)
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"About box not synchronized: {exc}", file=sys.stderr)
        return 1
    if matches:
        print("The About box matches the declared description, website and topics.")
    else:
        print("Nothing was changed. Run again with --apply to update the About box.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
