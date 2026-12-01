#!/usr/bin/env python3
"""Refuse to publish a commit that is not the reviewed release.

    python scripts/check_release_gate.py

The publication workflow supplies the request through its environment. A
published GitHub release must carry the tag ``v<version>`` of the declared
package version. A manual publication must run on that tag. In both cases the
latest ``ci.yml`` run of the exact commit must have completed successfully.
A manual run without publication only builds, so it passes without those
requirements. Standard library only: the request goes through the ``gh``
client of the runner. A green run is the declared gate, not a proof that the
package is correct.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CI_WORKFLOW = "ci.yml"
Runner = Callable[[Sequence[str]], str]
_REPOSITORY = re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+")
_COMMIT = re.compile(r"[0-9a-f]{40}")


def _gh(arguments: Sequence[str]) -> str:
    completed = subprocess.run(
        ["gh", *arguments], check=True, capture_output=True, text=True
    )
    return completed.stdout


def declared_version(root: Path) -> str:
    """Read the package version that a release tag must name."""
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    if match is None:
        raise ValueError("project version missing from pyproject.toml")
    return match.group(1)


def publication_kind(environment: Mapping[str, str], version: str) -> str | None:
    """Return ``release`` or ``manual`` for a publishing run, else ``None``.

    The tag is compared exactly: a different spelling of the same number is a
    different tag.
    """
    expected = f"v{version}"
    if environment.get("GITHUB_EVENT_NAME") == "release":
        tag = environment.get("RELEASE_TAG", "")
        if tag != expected:
            raise ValueError(
                f"release tag {tag!r} does not match package version {version!r}"
            )
        return "release"
    if environment.get("FORCE_PUBLISH", "").strip().lower() == "true":
        if (
            environment.get("GITHUB_REF_TYPE") != "tag"
            or environment.get("GITHUB_REF_NAME") != expected
        ):
            raise ValueError(f"a manual publication must run on the tag {expected}")
        return "manual"
    return None


def require_successful_ci(
    repository: str, commit: str, *, run: Runner | None = None
) -> str:
    """Require the latest CI run of ``commit`` to be a completed success.

    Return that run's address. A missing, running, cancelled, skipped or
    failed run refuses publication; success on another commit does not count.
    """
    if not isinstance(repository, str) or _REPOSITORY.fullmatch(repository) is None:
        raise ValueError("the repository must be written as owner/name")
    if not isinstance(commit, str) or _COMMIT.fullmatch(commit) is None:
        raise ValueError("a full commit identifier is required")
    if run is None:
        run = _gh
    answer = json.loads(
        run(
            [
                "api",
                f"repos/{repository}/actions/workflows/{CI_WORKFLOW}/runs"
                f"?head_sha={commit}&per_page=100",
            ]
        )
    )
    runs = [item for item in answer["workflow_runs"] if item.get("head_sha") == commit]
    if not runs:
        raise ValueError(
            f"no CI run exists for commit {commit}; push it to main and wait "
            "for CI before publishing"
        )
    latest = max(runs, key=lambda item: (item["created_at"], item.get("id", 0)))
    status, conclusion = latest.get("status"), latest.get("conclusion")
    if status != "completed" or conclusion != "success":
        raise ValueError(
            f"the latest CI run of commit {commit} is {status}/{conclusion}, "
            "not a completed success"
        )
    return str(latest.get("html_url", ""))


def check(
    environment: Mapping[str, str], root: Path, *, run: Runner | None = None
) -> str:
    """Apply the gate and return one line describing the outcome."""
    version = declared_version(root)
    kind = publication_kind(environment, version)
    if kind is None:
        return f"Build-only run for version {version}: nothing is published."
    address = require_successful_ci(
        environment.get("GH_REPO", ""), environment.get("GITHUB_SHA", ""), run=run
    )
    return f"Publication admitted ({kind}) for v{version}; CI run: {address}"


def main() -> int:
    try:
        print(check(os.environ, REPO_ROOT))
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"Publication refused: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
