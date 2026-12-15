#!/usr/bin/env python3
"""Publish one release, or show how far a release has come.

    python scripts/release.py                    # state of the next release
    python scripts/release.py 0.0.5              # state of that release
    python scripts/release.py 0.0.5 --notes-file NOTES.md --execute

Without ``--execute`` the tool changes nothing: it reads the checkout, GitHub,
the package index and the archive, and prints each step as done or pending.
With it, pending steps run in order. Every step first reads what already
exists, so a run that stopped continues where it left off and a finished
release only reports. Publication cannot be undone: the package index never
accepts the same version twice.

Steps: move the version owners and push the release commit; wait until the
workflows of that commit succeed; push the annotated tag; publish the GitHub
release with the notes, which starts the publication workflow; wait for that
workflow; confirm the release files, the package index and the archive
record; append the publication record to the release notes; write the About
box of the repository. A confirmation reads what each service publishes. It
does not rerun the tests or review the release notes.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import textwrap
import time
from collections.abc import Callable, Iterable, Sequence
from datetime import date
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import (  # noqa: E402
    bump_version,
    check_release_gate,
    sync_repository_about,
)

MAIN = "main"
REMOTE = "origin"
PACKAGE = "tnfr"
# Workflow names as GitHub lists them; the tests bind them to the workflow files.
CI_WORKFLOW = "CI"
PUBLICATION_WORKFLOW = "Package Publication"
GATES = (
    ("scripts/check_documentation.py",),
    ("scripts/verify_internal_references.py", "--ci"),
)
RECORD_HEADING = "## Publication"
POLL_SECONDS = 30.0
# The index and the archive list a release within seconds of its publication.
LISTING_MINUTES = 10.0
ARCHIVE_LOG = "https://zenodo.org/account/settings/github/"
Runner = Callable[[Sequence[str]], str]
Fetcher = Callable[[str], Any]


class ReleaseError(RuntimeError):
    """A precondition or a step refused; no later step ran."""


def _command(root: Path) -> Runner:
    def run(arguments: Sequence[str]) -> str:
        completed = subprocess.run(
            list(arguments),
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        return completed.stdout

    return run


def _fetch(url: str) -> Any:
    """Read one public JSON document; ``None`` when the server has none."""
    request = Request(
        url,
        headers={"Accept": "application/json", "User-Agent": "tnfr-release-check"},
    )
    try:
        with urlopen(request, timeout=60) as response:
            return json.load(response)
    except HTTPError as exc:
        if exc.code == 404:
            return None
        raise


def expected_assets(version: str) -> tuple[str, str, str, str, str]:
    """Wheel, source distribution, checksum file, development bundle, sidecar."""
    bundle = f"TNFR-{version}-light-development.zip"
    return (
        f"{PACKAGE}-{version}-py3-none-any.whl",
        f"{PACKAGE}-{version}.tar.gz",
        "SHA256SUMS",
        bundle,
        bundle + ".sha256",
    )


def _latest(runs: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Keep the most recent run of each workflow."""
    latest: dict[str, dict[str, Any]] = {}
    ordered = sorted(
        runs, key=lambda item: (str(item["createdAt"]), int(item["databaseId"]))
    )
    for item in ordered:
        latest[str(item["workflowName"])] = item
    return latest


class Release:
    """One release: what already exists and the steps that remain."""

    def __init__(
        self,
        root: Path,
        version: str | None,
        *,
        run: Runner,
        fetch: Fetcher,
        sleep: Callable[[float], None] = time.sleep,
        today: Callable[[], date] = date.today,
        report: Callable[[str], None] = print,
        notes_file: Path | None = None,
        summary: str | None = None,
        wait_minutes: float = 90.0,
    ) -> None:
        if summary is not None and (not summary.strip() or "\n" in summary):
            raise ReleaseError("the summary must be one line of text")
        self.root = root
        self.version = version
        self.run = run
        self.fetch = fetch
        self.sleep = sleep
        self.today = today
        self.report = report
        self.notes_file = notes_file
        self.summary = summary.strip() if summary else None
        self.wait_minutes = wait_minutes
        self.declared = bump_version.current_version(root)
        self.commit = ""
        self.facts: dict[str, Any] = {}

    @property
    def tag(self) -> str:
        return f"v{self.version}"

    # -- observations ------------------------------------------------------

    def _gh(self, arguments: Sequence[str]) -> str:
        return self.run(["gh", *arguments])

    def _published_tag(self, tag: str) -> str | None:
        """Return the commit a published tag names, peeled when annotated."""
        ref = f"refs/tags/{tag}"
        listing = self.run(["git", "ls-remote", "--tags", REMOTE, ref, ref + "^{}"])
        found = dict(
            reversed(line.split("\t", 1))
            for line in listing.splitlines()
            if "\t" in line
        )
        return found.get(ref + "^{}") or found.get(ref)

    def _clean_main(self) -> str:
        """Require a clean main that equals the published branch; return it."""
        branch = self.run(["git", "rev-parse", "--abbrev-ref", "HEAD"]).strip()
        if branch != MAIN:
            raise ReleaseError(f"a release starts from {MAIN}, not from {branch}")
        if self.run(["git", "status", "--porcelain"]).strip():
            raise ReleaseError("the working tree has uncommitted or untracked changes")
        self.run(["git", "fetch", REMOTE, MAIN])
        head = self.run(["git", "rev-parse", "HEAD"]).strip()
        if head != self.run(["git", "rev-parse", f"{REMOTE}/{MAIN}"]).strip():
            raise ReleaseError(
                f"{MAIN} differs from {REMOTE}/{MAIN}; push or pull first"
            )
        return head

    def _github_release(self) -> dict[str, Any] | None:
        try:
            answer = self._gh(
                ["release", "view", self.tag, "--json", "isDraft,url,body,assets"]
            )
        except subprocess.CalledProcessError as exc:
            if "release not found" in (exc.stderr or ""):
                return None
            raise
        return dict(json.loads(answer))

    def _runs(self, commit: str) -> list[dict[str, Any]]:
        fields = (
            "databaseId,workflowName,event,headBranch,status,conclusion,createdAt,url"
        )
        answer = self._gh(
            ["run", "list", "--commit", commit, "--limit", "100", "--json", fields]
        )
        return list(json.loads(answer))

    def _validated(self, commit: str) -> str | None:
        """Describe the successful workflows of ``commit``; ``None`` while any runs.

        The latest run of each workflow that a push to main, or a manual run
        on main, started on that commit must be a completed success, and CI
        must be among them. The publication gate then gives its own verdict
        on the same commit, so this tool cannot admit what that gate refuses.
        """
        runs = _latest(
            item
            for item in self._runs(commit)
            if item["event"] in ("push", "workflow_dispatch")
            and item["headBranch"] == MAIN
            and item["workflowName"] != PUBLICATION_WORKFLOW
        )
        if CI_WORKFLOW not in runs:
            return None
        if any(item["status"] != "completed" for item in runs.values()):
            return None
        failed = sorted(
            f"{name} ({item['conclusion']})"
            for name, item in runs.items()
            if item["conclusion"] != "success"
        )
        if failed:
            raise ReleaseError(
                f"workflows did not succeed on {commit[:9]}: " + ", ".join(failed)
            )
        repository = self._gh(
            ["repo", "view", "--json", "nameWithOwner", "--jq", ".nameWithOwner"]
        ).strip()
        try:
            address = check_release_gate.require_successful_ci(
                repository, commit, run=self._gh
            )
        except ValueError as exc:
            raise ReleaseError(str(exc)) from exc
        return f"{len(runs)} workflows succeeded on {commit[:9]}; CI: {address}"

    def _wait(
        self,
        probe: Callable[[], str | None],
        what: str,
        minutes: float,
        hint: str = "",
    ) -> str:
        polls = max(1, round(minutes * 60 / POLL_SECONDS))
        for attempt in range(polls + 1):
            evidence = probe()
            if evidence is not None:
                return evidence
            if attempt == 0:
                self.report(f"  waiting  {what}, up to {minutes:g} minutes")
            if attempt < polls:
                self.sleep(POLL_SECONDS)
        raise ReleaseError(
            f"{what} did not finish within {minutes:g} minutes; run this "
            f"command again to continue{hint}"
        )

    # -- admission ---------------------------------------------------------

    def start(self, execute: bool) -> None:
        """Admit the request and find the release commit; change nothing."""
        self._gh(["auth", "status"])
        following = bump_version.successor(self.declared)
        declared_tag = self._published_tag(f"v{self.declared}")
        if self.version is None:
            if execute:
                raise ReleaseError(
                    "--execute needs the version to release, written out"
                )
            self.version = self.declared if declared_tag is None else following
        bump_version.parse_version(self.version)
        if self.version == self.declared:
            tagged = declared_tag
        elif self.version != following:
            raise ReleaseError(
                f"the checkout declares {self.declared}: the release can be "
                f"{self.declared} or {following}, not {self.version}"
            )
        elif declared_tag is None:
            raise ReleaseError(
                f"{self.declared} is declared and its tag is not published; "
                f"release {self.declared} first"
            )
        else:
            tagged = self._published_tag(self.tag)
            if tagged is not None:
                raise ReleaseError(
                    f"the tag {self.tag} is published while the checkout "
                    f"declares {self.declared}; update the checkout"
                )
        # A published tag fixes the release commit. Before it exists, the
        # release can only start from a clean main that GitHub already has.
        self.commit = tagged or self._clean_main()
        if execute and self._github_release() is None:
            notes = self.notes_file
            if (
                notes is None
                or not notes.is_file()
                or not notes.read_text(encoding="utf-8").strip()
            ):
                raise ReleaseError("publishing needs --notes-file with the notes")

    # -- steps: a probe returns its evidence, or None while the step is pending

    def owners(self) -> str | None:
        if self.declared != self.version:
            return None
        return f"the checkout declares {self.version}"

    def move_owners(self) -> str:
        start = self.commit
        self._wait(
            lambda: self._validated(start),
            f"the workflows of {start[:9]}",
            self.wait_minutes,
        )
        day = self.today()
        changed = bump_version.plan(self.root, self.version, day)
        before = {relative: (self.root / relative).read_bytes() for relative in changed}
        message = self._commit_message(changed, day)
        bump_version.apply(self.root, changed)
        committed = False
        try:
            for gate in GATES:
                self._gate(gate)
            self.run(["git", "commit", "-m", message, "--", *changed])
            committed = True
        finally:
            if not committed:
                bump_version.apply(self.root, before)
        try:
            self.run(["git", "push", REMOTE, MAIN])
        except subprocess.CalledProcessError as exc:
            raise ReleaseError(
                f"the release commit exists locally but the push failed; push "
                f"it with: git push {REMOTE} {MAIN}, then run this command again"
            ) from exc
        previous, self.declared = self.declared, self.version
        self.commit = self.run(["git", "rev-parse", "HEAD"]).strip()
        return f"moved from {previous}, pushed as {self.commit[:9]}"

    def _gate(self, gate: Sequence[str]) -> None:
        try:
            self.run([sys.executable, *gate])
        except subprocess.CalledProcessError as exc:
            output = ((exc.stdout or "") + (exc.stderr or "")).strip().splitlines()
            raise ReleaseError(
                f"{gate[0]} failed, so the version change was undone:\n"
                + "\n".join(output[-12:])
            ) from exc

    def _commit_message(self, changed: Iterable[str], day: date) -> str:
        subject = f"Release {self.version}"
        if self.summary:
            subject += f": {self.summary}"
        owners = textwrap.fill(
            f"- {', '.join(changed)} declare {self.version}, dated {day.isoformat()}.",
            width=72,
            subsequent_indent="  ",
            break_long_words=False,
            break_on_hyphens=False,
        )
        gates = "".join(f"- python {' '.join(gate)}: passed\n" for gate in GATES)
        return (
            f"{subject}\n\n"
            f"Problem: the version owners declared {self.declared}, the previous "
            "release.\n\n"
            f"Resulting behavior:\n{owners}\n\n"
            "Mathematical scope: none. Release metadata only.\n\n"
            f"Validation:\n{gates}"
        )

    def validation(self) -> str | None:
        return self._validated(self.commit)

    def await_validation(self) -> str:
        return self._wait(
            self.validation, f"the workflows of {self.commit[:9]}", self.wait_minutes
        )

    def tagged(self) -> str | None:
        commit = self._published_tag(self.tag)
        return None if commit is None else f"{self.tag} names {commit[:9]}"

    def push_tag(self) -> str:
        if self.run(["git", "tag", "--list", self.tag]).strip():
            local = self.run(["git", "rev-parse", f"{self.tag}^{{commit}}"]).strip()
            if local != self.commit:
                raise ReleaseError(
                    f"the local tag {self.tag} names {local[:9]}, not the release "
                    f"commit {self.commit[:9]}; delete it with: git tag -d {self.tag}"
                )
        else:
            message = f"TNFR Python Engine {self.version}"
            self.run(["git", "tag", "-a", self.tag, "-m", message, self.commit])
        self.run(["git", "push", REMOTE, self.tag])
        return f"{self.tag} names {self.commit[:9]}"

    def published(self) -> str | None:
        release = self._github_release()
        if release is None:
            return None
        if release["isDraft"]:
            raise ReleaseError(
                f"a draft release exists for {self.tag}; publish or delete it on GitHub"
            )
        return str(release["url"])

    def publish(self) -> str:
        title = f"TNFR {self.version}"
        if self.summary:
            title += " - " + self.summary[:1].upper() + self.summary[1:]
        self._gh(
            [
                "release",
                "create",
                self.tag,
                "--title",
                title,
                "--notes-file",
                str(self.notes_file),
                "--verify-tag",
                "--latest",
            ]
        )
        release = self._github_release()
        if release is None:
            raise ReleaseError(f"GitHub does not show the release {self.tag}")
        return str(release["url"])

    def publication(self) -> str | None:
        latest = _latest(
            item
            for item in self._runs(self.commit)
            if item["workflowName"] == PUBLICATION_WORKFLOW
            and item["event"] == "release"
        ).get(PUBLICATION_WORKFLOW)
        if latest is None or latest["status"] != "completed":
            return None
        if latest["conclusion"] != "success":
            raise ReleaseError(
                f"the publication run ended as {latest['conclusion']}: "
                f"{latest['url']}\nCorrect the cause, rerun its failed jobs "
                f"(gh run rerun {latest['databaseId']} --failed) and run this "
                "command again"
            )
        self.facts["run"] = str(latest["url"])
        return self.facts["run"]

    def await_publication(self) -> str:
        return self._wait(
            self.publication, "the publication workflow", self.wait_minutes
        )

    def files(self) -> str:
        release = self._github_release() or {}
        attached = {str(asset["name"]): asset for asset in release.get("assets", ())}
        expected = expected_assets(self.version)
        missing = [name for name in expected if name not in attached]
        if missing:
            raise ReleaseError("the release lacks " + ", ".join(missing))
        listing = self._gh(
            [
                "release",
                "download",
                self.tag,
                "--pattern",
                "SHA256SUMS",
                "--output",
                "-",
            ]
        )
        sums = dict(
            reversed(match.groups())
            for match in re.finditer(r"(?m)^([0-9a-f]{64})  (\S+)\r?$", listing)
        )
        wheel, source, _, bundle, _ = expected
        for name in (wheel, source, bundle):
            if name not in sums:
                raise ReleaseError(f"SHA256SUMS does not cover {name}")
            recorded = attached[name].get("digest")
            if recorded and recorded != f"sha256:{sums[name]}":
                raise ReleaseError(f"{name} differs from its line in SHA256SUMS")
        self.facts["sums"] = sums
        self.facts["sizes"] = {name: int(attached[name]["size"]) for name in expected}
        return (
            f"{len(expected)} files attached; SHA256SUMS covers the wheel, the "
            "source distribution and the development bundle"
        )

    def indexed(self) -> str | None:
        answer = self.fetch(f"https://pypi.org/pypi/{PACKAGE}/{self.version}/json")
        if answer is None:
            return None
        listed = {str(item["filename"]): item for item in answer["urls"]}
        for name in expected_assets(self.version)[:2]:
            item = listed.get(name)
            if item is None:
                raise ReleaseError(f"the package index does not list {name}")
            if item.get("yanked"):
                raise ReleaseError(f"the package index marks {name} as yanked")
            if item["digests"]["sha256"] != self.facts["sums"][name]:
                raise ReleaseError(
                    f"{name} on the package index differs from SHA256SUMS"
                )
        return (
            f"https://pypi.org/project/{PACKAGE}/{self.version}/ lists both "
            "distributions with the SHA256SUMS digests"
        )

    def await_index(self) -> str:
        return self._wait(self.indexed, "the package index", LISTING_MINUTES)

    def archived(self) -> str | None:
        citation = (self.root / "CITATION.cff").read_text(encoding="utf-8")
        match = re.search(r'(?m)^doi:\s*"(10\.5281/zenodo\.(\d+))"\s*$', citation)
        if match is None:
            raise ReleaseError("CITATION.cff lacks the concept DOI of the archive")
        concept, number = match.groups()
        query = urlencode(
            {
                "q": f"conceptrecid:{number}",
                "all_versions": "true",
                "sort": "mostrecent",
                "size": "25",
            }
        )
        answer = self.fetch(f"https://zenodo.org/api/records?{query}") or {}
        for record in answer.get("hits", {}).get("hits", ()):
            metadata = record.get("metadata", {})
            if record.get("conceptdoi") != concept:
                continue
            if metadata.get("version") != self.version:
                continue
            archives = [
                item
                for item in record.get("files") or ()
                if str(item.get("key", "")).endswith(f"-{self.tag}.zip")
            ]
            if not archives:
                raise ReleaseError(
                    f"the archive record {record.get('doi')} holds no archive "
                    f"of {self.tag}"
                )
            size = sum(int(item["size"]) for item in archives)
            self.facts["archive"] = (str(record["doi"]), size)
            return (
                f"https://doi.org/{record['doi']}, published "
                f"{metadata.get('publication_date')}"
            )
        return None

    def await_archive(self) -> str:
        return self._wait(
            self.archived,
            "the archive record",
            LISTING_MINUTES,
            hint=f"; if it stays absent, read the integration log at {ARCHIVE_LOG}",
        )

    def recorded(self) -> str | None:
        body = str((self._github_release() or {}).get("body", ""))
        if any(line.strip() == RECORD_HEADING for line in body.splitlines()):
            return "present in the release notes"
        return None

    def publication_record(self) -> str:
        """Write the verified publication facts as the last section of the notes."""
        wheel, source, _, bundle, _ = expected_assets(self.version)
        sizes = self.facts["sizes"]
        doi, archived = self.facts["archive"]
        return (
            f"{RECORD_HEADING}\n\n"
            f"The [PyPI release](https://pypi.org/project/{PACKAGE}/{self.version}/) "
            f"provides the wheel ({sizes[wheel]:,} bytes) and the source "
            f"distribution ({sizes[source]:,} bytes), published by the "
            f"[release workflow]({self.facts['run']}). The copies attached here "
            "have the SHA256 digests that PyPI records. "
            f"[Zenodo version DOI {doi}](https://doi.org/{doi}) archives the "
            f"repository at this tag ({archived:,} bytes).\n\n"
            f"The same workflow attached `{bundle}` ({sizes[bundle]:,} bytes) "
            "with its SHA256 sidecar. `SHA256SUMS` covers the wheel, the source "
            "distribution and the development bundle."
        )

    def record(self) -> str:
        body = str((self._github_release() or {}).get("body", "")).rstrip()
        with tempfile.TemporaryDirectory() as folder:
            notes = Path(folder) / "notes.md"
            notes.write_text(
                f"{body}\n\n{self.publication_record()}\n",
                encoding="utf-8",
                newline="\n",
            )
            self._gh(["release", "edit", self.tag, "--notes-file", str(notes)])
        return "appended to the release notes"

    def about(self) -> str | None:
        wanted = sync_repository_about.declared(self.root)
        current = sync_repository_about.published(self._gh)
        if sync_repository_about.differences(wanted, current):
            return None
        return "description, website and topics match the checkout"

    def write_about(self) -> str:
        sync_repository_about.synchronize(
            self.root,
            write=True,
            run=self._gh,
            report=lambda line: self.report(f"           {line}"),
        )
        return "description, website and topics updated from the checkout"

    def advance(self, execute: bool) -> list[str]:
        """Report each step and, with ``execute``, run the pending ones.

        Return the steps that remain pending. Later steps depend on earlier
        ones, so reading stops at the first pending step.
        """
        for position, (label, probe, act) in enumerate(_STEPS):
            evidence = probe(self)
            if evidence is None and execute and act is not None:
                evidence = act(self)
            if evidence is None:
                pending = [name for name, _, _ in _STEPS[position:]]
                for name in pending:
                    self.report(f"  pending  {name}")
                return pending
            self.report(f"  done     {label}: {evidence}")
        return []


_STEPS: tuple[tuple[str, Callable[..., Any], Callable[..., Any] | None], ...] = (
    ("version owners", Release.owners, Release.move_owners),
    ("commit validation", Release.validation, Release.await_validation),
    ("tag", Release.tagged, Release.push_tag),
    ("GitHub release", Release.published, Release.publish),
    ("publication workflow", Release.publication, Release.await_publication),
    ("release files", Release.files, None),
    ("package index", Release.indexed, Release.await_index),
    ("archive record", Release.archived, Release.await_archive),
    ("publication record", Release.recorded, Release.record),
    ("About box", Release.about, Release.write_about),
)


def release(
    root: Path,
    version: str | None = None,
    *,
    execute: bool = False,
    run: Runner | None = None,
    fetch: Fetcher | None = None,
    report: Callable[[str], None] = print,
    **options: Any,
) -> list[str]:
    """Report one release and, with ``execute``, run its pending steps.

    Return the steps that remain pending: an empty list is a complete
    release. ``options`` are those of :class:`Release`.
    """
    state = Release(
        root,
        version,
        run=run or _command(root),
        fetch=fetch or _fetch,
        report=report,
        **options,
    )
    state.start(execute)
    mode = "" if execute else " (reading only; nothing is changed)"
    report(f"Release {state.version}{mode}:")
    pending = state.advance(execute)
    if not pending:
        report(f"Release {state.version} is complete.")
    else:
        notes = " --notes-file NOTES.md" if "GitHub release" in pending else ""
        report(
            "To run the pending steps: python scripts/release.py "
            f"{state.version}{notes} --execute"
        )
    return pending


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("version", nargs="?", help="release number, such as 0.0.5")
    parser.add_argument(
        "--execute", action="store_true", help="run the pending steps and publish"
    )
    parser.add_argument("--notes-file", type=Path, help="Markdown release notes")
    parser.add_argument(
        "--summary", help="short phrase for the release title and the commit subject"
    )
    parser.add_argument(
        "--wait-minutes",
        type=float,
        default=90.0,
        help="longest wait for the workflows of one commit (default: 90)",
    )
    args = parser.parse_args(argv)
    try:
        release(
            REPO_ROOT,
            args.version,
            execute=args.execute,
            notes_file=args.notes_file,
            summary=args.summary,
            wait_minutes=args.wait_minutes,
        )
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip().splitlines()[-3:]
        command = " ".join(map(str, exc.cmd))
        print(f"Release stopped: {command}\n" + "\n".join(detail), file=sys.stderr)
        return 1
    except (ReleaseError, ValueError, KeyError, TypeError, OSError) as exc:
        print(f"Release stopped: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
