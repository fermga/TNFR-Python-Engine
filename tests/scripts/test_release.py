"""One command releases, resumes and verifies against a modeled world.

The checkout is a copy of the real version owners. Git, GitHub, the package
index and the archive are one in-memory model that applies every request the
tool sends, so the controls assert the resulting state and the order of the
changes. Nothing here contacts a network or touches the working tree.
"""

import hashlib
import json
import re
import shutil
import subprocess
import sys
from datetime import date, datetime, timedelta
from fnmatch import fnmatch
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import pytest

from scripts import check_release_gate
from scripts import release as tool
from scripts import sync_repository_about as about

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
DAY = date(2031, 2, 3)
REPOSITORY = "example/engine"
PUSHED = (
    "CI",
    "Documentation",
    "Verify Internal References",
    "Dependency Vulnerability Audit",
)
PUBLICATION = "Package Publication"
STEPS = [
    "version owners",
    "commit validation",
    "tag",
    "GitHub release",
    "publication workflow",
    "release files",
    "package index",
    "archive record",
    "publication record",
    "About box",
]
GATES = [
    "gate scripts/check_documentation.py",
    "gate scripts/verify_internal_references.py",
]


def _sha(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _declared(root):
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    return re.search(r'(?m)^version = "([^"]+)"$', text).group(1)


def _raised(version):
    parts = [int(part) for part in version.split(".")]
    return ".".join(map(str, (*parts[:-1], parts[-1] + 1)))


def _snapshot(root):
    return {relative: (root / relative).read_bytes() for relative in OWNERS}


def _names(version):
    return {
        "wheel": f"tnfr-{version}-py3-none-any.whl",
        "source": f"tnfr-{version}.tar.gz",
        "bundle": f"TNFR-{version}-light-development.zip",
        "sidecar": f"TNFR-{version}-light-development.zip.sha256",
        "sums": "SHA256SUMS",
    }


SIZES = {
    "wheel": 4_725_053,
    "source": 4_002_479,
    "bundle": 47_110_506,
    "sidecar": 99,
    "sums": 277,
}


class World:
    """Model the checkout's Git state and the services a release touches."""

    def __init__(self, root):
        self.root = root
        citation = (root / "CITATION.cff").read_text(encoding="utf-8")
        self.concept = re.search(
            r'(?m)^doi: "10\.5281/zenodo\.(\d+)"$', citation
        ).group(1)
        self.branch = "main"
        self.untracked = False
        self.signed_in = True
        self.head = self.origin = _sha("start")
        self.local_tags = {}
        self.remote_tags = {}
        self.tag_messages = {}
        self.commit_messages = []
        self.committed = {}
        self.gate_saw = None
        self.releases = {}
        self.runs = []
        self.index = {}
        self.records = []
        self.box = {"description": "", "homepageUrl": "", "topics": []}
        self.clock = 0
        self.slept = []
        self.changes = []
        # Requests to refuse once, by change name, with the client's message.
        self.refuse = {}
        # Conclusion of the next runs of a workflow; success when absent.
        self.outcome = {}
        self.duration = {"push": 2, "release": 2, "index": 0, "archive": 0}
        self.archives = True
        self.archive_files = None
        self.withheld = set()
        self.uncovered = set()
        self.altered_assets = set()
        self.unlisted = set()
        self.yanked = set()
        self.altered_index = set()

    # -- setup helpers -----------------------------------------------------

    def start_run(self, workflow, event, branch, commit, duration, outcome=None):
        serial = len(self.runs) + 1
        created = datetime(2031, 2, 3) + timedelta(seconds=serial)
        self.runs.append(
            {
                "databaseId": 1000 + serial,
                "workflowName": workflow,
                "event": event,
                "headBranch": branch,
                "headSha": commit,
                "createdAt": created.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "url": f"https://github.example/{REPOSITORY}/runs/{1000 + serial}",
                "finish": self.clock + duration,
                "outcome": outcome or self.outcome.get(workflow, "success"),
                "settled": False,
            }
        )
        return self.runs[-1]

    def validate(self, commit, duration=0):
        """Start the workflows that a push of ``commit`` to main triggers."""
        for workflow in PUSHED:
            self.start_run(workflow, "push", "main", commit, duration)

    def archive(self, tag, delay):
        """Let the archive integration record a published release."""
        if not self.archives:
            return
        number = 24_000_000 + len(self.records)
        files = self.archive_files
        if files is None:
            files = [{"key": f"{REPOSITORY}-{tag}.zip", "size": 94_696_733}]
        self.records.append(
            {
                "due": self.clock + delay,
                "id": number,
                "conceptrecid": self.concept,
                "conceptdoi": f"10.5281/zenodo.{self.concept}",
                "doi": f"10.5281/zenodo.{number}",
                "metadata": {"version": tag[1:], "publication_date": DAY.isoformat()},
                "files": files,
            }
        )

    def complete(self, version, commit):
        """Install a release that was published and recorded earlier."""
        tag = f"v{version}"
        self.remote_tags[tag] = commit
        self.validate(commit)
        self.releases[tag] = {
            "isDraft": False,
            "url": f"https://github.example/{REPOSITORY}/releases/{tag}",
            "title": f"TNFR {version}",
            "body": "Earlier notes.\n\n## Publication\n\nRecorded earlier.\n",
            "assets": [],
            "sums": "",
        }
        self.start_run(PUBLICATION, "release", tag, commit, 0)
        self.archive(tag, 0)
        self._settle()

    def _deliver(self, tag):
        """Apply what a successful publication run uploads and attaches."""
        version = tag[1:]
        names = _names(version)

        def digest(name, altered):
            return _digest(name + ("*" if name in altered else ""))

        release = self.releases[tag]
        release["assets"] = [
            {
                "name": name,
                "size": SIZES[kind],
                "digest": "sha256:" + digest(name, self.altered_assets),
            }
            for kind, name in names.items()
            if name not in self.withheld
        ]
        release["sums"] = "".join(
            f"{_digest(names[kind])}  {names[kind]}\n"
            for kind in ("wheel", "source", "bundle")
            if names[kind] not in self.uncovered
        )
        self.index[version] = {
            "due": self.clock + self.duration["index"],
            "files": {
                names[kind]: digest(names[kind], self.altered_index)
                for kind in ("wheel", "source")
                if names[kind] not in self.unlisted
            },
        }

    def _settle(self):
        for item in self.runs:
            if item["finish"] > self.clock or item["settled"]:
                continue
            item["settled"] = True
            delivered = item["workflowName"] == PUBLICATION
            if delivered and item["event"] == "release":
                if item["outcome"] == "success":
                    self._deliver(item["headBranch"])

    def _view(self, item):
        done = item["finish"] <= self.clock
        view = {
            key: item[key]
            for key in (
                "databaseId",
                "workflowName",
                "event",
                "headBranch",
                "createdAt",
                "url",
            )
        }
        view["status"] = "completed" if done else "in_progress"
        view["conclusion"] = item["outcome"] if done else ""
        return view

    # -- the interfaces the tool receives ----------------------------------

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.clock += 1

    def fetch(self, url):
        self._settle()
        parts = urlsplit(url)
        if parts.netloc == "pypi.org":
            match = re.fullmatch(r"/pypi/tnfr/([0-9.]+)/json", parts.path)
            assert match, url
            listing = self.index.get(match.group(1))
            if listing is None or listing["due"] > self.clock:
                return None
            return {
                "info": {"version": match.group(1)},
                "urls": [
                    {
                        "filename": name,
                        "digests": {"sha256": digest},
                        "yanked": name in self.yanked,
                    }
                    for name, digest in listing["files"].items()
                ],
            }
        assert parts.netloc == "zenodo.org" and parts.path == "/api/records", url
        query = parse_qs(parts.query)
        assert query["all_versions"] == ["true"] and query["sort"] == ["mostrecent"]
        number = query["q"][0].removeprefix("conceptrecid:")
        hits = [
            {key: value for key, value in record.items() if key != "due"}
            for record in reversed(self.records)
            if record["conceptrecid"] == number and record["due"] <= self.clock
        ]
        return {"hits": {"total": len(hits), "hits": hits[: int(query["size"][0])]}}

    def run(self, arguments):
        command = [str(item) for item in arguments]
        self._settle()
        handlers = {"git": self._git, "gh": self._gh, sys.executable: self._gate}
        assert command[0] in handlers, command
        return handlers[command[0]](command[1:], command)

    def _change(self, name, command):
        if name in self.refuse:
            raise subprocess.CalledProcessError(
                1, command, output="", stderr=self.refuse.pop(name)
            )
        self.changes.append(name)

    def _gate(self, rest, command):
        name = "gate " + rest[0]
        if name in self.refuse:
            raise subprocess.CalledProcessError(
                1, command, output=self.refuse.pop(name), stderr=""
            )
        self.gate_saw = _declared(self.root)
        self.changes.append(name)
        return ""

    def _git(self, rest, command):
        if rest == ["rev-parse", "--abbrev-ref", "HEAD"]:
            return self.branch + "\n"
        if rest == ["status", "--porcelain"]:
            return "?? scratch.txt\n" if self.untracked else ""
        if rest == ["fetch", "origin", "main"]:
            return ""
        if rest == ["rev-parse", "HEAD"]:
            return self.head + "\n"
        if rest == ["rev-parse", "origin/main"]:
            return self.origin + "\n"
        if rest[:3] == ["ls-remote", "--tags", "origin"]:
            ref, peeled = rest[3:]
            assert peeled == ref + "^{}", command
            commit = self.remote_tags.get(ref.removeprefix("refs/tags/"))
            if commit is None:
                return ""
            return f"{_sha('tag object ' + ref)}\t{ref}\n{commit}\t{peeled}\n"
        if rest[:2] == ["tag", "--list"]:
            return rest[2] + "\n" if rest[2] in self.local_tags else ""
        if rest[0] == "rev-parse" and rest[1].endswith("^{commit}"):
            return self.local_tags[rest[1].removesuffix("^{commit}")] + "\n"
        if rest[:2] == ["tag", "-a"]:
            tag, flag, message, commit = rest[2:]
            assert flag == "-m" and tag not in self.local_tags, command
            self._change("tag", command)
            self.local_tags[tag] = commit
            self.tag_messages[tag] = message
            return ""
        if rest[:2] == ["push", "origin"] and rest[2] == "main":
            self._change("push main", command)
            self.origin = self.head
            self.validate(self.head, self.duration["push"])
            return ""
        if rest[:2] == ["push", "origin"]:
            tag = rest[2]
            self._change("push tag", command)
            assert tag not in self.remote_tags, command
            self.remote_tags[tag] = self.local_tags[tag]
            # Pushing a tag also starts a run; it does not validate the commit.
            self.start_run(
                "Copilot Setup Steps", "push", tag, self.local_tags[tag], 1, "failure"
            )
            return ""
        if rest[:2] == ["commit", "-m"]:
            assert rest[3] == "--", command
            self._change("commit", command)
            self.commit_messages.append(rest[2])
            self.committed = {
                relative: (self.root / relative).read_bytes() for relative in rest[4:]
            }
            self.head = _sha(f"commit {len(self.commit_messages)}")
            return ""
        raise AssertionError(command)

    def _gh(self, rest, command):
        if rest == ["auth", "status"]:
            if not self.signed_in:
                raise subprocess.CalledProcessError(
                    1, command, output="", stderr="You are not logged in.\n"
                )
            return ""
        if rest[:2] == ["repo", "view"] and "nameWithOwner" in rest:
            assert rest[2:] == ["--json", "nameWithOwner", "--jq", ".nameWithOwner"]
            return REPOSITORY + "\n"
        if rest[:2] == ["repo", "view"]:
            assert rest[2:] == ["--json", "description,homepageUrl,repositoryTopics"]
            return json.dumps(
                {
                    "description": self.box["description"],
                    "homepageUrl": self.box["homepageUrl"],
                    "repositoryTopics": [{"name": name} for name in self.box["topics"]]
                    or None,
                }
            )
        if rest[:2] == ["repo", "edit"]:
            self._change("about", command)
            options = dict(zip(rest[2::2], rest[3::2]))
            self.box["description"] = options.get(
                "--description", self.box["description"]
            )
            self.box["homepageUrl"] = options.get("--homepage", self.box["homepageUrl"])
            for name in filter(None, options.get("--remove-topic", "").split(",")):
                self.box["topics"].remove(name)
            self.box["topics"] += filter(
                None, options.get("--add-topic", "").split(",")
            )
            return ""
        if rest[0] == "api":
            match = re.fullmatch(
                rf"repos/{REPOSITORY}/actions/workflows/ci\.yml/runs"
                r"\?head_sha=([0-9a-f]{40})&per_page=100",
                rest[1],
            )
            assert match, command
            runs = []
            for item in self.runs:
                if item["workflowName"] != "CI" or item["headSha"] != match.group(1):
                    continue
                view = self._view(item)
                runs.append(
                    {
                        "head_sha": item["headSha"],
                        "created_at": item["createdAt"],
                        "id": item["databaseId"],
                        "status": view["status"],
                        "conclusion": view["conclusion"] or None,
                        "html_url": item["url"],
                    }
                )
            return json.dumps({"workflow_runs": runs})
        if rest[:2] == ["run", "list"]:
            assert rest[2] == "--commit" and rest[4:7] == ["--limit", "100", "--json"]
            return json.dumps(
                [self._view(item) for item in self.runs if item["headSha"] == rest[3]]
            )
        if rest[:2] == ["release", "view"]:
            assert rest[3:] == ["--json", "isDraft,url,body,assets"], command
            release = self.releases.get(rest[2])
            if release is None:
                raise subprocess.CalledProcessError(
                    1, command, output="", stderr="release not found\n"
                )
            return json.dumps(
                {key: release[key] for key in ("isDraft", "url", "body", "assets")}
            )
        if rest[:2] == ["release", "create"]:
            tag, options = rest[2], rest[3:]
            assert options[0] == "--title" and options[2] == "--notes-file", command
            assert options[4:] == ["--verify-tag", "--latest"], command
            self._change("release", command)
            # The real client aborts when the tag is not on the remote.
            assert tag in self.remote_tags and tag not in self.releases, command
            self.releases[tag] = {
                "isDraft": False,
                "url": f"https://github.example/{REPOSITORY}/releases/{tag}",
                "title": options[1],
                "body": Path(options[3]).read_text(encoding="utf-8"),
                "assets": [],
                "sums": "",
            }
            self.start_run(
                PUBLICATION,
                "release",
                tag,
                self.remote_tags[tag],
                self.duration["release"],
            )
            self.archive(tag, self.duration["archive"])
            return ""
        if rest[:2] == ["release", "download"]:
            assert rest[3:] == ["--pattern", "SHA256SUMS", "--output", "-"], command
            return self.releases[rest[2]]["sums"]
        if rest[:2] == ["release", "edit"]:
            assert rest[3] == "--notes-file", command
            self._change("record", command)
            self.releases[rest[2]]["body"] = Path(rest[4]).read_text(encoding="utf-8")
            return ""
        raise AssertionError(command)


@pytest.fixture
def checkout(tmp_path):
    for relative in OWNERS:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    return tmp_path


@pytest.fixture
def world(checkout):
    """A clean, validated main whose declared version is completely released."""
    model = World(checkout)
    model.complete(_declared(checkout), _sha("previous release"))
    model.validate(model.head)
    return model


@pytest.fixture
def notes(tmp_path_factory):
    path = tmp_path_factory.mktemp("notes") / "NOTES.md"
    path.write_text("# Notes\n\nWhat this release contains.\n", encoding="utf-8")
    return path


def _release(model, version=None, *, execute=False, notes=None, **options):
    lines = []
    pending = tool.release(
        model.root,
        version,
        execute=execute,
        run=model.run,
        fetch=model.fetch,
        sleep=model.sleep,
        today=lambda: DAY,
        report=lines.append,
        notes_file=notes,
        **options,
    )
    return pending, lines


def test_reading_the_next_release_changes_nothing(world, checkout):
    before = _snapshot(checkout)
    new = _raised(_declared(checkout))

    pending, lines = _release(world)

    assert pending == STEPS
    assert lines[0] == f"Release {new} (reading only; nothing is changed):"
    assert lines[1:-1] == [f"  pending  {step}" for step in STEPS]
    assert lines[-1].endswith(f"release.py {new} --notes-file NOTES.md --execute")
    assert world.changes == [] and world.slept == []
    assert _snapshot(checkout) == before


def test_one_command_releases_the_next_version(world, checkout, notes):
    old = _declared(checkout)
    new = _raised(old)
    tag = f"v{new}"

    pending, lines = _release(
        world, new, execute=True, notes=notes, summary="operator maintenance"
    )

    assert pending == []
    assert world.changes == [
        *GATES,
        "commit",
        "push main",
        "tag",
        "push tag",
        "release",
        "record",
        "about",
    ]
    # The checkout: every owner moved, the gates saw the moved owners and the
    # commit holds exactly those files.
    assert _declared(checkout) == new and world.gate_saw == new
    archive = json.loads((checkout / ".zenodo.json").read_text(encoding="utf-8"))
    assert archive["version"] == new
    assert archive["publication_date"] == DAY.isoformat()
    assert world.committed == _snapshot(checkout)
    message = world.commit_messages[0].splitlines()
    assert message[0] == f"Release {new}: operator maintenance"
    assert f"Problem: the version owners declared {old}, the previous release." in (
        message
    )
    assert all(len(line) <= 72 for line in message)
    assert all(relative in world.commit_messages[0] for relative in OWNERS)
    # Git and GitHub: the tag names the pushed, validated commit.
    assert world.origin == world.head == world.remote_tags[tag]
    assert world.tag_messages[tag] == f"TNFR Python Engine {new}"
    release = world.releases[tag]
    assert release["title"] == f"TNFR {new} - Operator maintenance"
    written = notes.read_text(encoding="utf-8").rstrip()
    assert release["body"].startswith(written + "\n\n## Publication\n\n")
    assert release["body"].count("## Publication") == 1
    record = release["body"].split("## Publication")[1]
    run = next(
        item
        for item in world.runs
        if item["workflowName"] == PUBLICATION and item["headBranch"] == tag
    )
    doi = world.records[-1]["doi"]
    for fact in (
        f"(https://pypi.org/project/tnfr/{new}/)",
        "wheel (4,725,053 bytes)",
        "source distribution (4,002,479 bytes)",
        f"[release workflow]({run['url']})",
        f"[Zenodo version DOI {doi}](https://doi.org/{doi})",
        "(94,696,733 bytes)",
        f"`TNFR-{new}-light-development.zip` (47,110,506 bytes)",
    ):
        assert fact in record, fact
    # The About box carries the description and topics of the checkout.
    project = (checkout / "pyproject.toml").read_text(encoding="utf-8")
    assert f'description = "{world.box["description"]}"' in project
    assert world.box["homepageUrl"].startswith("https://")
    assert world.box["topics"][0] == "tnfr" and len(world.box["topics"]) > 5
    # Reporting: every step in order, with real waiting between polls.
    done = [line for line in lines if line.startswith("  done")]
    assert [line.split(":")[0] for line in done] == [
        f"  done     {step}" for step in STEPS
    ]
    assert world.slept and set(world.slept) == {30.0}
    assert lines[-1] == f"Release {new} is complete."

    # A finished release is only reported: no notes needed, nothing repeated.
    changes = list(world.changes)
    assert _release(world, new, execute=True)[0] == []
    assert world.changes == changes


@pytest.mark.parametrize("stage", ("tag", "push tag", "release", "record", "about"))
def test_a_stopped_release_continues_without_repeating_a_step(
    world, checkout, notes, stage
):
    new = _raised(_declared(checkout))
    world.refuse[stage] = "transient failure\n"

    with pytest.raises(subprocess.CalledProcessError):
        _release(world, new, execute=True, notes=notes)
    assert stage not in world.changes

    assert _release(world, new, execute=True, notes=notes)[0] == []
    assert sorted(world.changes) == sorted(set(world.changes))
    order = [world.changes.index(name) for name in ("commit", "push tag", "release")]
    assert order == sorted(order)
    assert world.releases[f"v{new}"]["body"].count("## Publication") == 1


def test_a_failed_push_keeps_the_commit_and_says_how_to_continue(
    world, checkout, notes
):
    new = _raised(_declared(checkout))
    world.refuse["push main"] = "the remote hung up\n"

    with pytest.raises(tool.ReleaseError, match="git push origin main"):
        _release(world, new, execute=True, notes=notes)
    assert _declared(checkout) == new and world.head != world.origin

    with pytest.raises(tool.ReleaseError, match="differs from origin/main"):
        _release(world, new, execute=True, notes=notes)
    world.run(["git", "push", "origin", "main"])
    assert _release(world, new, execute=True, notes=notes)[0] == []
    assert world.changes.count("commit") == 1


@pytest.mark.parametrize("refused", (*GATES, "commit"))
def test_a_failing_gate_or_commit_undoes_the_version_change(
    world, checkout, notes, refused
):
    before = _snapshot(checkout)
    world.refuse[refused] = "first line\nRuntimeError: version drift\n"

    expected = (
        subprocess.CalledProcessError if refused == "commit" else tool.ReleaseError
    )
    with pytest.raises(expected) as error:
        _release(world, _raised(_declared(checkout)), execute=True, notes=notes)

    if refused != "commit":
        assert refused.split()[1] in str(error.value)
        assert "RuntimeError: version drift" in str(error.value)
    assert _snapshot(checkout) == before
    assert not {"commit", "push main", "tag", "release"} & set(world.changes)


@pytest.mark.parametrize(
    "field, value, expected",
    (
        ("branch", "topic", "starts from main, not from topic"),
        ("untracked", True, "uncommitted or untracked"),
        ("origin", _sha("elsewhere"), "differs from origin/main"),
    ),
)
def test_a_release_starts_only_from_a_clean_published_main(
    world, checkout, notes, field, value, expected
):
    before = _snapshot(checkout)
    setattr(world, field, value)

    for execute in (False, True):
        with pytest.raises(tool.ReleaseError, match=expected):
            _release(world, _raised(_declared(checkout)), execute=execute, notes=notes)
    assert world.changes == [] and _snapshot(checkout) == before


def test_only_the_declared_version_or_the_next_one_is_admitted(world, checkout, notes):
    old = _declared(checkout)

    for version in (_raised(_raised(old)), "0.0.1", f"{old}.1"):
        with pytest.raises(tool.ReleaseError, match="the release can be"):
            _release(world, version, execute=True, notes=notes)
    with pytest.raises(ValueError, match="release number"):
        _release(world, f"v{old}")
    with pytest.raises(tool.ReleaseError, match="needs the version"):
        _release(world, execute=True, notes=notes)
    with pytest.raises(tool.ReleaseError, match="one line"):
        _release(world, old, summary="two\nlines")
    world.remote_tags[f"v{_raised(old)}"] = _sha("tagged elsewhere")
    with pytest.raises(tool.ReleaseError, match="update the checkout"):
        _release(world, _raised(old), execute=True, notes=notes)
    assert world.changes == []


def test_a_prepared_version_is_released_before_the_next_one(checkout, notes):
    model = World(checkout)
    model.validate(model.head)
    old = _declared(checkout)

    with pytest.raises(tool.ReleaseError, match=f"release {re.escape(old)} first"):
        _release(model, _raised(old), execute=True, notes=notes)
    pending, lines = _release(model)
    assert lines[0].startswith(f"Release {old} ")
    assert pending == STEPS[2:]

    assert _release(model, old, execute=True, notes=notes)[0] == []
    assert model.changes == ["tag", "push tag", "release", "record", "about"]
    assert model.remote_tags[f"v{old}"] == model.head


@pytest.mark.parametrize("content", (None, "", "  \n"))
def test_publishing_needs_notes_before_anything_changes(
    world, checkout, tmp_path_factory, content
):
    before = _snapshot(checkout)
    path = None
    if content is not None:
        path = tmp_path_factory.mktemp("empty") / "NOTES.md"
        path.write_text(content, encoding="utf-8")

    with pytest.raises(tool.ReleaseError, match="--notes-file"):
        _release(world, _raised(_declared(checkout)), execute=True, notes=path)
    assert world.changes == [] and _snapshot(checkout) == before


def test_the_version_moves_only_from_a_commit_whose_workflows_succeeded(
    checkout, notes
):
    model = World(checkout)
    model.complete(_declared(checkout), _sha("previous release"))
    model.outcome["Documentation"] = "failure"
    model.validate(model.head)
    before = _snapshot(checkout)

    with pytest.raises(tool.ReleaseError, match=r"Documentation \(failure\)"):
        _release(model, _raised(_declared(checkout)), execute=True, notes=notes)
    assert model.changes == [] and _snapshot(checkout) == before


def test_other_events_and_superseded_attempts_do_not_decide(checkout, notes):
    model = World(checkout)
    model.complete(_declared(checkout), _sha("previous release"))
    head = model.head
    # A failed first attempt followed by a successful manual run on main.
    model.start_run("CI", "push", "main", head, 0, "failure")
    model.start_run("CI", "workflow_dispatch", "main", head, 0)
    for workflow in PUSHED[1:]:
        model.start_run(workflow, "push", "main", head, 0)
    # Failures that do not validate or invalidate a push to main.
    model.start_run(
        "Dependency Vulnerability Audit", "schedule", "main", head, 0, "failure"
    )
    model.start_run("Copilot Setup Steps", "push", "v9.9.9", head, 0, "failure")
    model.start_run(PUBLICATION, "workflow_dispatch", "main", head, 0, "failure")
    model.start_run("Dependency Graph", "dynamic", "main", head, 0, "failure")

    assert (
        _release(model, _raised(_declared(checkout)), execute=True, notes=notes)[0]
        == []
    )


@pytest.mark.parametrize(
    "workflow, outcome",
    (("CI", "cancelled"), ("CI", "skipped"), ("Verify Internal References", "failure")),
)
def test_a_release_commit_with_an_unsuccessful_workflow_is_not_tagged(
    world, checkout, notes, workflow, outcome
):
    world.outcome[workflow] = outcome

    with pytest.raises(tool.ReleaseError, match=rf"{workflow} \({outcome}\)"):
        _release(world, _raised(_declared(checkout)), execute=True, notes=notes)
    assert "push main" in world.changes
    assert not {"tag", "push tag", "release"} & set(world.changes)


def test_waiting_ends_after_its_budget_and_a_later_run_continues(
    world, checkout, notes
):
    new = _raised(_declared(checkout))
    world.duration["push"] = 5

    with pytest.raises(tool.ReleaseError, match="did not finish within 1 minutes"):
        _release(world, new, execute=True, notes=notes, wait_minutes=1)
    assert world.slept == [30.0, 30.0] and "tag" not in world.changes

    assert _release(world, new, execute=True, notes=notes, wait_minutes=5)[0] == []
    assert world.changes.count("commit") == 1


def test_a_failed_publication_names_the_run_to_repair(world, checkout, notes):
    new = _raised(_declared(checkout))
    world.outcome[PUBLICATION] = "failure"

    with pytest.raises(tool.ReleaseError, match=r"gh run rerun \d+ --failed"):
        _release(world, new, execute=True, notes=notes)
    assert "release" in world.changes
    assert not {"record", "about"} & set(world.changes)

    # The maintainer repairs the cause and reruns the failed jobs.
    run = next(
        item
        for item in world.runs
        if item["event"] == "release" and item["headBranch"] == f"v{new}"
    )
    run.update(outcome="success", settled=False)
    assert _release(world, new, execute=True)[0] == []


@pytest.mark.parametrize(
    "knob, kind, expected",
    (
        ("withheld", "wheel", "the release lacks tnfr-"),
        ("withheld", "sums", "the release lacks SHA256SUMS"),
        ("uncovered", "bundle", "SHA256SUMS does not cover TNFR-"),
        ("altered_assets", "source", "differs from its line in SHA256SUMS"),
        ("unlisted", "wheel", "the package index does not list tnfr-"),
        ("yanked", "source", "as yanked"),
        ("altered_index", "wheel", "on the package index differs from SHA256SUMS"),
    ),
)
def test_a_publication_that_cannot_be_confirmed_is_not_recorded(
    world, checkout, notes, knob, kind, expected
):
    new = _raised(_declared(checkout))
    getattr(world, knob).add(_names(new)[kind])

    with pytest.raises(tool.ReleaseError, match=expected):
        _release(world, new, execute=True, notes=notes)
    assert "release" in world.changes
    assert not {"record", "about"} & set(world.changes)


def test_the_index_and_the_archive_are_awaited(world, checkout, notes):
    world.duration.update(index=2, archive=6)

    pending, lines = _release(
        world, _raised(_declared(checkout)), execute=True, notes=notes
    )

    assert pending == []
    assert "  waiting  the package index, up to 10 minutes" in lines
    assert "  waiting  the archive record, up to 10 minutes" in lines


def test_a_missing_archive_record_points_to_the_integration_log(world, checkout, notes):
    new = _raised(_declared(checkout))
    world.archives = False

    with pytest.raises(tool.ReleaseError, match="zenodo.org/account/settings/github"):
        _release(world, new, execute=True, notes=notes)
    # Ten minutes of polling after the publication wait, then no record written.
    assert len(world.slept) >= 20 and "record" not in world.changes

    world.archives = True
    world.archive(f"v{new}", 0)
    assert _release(world, new, execute=True)[0] == []


def test_an_archive_record_without_the_tag_archive_is_refused(world, checkout, notes):
    world.archive_files = [{"key": f"{REPOSITORY}-v0.0.0.zip", "size": 1}]

    with pytest.raises(tool.ReleaseError, match="holds no archive of v"):
        _release(world, _raised(_declared(checkout)), execute=True, notes=notes)
    assert "record" not in world.changes


def test_a_local_tag_on_another_commit_is_not_pushed(world, checkout, notes):
    new = _raised(_declared(checkout))
    world.local_tags[f"v{new}"] = _sha("stale")

    with pytest.raises(tool.ReleaseError, match=f"git tag -d v{re.escape(new)}"):
        _release(world, new, execute=True, notes=notes)
    assert not {"tag", "push tag", "release"} & set(world.changes)


def test_a_draft_release_is_left_to_the_maintainer(world, checkout, notes):
    new = _raised(_declared(checkout))
    world.releases[f"v{new}"] = {"isDraft": True, "url": "", "body": "", "assets": []}

    with pytest.raises(tool.ReleaseError, match="draft release exists"):
        _release(world, new, execute=True, notes=notes)
    assert "push tag" in world.changes and "release" not in world.changes


def test_a_complete_release_is_reported_from_any_working_tree(world, checkout):
    old = _declared(checkout)
    declared = about.declared(checkout)
    world.box = {
        "description": declared.description,
        "homepageUrl": declared.homepage,
        "topics": list(declared.topics),
    }
    # A published tag fixes the commit: the working tree is not consulted.
    world.branch, world.untracked = "topic", True
    # A later manual build of the publication workflow publishes nothing, so
    # its failure does not undo the run that the release started.
    tag = f"v{old}"
    world.start_run(
        PUBLICATION, "workflow_dispatch", tag, world.remote_tags[tag], 0, "failure"
    )

    for execute in (False, True):
        pending, lines = _release(world, old, execute=execute)
        assert pending == [] and lines[-1] == f"Release {old} is complete."
        assert len([line for line in lines if line.startswith("  done")]) == len(STEPS)
    assert world.changes == [] and world.slept == []


def test_a_box_that_drifted_is_the_only_pending_step_of_a_published_release(
    world, checkout
):
    old = _declared(checkout)

    pending, lines = _release(world, old)
    assert pending == ["About box"]
    assert lines[-1].endswith(f"release.py {old} --execute")

    assert _release(world, old, execute=True)[0] == []
    assert world.changes == ["about"]


def test_the_tool_names_what_the_repository_defines():
    def name(workflow):
        text = (ROOT / ".github/workflows" / workflow).read_text(encoding="utf-8")
        return re.search(r"(?m)^name:\s*(.+?)\s*$", text).group(1).strip("'\"")

    assert tool.CI_WORKFLOW == name("ci.yml") == PUSHED[0]
    assert tool.PUBLICATION_WORKFLOW == name("pypi-zenodo.yml") == PUBLICATION
    assert name(check_release_gate.CI_WORKFLOW) == tool.CI_WORKFLOW
    assert [label for label, _, _ in tool._STEPS] == STEPS
    for gate in tool.GATES:
        assert (ROOT / gate[0]).is_file(), gate
    # The publication workflow selects its files with these patterns.
    workflow = (ROOT / ".github/workflows/pypi-zenodo.yml").read_text(encoding="utf-8")
    wheel, source, sums, bundle, sidecar = tool.expected_assets("1.2.3")
    for pattern, asset in (
        ("tnfr-*.whl", wheel),
        ("tnfr-*.tar.gz", source),
        ("TNFR-*-light-development.zip", bundle),
    ):
        assert pattern in workflow and fnmatch(asset, pattern)
    assert sums == "SHA256SUMS" and '"SHA256SUMS"' in workflow
    assert sidecar == bundle + ".sha256" and '".sha256"' in workflow
    assert set(_names("1.2.3").values()) == {wheel, source, sums, bundle, sidecar}


def test_an_absent_document_is_none_and_other_failures_propagate(monkeypatch):
    def answering(code):
        def urlopen(request, timeout):
            assert request.full_url == "https://example.org/x" and timeout == 60
            raise HTTPError(request.full_url, code, "status", None, None)

        return urlopen

    monkeypatch.setattr(tool, "urlopen", answering(404))
    assert tool._fetch("https://example.org/x") is None
    monkeypatch.setattr(tool, "urlopen", answering(503))
    with pytest.raises(HTTPError):
        tool._fetch("https://example.org/x")


def test_the_command_reports_and_stops_without_a_traceback(
    world, checkout, monkeypatch, capsys
):
    monkeypatch.setattr(tool, "REPO_ROOT", checkout)
    monkeypatch.setattr(tool, "_command", lambda root: world.run)
    monkeypatch.setattr(tool, "_fetch", world.fetch)
    new = _raised(_declared(checkout))

    assert tool.main([]) == 0
    output = capsys.readouterr().out
    assert output.startswith(f"Release {new} (reading only")
    assert output.count("  pending  ") == len(STEPS)

    assert tool.main(["--execute"]) == 1
    assert "needs the version" in capsys.readouterr().err
    assert tool.main([new, "--execute"]) == 1
    assert "--notes-file" in capsys.readouterr().err

    world.untracked = True
    assert tool.main([]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        "Release stopped: the working tree has uncommitted or untracked changes\n"
    )

    world.signed_in = False
    assert tool.main([]) == 1
    error = capsys.readouterr().err
    assert error.startswith("Release stopped: gh auth status\n")
    assert "not logged in" in error
    assert world.changes == []
