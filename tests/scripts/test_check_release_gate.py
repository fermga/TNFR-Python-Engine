"""The publication gate admits only the tagged, CI-green release commit.

A stand-in answers for the ``gh`` client with declared workflow runs: no
network request is made and nothing is published.
"""

import json

import pytest

from scripts import check_release_gate as gate

COMMIT = "a" * 40
OTHER = "b" * 40


def _checkout(tmp_path, version="1.2.3"):
    (tmp_path / "pyproject.toml").write_text(
        f'[project]\nname = "tnfr"\nversion = "{version}"\n', encoding="utf-8"
    )
    return tmp_path


def _runs(*runs):
    calls = []

    def answer(arguments):
        calls.append(list(arguments))
        return json.dumps({"workflow_runs": list(runs)})

    answer.calls = calls
    return answer


def _run(conclusion="success", *, status="completed", created="2031-01-01T10:00:00Z"):
    return {
        "head_sha": COMMIT,
        "status": status,
        "conclusion": conclusion,
        "created_at": created,
        "html_url": f"https://example.invalid/run/{created}",
    }


def _release(tag="v1.2.3"):
    return {
        "GITHUB_EVENT_NAME": "release",
        "RELEASE_TAG": tag,
        "GITHUB_SHA": COMMIT,
        "GH_REPO": "owner/name",
    }


def _manual(publish, ref_type="tag", ref_name="v1.2.3"):
    return {
        "GITHUB_EVENT_NAME": "workflow_dispatch",
        "FORCE_PUBLISH": publish,
        "GITHUB_REF_TYPE": ref_type,
        "GITHUB_REF_NAME": ref_name,
        "GITHUB_SHA": COMMIT,
        "GH_REPO": "owner/name",
    }


def test_a_tagged_release_with_green_ci_is_admitted(tmp_path):
    answer = _runs(_run())
    line = gate.check(_release(), _checkout(tmp_path), run=answer)
    assert "Publication admitted (release) for v1.2.3" in line
    assert answer.calls == [
        [
            "api",
            f"repos/owner/name/actions/workflows/ci.yml/runs?head_sha={COMMIT}"
            "&per_page=100",
        ]
    ]


@pytest.mark.parametrize(
    "tag", ("v1.2.4", "1.2.3", "v.1.2.3", "V1.2.3", "v1.2.3.0", "v1.2.3 ", "")
)
def test_a_release_whose_tag_is_not_the_declared_version_is_refused(tmp_path, tag):
    answer = _runs(_run())
    with pytest.raises(ValueError, match="does not match package version"):
        gate.check(_release(tag), _checkout(tmp_path), run=answer)
    assert answer.calls == []


@pytest.mark.parametrize(
    "runs,reason",
    (
        ((), "no CI run exists"),
        ((_run("failure"),), "completed/failure"),
        ((_run("cancelled"),), "completed/cancelled"),
        ((_run("skipped"),), "completed/skipped"),
        ((_run(None, status="in_progress"),), "in_progress/None"),
        (
            # A later failed run overrides an earlier success of the commit.
            (
                _run(created="2031-01-01T10:00:00Z"),
                _run("failure", created="2031-01-01T11:00:00Z"),
            ),
            "completed/failure",
        ),
        (({**_run(), "head_sha": OTHER},), "no CI run exists"),
    ),
    ids=(
        "absent",
        "failed",
        "cancelled",
        "skipped",
        "running",
        "later-failure",
        "other-commit",
    ),
)
def test_publication_needs_the_latest_run_of_this_commit_to_succeed(
    tmp_path, runs, reason
):
    with pytest.raises(ValueError, match=reason):
        gate.check(_release(), _checkout(tmp_path), run=_runs(*runs))


def test_a_later_success_after_a_failed_attempt_is_admitted(tmp_path):
    runs = (
        _run("failure", created="2031-01-01T10:00:00Z"),
        _run(created="2031-01-01T12:00:00Z"),
    )
    line = gate.check(_release(), _checkout(tmp_path), run=_runs(*runs))
    assert line.endswith("2031-01-01T12:00:00Z")


def test_a_manual_run_publishes_only_from_the_version_tag(tmp_path):
    root = _checkout(tmp_path)
    build_only = _runs()
    for publish in ("false", "", "no"):
        line = gate.check(_manual(publish, "branch", "main"), root, run=build_only)
        assert line == "Build-only run for version 1.2.3: nothing is published."
    assert build_only.calls == []

    for ref_type, ref_name in (
        ("branch", "main"),
        ("branch", "v1.2.3"),
        ("tag", "v1.2.4"),
        ("tag", "1.2.3"),
    ):
        refused = _runs(_run())
        with pytest.raises(ValueError, match="must run on the tag v1.2.3"):
            gate.check(_manual("true", ref_type, ref_name), root, run=refused)
        assert refused.calls == []

    assert "Publication admitted (manual)" in gate.check(
        _manual("TRUE"), root, run=_runs(_run())
    )
    with pytest.raises(ValueError, match="no CI run exists"):
        gate.check(_manual("true"), root, run=_runs())


@pytest.mark.parametrize(
    "repository,commit",
    (
        ("owner", COMMIT),
        ("owner/name/x", COMMIT),
        ("", COMMIT),
        ("owner/name", COMMIT[:12]),
        ("owner/name", COMMIT.upper()),
        ("owner/name", ""),
    ),
)
def test_incomplete_identities_are_rejected_before_any_request(repository, commit):
    answer = _runs(_run())
    with pytest.raises(ValueError):
        gate.require_successful_ci(repository, commit, run=answer)
    assert answer.calls == []


def test_command_line_reports_refusal_with_a_failing_status(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(gate, "REPO_ROOT", _checkout(tmp_path))
    for name, value in _release("v9.9.9").items():
        monkeypatch.setenv(name, value)
    assert gate.main() == 1
    assert "Publication refused" in capsys.readouterr().err

    monkeypatch.setenv("RELEASE_TAG", "v1.2.3")
    monkeypatch.setattr(gate, "_gh", _runs(_run()))
    assert gate.main() == 0
    assert "Publication admitted (release)" in capsys.readouterr().out


def test_the_gate_reads_the_version_the_package_declares():
    # The independent reader is the standard TOML parser of Python 3.11+.
    tomllib = pytest.importorskip("tomllib")

    declared = tomllib.loads((gate.REPO_ROOT / "pyproject.toml").read_text("utf-8"))
    assert gate.declared_version(gate.REPO_ROOT) == declared["project"]["version"]
