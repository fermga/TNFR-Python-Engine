"""The foundation record binds four pillar closures to reviewed evidence."""

import json
import subprocess
import sys
from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import pytest

from scripts import check_documentation as documentation
from scripts import check_research_prerequisites as gate


def _write_json(root, name, value):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, indent=2) + "\n").encode("utf-8")
    path.write_bytes(data)
    return {"path": name, "sha256": sha256(data).hexdigest()}


def _save(root, registry):
    _write_json(root, gate.REGISTRY, registry)


def _program(root, activity="foundations"):
    (root / gate.PROGRAM).write_text(
        "# Research program\n\n<!-- research-activity: " + activity + " -->\n",
        encoding="utf-8",
    )


@pytest.fixture
def workspace(tmp_path):
    (tmp_path / "theory").mkdir()
    _program(tmp_path)
    registry = {
        "schema": "tnfr.research-prerequisites.v1",
        "requirements": {
            identifier: {"status": "open", "evidence": [], "independent_review": None}
            for identifier in gate.REQUIREMENTS
        },
        "physical_mapping_readiness_review": None,
    }
    _save(tmp_path, registry)
    return tmp_path, registry


def _resolve(root, registry, identifier):
    path = root / "theory" / (identifier + ".md")
    data = b"# Synthetic protocol fixture\n\n## Closure\n\nA reviewed fixture claim.\n"
    path.write_bytes(data)
    evidence = [
        {
            "path": path.relative_to(root).as_posix(),
            "anchor": "closure",
            "sha256": sha256(data).hexdigest(),
        }
    ]
    criteria = {
        "closure": "The declared closure criteria have been individually assessed."
    }
    if identifier in ("operator_causality", "state_observation"):
        criteria["primitive_or_derived"] = (
            "The assumed and derived statements are explicitly separated."
        )
    review = {
        "schema": "tnfr.research-prerequisite-review.v1",
        "requirement": identifier,
        "verdict": "approved",
        "independent": True,
        "author": "fixture author",
        "reviewer": "independent fixture reviewer",
        "criteria_assessment": criteria,
        "evidence": deepcopy(evidence),
    }
    receipt = _write_json(root, "reviews/" + identifier + ".json", review)
    registry["requirements"][identifier] = {
        "status": "resolved",
        "evidence": evidence,
        "independent_review": receipt,
    }


def _review(root, entry):
    return json.loads((root / entry["independent_review"]["path"]).read_bytes())


def _replace_review(root, entry, review):
    entry["independent_review"] = _write_json(
        root, entry["independent_review"]["path"], review
    )


def test_open_foundations_and_historical_physics_reading_remain_allowed(workspace):
    root, _ = workspace
    (root / "theory/physics_history.md").write_text(
        "Historical physical hypotheses remain readable.", encoding="utf-8"
    )
    status = gate.validate_prerequisites(root)
    assert status.activity == "foundations"
    assert status.unresolved == gate.REQUIREMENTS


def test_physical_mapping_activity_is_admitted_with_open_pillars(workspace):
    root, _ = workspace
    _program(root, "physical-mapping")
    status = gate.validate_prerequisites(root)
    assert status.activity == "physical-mapping"
    assert status.unresolved == gate.REQUIREMENTS


@pytest.mark.parametrize(
    "mutation",
    ("missing-id", "unknown-id", "unknown-field", "unknown-status", "wrong-schema"),
)
def test_registry_schema_fails_closed(workspace, mutation):
    root, registry = workspace
    if mutation == "missing-id":
        registry["requirements"].pop("state_observation")
    elif mutation == "unknown-id":
        registry["requirements"]["fifth_pillar"] = registry["requirements"][
            "state_observation"
        ]
    elif mutation == "unknown-field":
        registry["requirements"]["operator_causality"]["done"] = True
    elif mutation == "unknown-status":
        registry["requirements"]["organizational_identity"]["status"] = "documented"
    else:
        registry["schema"] = "future-or-unknown"
    _save(root, registry)
    with pytest.raises(gate.PrerequisiteError):
        gate.validate_prerequisites(root)


def test_duplicate_json_keys_are_rejected(workspace):
    root, _ = workspace
    (root / gate.REGISTRY).write_text(
        '{"requirements": {}, "requirements": {}}', encoding="utf-8"
    )
    with pytest.raises(gate.PrerequisiteError, match="invalid strict JSON"):
        gate.validate_prerequisites(root)


@pytest.mark.parametrize(
    "marker",
    (
        "",
        "<!-- research-activity: physical -->",
        "<!-- research-activity: foundations -->\n<!-- research-activity: physical-mapping -->",
        "```markdown\n<!-- research-activity: foundations -->\n```",
    ),
)
def test_missing_ambiguous_or_example_only_activity_fails_closed(workspace, marker):
    root, _ = workspace
    (root / gate.PROGRAM).write_text("# Program\n" + marker + "\n", encoding="utf-8")
    with pytest.raises(gate.PrerequisiteError):
        gate.validate_prerequisites(root)


def test_navigation_tail_and_fenced_example_do_not_override_authored_activity(
    workspace,
):
    root, _ = workspace
    path = root / gate.PROGRAM
    path.write_text(
        path.read_text(encoding="utf-8")
        + "\n```markdown\n<!-- research-activity: physical-mapping -->\n```\n<!-- BEGIN RESEARCH CHAPTER ROUTES -->\n<!-- research-activity: physical-mapping -->\n",
        encoding="utf-8",
    )
    assert gate.validate_prerequisites(root).activity == "foundations"


def test_documentation_completion_and_status_flip_cannot_resolve_a_pillar(workspace):
    root, registry = workspace
    registry["requirements"]["operator_causality"]["status"] = "resolved"
    _save(root, registry)
    with pytest.raises(gate.PrerequisiteError, match="resolved without evidence"):
        gate.validate_prerequisites(root)


@pytest.mark.parametrize(
    "path",
    (
        "../outside.md",
        "/absolute.md",
        "C:/outside.md",
        "https://example.test/proof.md",
        "theory/../proof.md",
        "theory\\proof.md",
    ),
)
def test_evidence_paths_cannot_escape_or_fetch_remote_sources(workspace, path):
    root, registry = workspace
    _resolve(root, registry, "operator_causality")
    registry["requirements"]["operator_causality"]["evidence"][0]["path"] = path
    _save(root, registry)
    with pytest.raises(gate.PrerequisiteError, match="unsafe repository-relative path"):
        gate.validate_prerequisites(root)


def test_linked_evidence_path_is_rejected_before_reading(workspace, monkeypatch):
    root, registry = workspace
    _resolve(root, registry, "operator_causality")
    _save(root, registry)
    actual = Path.is_symlink
    monkeypatch.setattr(
        Path,
        "is_symlink",
        lambda path: path.name == "operator_causality.md" or actual(path),
    )
    with pytest.raises(gate.PrerequisiteError, match="linked evidence paths"):
        gate.validate_prerequisites(root)


@pytest.mark.parametrize(
    "failure",
    (
        "missing-file",
        "missing-anchor",
        "stale-proof",
        "updated-proof-unreviewed",
        "stale-review",
    ),
)
def test_missing_or_changed_evidence_invalidates_its_old_approval(workspace, failure):
    root, registry = workspace
    _resolve(root, registry, "operator_causality")
    entry = registry["requirements"]["operator_causality"]
    evidence = entry["evidence"][0]
    path = root / evidence["path"]
    if failure == "missing-file":
        path.unlink()
    elif failure == "missing-anchor":
        evidence["anchor"] = "absent"
    elif failure in ("stale-proof", "updated-proof-unreviewed"):
        path.write_bytes(path.read_bytes() + b"Changed premises.\n")
        if failure == "updated-proof-unreviewed":
            evidence["sha256"] = sha256(path.read_bytes()).hexdigest()
    else:
        review_path = root / entry["independent_review"]["path"]
        review_path.write_bytes(review_path.read_bytes() + b"\n")
    _save(root, registry)
    with pytest.raises(gate.PrerequisiteError):
        gate.validate_prerequisites(root)


@pytest.mark.parametrize(
    "field,value",
    (
        ("independent", False),
        ("independent", "true"),
        ("verdict", "pending"),
        ("reviewer", "fixture author"),
        ("requirement", "state_observation"),
        (
            "criteria_assessment",
            {"closure": "Explained, but primitive/derived was omitted."},
        ),
    ),
)
def test_approval_requires_scoped_independent_and_explicit_criteria(
    workspace, field, value
):
    root, registry = workspace
    _resolve(root, registry, "operator_causality")
    entry = registry["requirements"]["operator_causality"]
    review = _review(root, entry)
    review[field] = value
    _replace_review(root, entry, review)
    _save(root, registry)
    with pytest.raises(gate.PrerequisiteError):
        gate.validate_prerequisites(root)


def test_one_reviewed_closure_leaves_the_other_pillars_open(workspace):
    root, registry = workspace
    _resolve(root, registry, "operator_causality")
    _save(root, registry)
    assert gate.validate_prerequisites(root).unresolved == gate.REQUIREMENTS[1:]


def test_unused_readiness_field_must_stay_null(workspace):
    root, registry = workspace
    for identifier in gate.REQUIREMENTS:
        _resolve(root, registry, identifier)
    registry["physical_mapping_readiness_review"] = _write_json(
        root, "reviews/readiness.json", {"verdict": "approved"}
    )
    _save(root, registry)
    with pytest.raises(gate.PrerequisiteError, match="must stay null"):
        gate.validate_prerequisites(root)


@pytest.mark.parametrize("activity", ("foundations", "physical-mapping"))
def test_four_closed_pillars_pass_either_activity_and_the_check_is_read_only(
    workspace, activity
):
    root, registry = workspace
    _program(root, activity)
    for identifier in gate.REQUIREMENTS:
        _resolve(root, registry, identifier)
    _save(root, registry)
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    status = gate.validate_prerequisites(root)
    assert status.activity == activity and status.unresolved == ()
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == before


def test_a_changed_program_keeps_the_pillar_closures(workspace):
    root, registry = workspace
    for identifier in gate.REQUIREMENTS:
        _resolve(root, registry, identifier)
    _save(root, registry)
    path = root / gate.PROGRAM
    path.write_bytes(path.read_bytes() + b"\nA different active question.\n")
    assert gate.validate_prerequisites(root).unresolved == ()


def test_documentation_gate_checks_the_record_before_generation_or_examples(
    workspace, monkeypatch
):
    root, registry = workspace
    registry["requirements"]["operator_causality"]["status"] = "resolved"
    _save(root, registry)
    monkeypatch.setattr(documentation, "REPO_ROOT", root)
    monkeypatch.setattr(sys, "argv", ["check_documentation.py", "--write-generated"])
    reached = []
    monkeypatch.setattr(
        documentation, "update_glossary_index", lambda: reached.append("generation")
    )
    monkeypatch.setattr(
        documentation, "check_documented_examples", lambda: reached.append("examples")
    )
    with pytest.raises(gate.PrerequisiteError, match="resolved without evidence"):
        documentation.main()
    assert reached == []


def test_cli_is_fail_closed_even_under_optimization(workspace):
    root, registry = workspace
    command = [sys.executable, "-O", str(Path(gate.__file__)), "--root", str(root)]
    ordinary = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert ordinary.returncode == 0 and "0/4 resolved" in ordinary.stdout
    assert "physical mapping" not in ordinary.stdout
    removed = subprocess.run(
        command + ["--require-physical-mapping"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert removed.returncode == 2 and "unrecognized arguments" in removed.stderr
    registry["requirements"]["operator_causality"]["status"] = "resolved"
    _save(root, registry)
    broken = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert broken.returncode == 1 and "resolved without evidence" in broken.stderr
