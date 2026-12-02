"""Metadata-only source-entry decision closure; no audit or control replay."""
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import subprocess
from tnfr.utils.io import json_loads
from tnfr.research.artifact_io import file_receipt, verify_archive_members, write_json_once

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
CHAPTER = "theory/nodal/NATIVE_ACQUIRED_RESPONSE.md"
PROGRAM = "theory/RESEARCH_PROGRAM.md"
CHANGED = {CHAPTER, PROGRAM}
DRAFTS = ("chapter-draft.md", "program-introduction.md", "program-decision.md")


def read(name):
    return json_loads((OUT / name).read_bytes())


def receipt(path):
    return file_receipt(path, label=path.relative_to(ROOT).as_posix())


def verify(item):
    actual = file_receipt(ROOT / item["path"], label=item["path"])
    assert actual["sha256"] == item["sha256"], item["path"]
    if "bytes" in item:
        assert actual["bytes"] == item["bytes"], item["path"]


def draft(name):
    return (OUT / name).read_text(encoding="utf-8").replace("\n", "\r\n").encode()


def approved(name, required):
    review = read(name)
    assert review["verdict"] == "PASS" and review["independent"] is True and review["author"] != review["reviewer"]
    rows = review["reviewed_files"]
    paths = {item["path"] for item in rows}
    assert len(paths) == len(rows)
    assert {(OUT / source).relative_to(ROOT).as_posix() for source in required} <= paths
    for item in rows:
        verify(item)
    for item in review.get("source_dependencies", []):
        if item["path"] in CHANGED:
            with ZipFile(OUT / "before-edit.zip") as archive:
                data = archive.read(item["path"])
            assert sha256(data).hexdigest() == item["sha256"] and len(data) == item["bytes"]
        else:
            verify(item)
    return review


def main():
    baseline = read("baseline.json")
    original = baseline["source_sha256"]
    for key in ("prior_final_state", "prior_source_manifest"):
        verify(baseline[key])
    prior = json_loads((ROOT / baseline["prior_final_state"]["path"]).read_bytes())
    manifest = json_loads((ROOT / baseline["prior_source_manifest"]["path"]).read_bytes())
    assert prior["passed"] is True and original == prior["source_sha256"] == manifest["source_sha256"]
    assert len(prior["records"]) == 40
    for item in prior["records"]:
        verify(item)
    git = lambda *args: subprocess.check_output(["git", *args], cwd=ROOT, text=True)
    assert git("rev-parse", "HEAD").strip() == baseline["head"]
    dirty = git("status", "--porcelain=v1", "--untracked-files=all")
    assert dirty == baseline["dirty_paths_before"] and len(dirty.splitlines()) == 297
    names = {name for name in git("ls-files", "-z", "--cached", "--others", "--exclude-standard").split("\0") if name and (ROOT / name).is_file()}
    assert names == set(original) and len(names) == 4627
    current = {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in sorted(names)}
    assert {name for name in names if current[name] != original[name]} == CHANGED
    verify_archive_members(OUT / "before-edit.zip", {name: original[name] for name in CHANGED})
    with ZipFile(OUT / "before-edit.zip") as archive:
        old = {name: archive.read(name) for name in CHANGED}
    applied = read("applied-decision.json")
    assert applied["chapter"] == receipt(ROOT / CHAPTER) and applied["program"] == receipt(ROOT / PROGRAM)
    assert applied["drafts"] == [receipt(OUT / name) for name in DRAFTS]
    assert applied["proof_review"] == receipt(OUT / "proof-review.json")
    assert applied["decision_review"] == receipt(OUT / "decision-review.json")
    chapter = (ROOT / CHAPTER).read_bytes()
    assert chapter == draft(DRAFTS[0]) and chapter.startswith(old[CHAPTER])
    assert chapter[len(old[CHAPTER]):].count(b'<a id="native-source-entry-admission"></a>') == 1
    expected = old[PROGRAM]
    for start, end, name in ((b"## Continuation point:", b'<a id="foundational-pillars"></a>', DRAFTS[1]), (b"The [native foundation account]", b'<a id="foundation-refactoring-plan">', DRAFTS[2])):
        assert expected.count(start) == 1
        left, right = expected.index(start), expected.index(end, expected.index(start))
        expected = expected[:left] + draft(name) + b"\r\n" + expected[right:]
    assert (ROOT / PROGRAM).read_bytes() == expected
    freeze, execution, started = read("evaluation-freeze.json"), read("evaluation-execution.json"), read("execution-started.json")
    assert freeze["evaluation_authorized"] is True and freeze["evaluation_limit"] == 1
    assert freeze["timeout_seconds"] == execution["timeout_seconds"] == started["timeout_seconds"] == 60
    assert freeze["retries"] == execution["retries"] == started["retries"] == 0 and started["attempt"] == 1
    assert execution["passed"] is True and execution["exit_code"] == 0 and execution["timed_out"] is False
    assert started["source_freeze"] == receipt(OUT / "evaluation-freeze.json")
    assert execution["result"] == receipt(OUT / "endpoint-audit.json")
    for item in (freeze["archive"], execution["log"], execution["result"]):
        verify(item)
    sources = freeze["sources"]
    assert len(sources) == 24
    verify_archive_members(ROOT / freeze["archive"]["path"], {item["path"]: item["sha256"] for item in sources})
    with ZipFile(ROOT / freeze["archive"]["path"]) as archive:
        for item in sources:
            data = archive.read(item["path"])
            assert len(data) == item["bytes"] and sha256(data).hexdigest() == item["sha256"]
            if item["path"] in CHANGED:
                assert data == old[item["path"]]
            else:
                verify(item)
    protocol_review = approved("protocol-review.json", ("protocol.md", "audit_endpoints.py", "run_evaluation.py"))
    assert len(protocol_review["reviewed_files"]) == 3
    approved("proof-review.json", ("chapter-draft.md", "protocol.md", "audit_endpoints.py", "run_evaluation.py", "endpoint-audit.json", "evaluation-execution.json"))
    decision_review = approved("decision-review.json", DRAFTS[1:])
    assert len(decision_review["reviewed_files"]) == 2
    result = read("endpoint-audit.json")
    assert result["passed"] is True and result["trajectory_evaluations"] == result["historical_producer_replays"] == 0
    assert set(result["results"]) == {"DA", "W_dynamic"}
    exclusions = {key: row["whole_checkpoint_excluded_from_AR15"] for key, row in result["results"].items()}
    assert all(value is True for value in exclusions.values())
    for item in result["sources"]:
        verify(item)
    registry_path = ROOT / "theory/research_prerequisites.json"
    registry = json_loads(registry_path.read_bytes())
    assert registry["physical_mapping_readiness_review"] is None and len(registry["requirements"]) == 4
    for entry in registry["requirements"].values():
        assert entry["status"] == "resolved"
        for item in [entry["independent_review"], *entry["evidence"]]:
            verify(item)
    guards, docs, rendered = read("prerequisite-validation.json"), read("documentation-validation.json"), read("rendered-links.json")
    assert guards["passed"] is True and [row["exit_code"] for row in guards["checks"]] == [0, 1]
    assert guards["registry"] == receipt(registry_path) and guards["physical_mapping_readiness_review"] is None and guards["physical_mapping_authorized"] is False
    assert "missing final readiness review" in (ROOT / guards["checks"][1]["log"]["path"]).read_text(encoding="utf-8")
    assert docs["passed"] is True and len(docs["checks"]) == 5 and all(row["exit_code"] == 0 for row in docs["checks"])
    assert {item["path"] for item in docs["validated_sources"]} == CHANGED and len(docs["validated_sources"]) == 2
    for item in docs["validated_sources"]:
        verify(item)
    for record in (guards, docs):
        for row in record["checks"]:
            verify(row["log"])
    assert rendered["failures"] == []
    assert all(len((ROOT / name).read_bytes().splitlines()) <= 4000 for name in CHANGED)
    assert (ROOT / PROGRAM).stat().st_size <= 96 * 1024
    summary = {"head": baseline["head"], "source_sha256": current, "baseline_files": 4627, "unchanged_files": 4625, "changed_paths": sorted(CHANGED), "added_paths": [], "removed_paths": []}
    write_json_once(OUT / "source-manifest.json", summary)
    with ZipFile(OUT / "final-maintained-source.zip", "x", ZIP_DEFLATED) as archive:
        for name in sorted(CHANGED):
            archive.write(ROOT / name, arcname=name)
    verify_archive_members(OUT / "final-maintained-source.zip", {name: current[name] for name in CHANGED})
    records = ("baseline.json", "before-edit.zip", "prepare.py", "method-inventory.md", "protocol.md", "audit_endpoints.py", "run_evaluation.py", "freeze_evaluation.py", "protocol-review.json", "evaluation-freeze.json", "evaluation-source.zip", "execution-started.json", "evaluation-execution.json", "endpoint-audit.json", *DRAFTS, "proof-review.json", "decision-review.json", "applied-decision.json", "prerequisite-validation.json", "documentation-validation.json", "rendered-links.json", "check_rendered.py", "finalize.py", "source-manifest.json", "final-maintained-source.zip")
    write_json_once(OUT / "final-state.json", {
        "passed": True, "date_utc": datetime.now(timezone.utc).isoformat(), **summary,
        "prior_final_state": baseline["prior_final_state"], "prior_source_manifest": baseline["prior_source_manifest"], "prior_records_preserved": 40,
        "dirty_path_count": 297, "native_foundation_registry_four_approvals_catalog_and_navigation_unchanged": True,
        "original_acquired_response_prefix_preserved_bytes": len(old[CHAPTER]), "program_two_regions_match_reviewed_drafts": True,
        "recorded_endpoint_audits": 1, "evaluation_retries": 0, "AR15_checkpoint_exclusions": exclusions,
        "tail_or_source_entry_certificate_established_by_endpoint_audit": False,
        "new_trajectories": 0, "historical_producer_replays": 0,
        "physical_mapping_readiness_review": None, "physical_mapping_authorized": False,
        "records": [receipt(OUT / name) for name in (*records, "source-entry-section.md", "apply_decision.py", "validate.py")],
        "metadata_boundary": "A passing endpoint audit reports retained checkpoint exclusions, not successful source-entry feasibility or impossibility of later dynamical entry. The substantive method decision belongs to proof-review.json and decision-review.json. This closure only verifies bytes and associations, without any scientific or documentation replay.",
    })
    print({"passed": True, "maintained_files": 4627, "unchanged_files": 4625, "changed_files": 2, "checkpoint_exclusions": exclusions})


if __name__ == "__main__":
    main()
