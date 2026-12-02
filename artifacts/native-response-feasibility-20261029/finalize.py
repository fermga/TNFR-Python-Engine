"""Close three reviewed owner edits by metadata only; never rerun science/checks."""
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
ONTOLOGY = "theory/EMERGENT_ONTOLOGY.md"
CHANGED = {CHAPTER, PROGRAM, ONTOLOGY}
DRAFTS = ("chapter-draft.md", "program-introduction.md", "program-decision.md", "ontology-insertion.md")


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
            assert sha256(data).hexdigest() == item["sha256"]
            assert len(data) == item["bytes"]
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
    assert len(prior["records"]) == 28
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
    for key, owner in (("chapter", CHAPTER), ("program", PROGRAM), ("ontology", ONTOLOGY)):
        assert applied[key] == receipt(ROOT / owner)
    assert applied["drafts"] == [receipt(OUT / name) for name in DRAFTS]
    assert applied["proof_review"] == receipt(OUT / "proof-review.json")
    assert applied["decision_review"] == receipt(OUT / "decision-review.json")
    assert (ROOT / CHAPTER).read_bytes() == draft(DRAFTS[0])
    expected = old[PROGRAM]
    for start, end, name in ((b"## Continuation point:", b'<a id="foundational-pillars"></a>', DRAFTS[1]), (b"The [native foundation account]", b'<a id="foundation-refactoring-plan">', DRAFTS[2])):
        assert expected.count(start) == 1
        left, right = expected.index(start), expected.index(end, expected.index(start))
        expected = expected[:left] + draft(name) + b"\r\n" + expected[right:]
    assert (ROOT / PROGRAM).read_bytes() == expected
    marker = b"The unifying target includes electromagnetic"
    assert old[ONTOLOGY].count(marker) == 1
    offset = old[ONTOLOGY].index(marker)
    assert (ROOT / ONTOLOGY).read_bytes() == old[ONTOLOGY][:offset] + draft(DRAFTS[3]) + b"\r\n" + old[ONTOLOGY][offset:]
    freeze, execution, started = read("evaluation-freeze.json"), read("evaluation-execution.json"), read("execution-started.json")
    assert freeze["evaluation_authorized"] is True and freeze["evaluation_limit"] == 1
    assert freeze["timeout_seconds"] == execution["timeout_seconds"] == started["timeout_seconds"] == 60
    assert freeze["retries"] == execution["retries"] == started["retries"] == 0 and started["attempt"] == 1
    assert execution["passed"] is True and execution["exit_code"] == 0 and execution["timed_out"] is False
    assert started["source_freeze"] == receipt(OUT / "evaluation-freeze.json")
    for item in (freeze["archive"], execution["log"], execution["result"]):
        verify(item)
    sources = freeze["sources"]
    assert len(sources) == 13
    verify_archive_members(ROOT / freeze["archive"]["path"], {item["path"]: item["sha256"] for item in sources})
    with ZipFile(ROOT / freeze["archive"]["path"]) as archive:
        for item in sources:
            data = archive.read(item["path"])
            assert len(data) == item["bytes"] and sha256(data).hexdigest() == item["sha256"]
            if item["path"] in (PROGRAM, CHAPTER):
                assert data == old[item["path"]]
            else:
                verify(item)
    protocol_review = approved("protocol-review.json", ("protocol.md", "evaluate_bounds.py", "run_evaluation.py"))
    assert len(protocol_review["reviewed_files"]) == 3
    approved("proof-review.json", ("chapter-draft.md", "protocol.md", "evaluate_bounds.py", "run_evaluation.py", "exact-bounds.json", "evaluation-execution.json", "hand-analysis.md"))
    approved("decision-review.json", DRAFTS[1:])
    result = read("exact-bounds.json")
    assert result["passed"] is True and all(value is True for value in result["checks"].values())
    assert result["named_values"] == len(result["values"]) == 31 and result["maximum_record_integer_bits"] == 127
    assert result["peak_traced_python_bytes"] <= 32 * 1024**2
    registry_path = ROOT / "theory/research_prerequisites.json"
    registry = json_loads(registry_path.read_bytes())
    assert registry["physical_mapping_readiness_review"] is None and len(registry["requirements"]) == 4
    for entry in registry["requirements"].values():
        assert entry["status"] == "resolved"
        for item in [entry["independent_review"], *entry["evidence"]]:
            verify(item)
    historical = read("historical-provenance.json")
    for key in ("manuscript", "immutable_copy", "prior_source_review", "inspection_archive", "selected_pages", "notes"):
        verify(historical[key])
    source_review = read("source-review.json")
    for key in ("manuscript", "immutable_copy", "inspection_archive", "provenance", "reviewed_text", "historical_review", "detailed_notes", "suggested_ontology_wording"):
        verify(source_review[key])
    for page in (219, 221):
        assert (OUT / ("manuscript-page-" + str(page) + ".png")).is_file()
    guards, docs, rendered = read("prerequisite-validation.json"), read("documentation-validation.json"), read("rendered-links.json")
    assert guards["passed"] is True and [row["exit_code"] for row in guards["checks"]] == [0, 1]
    assert guards["registry"] == receipt(registry_path) and guards["physical_mapping_readiness_review"] is None and guards["physical_mapping_authorized"] is False
    assert "missing final readiness review" in (ROOT / guards["checks"][1]["log"]["path"]).read_text(encoding="utf-8")
    assert docs["passed"] is True and len(docs["checks"]) == 5 and all(row["exit_code"] == 0 for row in docs["checks"])
    assert {item["path"] for item in docs["validated_sources"]} == CHANGED and len(docs["validated_sources"]) == 3
    for item in docs["validated_sources"]:
        verify(item)
    for record in (guards, docs):
        for row in record["checks"]:
            verify(row["log"])
    assert rendered["failures"] == []
    assert all(len((ROOT / name).read_bytes().splitlines()) <= 4000 for name in CHANGED)
    assert (ROOT / PROGRAM).stat().st_size <= 96 * 1024
    summary = {"head": baseline["head"], "source_sha256": current, "baseline_files": 4627, "unchanged_files": 4624, "changed_paths": sorted(CHANGED), "added_paths": [], "removed_paths": []}
    write_json_once(OUT / "source-manifest.json", summary)
    with ZipFile(OUT / "final-maintained-source.zip", "x", ZIP_DEFLATED) as archive:
        for name in sorted(CHANGED):
            archive.write(ROOT / name, arcname=name)
    verify_archive_members(OUT / "final-maintained-source.zip", {name: current[name] for name in CHANGED})
    records = ("baseline.json", "before-edit.zip", "prepare.py", "protocol.md", "evaluate_bounds.py", "run_evaluation.py", "freeze_evaluation.py", "protocol-review.json", "evaluation-freeze.json", "evaluation-source.zip", "execution-started.json", "evaluation-execution.json", "exact-bounds.json", "quantitative-section.md", *DRAFTS, "proof-review.json", "decision-review.json", "applied-decision.json", "historical-provenance.json", "historical-review.md", "historical-selected-pages.txt", "historical-source-notes.md", "source-review.json", "ontology-historical-suggestion.md", "manuscript-page-219.png", "manuscript-page-221.png", "prerequisite-validation.json", "documentation-validation.json", "rendered-links.json", "check_rendered.py", "finalize.py", "source-manifest.json", "final-maintained-source.zip")
    write_json_once(OUT / "final-state.json", {
        "passed": True, "date_utc": datetime.now(timezone.utc).isoformat(), **summary,
        "prior_final_state": baseline["prior_final_state"], "prior_source_manifest": baseline["prior_source_manifest"], "prior_records_preserved": 28,
        "dirty_path_count": 297, "native_foundation_registry_four_approvals_catalog_and_navigation_unchanged": True,
        "maintained_edits_match_reviewed_drafts": True,
        "recorded_scientific_evaluations": 1, "evaluation_retries": 0, "recorded_scalar_values": 31, "recorded_maximum_integer_bits": 127,
        "new_trajectories": 0, "historical_producer_replays": 0,
        "physical_mapping_readiness_review": None, "physical_mapping_authorized": False,
        "root_reported_visual_inspection_pages": [219, 221],
        "records": [receipt(OUT / name) for name in (*records, "hand-analysis.md", "assemble_drafts.py", "apply_decision.py", "validate.py")],
        "metadata_boundary": "This closure verifies byte and receipt consistency without rerunning the scalar audit, guards or documentation checks. The mathematical certificate and its local scope rely on the substantive proof/decision reviews. Historical reading and root-reported visual inspection provide source context, not a physical readiness decision.",
    })
    print({"passed": True, "maintained_files": 4627, "unchanged_files": 4624, "changed_files": 3})


if __name__ == "__main__":
    main()
