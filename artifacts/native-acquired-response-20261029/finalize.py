"""Metadata-only closure; never reruns science, generation, guards or checks."""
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
CATALOG = "theory/research_catalog.json"
CHANGED = {PROGRAM, CATALOG, "theory/README.md", "mkdocs.yml"}
FINAL = CHANGED | {CHAPTER}


def read(name):
    return json_loads((OUT / name).read_bytes())


def receipt(path):
    return file_receipt(path, label=path.relative_to(ROOT).as_posix())


def verify(item):
    actual = receipt(ROOT / item["path"])
    assert actual["sha256"] == item["sha256"], item["path"]
    if "bytes" in item:
        assert actual["bytes"] == item["bytes"], item["path"]


def digest_record(data, item):
    assert sha256(data).hexdigest() == item["sha256"] and len(data) == item["bytes"]


def draft(name):
    return (OUT / name).read_text(encoding="utf-8").replace("\n", "\r\n").encode()


def outside(data, start, end):
    assert data.count(start) == data.count(end) == 1
    left = data.index(start) + len(start)
    right = data.index(end, left)
    return data[:left], data[right:]


def main():
    baseline = read("baseline.json")
    original = baseline["source_sha256"]
    for key in ("prior_final_state", "prior_source_manifest"):
        verify(baseline[key])
    prior = json_loads((ROOT / baseline["prior_final_state"]["path"]).read_bytes())
    manifest = json_loads((ROOT / baseline["prior_source_manifest"]["path"]).read_bytes())
    assert prior["passed"] and original == prior["source_sha256"] == manifest["source_sha256"]
    assert len(prior["records"]) == 15
    for item in prior["records"]:
        verify(item)
    git = lambda *args: subprocess.check_output(["git", *args], cwd=ROOT, text=True)
    assert git("rev-parse", "HEAD").strip() == baseline["head"]
    names = {name for name in git("ls-files", "-z", "--cached", "--others", "--exclude-standard").split("\0") if name and (ROOT / name).is_file()}
    assert len(original) == 4626 and names == set(original) | {CHAPTER} and len(names) == 4627
    current = {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in sorted(names)}
    assert {name for name in original if current[name] != original[name]} == CHANGED
    dirty = git("status", "--porcelain=v1", "--untracked-files=all").splitlines()
    assert len(dirty) == 297 and set(dirty) == set(baseline["dirty_paths_before"].splitlines()) | {"?? " + CHAPTER}
    verify_archive_members(OUT / "before-edit.zip", {name: original[name] for name in CHANGED})
    with ZipFile(OUT / "before-edit.zip") as archive:
        old = {name: archive.read(name) for name in CHANGED}
    applied, before, generation = read("applied-decision.json"), read("application-before-generation.json"), read("generated-navigation.json")
    for key in ("chapter", "program", "catalog", "proof_review", "decision_review", "before_generation", "generation"):
        verify(applied[key])
    for item in applied["generated_owners"]:
        verify(item)
    drafts = [receipt(OUT / name) for name in ("chapter-draft.md", "program-introduction.md", "program-decision.md")]
    assert applied["drafts"] == before["drafts"] == drafts
    assert (ROOT / CHAPTER).read_bytes() == draft("chapter-draft.md")
    expected_program = old[PROGRAM]
    for start, end, name in ((b"## Continuation point:", b'<a id="foundational-pillars"></a>', "program-introduction.md"), (b"The [native foundation account]", b'<a id="foundation-refactoring-plan">', "program-decision.md")):
        assert expected_program.count(start) == 1
        left = expected_program.index(start)
        right = expected_program.index(end, left)
        expected_program = expected_program[:left] + draft(name) + b"\r\n" + expected_program[right:]
    digest_record(expected_program, before["program"])
    for key in ("chapter", "catalog", "proof_review", "decision_review"):
        assert before[key] == applied[key]
    for name, start, end, previous in (
        (PROGRAM, b"<!-- BEGIN RESEARCH CHAPTER ROUTES -->", b"<!-- END RESEARCH CHAPTER ROUTES -->", expected_program),
        ("theory/README.md", b"<!-- BEGIN THEORY CATALOG -->", b"<!-- END THEORY CATALOG -->", old["theory/README.md"]),
        ("mkdocs.yml", b"# BEGIN GENERATED THEORY NAVIGATION", b"# END GENERATED THEORY NAVIGATION", old["mkdocs.yml"]),
    ):
        assert outside((ROOT / name).read_bytes(), start, end) == outside(previous, start, end), name
    expected_catalog = json_loads(old[CATALOG])
    position = next(i for i, row in enumerate(expected_catalog["chapters"]) if row["path"] == "theory/EMERGENT_ONTOLOGY.md") + 1
    expected_catalog["chapters"].insert(position, {"path": CHAPTER, "title": "Acquired native organization and regional response", "group": "Organized objects and retained identity"})
    assert json_loads((ROOT / CATALOG).read_bytes()) == expected_catalog
    freeze, execution, started = read("evaluation-freeze.json"), read("evaluation-execution.json"), read("execution-started.json")
    assert freeze["evaluation_authorized"] is True and freeze["evaluation_limit"] == 1
    assert freeze["timeout_seconds"] == execution["timeout_seconds"] == started["timeout_seconds"] == 60
    assert freeze["retries"] == execution["retries"] == started["retries"] == 0
    assert execution["passed"] is True and execution["exit_code"] == 0 and execution["timed_out"] is False
    assert started["source_freeze"] == receipt(OUT / "evaluation-freeze.json")
    for item in (freeze["archive"], freeze["independent_protocol_review"], execution["log"], execution["exact_result"]):
        verify(item)
    assert len(freeze["sources"]) == 14
    verify_archive_members(ROOT / freeze["archive"]["path"], {item["path"]: item["sha256"] for item in freeze["sources"]})
    with ZipFile(ROOT / freeze["archive"]["path"]) as archive:
        for item in freeze["sources"]:
            data = archive.read(item["path"])
            digest_record(data, item)
            if item["path"] == PROGRAM:
                assert data == old[PROGRAM]
            else:
                verify(item)
    review_sets = {
        "protocol-review.json": ("protocol.md", "evaluate_jet.py", "run_evaluation.py"),
        "proof-review.json": ("chapter-draft.md", "protocol.md", "evaluate_jet.py", "run_evaluation.py", "exact-jet.json", "evaluation-execution.json", "hand-analysis.md"),
        "decision-review.json": ("program-introduction.md", "program-decision.md"),
    }
    for name, files in review_sets.items():
        review = read(name)
        assert review["verdict"] == "PASS" and review["independent"] is True and review["author"] != review["reviewer"]
        assert review["reviewed_files"] == [receipt(OUT / file) for file in files]
        for item in review.get("source_dependencies", []):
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
    assert generation["passed"] is True and generation["exit_code"] == 0
    verify(generation["log"])
    assert docs["checks"][0]["reused_completed_check"] is True and docs["checks"][0]["log"] == generation["log"]
    assert docs["validated_sources"] == generation["validated_sources"]
    assert {item["path"] for item in docs["validated_sources"]} == FINAL
    for item in docs["validated_sources"]:
        verify(item)
    for record in (guards, docs):
        for row in record["checks"]:
            verify(row["log"])
    assert rendered["failures"] == []
    assert all(len((ROOT / name).read_bytes().splitlines()) <= 4000 for name in FINAL if name.endswith(".md"))
    assert (ROOT / PROGRAM).stat().st_size <= 96 * 1024
    summary = {"head": baseline["head"], "source_sha256": current, "baseline_files": 4626, "maintained_files": 4627, "unchanged_files": 4622, "changed_paths": sorted(CHANGED), "added_paths": [CHAPTER], "removed_paths": []}
    write_json_once(OUT / "source-manifest.json", summary)
    with ZipFile(OUT / "final-maintained-source.zip", "x", ZIP_DEFLATED) as archive:
        for name in sorted(FINAL):
            archive.write(ROOT / name, arcname=name)
    verify_archive_members(OUT / "final-maintained-source.zip", {name: current[name] for name in FINAL})
    records = ("baseline.json", "before-edit.zip", "prepare.py", "protocol.md", "evaluate_jet.py", "run_evaluation.py", "protocol-review.json", "evaluation-freeze.json", "evaluation-source.zip", "execution-started.json", "evaluation-execution.json", "exact-jet.json", "hand-analysis.md", "chapter-draft.md", "proof-review.json", "program-introduction.md", "program-decision.md", "decision-review.json", "application-before-generation.json", "applied-decision.json", "generated-navigation.json", "prerequisite-validation.json", "documentation-validation.json", "rendered-links.json", "check_rendered.py", "finalize.py", "source-manifest.json", "final-maintained-source.zip")
    write_json_once(OUT / "final-state.json", {
        "passed": True, "date_utc": datetime.now(timezone.utc).isoformat(), **summary,
        "prior_final_state": baseline["prior_final_state"], "prior_source_manifest": baseline["prior_source_manifest"], "prior_records_preserved": 15,
        "dirty_path_count": len(dirty), "native_registry_and_four_prepared_approvals_unchanged": True,
        "chapter_matches_reviewed_draft": True, "program_two_regions_and_generated_routes_only": True,
        "recorded_scientific_evaluations": 1, "evaluation_retries": 0, "new_trajectories": 0, "historical_producer_replays": 0,
        "physical_mapping_readiness_review": None, "physical_mapping_authorized": False,
        "records": [receipt(OUT / name) for name in records],
        "metadata_boundary": "This closure verifies preserved bytes and source/review/execution associations. It neither reruns the evaluator or checks nor independently re-proves the scientific result. Substantive claims remain scoped by proof-review.json and decision-review.json.",
    })
    print({"passed": True, "maintained_files": 4627, "unchanged_originals": 4622, "changed_originals": 4, "new_owners": 1})


if __name__ == "__main__":
    main()
