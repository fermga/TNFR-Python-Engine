"""Freeze current sources and tentative owners; this is not scientific admission."""
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import subprocess
import sys

import tnfr
from tnfr.utils.io import json_loads
from tnfr.research.artifact_io import file_receipt, verify_archive_members, write_json_once

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
PRIOR = ROOT / "artifacts/mathematical-guidance-20261029"
CANDIDATES = ["theory/RESEARCH_PROGRAM.md", "theory/research_catalog.json", "theory/README.md", "mkdocs.yml"]
PROPOSED_NEW_OWNER = "theory/nodal/NATIVE_ACQUIRED_RESPONSE.md"


def receipt(path):
    return file_receipt(path, label=path.relative_to(ROOT).as_posix())


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True)


prior = json_loads((PRIOR / "final-state.json").read_bytes())
manifest = json_loads((PRIOR / "source-manifest.json").read_bytes())
assert prior["passed"] is True
manifest_record = next(item for item in prior["records"] if item["path"] == "artifacts/mathematical-guidance-20261029/source-manifest.json")
assert receipt(PRIOR / "source-manifest.json") == manifest_record
for item in prior["records"]:
    assert receipt(ROOT / item["path"]) == item, item["path"]
names = sorted({name for name in git("ls-files", "-z", "--cached", "--others", "--exclude-standard").split("\0") if name and (ROOT / name).is_file()})
sources = {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in names}
assert sources == prior["source_sha256"] == manifest["source_sha256"] and len(sources) == 4626
head = git("rev-parse", "HEAD").strip()
assert head == prior["head"] == manifest["head"] == "0d3813fe7dd977968140d8ac05d54ba8685aae7b"
dirty = git("status", "--porcelain=v1", "--untracked-files=all")
assert len(dirty.splitlines()) == 296
assert Path(sys.executable).resolve() == ROOT / ".venv313/Scripts/python.exe"
assert sys.version_info[:2] == (3, 13)
assert Path(tnfr.__file__).resolve() == ROOT / "src/tnfr/__init__.py"
registry = json_loads((ROOT / "theory/research_prerequisites.json").read_bytes())
assert registry["physical_mapping_readiness_review"] is None
assert not (ROOT / PROPOSED_NEW_OWNER).exists()
assert (ROOT / "AGENTS.md").read_bytes() == (ROOT / ".github/agents/my-agent.md").read_bytes()
write_json_once(OUT / "baseline.json", {
    "head": head, "source_sha256": sources, "dirty_paths_before": dirty,
    "candidate_maintained_paths": CANDIDATES,
    "proposed_new_owner_absent_at_baseline": PROPOSED_NEW_OWNER,
    "change_scope_status": "Tentative preservation candidates only; no final edit allowlist, evaluation admission or prerequisite renewal is established by this baseline.",
    "python": sys.executable, "python_version": sys.version,
    "tnfr_source": tnfr.__file__, "tnfr_source_receipt": receipt(Path(tnfr.__file__).resolve()),
    "prior_final_state": receipt(PRIOR / "final-state.json"),
    "prior_source_manifest": manifest_record, "prior_phase_receipts_verified": len(prior["records"]),
    "preserved_candidates": [{**receipt(ROOT / name), "physical_lines": len((ROOT / name).read_bytes().splitlines())} for name in CANDIDATES],
    "physical_mapping_readiness_review": None,
    "preparation_activity": "Source inventory, interpreter provenance, owner preservation and metadata serialization only; no prerequisite guard, scientific test, evaluation, trajectory or historical producer replay.",
})
with ZipFile(OUT / "before-edit.zip", "x", ZIP_DEFLATED) as archive:
    for name in CANDIDATES:
        archive.write(ROOT / name, arcname=name)
verify_archive_members(OUT / "before-edit.zip", {name: sources[name] for name in CANDIDATES})
print({"baseline_files": len(sources), "dirty_paths": len(dirty.splitlines()), "head": head, "matches_prior_final_state_and_manifest": True, "prior_receipts_verified": len(prior["records"]), "preserved_candidate_count": len(CANDIDATES), "scope_finalized": False, "guards_run": 0})
