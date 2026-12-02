"""Preserve the last completed source state; no scientific evaluation."""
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
PRIOR = ROOT / "artifacts/native-response-feasibility-20261029"
CANDIDATES = ["theory/RESEARCH_PROGRAM.md", "theory/nodal/NATIVE_ACQUIRED_RESPONSE.md"]

def receipt(path):
    return file_receipt(path, label=path.relative_to(ROOT).as_posix())

def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True)

prior = json_loads((PRIOR / "final-state.json").read_bytes())
manifest = json_loads((PRIOR / "source-manifest.json").read_bytes())
assert prior["passed"] is True
manifest_record = next(item for item in prior["records"] if item["path"] == "artifacts/native-response-feasibility-20261029/source-manifest.json")
assert receipt(PRIOR / "source-manifest.json") == manifest_record
for item in prior["records"]:
    assert receipt(ROOT / item["path"]) == item, item["path"]
names = sorted({name for name in git("ls-files", "-z", "--cached", "--others", "--exclude-standard").split("\0") if name and (ROOT / name).is_file()})
sources = {name: sha256((ROOT / name).read_bytes()).hexdigest() for name in names}
assert sources == prior["source_sha256"] == manifest["source_sha256"] and len(sources) == 4627
head = git("rev-parse", "HEAD").strip()
assert head == prior["head"] == manifest["head"] == "0d3813fe7dd977968140d8ac05d54ba8685aae7b"
dirty = git("status", "--porcelain=v1", "--untracked-files=all")
assert len(dirty.splitlines()) == 297
assert Path(sys.executable).resolve() == ROOT / ".venv313/Scripts/python.exe"
assert sys.version_info[:2] == (3, 13)
assert Path(tnfr.__file__).resolve() == ROOT / "src/tnfr/__init__.py"
write_json_once(OUT / "baseline.json", {
    "head": head, "source_sha256": sources, "dirty_paths_before": dirty,
    "candidate_maintained_paths": CANDIDATES,
    "change_scope_status": "Preservation candidates only; no final edit scope, method admission or scientific evaluation is granted by this baseline.",
    "python": sys.executable, "python_version": sys.version, "tnfr_source": tnfr.__file__,
    "tnfr_source_receipt": receipt(Path(tnfr.__file__).resolve()),
    "prior_final_state": receipt(PRIOR / "final-state.json"), "prior_source_manifest": manifest_record,
    "prior_records_verified": len(prior["records"]),
    "preserved_candidates": [receipt(ROOT / name) for name in CANDIDATES],
    "preparation_activity": "Source inventory and preservation only; no guard, scientific test, evaluation, trajectory or historical producer replay.",
})
with ZipFile(OUT / "before-edit.zip", "x", ZIP_DEFLATED) as archive:
    for name in CANDIDATES:
        archive.write(ROOT / name, arcname=name)
verify_archive_members(OUT / "before-edit.zip", {name: sources[name] for name in CANDIDATES})
print({"baseline_files": len(sources), "dirty_paths": len(dirty.splitlines()), "head": head, "prior_records_verified": len(prior["records"]), "preserved_candidates": CANDIDATES, "guards_run": 0})
