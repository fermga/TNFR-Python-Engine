"""Archive admitted sources; metadata only, with no evaluation or law changes."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from tnfr.utils.io import json_loads
from tnfr.research.artifact_io import file_receipt, verify_archive_members, write_json_once

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
names = [
    "artifacts/native-response-feasibility-20261029/protocol.md",
    "artifacts/native-response-feasibility-20261029/evaluate_bounds.py",
    "artifacts/native-response-feasibility-20261029/run_evaluation.py",
    "artifacts/native-response-feasibility-20261029/protocol-review.json",
    "theory/nodal/NATIVE_ACQUIRED_RESPONSE.md",
    "theory/nodal/NATIVE_FOUNDATIONAL_ACCOUNT.md",
    "theory/nodal/RELATIONAL_EXCHANGE_ADMISSION.md",
    "theory/nodal/RELATIONAL_RECOVERY_AND_INTERACTION.md",
    "theory/RESEARCH_PROGRAM.md", "theory/research_prerequisites.json",
    "AGENTS.md", "src/tnfr/research/artifact_io.py", "src/tnfr/utils/io.py",
]


def receipt(name):
    return file_receipt(ROOT / name, label=name)


review = json_loads((OUT / "protocol-review.json").read_bytes())
assert review["verdict"] == "PASS" and review["independent"] is True
assert review["author"] == "/root" and review["reviewer"] != "/root"
assert review["reviewed_files"] == [receipt(name) for name in names[:3]]
records = [receipt(name) for name in names]
with ZipFile(OUT / "evaluation-source.zip", "x", ZIP_DEFLATED) as archive:
    for name in names:
        archive.write(ROOT / name, name)
verify_archive_members(OUT / "evaluation-source.zip", {r["path"]: r["sha256"] for r in records})
write_json_once(OUT / "evaluation-freeze.json", {
    "evaluation_authorized": True, "evaluation_limit": 1, "timeout_seconds": 60,
    "retries": 0, "sources": records,
    "archive": receipt("artifacts/native-response-feasibility-20261029/evaluation-source.zip"),
    "scope": "one exact rational audit plus independently reviewed analytical proof; no trajectory or source entry",
})
print({"sources_frozen": len(records), "evaluations_run": 0})
