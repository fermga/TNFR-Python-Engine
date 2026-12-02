"""Archive admitted sources; metadata only, with no evaluation or law changes."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from tnfr.utils.io import json_loads
from tnfr.research.artifact_io import file_receipt, verify_archive_members, write_json_once

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
names = [
    "artifacts/native-source-entry-20261029/protocol.md",
    "artifacts/native-source-entry-20261029/audit_endpoints.py",
    "artifacts/native-source-entry-20261029/run_evaluation.py",
    "artifacts/native-source-entry-20261029/protocol-review.json",
    "theory/nodal/NATIVE_ACQUIRED_RESPONSE.md",
    "theory/nodal/NATIVE_FOUNDATIONAL_ACCOUNT.md",
    "theory/nodal/RELATIONAL_EXCHANGE_ADMISSION.md",
    "theory/nodal/RELATIONAL_RECOVERY_AND_INTERACTION.md",
    "theory/RESEARCH_PROGRAM.md", "theory/research_prerequisites.json",
    "AGENTS.md", "src/tnfr/research/artifact_io.py", "src/tnfr/utils/io.py",
    "src/tnfr/research/native_capacity_selection.py",
    "src/tnfr/mathematics/_validated_taylor.py",
    "src/tnfr/mathematics/_validated_metric.py",
    "docs/assets/relational_capture_response/continuous-transit.audit.json",
    "docs/assets/relational_capture_response/continuous-transit.audit.protocol.json",
    "docs/assets/relational_capture_response/continuous-transit.audit.source.zip",
    "artifacts/native-selection-witness-20261028/dynamic-capture.json",
    "artifacts/native-selection-witness-20261028/paired-result.json",
    "artifacts/native-selection-witness-20261028/candidate.json",
    "artifacts/native-selection-witness-20261028/dynamic-steps.jsonl",
    "artifacts/native-selection-witness-20261028/evaluated-source.zip",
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
    "archive": receipt("artifacts/native-source-entry-20261029/evaluation-source.zip"),
    "scope": "one exact retained-source audit plus independent feasibility review; no trajectory or tail evaluation",
})
print({"sources_frozen": len(records), "evaluations_run": 0})
