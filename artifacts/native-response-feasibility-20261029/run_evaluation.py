"""One-attempt supervised arithmetic audit against frozen sources."""
from pathlib import Path
import subprocess
import sys
import time
from tnfr.utils.io import json_loads
from tnfr.research.artifact_io import file_receipt, write_json_once

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
freeze = json_loads((OUT / "evaluation-freeze.json").read_bytes())
assert freeze["evaluation_authorized"] is True
assert freeze["evaluation_limit"] == 1 and freeze["timeout_seconds"] == 60
for item in freeze["sources"]:
    assert file_receipt(ROOT / item["path"], label=item["path"]) == item
write_json_once(OUT / "execution-started.json", {
    "source_freeze": file_receipt(OUT / "evaluation-freeze.json", label="artifacts/native-response-feasibility-20261029/evaluation-freeze.json"),
    "attempt": 1, "retries": 0, "timeout_seconds": 60,
})
start = time.monotonic()
timed_out = False
with (OUT / "exact-audit.log").open("xb") as log:
    try:
        result = subprocess.run([sys.executable, str(OUT / "evaluate_bounds.py")], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=60, check=False)
        code = result.returncode
    except subprocess.TimeoutExpired:
        timed_out, code = True, None
passed = code == 0 and not timed_out
write_json_once(OUT / "evaluation-execution.json", {
    "passed": passed, "exit_code": code, "timed_out": timed_out,
    "wall_seconds": time.monotonic()-start, "timeout_seconds": 60, "retries": 0,
    "log": file_receipt(OUT / "exact-audit.log", label="artifacts/native-response-feasibility-20261029/exact-audit.log"),
    "result": file_receipt(OUT / "exact-bounds.json", label="artifacts/native-response-feasibility-20261029/exact-bounds.json") if passed else None,
})
print({"passed": passed, "exit_code": code, "timed_out": timed_out})
raise SystemExit(0 if passed else 1)
