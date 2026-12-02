"""Enforce the one-run, 60-second budget for the frozen exact evaluator."""
from pathlib import Path
import subprocess
import sys
import time

from tnfr.research.artifact_io import file_receipt, write_json_once
from tnfr.utils.io import json_loads


def main():
    root = Path(__file__).resolve().parents[2]
    out = Path(__file__).resolve().parent
    freeze_path = out / "evaluation-freeze.json"
    freeze = json_loads(freeze_path.read_bytes())
    assert freeze["evaluation_authorized"] is True
    for item in freeze["sources"]:
        assert file_receipt(root / item["path"], label=item["path"]) == item
    command = [sys.executable, str(out / "evaluate_jet.py")]
    write_json_once(out / "execution-started.json", {
        "command": command, "timeout_seconds": 60, "retries": 0,
        "source_freeze": file_receipt(freeze_path, label=freeze_path.relative_to(root).as_posix()),
    })
    started = time.perf_counter()
    try:
        result = subprocess.run(command, cwd=root, capture_output=True,
                                text=True, timeout=60)
        output = result.stdout + result.stderr
        exit_code = result.returncode
        timed_out = False
    except subprocess.TimeoutExpired as error:
        parts = (error.stdout or b"", error.stderr or b"")
        output = "".join(part.decode("utf-8", errors="replace")
                         if isinstance(part, bytes) else part for part in parts)
        exit_code, timed_out = None, True
    elapsed = time.perf_counter() - started
    log = out / "exact-evaluation.log"
    with log.open("x", encoding="utf-8") as stream:
        stream.write(output)
    report = {
        "passed": exit_code == 0 and not timed_out,
        "exit_code": exit_code, "timed_out": timed_out,
        "wall_seconds": elapsed, "timeout_seconds": 60, "retries": 0,
        "log": file_receipt(log, label=log.relative_to(root).as_posix()),
    }
    result_path = out / "exact-jet.json"
    if result_path.exists():
        report["exact_result"] = file_receipt(result_path, label=result_path.relative_to(root).as_posix())
    write_json_once(out / "evaluation-execution.json", report)
    print(output, end="")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
