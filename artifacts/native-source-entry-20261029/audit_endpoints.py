"""Detached retained-source audit; no field, integrator, or producer call."""
from fractions import Fraction as Q
from pathlib import Path
from tnfr.utils.io import json_loads
from tnfr.research.artifact_io import exact_record, encode_exact_tree, file_receipt, write_json_once

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
DA = "docs/assets/relational_capture_response/continuous-transit.audit.json"
W = "artifacts/native-selection-witness-20261028/dynamic-capture.json"
PAIRED = "artifacts/native-selection-witness-20261028/paired-result.json"


def load(name):
    path = ROOT / name
    if path.stat().st_size > 8*1024**2:
        raise ValueError("JSON source exceeds fixed 8 MiB limit")
    return json_loads(path.read_bytes())


def scalar(value):
    q = exact_record(value)
    if max(abs(q.numerator).bit_length(), q.denominator.bit_length()) > 4096:
        raise ValueError("exact scalar exceeds work policy")
    return q


def interval(row):
    if not isinstance(row, dict) or set(row) != {"lo", "hi"}:
        raise ValueError("source interval requires two authoritative endpoints")
    lo, hi = scalar(row["lo"]), scalar(row["hi"])
    if lo > hi:
        raise ValueError("reversed source interval")
    return lo, hi


def add(x, y):
    return x[0]+y[0], x[1]+y[1]


def scale(k, x):
    a, b = k*x[0], k*x[1]
    return min(a, b), max(a, b)


def pack(x):
    return {"lo": scalar(x[0]), "hi": scalar(x[1]), "width": scalar(x[1]-x[0])}


da, w, paired = load(DA), load(W), load(PAIRED)
report = da["certificate"]["report"]
assert da["continuous_capture_admitted"] is True and report["status"] == "admitted"
assert scalar(report["validated_horizon"]) == scalar(report["horizon"]) == 32
assert report["target_sector"] == 1 and len(report["steps"]) == 256
initial = tuple(interval(x) for x in report["initial_box"])
assert initial == ((1+Q(1, 2**54),)*2, (Q(0),)*2, (Q(875483625981347, 562949953421312),)*2, (Q(875483625981347, 562949953421312),)*2)
assert scalar(w["time"]) == Q(123, 4) and w["accepted_steps"] == 246
assert paired["passed"] is True and paired["models"]["dynamic"]["status"] == "captured"
assert paired["models"]["dynamic"]["sector"] == w["observation"]["sector"] == 0
assert paired["models"]["dynamic"]["box"] == w["endpoint"]
assert paired["models"]["dynamic"]["steps"] == 246
for item in (paired["candidate"], paired["step_logs"]["dynamic"]):
    assert file_receipt(ROOT / item["path"], label=item["path"]) == item

rows = {}
delta = Q(1, 2**64)
for label, raw, size, time in (("DA", report["endpoint"], 4, Q(32)), ("W_dynamic", w["endpoint"], 6, Q(123, 4))):
    box = tuple(interval(x) for x in raw)
    assert len(box) == size
    q, r, a, b = box[:4]
    s, t = box[4:] if size == 6 else ((Q(1), Q(1)),)*2
    A = scale(Q(1, 5), add(scale(2, q), r))
    B0 = scale(Q(1, 5), add(q, scale(3, r)))
    u = add((Q(5), Q(5)), scale(-2, add(s, t)))
    assert min(s[0], t[0], u[0]) > 0
    zero = (Q(0), Q(0))
    forms = (A, scale(-1, A), scale(-1, B0), zero, B0)
    phases = (a, scale(-1, a), scale(-1, b), zero, b)
    capacities = (s, s, t, u, t)
    q_abs_lower = max(Q(0), q[0], -q[1])
    rows[label] = {
        "time": time, "reduced_endpoint": [pack(v) for v in box],
        "nodal_form_outer_intervals": [pack(v) for v in forms*2],
        "nodal_phase_lift_outer_intervals": [pack(v) for v in phases*2],
        "nodal_capacity_outer_intervals": [pack(v) for v in capacities*2],
        "q_absolute_lower_bound": q_abs_lower, "AR15_necessary_q_upper": 6*delta,
        "whole_checkpoint_excluded_from_AR15": q_abs_lower > 6*delta,
        "capacity_mean": "exactly one through u=5-2s-2t; marginal intervals are correlated",
        "scope": "retained exact reflected IVP and its reduced enclosure, not a full-state open preparation family",
    }
write_json_once(OUT / "endpoint-audit.json", {
    "passed": True, "delta": encode_exact_tree(delta),
    "sources": [file_receipt(ROOT / name, label=name) for name in (DA, W, PAIRED)],
    "results": encode_exact_tree(rows),
    "trajectory_evaluations": 0, "historical_producer_replays": 0,
    "method_feasibility": "Arithmetic/source admission only; tail rate/domain requires substantive independent review.",
})
print({"passed": True, "AR15_checkpoint_exclusions": {k: v["whole_checkpoint_excluded_from_AR15"] for k,v in rows.items()}, "trajectories": 0})
