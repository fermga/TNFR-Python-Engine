"""One frozen exact second-order reference response; no trajectory execution."""
from pathlib import Path

import sympy as sp

from tnfr.research.artifact_io import file_receipt, write_json_once
from tnfr.utils.io import json_loads


def main():
    root = Path(__file__).resolve().parents[2]
    out = Path(__file__).resolve().parent
    freeze_path = out / "evaluation-freeze.json"
    freeze = json_loads(freeze_path.read_bytes())
    assert freeze["evaluation_authorized"] is True
    assert sp.__version__ == "1.14.0"
    for item in freeze["sources"]:
        assert file_receipt(root / item["path"], label=item["path"]) == item
    edges = [(offset + i, offset + (i + 1) % 5)
             for offset in (0, 5) for i in range(5)] + [(0, 5), (1, 6)]
    assert len(edges) == 12
    B = sp.zeros(10)
    degrees = [0] * 10
    for i, j in edges:
        v = sp.zeros(10, 1)
        v[i], v[j] = 1, -1
        B += v * v.T
        degrees[i] += 1
        degrees[j] += 1
    Dinv = sp.diag(*[sp.Rational(1, d) for d in degrees])
    A = -Dinv * B / 2
    b = sp.zeros(10, 1)
    b[0] = 1
    c = sp.zeros(1, 10)
    c[5], c[7] = 1, -1
    results = {}
    seconds = {}
    for name, ring_cosine in (("consensus", sp.Integer(1)),
                              ("twist", sp.cos(2 * sp.pi / 5))):
        K = sp.zeros(10)
        real_resultants = [sp.Integer(0)] * 10
        for i, j in edges:
            cosine = ring_cosine if i // 5 == j // 5 else sp.Integer(1)
            v = sp.zeros(10, 1)
            v[i], v[j] = 1, -1
            K += cosine * v * v.T
            real_resultants[i] += cosine
            real_resultants[j] += cosine
        Hinv = sp.diag(*[1 / (sp.pi * r) for r in real_resultants])
        C = -Hinv * K / 2
        Q = Hinv * B / 2
        first = sp.simplify((c * A * b)[0])
        transport_second = sp.simplify((c * A * A * b)[0])
        phase_second = sp.simplify((c * C * Q * b)[0])
        second = sp.simplify(transport_second + phase_second)
        seconds[name] = second
        results[name] = {
            "ring_cosine": str(ring_cosine),
            "first_per_epsilon": str(first),
            "transport_second_per_epsilon": str(transport_second),
            "phase_second_per_epsilon": str(phase_second),
            "second_per_epsilon": str(second),
        }
    contrast = sp.simplify(seconds["twist"] - seconds["consensus"])
    report = {
        "kind": "fixed exact reference jet; finite-state transfer requires proof",
        "sympy": sp.__version__, "node_order": list(range(10)), "edges": edges,
        "degrees": degrees, "probe_node": 0, "observation": "x_5-x_7",
        "maximum_derivative_order": 2, "results": results,
        "twist_minus_consensus_second_per_epsilon": str(contrast),
        "source_freeze": file_receipt(freeze_path, label=freeze_path.relative_to(root).as_posix()),
        "new_trajectories": 0, "historical_producer_replays": 0,
    }
    write_json_once(out / "exact-jet.json", report)
    assert (out / "exact-jet.json").stat().st_size < 65536
    print(results)
    print({"twist_minus_consensus_second_per_epsilon": str(contrast)})


if __name__ == "__main__":
    main()
