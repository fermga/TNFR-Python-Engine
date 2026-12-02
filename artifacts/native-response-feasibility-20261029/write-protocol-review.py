"""Serialize prospective static review; do not import or run the evaluator."""
from pathlib import Path

from tnfr.research.artifact_io import file_receipt, write_json_once


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


def receipt(path):
    return file_receipt(path, label=path.relative_to(ROOT).as_posix())


names = ["protocol.md", "evaluate_bounds.py", "run_evaluation.py"]
protocol = (OUT / "protocol.md").read_text(encoding="utf-8")
assert "Execute only through run_evaluation.py" in protocol
assert "subsequent JSON serialization/output excluded" in protocol
for name in ("exact-bounds.json", "execution-started.json", "evaluation-execution.json"):
    assert not (OUT / name).exists(), name

review = {
    "schema": "tnfr.native-response-feasibility-protocol-review.v1",
    "verdict": "PASS",
    "independent": True,
    "author": "/root",
    "reviewer": "/root/admission_guard",
    "reviewed_files": [receipt(OUT / name) for name in names],
    "freeze_helper_inspected": receipt(OUT / "freeze_evaluation.py"),
    "review_scope": (
        "Prospective static admission of one exact scalar inequality audit "
        "and the associated fixed-method hand proof. This receipt authorizes "
        "calculation after freeze; it does not certify the proposed constants "
        "or the final response-and-retention theorem."
    ),
    "assessments": {
        "fixed_scope": (
            "The protocol preserves AR1--AR3 on the actual two-bridge graph, "
            "all thirty coordinates and the positive mean-one capacity leaf. "
            "It fixes epsilon=2^-12, h=2^-18, delta=eta=2^-64, the outer "
            "centered coordinate tube r=1/64, the existing donor kick and "
            "receiver contrast. Only the common form and phase origins are "
            "free. Each independently prepared class retains its own "
            "unprobed control; no reduced witness, held-capacity replacement "
            "or postacquisition reset is admitted. No parameter search or "
            "new response candidate is encoded."
        ),
        "derivative_expression_structure": (
            "Static inspection of the scalar formulas is consistent with "
            "the proposed real C2 tube method. The port and nonport "
            "resultant bounds use their different reference margins and "
            "incident phase variation. The first and second g/inverse-H "
            "expressions retain differentiation of the complex resultant "
            "and of its logarithm or reciprocal. The form Jacobian and "
            "Hessian expressions include capacity cross terms; the phase "
            "expressions include inverse-metric derivatives, form-phase "
            "mixed terms and both capacity mixed terms. The capacity row "
            "has its own Jacobian bound and zero Hessian. These are "
            "appropriately shaped sufficient bounds, not yet proved "
            "numerical constants. The independent final proof must justify "
            "their induced norms and domain uniformly."
        ),
        "flow_and_remainder_structure": (
            "The proposed gain uses the positive series bound for exp(4h). "
            "The tube-distance check includes the kick and full initial "
            "uncertainty. The third derivative expression has the two "
            "chain-rule terms D2F[F,F] and DF*DF*F. Its factor four for "
            "the contrast accounts for the two-coordinate observation "
            "on each of the two kicked reference flows; unprobed exact "
            "references are stationary. The temporal remainder is the "
            "third-derivative bound integrated with the Taylor factor. "
            "The final proof must supply the strict first-exit argument, "
            "the reference-field bound and these response associations. "
            "No equilibrium jet is substituted at an arbitrary reached state."
        ),
        "uncertainty_and_resolution": (
            "The scalar audit retains four full-state flow errors with "
            "the receiver observation norm, and separately four final "
            "reading errors. This covers residual capacity differences "
            "that need not preserve the reference first-jet cancellation. "
            "Eta refers to each already formed final receiver reading, "
            "not automatically to each underlying nodal coordinate. The "
            "structural duration has zero timing uncertainty by explicit "
            "premise. The declared 128-bit local data budget and 64-bit "
            "fractional allowances are prospective consumer contracts; "
            "this audit neither executes an integrator nor establishes "
            "that an existing reader achieves them. Common-origin "
            "representation and the exact capacity-mean constraint remain "
            "consumer obligations."
        ),
        "recovery_and_work": (
            "The squared relative form/phase bound retains both ten-node "
            "channels and a safe kick cross term. It is checked against "
            "both RB6 radius and native energy thresholds, using the "
            "actual two-bridge bound E_rel<=3*Z^2. Capacity variance is "
            "not spuriously added to native storage. The positive heat "
            "hull and mean-one capacity leaf are retained. The work "
            "residual uses the full degree-three Laplacian row norm, "
            "and the equilibrium quadratic kick cost is separate. "
            "Same amplitude is not called equal work at actual states. "
            "The final proof must connect the finite readout tube to "
            "all-forward RB6 recovery without claiming that the small "
            "readout tube itself is invariant for all future time."
        ),
        "code_and_resource_enforcement": (
            "The evaluator contains only the fixed named Fraction scalar "
            "construction and its strict Boolean inequalities. It neither "
            "allocates state trajectories or matrices nor calls a scientific "
            "solver. Every recorded rational is checked against the "
            "256-bit numerator/denominator limit and the dictionary against "
            "128 named values. The supervisor checks frozen sources before "
            "writing the exclusive start receipt and launches one evaluator "
            "process with timeout=60. It records timeout/nonzero exit as "
            "failure, without retry. The protocol now explicitly mandates "
            "that supervisor path. The tracemalloc scope is now accurately "
            "limited to scalar construction/checking, excluding import "
            "baseline and later JSON serialization/output. It is not a "
            "whole-process RSS cap. No candidate inequality has been "
            "executed by this review."
        ),
        "freeze_and_stopping": (
            "The inspected metadata-only freeze helper requires PASS, "
            "independent authorship and exact current receipts for these "
            "three reviewed files, archives the review and consumed owners, "
            "verifies archive members and writes the freeze exclusively. "
            "Root must retain the actual isolated interpreter and execution "
            "command association. Source changes require renewed review "
            "before execution. Any failed inequality, resource bound or "
            "substantive proof obligation stops this fixed candidate; "
            "there is no automatic precision/radius adjustment or retry. "
            "The arithmetic passed flag can establish only the displayed "
            "scalar inequalities. A separate review of the complete "
            "analytical proof is required before reporting a theorem."
        ),
        "global_boundary": (
            "Even a positive reviewed result will be a local conditional "
            "postacquisition certificate. No finite DA/W source-entry "
            "budget is supplied by these calculations. The inherited "
            "huge sufficient RB bounds remain neither practical operating "
            "budgets nor necessary lower bounds. The program must reassess "
            "source entry against the preserved composite-identity "
            "alternative when this bounded decision closes. Historical "
            "TNFR.pdf material is context, not source of these constants "
            "or authority to extend the task. No physical readiness, "
            "source preparation or four-pillar scope expansion is granted."
        ),
        "independence": (
            "The reviewer inspected the actual final protocol, evaluator, "
            "supervisor and metadata freeze helper, using the existing "
            "AR/RB sources previously audited. Advisory corrections "
            "concerned the tracing scope and mandatory supervisor path; "
            "the author amended the protocol. The reviewer did not edit "
            "the scientific sources, execute or import the evaluator, "
            "calculate a new candidate response, perform a trajectory "
            "or retrieve external evidence. No start or result records "
            "existed when this prospective receipt was created. The "
            "receipt writer only reads file metadata and serializes JSON."
        ),
    },
    "blocking_issues": [],
    "remaining_before_theorem": [
        "Complete hand proof of every induced derivative and tube bound.",
        "Frozen single scalar execution and associated result integrity.",
        "Independent review of the final proof and uncertainty/recovery contract.",
    ],
    "new_scientific_executions_by_reviewer": 0,
    "new_trajectories_by_reviewer": 0,
    "final_theorem_approved": False,
    "physical_readiness_granted": False,
}
write_json_once(OUT / "protocol-review.json", review)
print(receipt(OUT / "protocol-review.json"))
