"""Serialize substantive proof review; perform file-association checks only."""
from pathlib import Path

from tnfr.research.artifact_io import file_receipt, write_json_once
from tnfr.utils.io import json_loads


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


def receipt(path):
    return file_receipt(path, label=path.relative_to(ROOT).as_posix())


freeze_path = OUT / "evaluation-freeze.json"
freeze = json_loads(freeze_path.read_bytes())
for item in freeze["sources"]:
    assert receipt(ROOT / item["path"]) == item, item["path"]
assert receipt(ROOT / freeze["archive"]["path"]) == freeze["archive"]
started = json_loads((OUT / "execution-started.json").read_bytes())
execution = json_loads((OUT / "evaluation-execution.json").read_bytes())
bounds = json_loads((OUT / "exact-bounds.json").read_bytes())
assert started["source_freeze"] == receipt(freeze_path)
assert execution["result"] == receipt(OUT / "exact-bounds.json")
assert execution["log"] == receipt(ROOT / execution["log"]["path"])
assert execution["passed"] is True and execution["exit_code"] == 0
assert execution["timed_out"] is False and execution["retries"] == 0
assert execution["wall_seconds"] < execution["timeout_seconds"] == 60
assert bounds["passed"] is True and all(bounds["checks"].values())
assert bounds["named_values"] == 31
assert bounds["maximum_record_integer_bits"] == 127
assert bounds["peak_traced_python_bytes"] == 5859
assert (OUT / "hand-analysis.md").exists()

names = [
    "chapter-draft.md", "protocol.md", "evaluate_bounds.py", "run_evaluation.py",
    "exact-bounds.json", "evaluation-execution.json", "hand-analysis.md",
]

review = {
    "schema": "tnfr.native-response-feasibility-proof-review.v1",
    "verdict": "PASS",
    "independent": True,
    "author": "/root",
    "reviewer": "/root/admission_guard",
    "reviewed_files": [receipt(OUT / name) for name in names],
    "evidence_associations": {
        "freeze": receipt(freeze_path),
        "prospective_review": receipt(OUT / "protocol-review.json"),
        "start": receipt(OUT / "execution-started.json"),
        "log": receipt(OUT / "exact-audit.log"),
        "all_frozen_source_receipts_match": True,
    },
    "review_scope": (
        "Independent substantive review of the complete fixed real-C2-tube "
        "proof, its exact scalar evidence and native RB6 recovery handoff. "
        "The inherited qualitative acquired-response theorem is preserved; "
        "the new quantitative conclusion is local and conditional on target "
        "domain entry, which has not been quantitatively established."
    ),
    "assessments": {
        "protocol_and_model": (
            "Section 7 retains every frozen candidate quantity: epsilon=2^-12, "
            "h=2^-18, delta=eta=2^-64, outer r=1/64 and the threshold 2^-56. "
            "The model is the full thirty-coordinate AR1 two-bridge native "
            "field at kappa=1, with the positive mean-one capacity leaf. "
            "Only the two common origins are free; they are fixed for the "
            "comparison and not repeatedly readjusted during flow. The "
            "probe, receiver and separate same-state controls are unchanged. "
            "No other graph, parameter, law or candidate is evaluated."
        ),
        "regularity_and_complex_notation": (
            "At the twist the port/nonport resultants have the stated "
            "different margins; consensus gives larger margins. Edge "
            "phase variation supplies the uniform real-part lower bound "
            "above one half on the convex lifted real tubes. The complex "
            "notation is solely a representation of real phase geometry. "
            "For real directional derivatives, the map Re(z)+i*t*Im(z) "
            "contracts magnitude for t in [0,1], so its first and second "
            "resultant derivative bounds are valid. The logarithm uses "
            "the native positive-real branch, and the reciprocal integral "
            "is uniformly nonsingular. Differentiation under this integral "
            "is justified, including the removable S=0 case. The bounds "
            "4, 56, 2/3, 8 and 208 respectively retain both terms in "
            "the second logarithm and inverse derivatives. No holomorphic "
            "state extension or complex EPI premise is introduced."
        ),
        "full_induced_norms": (
            "The norms are full induced coordinate-sup norms, with two "
            "independent unit directions for the bilinear Hessian. The "
            "rowwise sums correctly include form, phase and capacity "
            "blocks. F_x includes both capacity/form and capacity/phase "
            "mixed orders. F_theta includes phase/phase, both form/phase "
            "orders, both form/capacity orders and both phase/capacity "
            "orders. The capacity Jacobian is bounded by degree and its "
            "Hessian is zero. The displayed upper bounds agree with the "
            "hand analysis and retained rational output: in particular "
            "the phase Hessian bound 16231/256 is below 64 with every "
            "mixed term present. These prove DF<4 and D2F<64 for the "
            "actual refreshed field on the entire tube, not merely the "
            "equilibrium tangent or reflection subspace."
        ),
        "first_exit_and_temporal_remainder": (
            "Each reference is stationary for the complete law. The "
            "convex tube derivative bound gives a distance estimate from "
            "that fixed reference until first exit. The strict bound "
            "G*(epsilon+delta)<r, with exp(4h)<=G<2, rules out first "
            "exit and supplies continuation for all four actual branches "
            "and both reference probe branches through h. Their common "
            "origins are allowed to move in the tube. On each reference "
            "probe branch, F is bounded by 4 times its distance from "
            "the reference, yielding the stated 1/512 field bound. The "
            "chain rule s'''=D2F[F,F]+DF*DF*F is complete. Two reference "
            "probe flows and the receiver norm two give contrast third "
            "derivative below 1/4; the two unprobed references alone "
            "are stationary. Together with AR9 this gives the frozen "
            "Taylor lower bound with integral remainder h^3/24."
        ),
        "four_flow_and_reading_errors": (
            "Within each class both actual branches start from its own "
            "prepared state, with the same prescribed kick as its "
            "reference comparison. Their initial differences from those "
            "reference branches are below delta. Convex-tube Gronwall "
            "therefore bounds each full-state difference by G*delta. "
            "Four flows and observation norm two require the full "
            "8*G*delta allowance; four independent final reading errors "
            "add 4*eta. The proof does not cancel independently prepared "
            "residuals or assume reference first-jet equality at actual "
            "states. Capacity-dependent earlier drift is covered by the "
            "full-flow error. The exact scalar audit passes the resulting "
            "strict margin, and the independent hand analysis gives the "
            "stronger-than-threshold sufficient bound "
            "(337/192)*2^-56. This is a mathematical reading contract, "
            "not an observed signal or a validated numerical reader."
        ),
        "recovery_and_work": (
            "Projection contracts each Euclidean norm, giving the "
            "20*delta^2 two-channel bound. The kick cross term uses "
            "||P e0||_1=9/5 and the quadratic term uses "
            "||P e0||_2^2=9/10, so the stated simple upper bound is "
            "valid. The actual graph Hessian bound E_rel<=3*Z^2 and "
            "the frozen inequalities put kicked and unprobed states "
            "strictly inside both RB6 guards. Positive capacity and "
            "mean one persist under the exact heat row. RB6 supplies "
            "all-forward identity retention and recovery; no capacity "
            "variance is inserted into its native energy threshold. "
            "The small readout tube is only needed through h and is "
            "not incorrectly asserted invariant forever. The work bound "
            "retains the actual residual epsilon*(Bx)_0 with degree-three "
            "row norm six, separately from 3*epsilon^2/2. No equal-work "
            "or autonomous intervention conclusion follows."
        ),
        "execution_evidence_and_limits": (
            "The single retained supervised audit reports exit zero, "
            "no timeout or retry and 1.5857671000048867 seconds. It "
            "records 31 named rational values, maximum stored integer "
            "size 127 bits, and 5859 peak traced Python bytes for "
            "the declared scalar construction/checking scope. "
            "Serialization/output and the import baseline are excluded "
            "from that memory statistic; it is not total RSS. Source "
            "receipts, archive receipt, immutable start, log and result "
            "associations match. The evaluator only checks fixed scalar "
            "inequalities. Runtime success alone proves neither the "
            "derivative estimates nor any trajectory: those are supplied "
            "by the reviewed proof. No nonlinear integrator was executed."
        ),
        "claim_boundary": (
            "The result establishes a nonempty local full-state "
            "postacquisition implication with fixed state, time, amplitude "
            "and reading budgets. The 128-bit statement concerns a "
            "prospective local representation/error budget; origins and "
            "their numerical effects still require the stated handling. "
            "No actual implementation achieving eta, timing uncertainty "
            "or laboratory clock model is certified. Nonuniform capacities "
            "are included without being frozen, but there is no lower "
            "bound on their contrast or necessity claim. Finite entry "
            "of actual DA/W sources and useful original-source radii "
            "remain unquantified. The prior qualitative acquired-state "
            "theorem is not promoted to a numerically executed chain. "
            "No source reset, physical identification or expansion of "
            "the prepared one-bridge prerequisite scopes is admitted."
        ),
        "independence": (
            "The reviewer read the actual complete chapter, frozen "
            "protocol/evaluator/supervisor, exact scalar output, execution "
            "record and the independent hand analysis, with the existing "
            "AR/RB source owners. The reviewer inspected the proof and "
            "fixed arithmetic associations after seeing the exact result; "
            "this review is not a blinded prediction. The other analyst "
            "declares deriving the fixed result after freeze without "
            "reading exact-bounds.json. Earlier reviewer advice concerned "
            "scope, resource measurement and supervisor enforcement. "
            "The reviewer did not author the chapter, execute/import "
            "the evaluator, run a second scientific audit, compute "
            "another candidate, launch trajectories or edit maintained "
            "files. This receipt script performs metadata checks only."
        ),
    },
    "priority_assessment": {
        "recommendation": "One bounded source-entry feasibility decision before activating a new composite-identity acquisition study.",
        "rationale": (
            "The local quantitative margin now has a finite explicit "
            "budget, while retained DA/W source checkpoints already "
            "belong to the same complete law, support and structural "
            "clock. Their remaining quantitative handoff is a specific "
            "missing link in one native formation-response chain. A "
            "bounded feasibility decision can determine whether that "
            "link is affordable without immediately adding another "
            "identity or constitutive law. This is a conditional strategic "
            "preference, not a theorem of global superiority."
        ),
        "required_scope": (
            "Begin from the immutable whole DA and dynamic-W retained "
            "checkpoints and their archived producer associations. "
            "Preserve interval widths, every capacity coordinate, "
            "support, phase registration and the actual elapsed time. "
            "Specify one continuation/contraction method, target and "
            "precision/resource ceiling before evaluating anything. "
            "An exact reflected-reference continuation alone does "
            "not certify an open full-state source family: DA has "
            "uniform reference capacity, while dynamic W is nonuniform. "
            "Any full-family or evolving-capacity acquisition claim "
            "needs its own explicit transport. No midpoint substitute, "
            "equilibrium reset, uncertainty narrowing or replay of "
            "the historical producers is an acceptable shortcut."
        ),
        "stop_and_alternative": (
            "If the method only recycles the impractical sufficient "
            "RB entry/radius estimates, lacks a credible finite "
            "precision contract, or requires repeated adjustments, "
            "close that method and prioritize the preserved new "
            "composite-identity acquisition question. That alternative "
            "offers a more novel generative capability but predominantly "
            "uses sine-law antecedents; initial absence, joint identity "
            "and acquisition must be justified under its own complete "
            "law, without silently inheriting AR1's native result."
        ),
        "new_task_execution_authorized": False,
    },
    "blocking_issues": [],
    "new_scientific_executions_by_reviewer": 0,
    "new_trajectories_by_reviewer": 0,
    "actual_source_entry_certified": False,
    "physical_readiness_granted": False,
}
write_json_once(OUT / "proof-review.json", review)
print(receipt(OUT / "proof-review.json"))
