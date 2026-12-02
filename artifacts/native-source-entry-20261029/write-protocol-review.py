"""Serialize prospective static source-audit review; run no endpoint audit."""
from pathlib import Path

from tnfr.research.artifact_io import file_receipt, write_json_once


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


def receipt(path):
    return file_receipt(path, label=path.relative_to(ROOT).as_posix())


names = ["protocol.md", "audit_endpoints.py", "run_evaluation.py"]
protocol = (OUT / "protocol.md").read_text(encoding="utf-8")
assert "a false exclusion predicate leaves membership unresolved" in protocol
for name in ("endpoint-audit.json", "execution-started.json", "evaluation-execution.json"):
    assert not (OUT / name).exists(), name

review = {
    "schema": "tnfr.native-source-entry-protocol-review.v1",
    "verdict": "PASS",
    "independent": True,
    "author": "/root",
    "reviewer": "/root/admission_guard",
    "reviewed_files": [receipt(OUT / name) for name in names],
    "supporting_documents_read": [
        receipt(OUT / "method-inventory.md"),
        receipt(OUT / "freeze_evaluation.py"),
    ],
    "review_scope": (
        "Prospective static admission of one exact retained-endpoint "
        "source audit after freeze. PASS does not admit numerical "
        "continuation, certify a contractive tail or establish method "
        "infeasibility. The later substantive feasibility decision "
        "remains separate from the audit process exit status."
    ),
    "assessments": {
        "fixed_object_and_sources": (
            "The protocol retains AR1 and every AR15 parameter, the "
            "actual two-bridge support, structural clock and mean-one "
            "capacity law. It names the original whole DA endpoint "
            "at 32 and the dynamic-W endpoint at 123/4 with their "
            "actual reduced coordinate orders. The code reads those "
            "specific records, checks declared clocks/dimensions, "
            "retained status/sector/step counts, the exact represented "
            "DA initial box, and W's equality to the paired result. "
            "The W candidate and dynamic step-log receipts are checked. "
            "These are source-association checks consuming previously "
            "reviewed capture premises, not a new certification of "
            "the 502 retained transit steps."
        ),
        "exact_embedding_and_uncertainty": (
            "The scalar parser uses shared exact_record and preserves "
            "authoritative rational lower/upper endpoints, checks "
            "ordering and rejects its integer-work limit. It does not "
            "convert physical quantities to float or take midpoints. "
            "The supplied inverse q/r embedding reconstructs A and B0, "
            "then every labeled form and phase coordinate on both rings. "
            "Dynamic capacity retains s,t and the reconstructed central "
            "u=5-2s-2t, with positivity checked. DA receives only its "
            "already justified exact uniform-capacity slice. Marginal "
            "intervals are outer enclosures with dependencies retained "
            "in the documented embedding; their Cartesian product is "
            "not asserted to be the exact original uncertainty set. "
            "Copy/reflection and mean-one dependencies are not replaced "
            "by a new open full-state preparation family."
        ),
        "necessary_condition_and_two_outcomes": (
            "For any common form c, full coordinate distance below "
            "delta from c*1 implies |(Bx)_0|<6*delta, since the "
            "degree-three Laplacian row has absolute sum six and "
            "annihilates the common vector. On the retained reflected "
            "embedding that coordinate is q. The code's max(0,q_lo,-q_hi) "
            "is the correct lower bound for absolute q on the whole "
            "interval. A strict lower bound above 6*delta therefore "
            "excludes the entire saved checkpoint from AR15 under any "
            "common origin. This is sufficient exclusion from a "
            "necessary condition, not a complete membership test. "
            "The final protocol explicitly states that a false "
            "exclusion predicate leaves membership unresolved. No "
            "endpoint predicate has been executed by this reviewer."
        ),
        "candidate_tail_and_missing_obligations": (
            "The single proposed method is a finite validated prefix "
            "from preserved endpoint boxes, followed by a certified "
            "contractive analytic tail to the unchanged AR15 domain. "
            "Its local guard, metric, uniform rate, norm equivalence "
            "and source handoff are explicitly unproved obligations. "
            "The current CS2 LaSalle result, DA2 local Hurwitz argument "
            "and RB6 recovery guard do not themselves supply this "
            "quantitative tail. A negative rate cannot be imposed "
            "on both neutral origin directions. The reflected six-row "
            "adapter and generic Taylor/metric kernels can provide "
            "parts of a future implementation but do not discharge "
            "these obligations or cover an open 29-dimensional family. "
            "The present audit calls none of those kernels."
        ),
        "budget_and_supervision": (
            "The current admitted work is one source-audit process "
            "with one attempt and a 60-second subprocess timeout. "
            "Each JSON source read is limited to 8 MiB and admitted "
            "exact scalar records are checked against 4096-bit "
            "numerator/denominator work limits. The code reconstructs "
            "fixed endpoint marginals and widths; it builds no new "
            "trajectory, field, matrix campaign or parameter grid. "
            "The supervisor verifies frozen source receipts before "
            "its immutable start record, records failure or timeout "
            "and exposes no retry. Only this supervisor path is "
            "authorized. The separate proposed T<=2^20, 4096-step, "
            "600-second, 512-MiB and 128-bit limits concern a future "
            "complete entry protocol. They are neither executed "
            "nor demonstrated exceeded by this audit."
        ),
        "freeze_conditions": (
            "The inspected freeze helper requires an independent PASS "
            "receipt matching these exact three source receipts, then "
            "archives the protocol/review, consumed owners and actual "
            "retained data/source associations with member verification. "
            "The freeze and archive must be created before running "
            "the supervisor with the existing isolated interpreter. "
            "Source changes require renewed review, and failed "
            "execution does not permit source narrowing or a rerun. "
            "Byte associations prove provenance, not the mathematical "
            "truth of the inherited capture/convergence premises."
        ),
        "honest_progress_and_decision": (
            "This audit can establish exact source admission and "
            "whether the necessary q test already excludes a saved "
            "checkpoint. It is not a test of a constructed tail. "
            "If a concrete tail certificate remains absent, the "
            "proper conclusion is not_admitted_missing_tail_certificate, "
            "not dynamics_failure, tail_failure, an interval-width "
            "floor, a proved resource excess or impossibility of "
            "future entry. The possible informational gain is limited "
            "and must be reported as such. Moving to the preserved "
            "composite-identity alternative can be an explicit research "
            "priority decision under the program; it cannot be "
            "presented as experimental defeat of this method or "
            "scientific evidence favoring another constitutive law. "
            "A new composition task still requires its own exact "
            "identity, initial-absence and complete-law admission."
        ),
        "independence_and_claim_limits": (
            "The reviewer read the actual protocol, auditor, supervisor, "
            "freeze helper and method inventory after the prior "
            "read-only source-owner audit. The reviewer advised the "
            "necessary-condition wording correction and the author "
            "implemented it before receipt creation. The reviewer "
            "did not author or modify the scientific sources, execute "
            "or import the auditor, calculate endpoint widths or "
            "exclusion outcomes, run continuation or retrieve external "
            "evidence. No execution/start/result files existed when "
            "this prospective review was written. Historical data "
            "were previously available, so this is not described "
            "as a blinded prediction. No physical readiness or "
            "broader prepared-foundation approval is granted."
        ),
    },
    "blocking_issues": [],
    "new_audit_executions_by_reviewer": 0,
    "new_trajectories_by_reviewer": 0,
    "continuation_or_tail_execution_admitted": False,
    "source_entry_certified": False,
    "method_infeasibility_proved": False,
    "physical_readiness_granted": False,
}
write_json_once(OUT / "protocol-review.json", review)
print(receipt(OUT / "protocol-review.json"))
