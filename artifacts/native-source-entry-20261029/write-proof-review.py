"""Serialize result/scope review; check associations without rerunning the audit."""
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
audit = json_loads((OUT / "endpoint-audit.json").read_bytes())
assert started["source_freeze"] == receipt(freeze_path)
assert execution["result"] == receipt(OUT / "endpoint-audit.json")
assert execution["log"] == receipt(ROOT / execution["log"]["path"])
assert execution["passed"] is True and execution["exit_code"] == 0
assert execution["timed_out"] is False and execution["retries"] == 0
assert execution["wall_seconds"] < execution["timeout_seconds"] == 60
assert audit["passed"] is True
for item in audit["sources"]:
    assert receipt(ROOT / item["path"]) == item

# Compare authoritative saved endpoint tags, without arithmetic on their values.
da = json_loads((ROOT / audit["sources"][0]["path"]).read_bytes())
w = json_loads((ROOT / audit["sources"][1]["path"]).read_bytes())
for label, original in (
    ("DA", da["certificate"]["report"]["endpoint"]),
    ("W_dynamic", w["endpoint"]),
):
    retained = audit["results"][label]["reduced_endpoint"]
    assert [{"lo": row["lo"], "hi": row["hi"]} for row in retained] == original
    assert audit["results"][label]["whole_checkpoint_excluded_from_AR15"] is True
assert audit["trajectory_evaluations"] == audit["historical_producer_replays"] == 0
prior_body = (ROOT / "theory/nodal/NATIVE_ACQUIRED_RESPONSE.md").read_text(encoding="utf-8").rstrip("\n")
draft = (OUT / "chapter-draft.md").read_text(encoding="utf-8")
assert draft.startswith(prior_body)

names = [
    "chapter-draft.md", "protocol.md", "audit_endpoints.py", "run_evaluation.py",
    "endpoint-audit.json", "evaluation-execution.json",
]
review = {
    "schema": "tnfr.native-source-entry-proof-review.v1",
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
        "input_sources": audit["sources"],
        "all_frozen_source_receipts_match": True,
        "authoritative_endpoint_tags_preserved": True,
        "previous_chapter_text_is_preserved_prefix": True,
    },
    "review_scope": (
        "Substantive review of the saved-checkpoint exclusion and the "
        "limited continuation-admission decision in section 8. The "
        "source audit is successful; the proposed prefix-and-tail "
        "method remains unadmitted for a missing quantitative certificate. "
        "No tail or source-entry impossibility is proved."
    ),
    "assessments": {
        "matched_source_and_embedding": (
            "The chapter uses the original DA four-coordinate endpoint "
            "at time 32 and the dynamic-W six-coordinate endpoint at "
            "123/4. Their 256 and 246 accepted-step associations, "
            "exact represented initial/source identities and archived "
            "producer premises are retained. The audit result's "
            "authoritative reduced lo/hi tags match the original files. "
            "The inverse q/r embedding and copied reflected node "
            "associations agree with DA/CS. DA's exact uniform capacity "
            "is not promoted to nonuniform evolution; W retains s,t "
            "and the central u=5-2s-2t. These are exact symmetric IVPs "
            "with numerical enclosures, not newly admitted full-state "
            "source families. Existing qualitative openness is preserved."
        ),
        "gauge_invariant_exclusion_proof": (
            "On the actual graph node 0 has neighbors 1,4,5, with "
            "forms -A,B0,A in the reflected embedding. Its ordinary "
            "Laplacian coordinate is therefore 3A-B0=q. The coefficient "
            "six is the absolute row sum at this degree-three port. "
            "Because B annihilates a common form shift, every state "
            "within full sup-distance delta of any constant form has "
            "|q|<6*delta. Phase origin does not affect this condition. "
            "The chapter correctly distinguishes q from complete native "
            "pressure. Thus exclusion of the whole authoritative q "
            "interval from the closed necessary band is sufficient "
            "to exclude the saved checkpoint from AR15, independently "
            "of its phase/capacity coordinates. A non-excluding test "
            "would not establish AR15 membership."
        ),
        "exact_audit_scope_and_result": (
            "The frozen code uses max(0,q_lo,-q_hi) for the exact "
            "minimum absolute value on the saved interval and tests "
            "it strictly against 6*delta. Its retained output reports "
            "exclusion for both DA and dynamic W. The reported lower "
            "bounds correspond respectively to the positive DA lower "
            "endpoint and the absolute negative W upper endpoint. "
            "All input endpoints are exact rationals; no midpoint, "
            "float response, trajectory or independent phase reset "
            "enters this predicate. The result concerns the two saved "
            "times only and says nothing about later entrance. This "
            "review did not rerun the predicate or calculate new "
            "endpoint widths."
        ),
        "correlations_and_interval_widths": (
            "The nodal arrays are explicitly outer marginal intervals "
            "constructed from the retained reduced variables. The "
            "embedding equations continue to own their correlations, "
            "especially the mean-one capacity constraint through u. "
            "Independent marginal selections are not substituted for "
            "the source set. Using authoritative q for exclusion "
            "is justified on that correlated source set, even if "
            "the separately displayed nodal marginal box is wider. "
            "The chapter correctly treats width as numerical uncertainty "
            "about an exact IVP, not an irreducible error floor. It "
            "does not rule out a later justified contraction of the "
            "entire set or omit central-capacity admission at a future "
            "terminal tolerance."
        ),
        "missing_tail_and_source_owner_scope": (
            "The component table accurately distinguishes CS2 protected "
            "capture/convergence, DA2 local Hurwitz/Lyapunov existence, "
            "RB6 explicit invariant recovery and generic validated "
            "transport tools. None of the supplied certificates "
            "jointly specifies the candidate's terminal domain, "
            "decay metric, norm equivalence and uniform nonlinear "
            "tail to delta=2^-64. The historical sufficient RB bounds "
            "do not satisfy the declared useful-budget policy; they "
            "are not necessary lower bounds. Strict contraction "
            "cannot silently remove the two exact neutral origin "
            "modes. A reflected-reference proof would still require "
            "separate off-slice transport before any open full-state "
            "source-family claim. These are precise unclosed proof "
            "obligations, not observed failures of the dynamics."
        ),
        "admission_vs_feasibility_claim": (
            "The chapter labels the proposed continuation NOT ADMITTED "
            "from the presently supplied certificates and explicitly "
            "states that the expensive prefix and tail were not "
            "executed. No evaluated tail failure or budget-excess "
            "theorem is asserted. The absolute 2^20 horizon, 4096 "
            "steps, 128-bit outward arithmetic, 600 seconds and "
            "512 MiB remain research work policies for a prospective "
            "entry method, not measured dynamical requirements. "
            "The checkpoint exclusion is a limited exact data result; "
            "the missing-tail decision is a substantive certificate "
            "inventory judgment. A successful audit exit code cannot "
            "establish either a contractive tail or its impossibility. "
            "The subsequent program priority remains a separate "
            "research decision."
        ),
        "execution_and_provenance": (
            "The retained supervisor record reports one successful "
            "audit with exit zero, no timeout, no retries and "
            "1.6055983999976888 seconds under the 60-second allowance. "
            "The start/freeze association, log and result receipts "
            "match; all 24 frozen source receipts and the archive "
            "receipt match their files. Original source records "
            "and historical archives remain associated without "
            "producer replay. These checks establish evidence "
            "integrity, not a new recertification of historical "
            "Picard/transit inequalities. The source auditor calls "
            "no native field, integrator or tail solver."
        ),
        "independence_and_preserved_results": (
            "The reviewer read the actual section-8 draft, protocol, "
            "auditor/supervisor and retained result/execution records, "
            "using the source-owner audit and original endpoint "
            "associations. The previously reviewed chapter text "
            "is preserved as its prefix. Earlier advice clarified "
            "the unilateral necessary-condition test and the distinction "
            "between missing admission and method refutation; the "
            "reviewer did not author or edit the chapter. No second "
            "endpoint audit, new scientific arithmetic, trajectory, "
            "tail evaluation or external retrieval was performed "
            "by this reviewer. The receipt script only checks hashes, "
            "record identities and text preservation. The valid "
            "qualitative acquisition and quantitative local response "
            "results are retained. No new source entry, formation "
            "evidence, physical readiness or prerequisite expansion "
            "is granted."
        ),
    },
    "blocking_issues": [],
    "source_audit_result_approved": True,
    "continuation_admission_decision": "not_admitted_missing_tail_certificate",
    "source_entry_certified": False,
    "tail_evaluated": False,
    "method_infeasibility_proved": False,
    "new_audit_executions_by_reviewer": 0,
    "new_trajectories_by_reviewer": 0,
    "physical_readiness_granted": False,
}
write_json_once(OUT / "proof-review.json", review)
print(receipt(OUT / "proof-review.json"))
