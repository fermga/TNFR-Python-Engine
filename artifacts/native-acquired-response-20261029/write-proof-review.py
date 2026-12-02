"""Record an independent proof review using metadata checks only."""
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
assert receipt(ROOT / freeze["independent_protocol_review"]["path"]) == freeze["independent_protocol_review"]

exact = json_loads((OUT / "exact-jet.json").read_bytes())
execution = json_loads((OUT / "evaluation-execution.json").read_bytes())
started = json_loads((OUT / "execution-started.json").read_bytes())
assert exact["source_freeze"] == receipt(freeze_path)
assert started["source_freeze"] == receipt(freeze_path)
assert execution["exact_result"] == receipt(OUT / "exact-jet.json")
assert execution["log"] == receipt(ROOT / execution["log"]["path"])
assert execution["passed"] is True and execution["exit_code"] == 0
assert execution["timed_out"] is False and execution["retries"] == 0
assert execution["timeout_seconds"] == 60
assert execution["wall_seconds"] < 60
assert exact["maximum_derivative_order"] == 2
assert exact["new_trajectories"] == exact["historical_producer_replays"] == 0

names = [
    "chapter-draft.md", "protocol.md", "evaluate_jet.py", "run_evaluation.py",
    "exact-jet.json", "evaluation-execution.json", "hand-analysis.md",
]
source_names = [
    "theory/nodal/NATIVE_FOUNDATIONAL_ACCOUNT.md",
    "theory/nodal/RELATIONAL_EXCHANGE_ADMISSION.md",
    "theory/nodal/RELATIONAL_RECOVERY_AND_INTERACTION.md",
    "theory/nodal/RELATIONAL_SUPPORT_EVENTS.md",
]

review = {
    "schema": "tnfr.native-acquired-response-proof-review.v1",
    "verdict": "PASS",
    "independent": True,
    "author": "/root",
    "reviewer": "/root/admission_guard",
    "reviewed_files": [receipt(OUT / name) for name in names],
    "source_dependencies": [receipt(ROOT / name) for name in source_names],
    "evidence_associations": {
        "freeze": receipt(freeze_path),
        "prospective_review": receipt(OUT / "protocol-review.json"),
        "start_record": receipt(OUT / "execution-started.json"),
        "log": receipt(OUT / "exact-evaluation.log"),
        "all_frozen_source_receipts_match": True,
    },
    "review_scope": (
        "Substantive review of the fixed order-two finite-kick proof and its "
        "qualitative full-state acquired-response transfer, with static code "
        "inspection and retained execution/evidence association checks. No "
        "second scientific execution or alternate candidate evaluation."
    ),
    "assessments": {
        "same_complete_model": (
            "AR1 is DA1 with kappa=1 on the actual two-C5 graph with bridges "
            "(0,5),(1,6), coefficients e=w=1/2 and beta=1, positive mean-one "
            "capacity, all native channels and the regular relative-resultant "
            "domain. The DA reference supplies twist acquisition; only the "
            "dynamic W branch supplies consensus acquisition. Their finite "
            "capture checkpoints remain transit evidence, not equilibrium "
            "response preparations. The proof consumes their retained "
            "conditional convergence and CS6 full-state recovery premises. "
            "It does not transfer one-bridge JO coefficients, held-capacity "
            "trajectories or sine-law results to this comparison."
        ),
        "finite_kick_identity": (
            "At the two exact references, the phase is critical, form is "
            "uniform and capacity equals one. After the finite prescribed "
            "form kick, capacity stays uniform by its autonomous heat row; "
            "the full rows give xdot=epsilon*A*b and thetadot=epsilon*Q*b. "
            "Differentiating the form row once yields epsilon*(A*A+C*Q)*b "
            "exactly. Its phase derivative is Dg/2=C at the unchanged "
            "critical phase, and the capacity derivative contributes zero "
            "because nudot=0. Differentiating H inverse is not required for "
            "this second derivative of form. Thus AR7 is a finite-amplitude "
            "initial-time identity, not an unsupported promotion of the "
            "tangent flow to the nonlinear flow. The unprobed exact "
            "reference is stationary and the receiver reading has no "
            "instantaneous jump. No higher-order identity is claimed."
        ),
        "algebra_and_sign": (
            "The displayed local graph products use the actual four "
            "degree-three ports. The first response is 1/6 per epsilon, "
            "and the common transport curvature is -1/6. With port "
            "resultant h=1+2*gamma, the phase contribution is "
            "(h+3)/(4*pi^2*h^2). The consensus and twist substitutions "
            "give the stated positive contrast "
            "a=(10-3*sqrt(5))/(12*pi^2). Its equality to the retained "
            "symbolic expression follows directly by multiplying "
            "(10-3*sqrt(5)) by (sqrt(5)+3); positivity follows from "
            "3*sqrt(5)<10. The independent hand analysis agrees. This is "
            "a geometry-dependent response distinction under one supplied "
            "law, not a universal winding response or a physical constant."
        ),
        "finite_time_and_retention": (
            "DA2 and CS6 provide open forward-invariant attracting "
            "neighborhoods on the complete mean-one quotient. One common "
            "positive epsilon can be chosen so each reference and its "
            "kicked state lie inside its own neighborhood. For that fixed "
            "epsilon, smoothness and the positive second derivative imply "
            "a positive common finite readout duration h and the lower "
            "bound d>=epsilon*a*h^2/4. This Taylor consequence is valid "
            "without specifying a computable h. Recovery belongs to the "
            "full local organization and regular domain, not only a "
            "winding label. Common form and phase origins are the only "
            "quotients; the probe need not conserve the arithmetic form mean."
        ),
        "full_state_transfer_and_common_time": (
            "The proof fixes epsilon and h before using continuity of "
            "the full response functional to choose target neighborhoods "
            "V_j with both their probed and unprobed states inside the "
            "respective recovery domains. The d/4 error allowance per "
            "class gives strict separation greater than d/2 for arbitrary "
            "independent reached states in these neighborhoods. All form, "
            "phase and evolving-capacity residuals are included. Reference "
            "convergence gives eventual membership, so a common sufficiently "
            "late finite T exists after both capture checkpoints. Compact "
            "regular source segments and finite-transit dependence then "
            "supply nonempty open initial neighborhoods whose time-T "
            "images lie in V_j. Shrinking preserves positive mean-one "
            "capacity and each initial winding. This is a common time "
            "for the newly restricted source neighborhoods, not a uniform "
            "time for the entire earlier basin. No reached state is reset "
            "or separately aligned, and each control starts from its own "
            "exact reached state."
        ),
        "genuinely_evolving_capacity": (
            "The twist source neighborhood is open in the full mean-one "
            "leaf, so removing its uniform-capacity slice leaves a "
            "nonempty open subset. The W witness is already nonuniform "
            "and its source neighborhood can retain that property. The "
            "finite-time exponential exp(-B*t/2) is invertible, and B "
            "is invertible on the mean-zero capacity subspace. Hence "
            "both the capacity contrast vector and its derivative vector "
            "remain nonzero at every finite time. This does not require "
            "every individual nodal derivative to be nonzero. The probe "
            "does not alter capacity. The existence theorem genuinely "
            "covers dynamic capacities while making no claim that their "
            "transport is necessary for the response contrast."
        ),
        "work_and_observation": (
            "The endpoint storage exchange retains epsilon*(Bx)_0 plus "
            "3*epsilon^2/2, with the latter coefficient fixed by degree "
            "three. The cross-term bound follows from ||B*e_0||_2=2*sqrt(3) "
            "and the Euclidean relative-form norm. Thus equal amplitudes "
            "are not mislabeled equal work at arbitrary acquired states. "
            "The regional reading and intervention retain fixed labeled "
            "ports. The response is defined against each state's own "
            "unprobed continuation, so autonomous relaxation is not counted "
            "as probe effect. Storage exchange, idealized access and event "
            "occurrence are supplied structural premises, not SI energy "
            "or a derived runtime operator."
        ),
        "execution_and_evidence_boundary": (
            "The retained immutable execution record reports one "
            "successful evaluator process with exit zero, no timeout, "
            "no retries and wall_seconds=1.7990776000006008 under the "
            "60-second supervisor allowance. Its exact-result/log "
            "receipts and the freeze/start associations match, as do "
            "all current frozen source receipts. The evaluator's fixed "
            "matrix operations use SymPy 1.14.0 and only the two admitted "
            "reference geometries through order two. This evidence "
            "cross-checks detached exact algebra; it is not an executed "
            "nonlinear dynamic-capacity integrator or a trajectory "
            "certificate. Finite-kick and acquired-state validity come "
            "from the analytical argument, not exit status or matching "
            "symbolic output. No historical producer was rerun."
        ),
        "claim_limits_and_admission": (
            "PASS is conditional on the existing admitted native law, "
            "support, source/transit evidence and local recovery theorems. "
            "It supports the qualitative acquisition-response-recovery "
            "chain for these two organizations and this one fixed probe. "
            "It supplies no numerical amplitude, acquisition time, "
            "readout duration, preparation tolerance, remainder bound "
            "or observation-error budget. It does not derive source "
            "preparation, graph formation, autonomous intervention, "
            "new composite identity, unique law selection or a physical "
            "identification. Later quantitative or physical tasks need "
            "their own prospective admission. This review neither "
            "expands the four prepared prerequisite scopes nor grants "
            "physical readiness."
        ),
        "independence": (
            "The reviewer read the actual chapter draft, frozen protocol "
            "and evaluator/supervisor, retained exact output/execution "
            "record, the other reviewer's hand analysis, and the linked "
            "DA/CS/W/RB and native-law sources. The reviewer checked the "
            "fixed proof's algebra by hand after reading the result; this "
            "is not a blinded independent prediction. Earlier protocol "
            "advice concerned full-state scope, finite kicks and resource "
            "enforcement. The reviewer did not author or modify the "
            "chapter, execute/import the evaluator, run scientific "
            "tests, compute alternative responses or retrieve external "
            "sources. The receipt-writing script performs only file "
            "association checks and JSON serialization."
        ),
    },
    "blocking_issues": [],
    "new_scientific_executions_by_reviewer": 0,
    "new_trajectories_by_reviewer": 0,
    "physical_readiness_granted": False,
}
write_json_once(OUT / "proof-review.json", review)
print(receipt(OUT / "proof-review.json"))
