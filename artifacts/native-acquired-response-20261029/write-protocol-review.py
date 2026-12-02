"""Record static prospective review only; never imports or executes the evaluator."""
from pathlib import Path

from tnfr.research.artifact_io import file_receipt, write_json_once

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


def receipt(path):
    return file_receipt(path, label=path.relative_to(ROOT).as_posix())


names = ['protocol.md', 'evaluate_jet.py', 'run_evaluation.py']
contents = {name: (OUT / name).read_text(encoding='utf-8') for name in names}
assert 'detached reference algebra' in contents['protocol.md']
assert 'Prior locality reasoning' in contents['protocol.md']
assert 'timeout=60' in contents['run_evaluation.py']
assert 'execution-started.json' in contents['run_evaluation.py']
for name in ('exact-jet.json', 'execution-started.json', 'evaluation-execution.json'):
    assert not (OUT / name).exists(), name

payload = {
    'schema': 'tnfr.native-acquired-response-protocol-review.v1',
    'verdict': 'PASS',
    'independent': True,
    'author': '/root',
    'reviewer': '/root/admission_guard',
    'reviewed_files': [receipt(OUT / name) for name in names],
    'review_scope': 'Static source and F1-F4 admission before freeze; no evaluator execution or second-order contrast calculation.',
    'assessments': {
        'fixed_candidate': (
            'The actual protocol declares only the x+=epsilon*e_0 intervention and '
            'the x_5-x_7 observation on the labeled two-C5 graph with bridges '
            '(0,5),(1,6). Both organizational comparisons use DA1 with kappa=1, '
            'e=w=1/2, beta=1 and positive mean-one capacity. There is no alternate '
            'probe, topology, coefficient or order scan. The reference twist is '
            'the DA3 orbit, not a separately rotated or reset reached state. '
            'Only the dynamic W/RB branch is used for consensus. The declared '
            'per-source unprobed continuation separates probe effect from '
            'intrinsic relaxation; it is not an assumed zero baseline.'
        ),
        'actual_code': (
            'Static inspection confirms exact SymPy construction of the fixed '
            '12-edge undirected Laplacian, actual degrees, consensus and aligned '
            'twist cosine Hessians and target phase metrics. The only evaluated '
            'expressions are c*A*b and c*(A*A+C*Q)*b, with their displayed '
            'transport/phase decomposition. No graph, source, trajectory, '
            'numerical derivative, integration or eigenvalue campaign is '
            'executed by this code. These are detached form/phase tangent '
            'blocks at the critical orbits. They are not a dynamic-capacity '
            'executor, a thirty-state nonlinear evaluator or jets at actual '
            'acquired states. The protocol now makes that distinction explicit '
            'and retains the full capacity law in the mathematical claim. '
            'Zero reference capacity perturbation and vanishing target '
            'crosscolumns are the declared reasons those block products '
            'suffice for this limited calculation.'
        ),
        'finite_kick_and_transfer': (
            'The output is labeled per unit epsilon and does not certify a '
            'finite nonlinear kick. The separate post-freeze derivation must '
            'establish its relation to actual finite-kick jets. A nonzero '
            'equilibrium coefficient alone will not close the acquired-state '
            'claim. The protocol requires fixed sufficiently small positive '
            'epsilon, then a common positive readout duration, followed by '
            'full-state tolerances preserving separation, regularity and '
            'recovery. All residual form, phase and evolving capacity must '
            'remain in the transfer. A common late time for suitable open '
            'source neighborhoods needs an argument from convergence and '
            'finite-transit dependence, not an unsupported uniform time for '
            'the entire prior open family. Existing capture checkpoints are '
            'not exact equilibrium initializations. No reset to a target or '
            'held-capacity replacement is admitted.'
        ),
        'symmetry_work_and_identity': (
            'The intervention is supplied and labeled, not an autonomous '
            'operator-occurrence law. Common-origin symmetries may be '
            'quotiented, while independent ring origins, port association '
            'and phase/capacity residuals remain retained. The protocol does '
            'not impose conservation of arithmetic form mean after the '
            'kick. It retains the state-dependent storage cross term '
            'rather than substituting only equilibrium kick cost. Native '
            'resultant-domain admission and full-state local recovery are '
            'required; winding or a scalar reading alone is insufficient. '
            'The one-bridge JO/FO coefficients and sine certificates are '
            'context only and do not transfer to this graph.'
        ),
        'exposure_stopping_and_budget': (
            'Prior locality reasoning about the first derivative is openly '
            'declared and is not portrayed as a reserved prediction. The '
            'second-order candidate contrast has not been evaluated by this '
            'reviewer. The frozen budget is two reference geometries, one '
            'probe/observation and derivatives through order two. Agreement '
            'through that order closes only an inconclusive jet result, '
            'not equality of whole responses. Nonzero output triggers '
            'separate sign, finite-time and actual-state obligations. '
            'The actual supervisor permits one evaluator process, uses '
            'subprocess timeout=60 and writes an immutable start record '
            'before launching, preventing a second supervised attempt. '
            'Timeout or nonzero exit is recorded as failure, with no retry '
            'or budget expansion. The evaluator requires SymPy 1.14.0, '
            'checks source receipts, uses immutable JSON output and checks '
            'the exact-result file against the 64-KiB ceiling. The '
            'supervisor is metadata/process control, not another scientific '
            'evaluation. The written hand derivation remains restricted to '
            'this same candidate and derivative order.'
        ),
        'freeze_and_gate_conditions': (
            'PASS admits these sources for the stated bounded evaluation '
            'only after root captures the actual final protocol, evaluator, '
            'supervisor and consumed dependencies in an evidence-bound '
            'freeze and associates the independent reviews. Execution must '
            'use run_evaluation.py with the admitted isolated interpreter, '
            'never bypass it by directly running the evaluator. Source '
            'changes require another review before execution. This '
            'mathematical protocol neither grants physical readiness nor '
            'broadens the four prepared prerequisite approvals. A later '
            'quantitative certificate or physical comparison requires its '
            'own admission.'
        ),
        'independence': (
            'The reviewer read the actual final three files and relevant '
            'existing DA/CS/JO scope sources. Earlier advice concerned '
            'finite-kick/jet distinctions, full-state transfer, mean/work '
            'accounting and resource enforcement. The author implemented '
            'the clarified detached-algebra language and timeout supervisor; '
            'the reviewer did not edit those scientific sources. No '
            'evaluator was imported or executed, no second-order contrast '
            'was calculated, and no new scientific proof, trajectory, test '
            'or external search was performed by this review. Local '
            'execution-start/result records were absent when this receipt '
            'was written. This is prospective admission, not a result review.'
        ),
    },
    'blocking_issues': [],
    'new_evaluator_runs_by_reviewer': 0,
    'new_trajectories_by_reviewer': 0,
    'physical_readiness_granted': False,
}
write_json_once(OUT / 'protocol-review.json', payload)
print(receipt(OUT / 'protocol-review.json'))
