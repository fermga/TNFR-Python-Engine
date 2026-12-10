# Research archive and recovery index

The [research program](../../RESEARCH_PROGRAM.md#research-current-question)
owns the current question; the [theory catalog](../../README.md) owns current
definitions. This directory holds no archived source: it is the index for
recovering retired material from Git history. A retired narrative is not
current authority and reopens no campaign.

<a id="recovery-records"></a>
## Recovery records

On 2026-11-06 the [retention policy](../../../AGENTS.md) retired material that
no active question consumes: frozen evidence of secondary campaigns under
`docs/assets/`, the consumed formed two-port attempt, the archived
factorization lab and primality adapters, historical captures and cleanup
manifests formerly kept here, secondary chapters without a maintained
implementation, and the tests, producers and research modules that served only
them. Everything is recoverable from commit `279054b8694a9bf5fd3a7e67da65847a3e36d749`
(tag `pre-retirement-2026-11-06`):

```sh
git show 279054b8694a:<path> > <file>
git checkout pre-retirement-2026-11-06 -- <path>
```

Use a binary-safe writer when recovering frozen bytes. Maintained documents link
retired sources by permalink to that commit. Earlier retirements, with their
revisions, blobs and hashes, are listed in the
[previous version of this index](https://github.com/fermga/TNFR-Python-Engine/blob/279054b8694a9bf5fd3a7e67da65847a3e36d749/theory/research/archive/README.md#recovery-records).
A recovery record is a receipt, not evidence that a former claim is correct.

On 2026-12-01 the same policy retired the completed
[engine maintenance log](https://github.com/fermga/TNFR-Python-Engine/blob/4160b01ccd293ff710b42ac6c50017b49211db22/docs/guides/ENGINE_OPTIMIZATION_PLAN.md)
and five engine modules that no maintained code, test or document consumed:
`physics/calibration.py`, `physics/patterns.py`, `operators/structural_units.py`,
`riemann/telemetry.py` and `utils/fast_diameter.py` under `src/tnfr/`, together
with the four regression constants that only the first of them read. All are
recoverable from commit `4160b01ccd293ff710b42ac6c50017b49211db22`. The audited
engine routes keep their contracts in the [API](../../../docs/API_CONTRACTS.md)
and [event](../../../docs/contracts/OPERATOR_EVENTS.md) owners.

<a id="scope-reduction-2026-12-01"></a>
On the same date the tree was reduced to what concerns the structure and
dynamics of the paradigm directly. The lines below were retired together with
their chapters, evidence, producers and tests, and wait until that base is
developed:

- the normalized-sine comparison: formed classes, pair and replica studies,
  contact, observation and inference, with the sine contracts and guides under
  `docs/` and the eleven-node receiver study formerly archived here;
- organized source ports, the maintained-parent and child hierarchy studies,
  collective winding and contact response, collective maintenance and assembly;
- localized transport, the variational, gauge, symplectic and metriplectic
  auxiliary models, and the observational-interface application;
- physical correspondences, arithmetic, number-theory and Riemann studies, the
  parked research chapters and `applications/`;
- the engine packages that only those lines used (`riemann`, `factorization`,
  `primality`) and engine modules that nothing reached (`parallel`, `sparse`,
  `multiscale`, `visualization`, `services`, `recipes`, the n-body and FFT
  dispatch modules and four compatibility shims);
- inside kept engine modules: the phase-information readers of the sine and
  cubic source comparison (`physics/phase_response.py`), the inspection and
  restoration adapters of the retired freeze formats
  (`research/frozen_source.py`, `scripts/restore_frozen_source.py`) and the
  particle labels of the winding read-out (`physics/emergent_particles.py`);
- engine helpers that no path consumed: the query, command and parallel
  validation modules of `security/`, the service container of `core/` and the
  interactive validator of `cli/`.

Everything is recoverable from commit `4160b01ccd293ff710b42ac6c50017b49211db22`:

```sh
git show 4160b01ccd29:<path> > <file>
git checkout 4160b01ccd29 -- <path>
```

Maintained documents link those sources by permalink to that commit. Reopening
a line restores its chapter, modules, tests and evidence together, adds the
chapter to `theory/research_catalog.json` and passes the
[selection rule](../../RESEARCH_PROGRAM.md#research-selection). Four generated
compatibility pages remain under `theory/` only because the frozen
[foundational account](../../nodal/NATIVE_FOUNDATIONAL_ACCOUNT.md) links those
retired chapters.

<a id="engine-facades-2026-12-01"></a>
Later the same day the engine lost seven facades that no engine path, script,
example or maintained document consumed: the sequence and distributed FFT
facades (`dynamics/advanced_fft_arithmetic.py`, `dynamics/distributed_fft.py`,
`dynamics/fft_backend.py` and `engines/computation/unified_fft_engine.py`),
the emergent integration engine (`dynamics/emergent_integration_engine.py` and
`engines/integration/`) and the unified cache orchestrator
(`dynamics/unified_mathematical_cache_orchestrator.py`), all under `src/tnfr/`,
with their tests and the sixteen operational constants that only they read.
Thirty-two further constants that no path read left `constants/canonical.py`
and `constants/operational.py`, together with the placeholder
`TNFRNetwork.visualize`, which always raised. All of it is recoverable from
commit `b045dd8b475cb571a79c13cc6bd19b8c376fe359`, the last one that holds it:

```sh
git show b045dd8b475c:<path> > <file>
```

<a id="temporal-ordering-telemetry-2026-12-02"></a>
On 2026-12-02 the experimental telemetry of an earlier use of the name U6,
for temporal spacing, was retired because no engine path consumed it and U6
names the structural-potential monitor: `src/tnfr/operators/metrics_u6.py`
(a relaxation snapshot that observed no trajectory, an accumulation factor and
a bifurcation index), `src/tnfr/utils/topology.py` (a normalized-Laplacian
spectrum, its Fiedler value and the empirical factor `k_top`), their test and
three `K_TOP` constants. The opt-in spacing diagnostic of the word validator
(`GrammarValidator.validate_temporal_ordering` and its flag `experimental_u6`,
in `src/tnfr/operators/grammar_core.py`) went with them. They are recoverable
from the same commit `b045dd8b475cb571a79c13cc6bd19b8c376fe359`.

<a id="unconsumed-source-2026-12-04"></a>
On 2026-12-04 three source items that no engine path, test or document
consumed were retired: `src/tnfr/physics/spectral_metrics.py` (a variance of
capacities over a neighborhood, a spectral kurtosis and a suite of both, with
the two helpers of `src/tnfr/physics/vectorized_ops.py` that only it called;
its text called the first a promoted standard metric, which no owner states),
the compatibility package `src/tnfr/sequencing/` (it forwarded
`AdvancedPatternDetector` from `tnfr.operators.patterns`) and the package
`src/tnfr/engines/constants/` (it re-exported `tnfr.constants.operational`
inside the engines namespace). They are recoverable from commit
`8dbbcb7108bd99b87a7388f5fb678be48744ef21`.

<a id="operator-studies-2026-12-04"></a>
Later the same day the owner decided to retire, block by block, the operator
studies of the formalization that precedes the
[floor rule set](../../FLOOR_EMISSION_ORGANIZATION.md). The engine, its
contracts, the foundation chapters, the glossary and the pillar evidence stay.
The engine mechanisms that those studies introduced stay as well wherever a
selector, the Mutation gate or a network stage consumes them, with the tests
of their contracts.

The first block holds five chapters: finite-duration Emission and native
source competition (`theory/EMISSION_EPISODES.md`), the synthesis of
Contraction and Reception with its pooled recovery clocks
(`theory/NUL_SYNTHESIS.md`), autonomous occurrence and pulse closure
(`theory/nodal/OPERATOR_PULSE_CLOSURE.md`), Coupling between connected
organizations with the ring-loss evaluation (`theory/COUPLING_COMPOSITION.md`)
and the post-birth participation of Recursivity
(`theory/REMESH_STRUCTURE_AND_MEMORY.md`). With them went eleven research
modules that only they used (the pooled and directed receipt clocks and the
delayed and resonance Coupling laws of `src/tnfr/research/`), four opt-in
stage modules of `src/tnfr/operators/` that no engine path consumed
(`reception_return`, `retained_reception`, `retained_emission` and
`retained_synthesis`), the test files that were their evidence and the
entries of those tests in `tests/consumed_trajectories.txt`.

The second block holds four chapters: the pressure feedback of
Self-organization (`theory/THOL_PRESSURE_FEEDBACK.md`), its birth, transport
and regional audits (`theory/THOL_BIRTH_AND_TRANSPORT.md`), the native
collective calculus with the feasibility study of a native Mutation
(`theory/NATIVE_COLLECTIVE_CALCULUS.md`) and the aggregate operators
(`theory/NATIVE_AGGREGATE_OPERATORS.md`). With them went seven research
modules (`recorded_support` and the six private modules of that feasibility
study), `src/tnfr/physics/selector_symmetry.py`, thirty benchmarks (the
producers and audits of Self-organization and the producers that imported
their helpers), the test files that were their evidence and the frozen
record `docs/assets/native_mutation_joint_source/`.

The chapters of the native relational flow, of forced support and of form
and phase were examined and stay: engine paths, contracts and glossary
entries that remain name them as their owners.

Both blocks are recoverable from commit
`984bdd57ad7477991e1181bb669f63a24d1f47e1`:

```sh
git show 984bdd57ad74:<path> > <file>
```

Maintained documents link those sources by permalink to that commit. One more
generated compatibility page, `theory/nodal/OPERATOR_PULSE_CLOSURE.md`,
remains because the frozen foundational account links it.

<a id="unconsumed-helpers-2026-12-05"></a>
On 2026-12-05 fourteen source modules that no engine path, chapter, guide,
script or linked test consumed were retired, with the seventeen test files
that covered them alone and the test functions that exercised them in five
shared files:

- a cache optimizer, a spectral fusion engine and a centralization diagnostic
  (`dynamics/advanced_cache_optimizer.py`, `dynamics/spectral_structural_fusion.py`
  and `dynamics/emergent_centralization.py`);
- the cycle scoring of token sequences and the strategy scaffolding
  (`operators/cycle_detection.py` and `operators/strategies/`);
- the executor of carried remainders and its exact observers
  (`operators/nodal_remainder_runtime.py`, `physics/nodal_remainder.py` and
  `physics/binary64_nodal_flow.py`);
- the forecast and calibration helpers of a restricted transport comparison
  (`validation/nodal_prediction.py`, `validation/p2_transport.py` and
  `physics/p2_transport_reference.py`).

All of them lived under `src/tnfr/`. Twenty-nine constants that only they read
left `constants/operational.py` and `constants/canonical.py`. Twenty-one other
modules outside the import closure of the engine were examined and stay,
because a guide, a contract, a chapter, a linked test or the distribution check
names them. The retired files are recoverable from the same commit
`984bdd57ad7477991e1181bb669f63a24d1f47e1`.

<a id="earlier-formalization-2026-12-10"></a>
On 2026-12-10, after the canon was refounded on the
[pulse law](../../PULSE_FOUNDATIONS.md), the owner decided to retire by
blocks the parts of the earlier formalization that the
[refoundation plan](https://github.com/fermga/TNFR-Python-Engine/blob/482ac4ed1474316585e86f050dc87189a49d40df/theory/CANON_REFOUNDATION.md#refoundation-record)
lists.
Each block leaves with its tests, and the plan records what was checked.

The first block holds the adaptive services, supplied controllers that chose
an operator or a word for one node from configured thresholds: the feedback
loop, the homeostasis, the learning system, the metabolism and the adaptive
selector of sequences (`dynamics/feedback.py`, `dynamics/homeostasis.py`,
`dynamics/learning.py`, `dynamics/metabolism.py` and
`dynamics/adaptive_sequences.py` under `src/tnfr/`) with the facade that
joined them (`sdk/adaptive_system.py`), their names in `tnfr.dynamics` and
`tnfr.sdk`, six constants that only the feedback loop read and three test
files. They are recoverable from commit
`3c0e49ebdad586c0d615599e181f1001606a31f8`:

```sh
git show 3c0e49ebdad5:<path> > <file>
```

The second block holds the package `src/tnfr/engines/` and what served it
alone: the self-optimizing engine, the spectral graph-dynamics engine, the
nodal optimizer, the optimization orchestrator and the unified backend of
`src/tnfr/dynamics/` (`self_optimizing_engine.py`, `fft_engine.py`,
`nodal_optimizer.py`, `optimization_orchestrator.py` and
`unified_backend.py`), the SDK helpers of `src/tnfr/sdk/self_opt.py`, the
scripts `run_self_optimization.py` and `run_self_opt_validation.py` with
their test data, the advisory functions of the field owner and of the
telemetry emitter, four methods of the fluent SDK, thirty-two tuning
constants and the test files that were their evidence. They proposed a
strategy from configured scores, and no measured execution path applied one.
The block is recoverable from the same commit.

The plan closed on the same day, with two blocks retired and four kept for
what consumes them
([architecture](../../../ARCHITECTURE.md#earlier-formalization-retained)),
and left the tree as its first lines said that it would. The file
`theory/CANON_REFOUNDATION.md`, with the reasons, the pre-study, the record
of its eighteen steps, the independent review and the closing
verification, is recoverable from commit
`482ac4ed1474316585e86f050dc87189a49d40df`.

<a id="remesh-historical-claims"></a>
### REMESH claim ledger

The former REMESH §19 claim ledger is recoverable in
[`REMESH_INFINITY_DERIVATION.md` at revision `a5ff1882`](https://github.com/fermga/TNFR-Python-Engine/blob/a5ff1882a488667ea818f79bbbe7a989ca5d23f1/theory/REMESH_INFINITY_DERIVATION.md#19-historical-claim-ledger),
blob `c53b36b5bce032d33d3967c6f1922a97562de5bf`. The
[maintained REMESH owner](../../REMESH_INFINITY_DERIVATION.md) retains the
runtime, companion and cyclic-filter models, their proofs and open boundaries.

<a id="four-foundation-source-audit"></a>
### Historical source audit for the foundational stages

The original manuscript mixes derivative, distance and response meanings; the
[dimensional correction](../../FUNDAMENTAL_THEORY.md#25-dimensional-consistency-and-structural-activity)
owns the remedy, and earlier Banach/irreducibility assertions are not foundation
proofs. The audit identifiers are in the
[previous index](https://github.com/fermga/TNFR-Python-Engine/blob/279054b8694a9bf5fd3a7e67da65847a3e36d749/theory/research/archive/README.md#four-foundation-source-audit).

<a id="benchmark-instrument-cleanup-2026-09-27"></a>
<a id="foundation-reassessment-2026-09-20"></a>
### Earlier cleanups

The 2026-09-20 foundation reassessment and the 2026-09-27 benchmark cleanup are
described in the [previous index](https://github.com/fermga/TNFR-Python-Engine/blob/279054b8694a9bf5fd3a7e67da65847a3e36d749/theory/research/archive/README.md#retained-boundaries-and-replacements);
their manifests were retired on 2026-11-06 with this archive.
