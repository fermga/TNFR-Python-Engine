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
