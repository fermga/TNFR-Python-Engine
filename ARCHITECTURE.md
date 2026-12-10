# TNFR Python Engine Architecture

**Python Engine 0.0.5**

This reference maps implementation responsibilities and execution boundaries.
Start with the object's [state and execution boundary](#objects-state-and-execution),
choose its [public interface](#public-api) and
[execution path](#relational-execution-and-observation-dependencies), then use
the implementation owners below. Mathematical definitions and proofs belong to
[theory](theory/README.md); detailed admission and mutation guarantees belong
to [API contracts](docs/API_CONTRACTS.md). [AGENTS](AGENTS.md) owns contributor
instructions.

## Objects, state and execution

An organized mathematical object is represented by admitted nodal or collective
state, its constituent and boundary relations, a complete law and an identity
criterion. Its implementation can span a graph, a model declaration and scoped
reports; there is no universal report or Python wrapper that makes every
organization a node of the full operator runtime.

The reference law of the canon is the pulse law, owned by `tnfr.pulse`
([foundations](theory/PULSE_FOUNDATIONS.md)). Its object is a medium: units,
each joined to a held sink, with the pairs that can relate. `prepare_medium`
builds it in the canonical chart. The law has two executions that write one
record of events. `run_pulse` runs the set as it stands with its
emissions and its exchange as registered stages of the engine, under the
live grammar, and
`run_pulse_exact` runs it in closed form on the exact kernel, with no stage
and no step of the flow. `tnfr.pulse.readers` read from that record and
from the graph what the law does not store: the nodal balance, the
structural frequency, the stage, the cut into parts, the coherence held on
the relations and the word of every unit. `tnfr.pulse.language` names the
occurrences of a run as operators and reads the registered grammar on its
words. The interfaces below belong to the earlier formalization, whose
models stay declared and conditional.

`Network` provides access to graph-owned state and selected execution methods.
For the introductory native object, `RelationalExchangeModel` declares the
joint law, `relational_cycle_capture` assesses recovery and `step_relational`
commits a finite form/phase step. More specialized collective constructions use
their mathematical owners and detached reports. The
[regional workflow guide](docs/guides/REGIONAL_AND_RELATIONAL.md) routes them
without replacing their laws or importing an unrelated execution path.

Keep three boundaries explicit when extending an object study: state sufficient
for its response, transformations admitted on that state, and observations of
the resulting behavior. Collective means or identity labels do not automatically
close a law. Requested operator actions require live targets and grammar
context; their availability does not select their occurrence. The
[collective readiness contract](theory/EMERGENT_ONTOLOGY.md)
owns these mathematical obligations.

## Implementation owners

| Concern | Source of truth |
| --- | --- |
| Contributor and agent instructions; six invariant identifiers | [AGENTS.md](AGENTS.md) |
| Foundation record | [Research program](theory/RESEARCH_PROGRAM.md#foundational-pillars) owns criteria/activity; [foundation record](theory/research_prerequisites.json) owns evidence associations; [checker](scripts/check_research_prerequisites.py) verifies their integrity in documentation CI. This is an evidence record, not a physical theorem, runtime law or task gate. |
| Mathematical definitions, derivations and scientific scope | [Theory catalog](theory/README.md) |
| Reference law of the canon | [`pulse/law.py`](src/tnfr/pulse/law.py) runs the set as it stands and owns its numbers; [`pulse/emission.py`](src/tnfr/pulse/emission.py), [`pulse/resonance.py`](src/tnfr/pulse/resonance.py) and [`pulse/domains.py`](src/tnfr/pulse/domains.py) own its rules; [`pulse/kernel.py`](src/tnfr/pulse/kernel.py) runs it in closed form, with no stage; [`pulse/record.py`](src/tnfr/pulse/record.py) is the record that the two executions write; [`pulse/readers.py`](src/tnfr/pulse/readers.py) reads what the law does not store and [`pulse/language.py`](src/tnfr/pulse/language.py) the words of a run. [Pulse foundations](theory/PULSE_FOUNDATIONS.md) own the definitions |
| Operator channel, scale and postcondition | [`operator_contracts.py`](src/tnfr/operators/operator_contracts.py) |
| Operator-role derivation | [`physics_derivation.py`](src/tnfr/config/physics_derivation.py) |
| Grammar specification | [`grammar_canon.py`](src/tnfr/operators/grammar_canon.py) |
| Grammar validation facade | [`grammar.py`](src/tnfr/operators/grammar.py) |
| Structural constants and operational defaults | [`constants/`](src/tnfr/constants); mathematical status in the parameter foundations |
| Sense Index measurement and selector thresholds | [`sense_index.py`](src/tnfr/metrics/sense_index.py) computes node readings; [`selector_thresholds.py`](src/tnfr/config/selector_thresholds.py) resolves the configured decision thresholds |
| U3 admission limits and phase-neighbor selection | [`_phase_gate.py`](src/tnfr/operators/_phase_gate.py) |
| Resonance capacity proposal and identity predicates | [`_resonance_identity.py`](src/tnfr/operators/_resonance_identity.py) |
| Configured capacity rails where operators write capacity | [`_capacity_rails.py`](src/tnfr/operators/_capacity_rails.py); [contract](docs/contracts/OPERATOR_EVENTS.md#capacity-rails-at-the-write-boundary) |
| Nodal pressure computation | [`dnfr.py`](src/tnfr/dynamics/dnfr.py) |
| Numerical nodal rate and integration | [`dynamics/canonical.py`](src/tnfr/dynamics/canonical.py) evaluates the represented product. [`integrators.py`](src/tnfr/dynamics/integrators.py) advances the selected law. |
| Runtime invocation ordinals | [`_runtime_steps.py`](src/tnfr/_runtime_steps.py); separate from physical time, operator counts and retained metric samples |
| Represented-real scalar admission | [`_exact_time.py`](src/tnfr/_exact_time.py), reused by clocks, phases, rates and operator gates |
| Signed scalar EPI admission | [`types.py`](src/tnfr/types.py), validating raw scalars and serialized components before BEPI coercion; shared by standard and optimized execution |
| Finite matrix products, differences and norms for reductions | [`physics/_finite_linear_algebra.py`](src/tnfr/physics/_finite_linear_algebra.py); quotient and morphism checks preserve finite-range failures |
| Nodal rate prediction, held-step comparison and acceleration history | [`operators/nodal_equation.py`](src/tnfr/operators/nodal_equation.py) owns `compute_expected_depi_dt`, `validate_nodal_equation` and `observe_structural_acceleration` |
| Optional THOL preconditions and threshold resolution | [`preconditions/self_organization.py`](src/tnfr/operators/preconditions/self_organization.py), [`_thol_config.py`](src/tnfr/operators/_thol_config.py) |
| Public THOL birth proposals | [`self_organization.py`](src/tnfr/operators/self_organization.py) |
| All-node THOL eligibility and explicit finite dispatch | [`self_organization_selection.py`](src/tnfr/operators/self_organization_selection.py) |
| Simultaneous stage execution and graph transactions | [`network_stage.py`](src/tnfr/operators/network_stage.py) |
| Structural field implementations and public facade | [Field ownership and observation scope](#structural-fields-and-scope) |
| Regional/relational observations, proof adapters and retained evidence | [Dependency map below](#relational-execution-and-observation-dependencies) |
| Coherence and equilibrium kernel | [`common.py`](src/tnfr/metrics/common.py) |
| Public high-level API | [`sdk/simple.py`](src/tnfr/sdk/simple.py) |
| JSON decoding and atomic file writes | [`utils/io.py`](src/tnfr/utils/io.py); one strict JSON value policy shared by configuration and SDK readers |
| JSON report I/O | [`sdk/utils.py`](src/tnfr/sdk/utils.py); delegates to shared decoding/writing, also used by the CLI and fluent `save()` |
| Research artifact records and byte integrity | [`research/artifact_io.py`](src/tnfr/research/artifact_io.py); exact tagged records, bounded reads/hashes, receipts, ZIP inventory and exclusive creation; scientific admission remains with each consumer |
| Archived-source drift | [`research/frozen_source.py`](src/tnfr/research/frozen_source.py); names archived members a working tree no longer reproduces modulo CRLF/LF, without restoring a revision or certifying a runtime |
| Model-specific research instruments | [Theory-to-execution map](theory/THEORY_TO_EXECUTION.md) connects model-specific claims, instruments and tests |
| Configured validation orchestration | [`validation/validator.py`](src/tnfr/validation/validator.py); fresh checks, shared input/precondition owners and explicit runtime clamp effects |
| Buffered event storage | [`telemetry/unified_telemetry_system.py`](src/tnfr/telemetry/unified_telemetry_system.py); shared capture/flush path using `utils.io` atomic writes |

These are implementation responsibilities. The [documentation ownership map](docs/README.md)
identifies the single maintained guide for each responsibility.

The `tnfr.physics` public namespace resolves its exports on first access.
One ordered owner map supplies `__all__`, discovery through `dir()` and lazy
dispatch; resolved names are the actual owner objects, not proxies. Importing
one field or observer therefore does not eagerly load unrelated research and
runtime certificates. Direct module imports retain their own dependencies.
The [facade controls](tests/physics/test_physics_facade_imports.py) check cold
imports, public object identity and discovery independently of timing.
The generated [typing facade](src/tnfr/physics/__init__.pyi) re-exports those
same owners for static analyzers. Its
[generator](scripts/generate_physics_stub.py) reads the runtime map without
importing the package; the [testing guide](TESTING.md#code-quality-and-documentation-checks)
owns regeneration and drift checks.

The core dependencies declared in `pyproject.toml` include NumPy, SciPy and
NetworkX. Individual consumers retain availability checks and fallback behavior;
acceleration backends are optional.

## Nodal execution flow

The reference law runs as a loop of its own, on the shared kernel and the
registered stages:

```mermaid
flowchart TD
    M[Medium: units, sinks, pairs and the numbers of the law] --> K[Flow of the form row on the shared RK4 kernel]
    K --> T{A unit reaches its floor on pressure}
    T --> A[Emission stage on every unit at its level, and on those that it brings there]
    A --> W[Write of the relations of the pairs with an emitter]
    W --> X[When the instant has closed: Expansion and Coherence on the units that rise, Silence on the emitters]
    X --> K
    X -.-> R[Readers: balance, frequency, stage, parts, coherence, words]
```

No selector, phase coordination or adaptation of capacity takes part in it.
The stored phase is written from the stage of a unit, and the pressure is
computed with its form term alone.

The general operator runtime of the earlier formalization composes the
following configured operations. The diagram
does not assert that their laws or invocation schedule emerge from one another.

```mermaid
flowchart TD
    A[Graph, configuration and integrator] --> P[Preflight built-in policy and integrator settings]
    P --> B[Refresh pressure and optional Si]
    B --> G[Optional glyph selection and execution]
    G --> C[Integrate held post-glyph pressure]
    C --> D[Phase coordination]
    D --> E[Capacity adaptation using retained pressure and Si]
    E --> F[History, optional REMESH, validators and callbacks]
    F -.-> R[Metrics, tetrad and reports under their declared mutation scope]
```

1. Nodes retain signed form, capacity, circular phase, pressure and consumed history.
2. `tnfr.dynamics.dnfr` computes the configured pressure channels. The EPI
   channel realizes random-walk graph diffusion; other channels retain their
   documented circular, capacity, and topology semantics.
3. `tnfr.dynamics.integrators` advances the declared nodal row. Optional Gamma
   is an additive rate source, separate from the unforced product. Rate/history
   evidence depends on the selected execution path.
4. `tnfr.metrics` and `tnfr.physics` compute coherence, equilibrium, the tetrad,
   conservation diagnostics, auxiliary spectra and other read-outs.
5. Grammar-aware sequence and runtime paths enforce word policies and live
   checks. Direct glyphs, public classes and atomic stages have distinct
   secondary effects; a low-level map is not a full sequence certificate.
   Coupling and Resonance retain their path-specific circular U3 checks.

[`runtime.step`](src/tnfr/dynamics/runtime.py) preflights built-in selector,
capacity and phase policies; the default integrator preflights its numerical
parameters. Consumption-time admission still applies, and arbitrary callbacks
or custom integrators do not acquire transaction guarantees from preflight.
With `apply_glyphs=False`, selector construction is skipped.

Built-in selectors share a graph-bound metric snapshot and decision kernel
across scalar, vector and worker paths. Engine batches release their snapshots
on success or failure; manual preparation remains fixed until refreshed or
cleared. The default selector reads stored Si and normalizes pressure across
the graph. Capacity enters the measured index through its own graph-wide
maximum when `compute_Si` runs. A directly offered batch uses the values it
finds. The ordinary runtime refreshes pressure and, with `use_Si=True`,
computes Si before preparing the batch.

Selection occurs at each outer call's left boundary; integrator subdivision
does not add decisions. The capacity gate reads retained pressure and Si after
integration and phase coordination. Changing those decision times or refreshing
inputs at another boundary changes the supplied hybrid model; see
[native selector timing and inputs](theory/NATIVE_OPERATOR_DYNAMICS.md).

### Foundational integration boundaries

Shared admission precedes materialization, caching and arithmetic:
`_exact_time.py` admits represented real values, `types.py` signed scalar form,
and `alias.py` authoritative attribute access. Each consuming law declares
required coordinates and defaults. The
[parameter ledger](theory/NODAL_PARAMETER_FOUNDATIONS.md)
classifies units and thresholds; a diagnostic policy does not select a law.

Pressure and integration keep distinct owners. Graph/dense pure-EPI paths use
`mathematics/_neighbor_differences.py`; unique-neighbor phase, capacity and
degree channels retain their separate support semantics. The integrator
preserves the registry's live Gamma source in addition to the nodal product.
`dynamics/structural_clip.py` owns numerical clipping policy. The numerical
row can round a nonzero product to zero. The rate diagnostic and the optional
held-step comparison reject that underflow, which matters when claiming exact
stationarity. Comparing a supplied endpoint assumes held inputs over the
declared duration. Operator jumps and timestamped history have their own
evidence. [Rate and interval contracts](theory/NODAL_PARAMETER_FOUNDATIONS.md#capacity-identification-by-pressure-intervention)

Rebuildable caches retain their mutation scope. `utils.cache.edge_version_cache`
checks ordered support, node/parallel-key identity and raw `weight`/`length`
channels, including direct edits that leave graph size unchanged. Its scalar
edge check costs O(V+E); other state dependencies belong to the consumer key
or invalidation contract. Graph views compute afresh and concurrent mutation
during a read is unsupported. `utils/unified_cache.py` owns LRU storage and
callbacks; established names in `utils.cache` remain aliases.

Field and metric consumers share the owners in
[structural fields](#structural-fields-and-scope). Invalid authoritative values
cannot be hidden by a cache or another alias, and unavailable observations do
not become zero or a passing verdict. Higher precision does not guarantee
identical rounded decisions at strict thresholds.

### Relational execution and observation dependencies

The repository exposes distinct execution and evidence paths. Reusing state
admission, a coefficient container or an arithmetic kernel does not select the
same complete law.

| Path | Entry point | Execution boundary |
| --- | --- | --- |
| Operator-word studies | `StudySpec` / `run_study`, `Network.evolve` | Registered words execute through shared atomic stages; cycles count complete words. |
| Configured nodal runtime | `runtime.step` | Pressure refresh, optional selection, integration and later phase/capacity updates follow the schedule above. |
| Native relational law | `Network.relational_exchange`, `Network.step_relational` | `dynamics/relational.py` owns the neighbor-resultant Arg field and atomic Euler step. |
| Supplied observations or linear models | Regional, sample-jet and exact linear-observation functions | The caller supplies the observation map, input law or error premises; a reader does not create them. |

Native `phase_domain` values (`acute`, `positive_resultant`, `regular`) select
admission domains for the **same native law**. The
[execution contract](docs/contracts/relational/RELATIONAL_EXECUTION.md#conditional-relational-execution)
owns the exact domains.

Coefficient admission has one base owner:
`dynamics/relational.py::_relational_model_coefficients`. The constructor
normalizes weights once; later readers validate the stored coefficients without
renormalizing them. Each consumer retains its stronger loss, capacity and
numerical-budget premises.
`_exact_time.py` distinguishes exact rational admission from finite represented
materialization; a consumer that requires a float must reject nonzero values
lost in that conversion.

#### Shared observation and proof kernels

| Owner | Responsibility and dependency |
| --- | --- |
| [`physics/form_geometry.py`](src/tnfr/physics/form_geometry.py) | Stored-pressure regional contrasts, Gram geometry and conditional affine closure; `Network.regional_form` delegates here. |
| [`physics/source_relative_form.py`](src/tnfr/physics/source_relative_form.py) | Composes the form observer with an independently supplied held rate source; `Network.source_relative_form` is the adapter. |
| [`physics/relational_observations.py`](src/tnfr/physics/relational_observations.py) | Native field, region and hypothetical support-change reports; separately, graph-independent coefficient/rate/sample-jet bounds. Sample adapters share stencils and outward error propagation. |
| [`mathematics/linear_observation.py`](src/tnfr/mathematics/linear_observation.py) | Exact row-space realization and visible/hidden memory for a supplied rational generator; scoped lower bounds distinguish conservative observation from a supplied form-loss model. `physics/epi_memory.py` retains its own diffusion admission. |
| [`mathematics/_exact_linear_algebra.py`](src/tnfr/mathematics/_exact_linear_algebra.py) | Shared rational products, powers, inverses and semidefinite tests. Exact LDL skips zero Schur products in the evolving matrix, retaining fill-in and primitive admission; observation, fixed-map stage and arithmetic consumers retain their own model admission. |
| [`mathematics/krylov.py`](src/tnfr/mathematics/krylov.py) | Exact rational rank, Krylov reachability, invariant-subspace bases of several seeds and Hankel moment calculations under their declared input/output premises. |
| [`mathematics/_phase_resultant_chamber.py`](src/tnfr/mathematics/_phase_resultant_chamber.py) | Rational trigonometric/resultant bounds, principal-argument charts and supplied-rate kinematics. Reused geometry does not transfer a law. |
| [`mathematics/_validated_taylor.py`](src/tnfr/mathematics/_validated_taylor.py) | Strict Picard tubes and Taylor remainders; comparison propagation retains its 1–24-coordinate policy, while direct source-box propagation has its separate 1–64-coordinate policy. Each flow adapter retains its layout and other admission budgets. |
| [`sdk/relational_reports.py`](src/tnfr/sdk/relational_reports.py) | Shared exact JSON projection and supported report delegation, using the atomic SDK writer; not a checkpoint or provenance authenticator. |

Native regional reports consume `dynamics/relational.py`, preserving its nodal
work, mobility and numerical defects. Winding and cut accounting delegate to
`winding_certificates.py` and `support_transport.py`. Hypothetical attachments,
relocations and resets keep event work separate from continuous loss; they do
not change live edges. See the [regional guide](docs/guides/REGIONAL_AND_RELATIONAL.md)
for public adapters and the [composition owner](theory/nodal/RELATIONAL_PATTERN_COMPOSITION.md)
for closure and hidden-information obligations.

#### Native relational proof adapters

Native capture, memory, recovery and transit adapters reuse the admitted field
from `dynamics/relational.py`. They add their own domain, symmetry, positive
capacity/loss and uncertainty premises. Validated trajectories share the Taylor
kernel; static basin readers do not execute an integrator or mutate a graph.

The [theory-to-execution map](theory/THEORY_TO_EXECUTION.md) owns the
module/proof/test inventory. Public admission and outputs belong to the
[native relational contract](docs/contracts/relational/RELATIONAL_CAPTURE_AND_MEMORY.md).
A small residual cannot substitute for a theorem's full hypothesis set.

#### Retained evidence adapters

`research/artifact_io.py` owns shared exact-record encoding, bounded byte reads
and digests, receipts, exact ZIP inventory verification and exclusive record
creation. JSON syntax and finite-value policy still belong to `utils/io.py`.
Model-specific adapters retain their schemas, admission errors and scientific
domains while sharing those mechanics.

Model-specific `tnfr.research` readers reconstruct consumed source, law, clock,
event and observation evidence through shared numerical owners. Generic artifact
integrity or retained Taylor arithmetic cannot replace those checks or prove the
validity of stored derivative enclosures. A hash binds bytes; it neither proves
a mathematical model nor authenticates historical execution.

`reconstruct_box_taylor_arithmetic` in `_validated_taylor.py` re-admits interval
shape, source/tube inclusion and the retained polynomial/remainder arithmetic,
returning increments and intersected endpoints. The source-box solver reuses
this arithmetic; it does not generate derivatives or a Picard certificate on
its own. A detached reader using it must still compare cached outputs and retain
its own complete-law, event and strict-inclusion obligations.

Frozen helper programs and archives remain immutable. Current maintenance code
can audit their bytes without executing them. A later frozen execution requires
its entire declared base revision plus admitted overlays and original environment;
selected archived snapshots are not a replacement for unlisted dependencies.
`research/frozen_source.py` names the archived members that a working tree no
longer reproduces; it restores no revision and certifies no runtime.
The [evidence workflow](docs/guides/RESEARCH_EVIDENCE.md) separates audit,
immutable freeze, source restoration and first-outcome execution.

The [benchmark catalog](benchmarks/README.md) owns instrument selection and
lifecycle. Preparation, prospective prediction, reserved evaluation and
retrospective analysis remain distinct. Available code or a saved verdict does
not create another campaign: the [research program](theory/RESEARCH_PROGRAM.md#research-current-question)
alone schedules research under its current question and admission conditions.

### Operator events and history

For SelfOrganization (THOL), grammar admission, the optional public precondition gate, acceleration
threshold crossing and a viable birth proposal are distinct checks. The public
operator and simultaneous THOL stage share proposal/commit logic; the ordinary
glyph selector's primitive THOL route writes pressure without creating children.
`validate_self_organization` delegates to the shared read-only public
gate and does not write execution telemetry. Gate activation remains a caller/
configuration choice. Birth metadata does not create a transport edge; Coupling (UM) and
its candidate inventory retain their separate owners. These boundaries also
apply to research readiness observations, which must not implement competing
gates or silently select an execution policy.

`observe_self_organization_eligibility` reads all current nodes and retains
independent history, grammar, configured preconditions and complete proposal
results. It shares the stage's detached collision/hierarchy validation.
`execute_eligible_self_organization_stage` is an explicit all-eligible-once
policy: it recomputes eligibility inside one outer transaction, skips empty
sets and reuses the built-in simultaneous public stage. It checks actual
isolated births and preserved original node/edge support; it does not derive
autonomous selection, certify every old attribute or connect the newborns.

History observations expose source, availability, time basis and validated
samples. THOL, SDK nodal reports and propagation diagnostics share this owner.
The numeric `compute_d2epi_dt2` wrapper retains its compatibility zero for
unavailable history; callers needing evidence must inspect the observation.
Mutation's two-sample signed secant and the integrator's cached RHS-rate
difference are distinct quantities. Neither a threshold crossing nor a
historical propagation record proves that an operator caused a bifurcation.

The [event contract](docs/contracts/OPERATOR_EVENTS.md) owns stage atomicity,
history, optional diagnostics and event-schedule transactions. A stage, a
multi-stage word and a scheduled flow/event transaction have distinct rollback
boundaries.

## Package boundaries

<a id="canon-classification"></a>
### What the reference law consumes

A package that the law imports is not a package that the law uses: the
initializer of a package imports the whole package. On 2026-12-09 the modules
of the law imported 272 of the 472 source modules of that day, and a profile
over a run of the set as it stands on three units, a declared study, a remesh
of four units and every reader found code executing in 73 of them. That
measure classifies the tree.

| Class | Owners | What it is |
| --- | --- | --- |
| Reference law | `tnfr.pulse` | The law in its two executions, the registered stages and the exact kernel, its numbers, its readers, the language of its words and its declared study. |
| Engine under the law | `tnfr.operators`: the atomic stages, the registry, the factor and stage contracts, the checks of the grammar and the rails of capacity, 21 modules. `tnfr.dynamics`: the pressure owner, the integrators and the nodal arithmetic, 6 modules. `tnfr.metrics`: the shared kernels of phase affinity and trigonometry, 6 modules. `tnfr.mathematics`: weighted sums and neighbor differences, 8 modules. `tnfr.utils`, `tnfr.config`, `tnfr.alias`, `tnfr.types`, `tnfr._exact_time` and the other owners of admission. | What executes in a run of the law: admitted values, the pressure with its form term alone, the shared kernel, the registered stages and the live grammar. |
| Instruments | The fields and diagnostics of `tnfr.physics`, the read-outs of `tnfr.metrics`, `tnfr.validation`, `tnfr.telemetry` and the evidence infrastructure of `tnfr.research`. | Readers of stored state or of records. None executes in the law, and none is a law. |
| Earlier formalization | The general operator runtime: `dynamics/runtime.py`, `dynamics/selectors.py` with `selector.py`, `dynamics/coordination.py`, `dynamics/adaptation.py` and the Sense Index. Its public interfaces: `tnfr.sdk` and the commands `run`, `sequence`, `metrics` and `network`. The native relational flow: `dynamics/relational.py` and the relational modules of `tnfr.physics`, with the pillar evidence that binds them. | Declared models with their instruments. Their theorems hold for them, and they are not canonical dynamics. Each stays while a retained result, a public interface or a pillar record consumes it, and says in its own text what it is. |
| Research options | `research/floor_assembly.py`, `research/floor_history.py` and the options of the modules of the law beyond the set. | Rules that the set as it stands does not hold. |

<a id="earlier-formalization-retained"></a>
On 2026-12-10 two parts of the earlier formalization left the tree, the
adaptive services and the package of engines
([record](theory/research/archive/README.md#earlier-formalization-2026-12-10)).
Four parts stay, each for what consumes it:

| Part | What consumes it | What would release it |
| --- | --- | --- |
| The general operator runtime, with `tnfr.sdk` and the commands `run`, `sequence`, `metrics` and `network` | The published interface of the package, which serves first the declared run of the reference law | A release that breaks that interface, at the owner's explicit request |
| The study mechanisms of `tnfr.operators` and `tnfr.dynamics` that the [native operator dynamics](theory/NATIVE_OPERATOR_DYNAMICS.md) own | The selector of that runtime and the Mutation gate, which import them | The retirement of the runtime |
| The chapters on forced support, on cycles and on form and phase, with their modules of `tnfr.physics` | The [parameter foundation](theory/NODAL_PARAMETER_FOUNDATIONS.md), which takes derivations from them, and other modules of `tnfr.physics` | Owners that no longer take those derivations or import those modules |
| The native relational flow, with its chapters and the four pillar records | The reviewed pillar evidence, which the retention policy keeps | The owner's word on the pillars |

### Foundations

- `tnfr.constants` separates canonical structural quantities from operational
  tuning parameters.
- `tnfr.config` owns attribute configuration and contract-derived operator
  classifications.
- `tnfr.errors` provides contextual public exceptions.
- `tnfr.schemas` ships the JSON schema of the grammar configuration as
  package data.
- `tnfr.topology` holds static ego-network degree and clustering
  heterogeneity.
- `tnfr.security` admits file paths for the JSON readers, the writers and
  the persistent caches, and signs cache envelopes. It authenticates no
  content.
- `tnfr.mathematics` owns numerical backends and domain-neutral mathematical
  structures. Its private `_complex_arrays` reader shares original-component
  admission and range-safe normalization across spectral consumers.
  `_integer_admission` owns exact integer/index admission for the circulant,
  Krylov and discrete-step helpers.
- `tnfr.math.symbolic` owns supplied-law symbolic calculus when SymPy is
  installed, and imports SymPy at its first use. Its public helpers are
  re-exported by `tnfr.mathematics` and `tnfr`; those import paths share
  the same implementations.

### Structural dynamics

- `tnfr.pulse` owns the reference law of the canon, the pulse law
  ([foundations](theory/PULSE_FOUNDATIONS.md)): the flow and the emission at
  a floor on the pressure (`emission`), the memory of emissions, the write
  of relations and the exchange of capacity (`resonance`), the remesh of a
  medium into its parts (`domains`), the entry that runs the set as it
  stands in its canonical chart (`law`) and the kernel that runs it in
  closed form (`kernel`). The first executes registered stages on
  the shared kernel and the pressure owner, and adds no operator.
- `tnfr.operators` implements the fixed 13-operator catalog, contracts,
  grammar, preconditions, postconditions, and sequence execution.
- `tnfr.dynamics` computes `Delta NFR`, integrates the nodal equation, and owns
  the step, the selector and the capacity adaptation of the general operator
  runtime.
- `tnfr.physics` computes fields and mathematically scoped diagnostics.
- `tnfr.metrics` owns shared constitutive and telemetry kernels.

### Orchestration and public APIs

- `tnfr.core.exceptions` holds the exception hierarchy shared with the
  computational backends.
- `tnfr.sdk` serves first the declared run of the reference law
  (`PulseStudy` and `run_pulse_study`, owned by `tnfr.pulse.study`) and
  provides the Simple and fluent user interfaces of the earlier formalization.
- `tnfr.cli` owns the `tnfr` console entry point. Its study commands
  delegate to `StudySpec` / `run_study`.
- `tnfr.backends` holds graph-computation adapters for pressure and
  sense-index evaluation. The JAX and Torch adapters delegate to the CPU
  kernels.
- `tnfr.performance` holds opt-in timing observations.
- `tnfr.tools` generates operator sequences for a declared goal and holds
  their domain templates. It validates every sequence with the shared
  grammar.

### Research modules

`tnfr.research` owns reusable evidence and admission infrastructure: claims,
manifests, certificates, circularity audits, evidence sidecars and artifact
readers. It also holds two research laws on the pulse law, for options that
the set does not hold (`floor_assembly` and `floor_history`), the earlier
import paths of the law (`floor_emission`, `floor_resonance` and
`floor_domains`, which are the modules of `tnfr.pulse` themselves), and the
readers and
discriminators that the retained relational and capacity chapters use. It
does not redefine the operator catalog, grammar, coherence kernel or tetrad.
The arithmetic, Riemann, factorization and primality modules and
`applications/` were retired on 2026-12-01, and the research modules of the
earlier operator studies on 2026-12-04; see the
[recovery records](theory/research/archive/README.md#recovery-records).
SDK manifest orchestration reports do not execute operator words or establish
an optimization result.

## Structural fields and scope

[`physics/fields.py`](src/tnfr/physics/fields.py) exports the structural tetrad.
[`physics/canonical.py`](src/tnfr/physics/canonical.py) implements the field
readers and selects the coherence-length method.
[`_coherence_fit.py`](src/tnfr/physics/_coherence_fit.py) fits the logarithms
of the pressure-based products grouped by distance. Use
`estimate_coherence_length_with_provenance` to retain the method. A fitted
length has path-distance units and the spectral fallback is dimensionless.
[`observability.py`](src/tnfr/physics/observability.py) assembles the full
node-ordered or global tetrad. [Field definitions and availability](docs/STRUCTURAL_FIELDS_TETRAD.md)

`sdk.study.diagnose_network` composes the admitted primitive projection and
optional coherence-profile, phase-resultant and supplied winding-cycle evidence
on one detached graph. Shared owners retain their individual domains; optional
observations are computed only when requested. The resolution-aware coherence
reader reuses the live exact-bin profile and an explicit width/radius policy.
It neither replaces the scalar estimator nor adds an evolution law.

An operator can write pressure that immediately changes a neighbor's structural
potential. A return signal requires an execution path that reads that change
and alters a subsequent action. The matched THOL and OZ controls follow a
public operator call with a field reading and a held nodal step.
[Capacity identification by a pressure intervention](theory/NODAL_PARAMETER_FOUNDATIONS.md#capacity-identification-by-pressure-intervention)

The retired [physical-emergence atlas](https://github.com/fermga/TNFR-Python-Engine/blob/4160b01ccd293ff710b42ac6c50017b49211db22/theory/PHYSICAL_REGIME_CORRESPONDENCES.md#electromagnetic-emergence-audit) was a comparison library that separated transport and organized-object laws from auxiliary gauge, wave and harmonic models; restoring it is part of admitting a physical task. No shared physics label makes two laws equivalent.

## Operator registry and grammar

The lookup in [`operators/registry.py`](src/tnfr/operators/registry.py) lazily
loads the 13 built-in classes and retains distinct-name compatibility
registration. Runtime package scanning is not part of registration. The
canonical inventory remains `operator_contracts`; registering a class does not
add a canonical glyph, grammar role or atomic-stage contract.

Public operator identifiers are the canonical lowercase English tokens.
Reader-facing explanations lead with registered English display names, such
as Coherence (IL); glyphs abbreviate compact words and formulas. The grammar
authority is split deliberately:

1. contract predicates derive operator roles;
2. `grammar_canon.py` materializes U1-U6;
3. `grammar.py` exposes validation;
4. precondition modules enforce state-dependent requirements during execution.

Name and typed words share `GrammarValidator.validate_checks`, defaulting to
`core`; historical adjacency/terminal preferences require explicit `legacy`.
The semantic-validation adapter reports those same checks. Candidate generation
uses this admission before heuristic ranking. Sequential programs separately
retain block/target scope and explicit closure; they use native glyph execution,
not simultaneous network stages or a derived collective event law.

Passing a word validator does not prove infinite-horizon convergence or future
U6 confinement. The exact scope is stated in
[Unified Grammar Rules](theory/UNIFIED_GRAMMAR_RULES.md).
`grammar_debt.read_grammar_state` owns fresh normalized history/bookkeeping
admission. Recording, observations and selector consumers reuse that view;
it is not a cached permission or a certificate of historical execution.

## Public API

`tnfr.sdk.Network` wraps graph-owned nodal state and exposes the native
relational flow and report adapters. `RelationalExchangeModel` supplies that
route's coefficients and domain; it does not configure all other model families.
The [organized-object introduction](examples/01_foundations/01_hello_world.py)
uses these public interfaces together.

`tnfr.sdk.TNFR` owns the Simple construction interface;
`tnfr.sdk.fluent.TNFRNetwork` owns fluent construction and measurement.
`StudySpec` / `run_study` owns the common requested-word workflow used by the
CLI. All routes delegate to their shared runtime and report owners. Public
serialization uses the same strict JSON reader and atomic writer; exports
retain their stated projection scope.

The [CLI/SDK guide](docs/CLI_AND_SDK.md) owns executable usage, and the
[API contracts](docs/API_CONTRACTS.md) own admission and migration. Low-level
operator and dynamics APIs retain their separate event/runtime contracts.

[`relational_report_to_dict`](src/tnfr/sdk/relational_reports.py) holds one
explicit list of supported native report types and projects them with a
shared exact projection. Exact fractions,
unavailable values and nested evidence retain their representation. Dispatch
establishes supported Python types; scientific admission remains with the
consuming model. A report export neither authenticates a source nor installs
a law in `Network.G`.

## Numerical backends

NumPy is a core dependency. JAX and Torch are optional numerical backends
selected through the mathematics backend interface and tested through the
backend suite. The repository does not currently contain a dedicated
`TNFRGPUEngine`; backend availability alone is not evidence of CUDA acceleration
or a performance guarantee. Any future GPU claim requires an implementation,
hardware metadata, reproducible benchmark inputs, and recorded results.

## Event storage

The optional telemetry sink records supplied values in structural, performance
and failure channels. It does not compute or certify structural fields. All
channels share detached payload capture, serialization and atomic UTF-8 batch
writes. Distinct batch filenames prevent same-second overwrites. A failed write
raises on the manual path, leaves accepted events buffered and can be retried
with `flush_all()`; timer failures are logged. Cleanup cancels future scheduling,
rejects new emission and retains failed pending writes for a later flush retry.
The global switch disables collection in every channel.

Correlation IDs are admitted before enqueueing. Events and SDK reports share
JSON object-name collision rejection, so distinct Python keys cannot silently
collapse into one decoded metadata field. Invalid JSON/UTF-8 data rejects
before an event enters the accepted buffer or count.

Supported storage formats are JSON and JSONL. Compression, memory-limit and
severity/type-filter settings remain reserved compatibility fields, with no
active guarantees. Collection timestamps are wall time, not a derived TNFR
clock. Scientific provenance and unavailable observations remain the caller's
responsibility; specialized cache and count telemetry keep their own owners.

## Documentation architecture

The [documentation map](docs/README.md) owns guide responsibilities and update
rules. The [research program](theory/RESEARCH_PROGRAM.md#research-current-question)
contains the objective and sole active question, with links to the technical
chapters. Each chapter has one canonical Markdown file. The
[theory index](theory/README.md) is a generated navigation view. Definitions,
conditional results, counterexamples and open premises retain their distinct
status in their respective owners.

[`scripts/research_book.py`](scripts/research_book.py) reads chapter metadata
from `theory/research_catalog.json` and content from canonical chapter files.
It preserves the reader API for historical monolithic captures. Direct file
edits are visible to all consumers; optional `list`, `extract` and `replace`
commands support focused work. Staging resolves each chapter in its original
link context and publishes the same routes. The program has a separate 64-KiB
budget; the execution map is its own chapter. Four retired chapter routes are
generated inactive compatibility views. Each chapter and maintained guide has
a 256-KiB budget.
Generated contract tables read the registry; frozen captures retain their
original paths, hashes and historical context without redefining current work.

Documentation checks, staging and site construction are described in
[scripts/README](scripts/README.md). Publication triggers and permissions belong
to [workflow YAML and its guide](.github/WORKFLOWS.md).

### Single-file public facades

These modules are files, not importable same-named directories. Their
functions and stubs own API details.

| Module | Responsibility |
| --- | --- |
| `tnfr.backend_config` | Configuration of the optional execution services and numerical backends |
| `tnfr.execution` | Execution helpers for canonical programs |
| `tnfr.flatten` | Nested-data projection helpers; not an evolution or identity theorem |
| `tnfr.gamma` | Registry of optional additive EPI-rate sources, separate from unforced nodal evolution |
| `tnfr.glyph_history` | Recorded operator history |
| `tnfr.glyph_runtime` | Runtime glyph execution |
| `tnfr.immutable` | Immutable data helpers |
| `tnfr.initialization` | Node/network initial conditions |
| `tnfr.locking` | Named process-wide locks |
| `tnfr.node` | Nodal data/lifecycle helpers |
| `tnfr.observers` | Runtime observer interfaces |
| `tnfr.ontosim` | Orchestration of the default simulation loop |
| `tnfr.rng` | Deterministic random-number helpers |
| `tnfr.selector` | Selection of operator symbols from structural metrics |
| `tnfr.sense` | Sense calculations and symbol-vector analysis |
| `tnfr.structural` | NFR creation and sequence execution |
| `tnfr.tokens` | Token primitives of the DSL |
| `tnfr.trace` | Trace logging that detaches captured metadata from live graph dictionaries |
| `tnfr.units` | Structural unit conversion helpers |

The private modules `_binary64`, `_coherence_validation`, `_fixed_rows`,
`_remesh_contract`, `_report_types` and `_spectral_expectation` hold shared
checks of representation and admission: binary64 results, coherence values,
declared sizes of report rows, the inputs of delayed REMESH, the JSON form of
relational reports and the auxiliary spectral expectation. `_version` holds
the version string.

## Extension constraints

Use the [working invariants](AGENTS.md#8-canonical-invariants) and the actual
operator/solver contract. Reproducibility requires fixed source, inputs,
configuration, seed, order, precision and backend. Do not replace a scoped
precondition with an unconditional claim that a name, seed or grammar label
ensures a trajectory property.

New domain modules should depend on the canonical core and expose diagnostics
without adding parallel definitions of constants, grammar sets, coherence, or
operator contracts.
