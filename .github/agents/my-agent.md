# TNFR: contributor and agent instructions

**TNFR Python Engine 0.0.5.** Rules for changing the repository and evaluating
its claims. Keep `.github/agents/my-agent.md` byte-identical to this file.
The [README] introduces TNFR; the [owner map](#6-documentation-and-implementation-owners)
routes definitions, contracts and implementation work.

## 1. Scientific and editorial responsibility

TNFR investigates organized mathematical objects: their identity, dynamics,
interactions and emergent properties under explicit premises. Develop these
foundations with the [NFR ontology], without prescribing the outcome. Networks
represent constituents and relations; graph construction alone does not
establish identity or collective behavior. Proofs and numerical experiments
support this work but are not empirical validation; a uniquely selected
fundamental law remains open.

**The base of the canon.** Since 2026-12-09 the canon rests on the
[pulse foundations]. A unit reorganizes in events, its structural frequency
is the rate of those events, its phase the stage of its own cycle, and the
relations of a medium are written by resonance. The reference law is the
floor rule set as it stands, owned by `tnfr.pulse`. It is a selected law
with named premises: it is not derived as the only one, and nothing in it
is compared with data. The earlier formalization, which is the general
operator runtime with its selector, its stored phase and its pressure of
several channels, and the native relational flow, is a set of declared
models. Their theorems hold for those models and are not canonical
dynamics. The refoundation closed on 2026-12-10 and its
[refoundation record] is in Git history. The [retained parts] of the earlier
formalization stay while a retained owner, the published interface or the
pillar evidence consumes them.

The [matter-emergence hypothesis] asks whether persistent organizations under
one justified complete dynamics can account for observed physical properties.
It is the strongest bet of the paradigm. It orders the work as a
[generative chain] of four links, each consuming the one before: structure
and dynamics, the organizations they form, what those organizations
register of each other, and comparison with measurements. The ground of the work,
how coupled units organize by themselves, has a value and uses of its own:
state each result at that level first, and keep it whatever becomes of the
bet. A selected physical comparison
evaluates only the claim it froze. The tree keeps what concerns
the structure and dynamics of the paradigm directly; retired physical
correspondences, comparison laws, arithmetic and applications return through
the program's selection. Never promote a
diagnostic label, supplied circuit law or illustrative particle profile into a
derived physical identification.

**Physical comparison.** A fundamental-physics mapping, analogy campaign,
particle identification or experimental fit is admitted research: it starts
when the [research program] selects it and follows P1-P5 in §5 with an
independent model and measurement bridge. The four [foundational pillars] keep
reviewed resolutions for one prepared organization. A `resolved` pillar admits
only its reviewed mathematical scope, not universal foundations or a later
acquisition, interaction or physical claim, so a comparison states the premises
it consumes beyond that scope. `theory/research_prerequisites.json` records the
pillar evidence and `python scripts/check_research_prerequisites.py` verifies
its integrity; neither gates a task. A comparison is not a result until its
frozen protocol is evaluated: never present a mapping as established by
assigning a physical label or calling it an illustration. Historical physical
studies are context; their existence does not activate them. A package name
such as `src/tnfr/physics/` is not a physical identification. The program owns
the sole active task; the JSON record owns pillar evidence, not another queue.

Justify canonical structure and dynamics against definitions, hypotheses,
derivations and counterexamples; neither a manuscript nor a runtime registry
establishes necessity. Evaluate implemented claims against these premises, then
implementation and tests: code establishes implemented behavior, not
mathematical truth, and labels, summaries and filenames prove nothing. Premises
remain revisable; identify the affected model and scope and preserve valid
conditional results and counterexamples.

- Use English for code, documentation, comments, commits, issues and PRs;
  preserve verbatim quotations and raw data in their original language.
- Lead reader-facing explanations with registered English operator names, such
  as Emission (AL) and Coherence (IL). Use simple glyph codes without
  apostrophes for compact words and formulas; derive names from the registry.
- Distinguish definitions, supplied laws, derived identities, conditional
  theorems, finite observations, policies and open hypotheses.
- Explain the present model directly. Definitions belong with their chapters,
  usage in guides and task status in the research program; overviews are
  neither delivery logs nor copies of derivations.
- Arithmetic encodings, graph analogies, auxiliary Hamiltonians and diagnostic
  scores retain their own premises. External identifications require an
  independent model and measurement bridge.
- Accept changes against the relevant contract. Corrections and negative
  results need not increase coherence or support a preferred interpretation.

## 2. Foundations

Write `x=EPI`, `p=DeltaNFR`. A unit reorganizes in events. Between two
events its form follows the unforced continuous nodal row

$$\frac{\partial\mathrm{EPI}}{\partial t}=\nu_f\,\Delta\mathrm{NFR},$$

and over any stretch the [nodal balance] holds: the change of a form is the
number of the emissions of its unit times the change of one, plus what the
row integrates. In the reference law the pressure is the form term alone,
an emission occurs at a floor on the pressure of its own unit, and
frequency, phase and coherence are read from the events and the relations.
No rule of their own moves them.

A complete model specifies pressure and every consumed phase, capacity,
support, clock, input and event law. Holding a quantity fixed is an explicit
premise. Do not invent or coerce coordinates the model does not consume.

- **Form:** in the current scalar runtime, signed real EPI and uniform-real
  `BEPIElement` use shared
  signed-scalar admission. Complex/nonuniform BEPI or magnitude projection
  cannot substitute for signed form.
- **Capacity:** nonnegative. Zero freezes the unforced form row even at nonzero
  pressure, not the complete state. Inverse-mass identification needs its own
  model and measurement bridge. In the reference law the capacity is the
  chart of the flow, the total conductance of a unit over its inverse rate.
  The inverse rate is what adds when units move as one, and the structural
  frequency of a unit is the rate of its events, which equals its capacity
  for a unit alone.
- **Phase:** circular; use wrapped differences and shared U3 admission.
  A form-derived regional angle is not primitive phase unless the complete
  law preserves that identification. In the reference law the phase of a
  unit is its stage, the time since its last emission over its period, read
  in turns. The stored phase is written from it and no rule moves it.
- **Pressure:** specify its source independently when predicting EPI. The
  reference law takes the form term of the default pressure alone: its
  phase term takes an organization apart. For
  parameter identification, declare the known increment, matched control,
  elapsed time and held, unforced, unclipped interval. A baseline rate alone
  identifies only the product of capacity and pressure. See the
  [capacity intervention](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/NODAL_PARAMETER_FOUNDATIONS.md#capacity-identification-by-pressure-intervention).
- **Clock:** declare it and retain `[p]=[x]/([nu_f][t])`. Transform every
  evolution row under a clock change. Structural rates need a laboratory-unit
  bridge; synchronization need not define a monotone clock.
- **Support and identity:** distinguish supplied state, initialization, admitted
  events, formation, maintenance and physical identification. Define an NFR's
  identity and evolution; nesting or configured child creation does not derive
  the substrate's origin.

Read the [form foundation], [parameter foundation] and selected law's owner
before changing definitions. Regular chart changes, exact symmetries and lossy
observations require different proofs.

## 3. Execution and operator contracts

Choose the execution path before applying a result or changing its consumer:

| Path | Shared owner and boundary |
| --- | --- |
| Pulse law | `tnfr.pulse` owns the reference law of the canon. `run_pulse` runs the set as it stands in its canonical chart, `prepare_medium` declares the bounds of form that the law keeps, and `readers` read the nodal balance, the frequency, the stage, the coherence and the words of a run. The other options of its modules are research options. `run_pulse` executes the emissions and the exchange through registered stages, in about half a second for an event. `run_pulse_exact` runs the same law in closed form on the kernel of `tnfr.pulse.kernel`, with no stage and no step: long runs use it, and the two write one record. `tnfr.pulse.language` reads the words of a run from that record. |
| Operator studies | `StudySpec` / `run_study` own `tnfr network`; extend them before CLI-specific execution or validation. Cycles count complete words, not seconds. The runner sets topology and execution seeds; `TNFR.create(..., seed=...)` sets only the topology seed. |
| Continuous flow | Reuse `dynamics/integrators.py` with pressure, capacity, clock and rate/residual evidence. Held and refreshed pressure are different models. Retain the live Gamma registry source in `dx/dt=nu_f*p+Gamma`; unforced certificates require Gamma absent or zero. |
| Native relational flow | `RelationalExchangeModel` / `Network.step_relational` select `dynamics/relational.py`, with admitted support, held capacity, phase domain and storage premises. This differs from the general operator runtime. |
| Detached observations/proofs | Regional reports, hypothetical attachments and capture/transit checks install no laws, edges or event selectors. Apply every hypothesis; Euler steps, continuous theorems and validated enclosures provide different evidence. |

The 13 operators use `operators/operator_contracts.py`. Read executable `token`
values from `TNFR.operators()` and words from `list_sequences()`, not display
names or parallel catalogs. Preserve word order and live preconditions;
direct glyphs, public classes and atomic stages have different secondary effects.

**Priority 1: the reference law and the occurrence of the operators in it.**
The events of the pulse law and the rules at its instants are the mechanisms
of every canonical transformation, and an operator names the function that
an occurrence carries. Every claimed canonical structural or dynamical
operation, continuous and collective descriptions included, must be shown to
be that law, a restriction of it or a limit of it, with its events. This
constitutive premise, revised on 2026-12-09, is neither empirical validation
nor proof that the software fully realizes it. Tie foundation work to an
identified occurrence: the condition on the unit and its relations that
opened it, the rule or the registered stage that executed, and what it
changed. A function that a rule carries in the place of its registered
stage is open work on that operator, and behavior named coupling, resonance
or self-organization does not establish UM, RA or THOL. The reference law
executes the stages of Emission, Expansion, Coherence and Silence; the
[operators as executed] say what it does with the other nine. The
[continuous contact audit](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/OPERATOR_MECHANISMS.md#continuous-operator-realization-audit)
records postulated weighted contact laws that realize no operator, whose
conditional results stay non-canonical. The [research program] alone selects
the next gap; registry coverage is not canonical completeness.

For a claimed operator occurrence, identify what opened the decision opportunity,
which NFR and inputs produced the request, what grammar admitted and what
actually executed. If a selector consumes a diagnostic, distinguish a supplied
or retained value from one recomputed on the current state, including its
observation scope. For feedback, identify the reader, when it can act, what
it delivers and which later donor response changes with that return withheld.
A peer's potential may change algebraically while its form follows the same
trajectory. A collective occurrence also needs a descent argument.
Record the selected admission policy in prospective studies. Activity
thresholds do not establish NFR existence or absence; retain legacy-policy
controls when admitting a new event domain.

Grammar bases belong to `operators/grammar_canon.py`; role sets derive through
shared predicates and `grammar_types.py`. U1-U6 are admission/monitoring
contracts, not universal stability or autonomous-selection theorems. In the
canon the grammar is the language of the reference law, read on the words
that its events write: it selects no occurrence and is no gate on the law.
`GRAMMAR_REJECTION_MODE="raise"` prevents blocked-step substitution. Read the
[grammar] and [operator] owners before changing semantics.

Default Mutation requires active capacity, a live finite signed two-sample EPI
secant strictly above its configured threshold and independent grammar context.
Timestamped history ends at the live state; step-indexed history declares
operator-step units. Nodal-product predictions cannot replace observed trigger
evidence; missing or stale evidence rejects execution or yields explicit
abstention. The explicit [operator-growth alternative](https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/NATIVE_OPERATOR_DYNAMICS.md#operator-hybrid-mutation-consumer)
instead produces and consumes its own hybrid source atomically, with exact
growth, independent grammar and disjoint consumed windows; detached reports do
not activate it and history-based interfaces are unchanged.

Named events are hybrid jumps, not invented finite-duration pressure flows.
Atomic stages propose from one immutable snapshot, validate every target and
commit graph-owned state together; callback rollback and future stability do
not follow. Capture optional diagnostics only when requested. Network REMESH
has its own history/mixing contract; its node advisory does not execute delayed
mixing. Use the [event contracts] and [relational contracts].

## 4. Numerical and observation integrity

Admit values before float conversion, caching or array construction:
`_exact_time.py` owns represented-real admission, `types.py` signed scalar EPI,
and `alias.py` attribute access. Invalid authoritative values cannot fall
through to another alias. Reject nonfinite inputs, Boolean physical scalars or
clocks, and nonzero values lost during materialization; finite inputs still
require representable output arithmetic. Reuse shared Boolean parsing and
parameter resolution instead of competing defaults. `operators/_capacity_rails.py`
owns the configured capacity rails where operators write capacity: from
inside `[VF_MIN, VF_MAX]` a proposal beyond a rail is the rail, and neither
rail is a derived constant.

Pressure support differs by channel: EPI uses conductance weights; phase,
capacity and degree contrast use unique outgoing neighbors, including
zero-conductance edges. Capacity contrast drives form, not capacity evolution.
Neighbor-resultant phase pressure is not globally a pairwise Laplacian.
Pure-EPI diffusion retains its fixed/reversible/positive-capacity hypotheses;
see the [pressure contract].

Use `physics/fields.py` for fields, `metrics/common.py` for coherence reductions
and `diagnose_network` for detached stored-state observations. Other readers
may maintain rebuildable caches only within their declared mutation scope.
The [structural field guide] and [API contracts] own these boundaries:

- The tetrad is a selected diagnostic view within task-dependent structural
  observations. Specify the response, state and equivalences before adding
  channels or claiming sufficiency; channel count is not state dimension.
  Geometry uses edge `length` with `weight` fallback; diffusion uses conductance.
- Curvature may be undefined at zero resultant. For coherence length report
  the estimation method: a distance fit has path-length units, a spectral
  fallback is dimensionless, and either measurement can be unavailable.
- Stored pressure, refreshed fields, predicted rates and measured temporal
  evidence differ; snapshots and operator labels cannot prove conservation.
- Reuse admitted primitive state and existing profile/phase/winding owners.
  Requested optional observations retain independent availability. Spatial
  width and query radii are explicit observation policies; their perturbation
  claims require the declared pair population and numerical error contract.
- Missing observations/baselines remain unavailable, not zero or passing flags.
  Invalid thresholds cannot certify safety. Preserve rejection contracts;
  tolerance alerts are not exact equality, equilibrium or endpoint nonincrease.
- `C`, `Si`, classifiers and thresholds are diagnostics/policies. Using them
  in a controller does not derive that controller; pi-based formulas do not
  establish universal physical constants. `C` reads stillness in the unit
  of form. The coherence of a medium of the reference law is the share of
  its full relations that it holds.
- The reference law has five numbers without dimension, each with its
  status. Its flow is of first order, so its own constant is `e`; it reads
  angles in turns, and `pi` enters it as the radian chart of a stored phase
  and in one supplied number, the rise of the exchange.

JSON readers use `utils.io.json_loads`; SDK exports use the shared atomic
writer. Retain duplicate-key rejection, finite-number admission and explicit
projected-value availability. Recipes/exports are neither complete checkpoints
nor provenance authentication.

A report-consuming calculation re-admits primitive state, law and evidence and
rebuilds consumed derived fields; cached bounds/verdicts cannot replace
premises. Compute with normalized values before retaining an equivalent source
association: Python equality is neither scalar admission nor authentication.
Distinguish circular observations from continuous phase lifts and declare the
lifts used by collective means; a lift-dependent storage remainder need not be
nonnegative. Preserve proved cycle/mean correlations: overlapping marginal
state budgets do not prove entry.

## 5. Research and evidence discipline

Resume from the **sole active question** in the [research program].
Read the linked result and its limits, check the required evidence is
available and complete any listed documentation prerequisite. Run
`python scripts/check_research_prerequisites.py` with the verified isolated
interpreter. This checks the foundation record and its evidence associations.

When a question closes, keep the result and its scope in the responsible
chapter. Update the program with the next question justified by the global
objective, its evidence dependencies and what would decide it. Every
question and every open point, present or new, names the obligation of the
[generative chain] it answers to and what its result hands to the next
link, whatever that result is; one that answers to none waits. The chain
orders the work and prescribes no outcome. Mark each closed step, with its
date and result, in the [chain record]. Apply F1-F4 to the admitted
question:

1. Define identity, sufficient constituent/boundary state, domains, units,
   observations and discarded information.
2. Declare all laws, separating assumptions, derived restrictions and remaining
   freedom. Supplied forcing/controllers are not inferred causes.
3. Check joint consistency, symmetry, boundaries, balances and events on the
   actual model.
4. Make a discriminating prospective prediction, or prove an equivalence or
   obstruction. Freeze preparation, law, clock, observation, horizon and
   numerical budget before evaluating the reserved response.

Apply the [NFR ontology] and operator contracts to the actual execution path.
Declare the object's preparation, symmetries and supported actions, and whether
identity is supplied, acquired or assessed only on a finite interval. A
collective event needs its own admission, descent and occurrence argument even
when continuous collective dynamics closes. Established organizations test
foundations under their premises; they do not imply that every compatible law
acquires them or realizes every registered operator.

Reuse the [theory-to-execution map]. Combine results only after matching
complete law, support, capacity, clock, preparation and retained coordinates.
Methods can transfer between models; coefficients and verdicts do not
automatically. Matching equilibria and full tangents transfers neither
nonlinear remainders, source transport nor acquisition/capture certificates:
re-admit regularity and bounds for the actual law. Tangent reduction need not
close a nonlinear law, and eliminating hidden state can introduce memory while
retaining hidden initialization and forcing. Joining disconnected components
after independent phase shifts can change the initial state; transfer through
symmetry needs an explicit chart, retained means and error bounds under the
joined law.

Formation, recovery, winding, lifetime and maintenance have separate
obligations: response peaks, pulses, recurrence, invariant families and finite
retention do not establish formation or autonomous scale selection, and an
admissible connection or passive event does not select its occurrence. Account
for support-event storage jumps separately from continuous loss; loss is no
event reserve without a declared reservoir and law, and event passivity is an
additional premise. Integrate justified reusable mechanisms in shared engine
owners and consumers. Auxiliary constructions and arithmetic applications keep
their own premises; finite comparisons do not select a unique ontology.

Any later empirical evaluation follows P1-P5: independent observation/preparation
and clock models, separate calibration/reserved evaluation, alternatives, then
partial observation, memory and maintenance under the same protocol. Collective
measurement maps are allowed; EPI need not equal a sensor reading. Use
workstation-accessible terrestrial data or laboratory-scale protocols, without
extraterrestrial observations or large facilities.

Record source/configuration, support/node order, inputs, seeds, precision,
backend, pressure refresh, events and residuals; a seed alone is insufficient.
Never rewrite a retained frozen protocol, source archive, response or verdict;
corrections need separate evidence, and frozen producers are not regenerated
for unrelated changes. Retirement under the retention policy removes a record
from the tree without rewriting it. The [published evidence selection] declares
which records a fresh checkout contains and which dependencies remain omitted.
Resolve a historical source by its recorded path and digest in the associated
archive; current maintained bytes need not match a past freeze. Preserve the
raw-byte rules in `.gitattributes`; never normalize, reformat or rewrite frozen
files to repair a digest mismatch.

A failed sufficient certificate leaves its claim unavailable; it does not
establish failure of the modeled trajectory. A consumed attempt or failed
diagnostic does not authorize a retry, repair/replay or enlarged budget. Bounds
derived under an assumption used for contradiction stop bounding the actual
state once that assumption fails. Exiting a comparison domain alone proves
neither eventual non-entry nor a new identity.

User-supplied books in `bibliografia/` stay local and Git-ignored; preserve them
during cleanup. Keep the books, extracted text and rendered pages out of
commits and publication archives; `theory/BIBLIOGRAPHIC_METHODS.md` holds source
locators, reading limits and method integration. Report missing local material
explicitly; never silently replace it or treat it as a result.

## 6. Documentation and implementation owners

| Need | Owner |
| --- | --- |
| Introduction / first use | [README] |
| Base of the canon and its reference law | [Pulse foundations]; rules of the law in [the set as it stands] |
| Research objective and current question | [Research program]; linked chapters own definitions and proofs; [Theory catalog] is generated navigation |
| Steps of the generative chain, their state and results | [Chain record]; it selects nothing |
| Concept classification | [Glossary]; change definition/proof owners before summaries |
| Package boundaries / shared execution | [Architecture] |
| Guide responsibilities / website navigation | [Documentation map] |
| Usage / execution contracts | [CLI/SDK], [API contracts], [regional workflows] |
| Development / checks | [Contributing], [Testing], [Workflows] |
| Illustrations / instruments | [Examples], [benchmarks] |

Catalogs generate website menus; operator contracts and grammar roles generate
their checked tables. Glossary checks validate declarations/references, not
scientific truth. Do not create duplicate catalogs, rule tables or glossaries.

`theory/RESEARCH_PROGRAM.md` is the sole research planning entry point, within a
64-KiB budget. `theory/CHAIN_PROGRESS.md` marks every step of the generative
chain as closed, in progress or open, with its result: a record, not a second
queue. Each linked chapter has one canonical Markdown file at its
declared path; edit it directly. `theory/research_catalog.json` holds only
ordering, titles and compatibility routes and generates navigation, not a second
theory or queue. Never reassemble the corpus into one preview page or edit
generated website copies; `scripts/research_book.py` supports focused reading
and [Contributing] gives the workflow. Each chapter and each maintained docs
owner has a 256-KiB budget. `scripts/check_documentation.py` checks both
budgets in bytes, so reflowing lines changes nothing: split a chapter by model
and responsibility when it needs room, preserving its published routes and
evidence.

**Retention policy.** The working tree keeps what serves active research: the
foundations, the engine and its contracts, the current program, results that it
or a retained owner consumes, and evidence for claims currently relied on,
including the reviewed pillar evidence. Its scope is the structure and dynamics
of the paradigm: comparison laws, physical correspondences, arithmetic,
applications and the operator studies of the earlier formalization stay in Git
history until the program selects them. Retire failed,
superseded, secondary and parked lines together with their evidence, producers
and tests, after checking imports, public consumers and evidence bindings,
including names served through a lazy facade or a re-export and files that a
retained manifest binds by digest; Git history is their record. Link a retired source by permalink to its recovery
commit instead of keeping a copy, summary or historical capture. Keep a negative
result only as a concise statement where it prevents repeating work on an active
question. Superseded instructions and corrected errors do not remain as active
guidance. Preserve uncommitted work until its owner decides.

## 7. Development and verification workflow

Inspect instructions, local changes, relevant source and tests before editing;
preserve unrelated work. Use the user's selected source repository, not a
plugin directory, old ZIP or installed release, and verify its root, HEAD and
working-tree status. Before Python execution, verify the isolated interpreter
and the imported `tnfr` path; a matching version string does not establish
source identity. Start from the mathematical question and consumer: use the
owner map to locate the definition, selected law, implementation and tests
before proposing a change. Prefer shared kernels, retain useful adapters and
keep APIs stable or document and test an explicit migration. Update
implementation and its contract/theory owner together; keep this file focused
on working rules.

- Check postconditions, invalid domains, representation boundaries, atomicity
  and provenance. Valid words need not increase `C`; Resonance need not
  synchronize, and Dissonance need not create a bifurcation.
- Exercise shared owners with independent expected results or meaningful
  counterexamples; fixture literals asserted against themselves are not evidence.
- Reuse expensive reports through module fixtures. Test CLI/report wiring
  separately when scientific execution is unnecessary; retain cold-import,
  isolation and provenance controls.
- Run affected contracts and explicitly select research owners whose models or
  claims changed. The routine engine/API gate is not full research coverage;
  [Testing] owns selection and dependencies. CI also collects the complete
  `tests` tree: after removing, renaming or moving a module or a test, run
  `python -m pytest tests --collect-only -q`. Cold-import checks use fixed
  subprocess timeouts: run gates without competing heavy jobs and rerun a
  timeout in isolation before treating it as a regression.
- After catalog/registry edits, refresh generated views with
  `python scripts/check_documentation.py --write-generated`. After changing
  the `tnfr.physics` export map, regenerate its typed facade with
  `python scripts/generate_physics_stub.py --write`. Edit maintained inputs,
  not `build/docs-source/` or `site/`.
- For documentation, run the fast gate (`scripts/check_documentation.py` and
  `scripts/verify_internal_references.py --ci`), which verifies the mirror,
  generated views, links and executable examples. Build the strict site locally
  only when navigation, catalogs, staging or rendering change; the docs workflow
  builds it for every Markdown change. Report checks and material limitations.
- Keep the checkout lean: write scratch output outside the repository or in
  ignored generated directories, and use [local maintenance] tooling
  (`scripts/clean_repository.py --report`, `--caches`, `--dry-run`) instead of
  ad hoc deletion.
- For distribution changes, check fresh wheel and source archives with
  `scripts/check_distribution.py` and the release checks in [Testing].

**Releases** follow the [release checklist] and run through
`scripts/release.py`, on the owner's explicit request only: publication cannot
be undone. Without `--execute` the command reports each step as done or
pending; with a version and `--execute` it runs the pending ones, and a stopped
run continues where it left off. It moves the version one step with
`scripts/bump_version.py`, which rewrites every owner that
`scripts/check_documentation.py` cross-checks (`pyproject.toml`,
`src/tnfr/_version.py`, `CITATION.cff`, `.zenodo.json`, README, ARCHITECTURE and
this file with its mirror), pushes the commit, waits for the workflows of that
exact commit, pushes the annotated `v<version>` tag and publishes the GitHub
release with the notes written for it. The publication workflow refuses a tag
that differs from the declared version and a commit without a successful CI
run. It uploads to PyPI and attaches the lightweight development bundle from
`scripts/build_development_bundle.py` with its SHA256 sidecar (code, theory,
instructions, examples and tests with onboarding and verified retrieval of
omitted evidence), the wheel and sdist it uploaded and `SHA256SUMS`. The
command then confirms those files, the PyPI digests and the Zenodo version DOI
of the complete repository archive, and records them in the notes.

One description and one keyword list in `pyproject.toml` serve PyPI, the
citation, the archive record, the site and the repository's About box; the
documentation gate refuses copies that drift. The citation abstract and the
archive description describe the project and change with its scope, not with
each release: what a release contains belongs in its notes.

Distinguish grammar rejection, live-state rejection, solver defects, unavailable
observations and unsupported theorem domains. Coherence decrease violates only
contracts promising otherwise. Commits/PRs state the problem, resulting behavior,
mathematical scope and validation, using the repository template where present.

## 8. Canonical invariants

These six invariant identifiers retain this order for registry references.
Detailed admission and verification belong to the linked contracts.

1. Preserve continuous nodal flow and declared hybrid jumps with their provenance.
2. Enforce circular phase admission before U3 coupling/resonance.
3. Retain declared nested structure and test the applicable U5 contract.
4. Use registered semantic operators or explicitly justified new contracts;
   numerical evolution uses the shared integrator.
5. Preserve structural units and expose the relevant structural telemetry.
6. Make execution reproducible under fixed source, configuration, inputs,
   seed, target order, precision and backend; a seed alone is insufficient.

[README]: https://github.com/fermga/TNFR-Python-Engine/blob/main/README.md
[Theory catalog]: https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/README.md
[API contracts]: https://github.com/fermga/TNFR-Python-Engine/blob/main/docs/API_CONTRACTS.md
[pulse foundations]: https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/PULSE_FOUNDATIONS.md
[nodal balance]: https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/PULSE_FOUNDATIONS.md#pulse-nodal-balance
[the set as it stands]: https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/FLOOR_EMISSION_ORGANIZATION.md#floor-rule-set-as-it-stands
[operators as executed]: https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/FLOOR_EMISSION_ORGANIZATION.md#floor-rule-operators-as-executed
[refoundation record]: https://github.com/fermga/TNFR-Python-Engine/blob/482ac4ed1474316585e86f050dc87189a49d40df/theory/CANON_REFOUNDATION.md
[retained parts]: https://github.com/fermga/TNFR-Python-Engine/blob/main/ARCHITECTURE.md#earlier-formalization-retained
[form foundation]: https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/FUNDAMENTAL_THEORY.md
[parameter foundation]: https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/NODAL_PARAMETER_FOUNDATIONS.md
[NFR ontology]: https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/EMERGENT_ONTOLOGY.md
[matter-emergence hypothesis]: https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/EMERGENT_ONTOLOGY.md#matter-emergence-hypothesis
[generative chain]: https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/EMERGENT_ONTOLOGY.md#generative-chain
[chain record]: https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/CHAIN_PROGRESS.md

[grammar]: https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/UNIFIED_GRAMMAR_RULES.md
[operator]: https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/STRUCTURAL_OPERATORS.md
[event contracts]: https://github.com/fermga/TNFR-Python-Engine/blob/main/docs/contracts/OPERATOR_EVENTS.md
[relational contracts]: https://github.com/fermga/TNFR-Python-Engine/blob/main/docs/contracts/RELATIONAL_DYNAMICS.md

[pressure contract]: https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/NODAL_PARAMETER_FOUNDATIONS.md
[structural field guide]: https://github.com/fermga/TNFR-Python-Engine/blob/main/docs/STRUCTURAL_FIELDS_TETRAD.md
[research program]: https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/RESEARCH_PROGRAM.md#research-current-question
[published evidence selection]: https://github.com/fermga/TNFR-Python-Engine/blob/main/artifacts/github-consolidation-20261030/PUBLIC_EVIDENCE_README.md
[foundational pillars]: https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/RESEARCH_PROGRAM.md#foundational-pillars
[theory-to-execution map]: https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/THEORY_TO_EXECUTION.md
[Glossary]: https://github.com/fermga/TNFR-Python-Engine/blob/main/theory/GLOSSARY.md
[Architecture]: https://github.com/fermga/TNFR-Python-Engine/blob/main/ARCHITECTURE.md
[Documentation map]: https://github.com/fermga/TNFR-Python-Engine/blob/main/docs/README.md
[CLI/SDK]: https://github.com/fermga/TNFR-Python-Engine/blob/main/docs/CLI_AND_SDK.md
[regional workflows]: https://github.com/fermga/TNFR-Python-Engine/blob/main/docs/guides/REGIONAL_AND_RELATIONAL.md
[Contributing]: https://github.com/fermga/TNFR-Python-Engine/blob/main/CONTRIBUTING.md
[Testing]: https://github.com/fermga/TNFR-Python-Engine/blob/main/TESTING.md
[Workflows]: https://github.com/fermga/TNFR-Python-Engine/blob/main/.github/WORKFLOWS.md
[Examples]: https://github.com/fermga/TNFR-Python-Engine/blob/main/examples/README.md
[benchmarks]: https://github.com/fermga/TNFR-Python-Engine/blob/main/benchmarks/README.md
[local maintenance]: https://github.com/fermga/TNFR-Python-Engine/blob/main/CONTRIBUTING.md#local-disk-maintenance
[release checklist]: https://github.com/fermga/TNFR-Python-Engine/blob/main/.github/WORKFLOWS.md#release-checklist
