# TNFR Testing Guide

This page owns local validation instructions. [pyproject.toml](pyproject.toml)
defines tools and dependencies; [the workflow guide](.github/WORKFLOWS.md)
describes CI, whose executable commands belong to the linked workflow YAML.
Expected mathematics and contracts follow [AGENTS.md](AGENTS.md)
and the source being tested. A passing test establishes its asserted behavior
and domain, not a general physical theorem.

## Run the repository tests

Run commands from the repository root with the interpreter of a separate
environment. Install the editable project and the dependency groups used by
the main CI test job:

```sh
python -m pip install -e ".[test,yaml]"
python -m pytest
```

`test` is the compatibility alias for `test-all`; `yaml` adds PyYAML for the
structured-file readers. NumPy is a core dependency and JSON uses the standard
library, so there are no `numpy` or `orjson` extras, nor `dev` or `all` ones. Smaller extras such as
`test-unit` install only their declared tools and may not support collection
of the whole repository.
Aggregate extras reference the smaller groups so their dependency bounds have
one owner; the compatibility alias does not maintain another dependency list.
The maintained benchmark instruments are standalone CLIs, so these groups do
not install `pytest-benchmark`. The `test-performance` extra remains available
as an explicit optional plugin for downstream tests; it does not define a
benchmark-directory test suite.

The default `testpaths` in [pyproject.toml](pyproject.toml) selects the routine
engine gate: nodal execution, operator/grammar contracts, numerical admission,
public diagnostics, caches, CLI and SDK. It includes the complete operator,
pulse-law and SDK directories and the listed production-field owners. The broad historical
research/certificate directories are not part of every routine run.
Production Hilbert-space, projector, generator and auxiliary-runtime boundary
tests are included even though their files live under `tests/mathematics`.
The source-drift control under `tests/research` is included because retained
evidence audits in the operator directory consume that owner.
CI also collects the complete retained inventory on Python 3.11, catching test
module name collisions and import errors outside the routine execution gate.
Collection alone does not execute fixtures or validate their assertions.
`pythonpath = ["src"]` imports the working tree, and `addopts = "-m 'not slow'"`
excludes marked slow cases. No custom collection plugin or second test registry
is involved. The test dependency requires pytest 7.4 or newer, supporting the
[standard testpaths wildcard configuration](https://docs.pytest.org/en/7.4.x/reference/reference.html#confval-testpaths).

Use the explicit root path for the complete retained inventory, or a research
module/directory when its owner changes:

```sh
python -m pytest tests --collect-only -q
python -m pytest tests -q
python -m pytest tests/physics/test_phase_alignment_metric.py -q
python -m pytest tests/mathematics -q
```

Explicit paths take precedence over `testpaths`. Research tests remain
executable evidence for retained conditional results; they have not been
declared obsolete merely because they are outside the routine gate. Add a new
production-field regression to `testpaths` when it belongs in that gate. A
routine pass is not a claim that every mathematical campaign was replayed.

Choose affected mechanisms through the [theory-to-execution map](theory/RESEARCH_PROGRAM.md#theory-to-execution),
then inspect their source and tests. That map links shared implementations,
representative controls and theorem owners; this guide does not maintain a
second inventory of research results or individual test cases.

For a repository-wide audit, preserve the starting working tree and review
complete defect families across their actual consumers. A scalar-boundary fix
needs both direct and adapter coverage; a rollback fix needs shared views,
container nesting and restoration order. Pair invalid-domain controls with
ordinary executions, independent expected values and the model's intentional
rounding conventions. An unusual result is not a defect merely because a
different model would reject it.

Collect the full inventory before broad execution. Choose the non-slow suites
and any additional slow owners explicitly, preserving frozen-producer guards.
Before adding a test to a scoped foundation run, inspect its fixtures and
helper imports: an unmarked runtime test can replay a historical producer in
memory even when it writes no artifact. Such a fixture still requires the
research program's scientific admission. A construction helper or detached
contract check does not automatically have the same scope as a producer.
Finish source changes and independent review before the final regression run;
if code changes during that run, its result cannot alone validate the new
source. Record the final interpreter, selection, skipped scope and checks.
The [consumed trajectory inventory](tests/consumed_trajectories.txt) identifies
individual test functions and their parameterized preparations. Collection
marks these cases skipped before fixture setup, including explicit paths and
`--run-admitted-research`. The inventory travels with the checkout regardless
of local artifact availability. Keep construction-only helpers, graph-free
calculations, injected admission controls and read-only evidence checks in the
routine suite. The retired [recovery reader](https://github.com/fermga/TNFR-Python-Engine/blob/984bdd57ad7477991e1181bb669f63a24d1f47e1/tests/operators/test_acquired_edge_recovery.py)
authenticated a retained failure, both subsequent controls and their sources:
missing local evidence produced an explicit skip and a digest mismatch failed.

For a newly admitted experiment, mark its entry point `admitted_research` and
select that node explicitly with `--run-admitted-research` under the frozen
protocol. Once its budget is consumed, register the node in the inventory
before running routine validation. The flag controls selection. The current
research program and frozen protocol supply authorization.

Freeze the decision rule together with the evaluator, in a module that
classifies the raw records and trusts no stored verdict or stored comparison.
Keep that module free of engine, producer and file access, so that the reader
can require the working copy to equal the archived one. Exercise the rule
beforehand on hand-made records, and rehearse the instrument on synthetic
state only. Enter the archive and result digests and the verdict in the reader
once, when the single attempt completes.

Three rules keep the single attempt for the question it was admitted for.
Compare what a reserved arm has recorded immediately before its reserved call
and raise a dedicated control failure, so that a deviating input leaves the
reading unopened. Record a failure by type and message: only a gate that the
protocol declares is a scientific obstruction, and any other failure leaves
the response unavailable. Before writing the attempt record, check the frozen
source and tool, the interpreter and dependency versions, the imported engine
path, the retained inputs, the consumed inventory and collection of the node.
The retired [joint repair evaluator](https://github.com/fermga/TNFR-Python-Engine/blob/984bdd57ad7477991e1181bb669f63a24d1f47e1/tests/operators/test_acquired_triangle_joint_repair.py)
and its [frozen rule](https://github.com/fermga/TNFR-Python-Engine/blob/984bdd57ad7477991e1181bb669f63a24d1f47e1/tests/operators/_triangle_joint_repair_rule.py) applied
the first two. The third belongs to the run tool that opens the attempt. That
tool is retained with the local evidence and archived in its source record, so
a fresh checkout does not contain it. An evaluation that continues from
retained records follows the
[continuation workflow](docs/guides/RESEARCH_EVIDENCE.md#continue-from-retained-records):
authenticate the records, report the source drift and reproduce the consumed
outcomes as controls before the reserved reading opens.

Some historical controls declare an explicit replication protocol. The marked
barbell response, one- and two-port contact, and directed-form trajectory tests
use `--run-admitted-research` for such an authorized replication in a fresh
output location. Their static predictions, admission and algebra tests remain
independently selectable. A protocol with an exhausted attempt budget stays
blocked by the consumed inventory under the same flag.

For long runs, retain verbose output and JUnit XML so failures remain identifiable
before completion; keep a failed run's evidence when validating its corrections.
Close the audit when reproduced defects in that scope are corrected and its
checks pass, without interpreting that finite coverage as proof of no further
bugs or of the physical claims.

## Shared evidence maintenance

The [evidence workflow](docs/guides/RESEARCH_EVIDENCE.md) separates maintained
artifact mechanics, model-specific audits and immutable archived programs.
For changes to their shared owners, select exact-record, archive and source-drift
controls separately from scientific producers:

```sh
python -m pytest tests/research/test_artifact_io.py tests/research/test_frozen_source.py tests/mathematics/test_validated_taylor_arithmetic.py tests/mathematics/test_validated_box_taylor.py -q
```

Exercise duplicate/nonfinite JSON, exact tags before scalar comparison, unsafe or
duplicate archive names, expanded-byte limits, altered hashes and refusal to
replace an existing record. Do not create a real reserved workspace or invoke
an evaluator during regression.
Source-drift controls compare synthetic archived bytes with a temporary tree:
CRLF and LF checkouts of one text agree, while a reformatted, changed or
missing file is named and a name outside the declared root is rejected.

Retained Taylor reconstruction checks primitive shape/source admission and
Horner/remainder/endpoint arithmetic. It does not prove stored derivative
enclosures or replace a consumer's source, law, event or strict Picard checks.
The shared sine field still needs independent edge-sum and jet controls for its
layouts and held coefficients. Select changed consumers and existing read-only
evidence audits in addition to these shared tests.

Exact arithmetic controls must include fractions carrying fixed-width integer
components, alongside ordinary Python integers. Normalize admitted components
before matrix products, interval rounding, comparison flows and Taylor powers;
otherwise overflow can invalidate an enclosure or a positivity certificate.
Equivalent representations must retain the same mathematical bounds without
widening each kernel's admitted scalar or container domain.

Reuse expensive parsed records and archive bytes through module-scoped fixtures;
copy a fixture before a mutation test. Pure test helpers must not import other
test modules' autouse fixtures. Keep no-execution guards scoped and reversible,
so an audit cannot leak patched producers or subprocess calls into unrelated
tests. Overrides inside an execution guard must unwind before the guard itself;
check restoration in the same process as subsequent evidence readers.
Historical report keys such as `current` refer to their recorded source. Rebuild
their summaries from retained primitive captures; a present-engine wiring test
needs a distinct protocol identity and its actual pressure path.
Shared arithmetic must not collapse a producer and its independent
mathematical expectation into the same implementation. Current-code regression
does not update frozen evidence or authorize the pending research response.

## Grammar and scoped-program integration

Select the shared owner and its public consumers together. Operator changes
need direct glyph, public class and atomic-stage coverage where supported;
word changes need initialized and uninitialized grammar, live target/history,
accepted-prefix behavior and strict rejection controls. Runtime and program
boundaries belong to [operator events](docs/contracts/OPERATOR_EVENTS.md)
and [program execution](docs/CLI_AND_SDK.md).

Exercise signed scalar and circular phase admission before diagnostics or
mutation. Test observed Mutation secants, immutable stage snapshots, all-target
preflight, graph-owned atomic commit and restoration boundaries. A valid word
does not promise increasing coherence or future stability. Optional callbacks,
monitors, activity policies and pressure refresh must match the studied path.

## Select research checks by contract

Use the [theory-to-execution map](theory/RESEARCH_PROGRAM.md#theory-to-execution) to select
the affected proof, shared implementation and test owners. Inspect those tests
before invoking them: explicit research paths override the routine testpaths,
and a producer's availability does not authorize new evaluated responses.

| Changed responsibility | Required checks |
| --- | --- |
| State, pressure, phase or capacity admission | Primitive invalid/finite domains, alias authority, boundary values, every consumed row and actual clocks; keep held and refreshed pressure distinct |
| Exact identity or theorem | Independent incidence/matrix calculations or counterexamples, all hypotheses, branch/lift choices and unavailable domains; the theorem's scope is not proved by a literal fixture |
| Numerical certificate | Outward bounds, independent high-precision controls, source inclusion, arithmetic/representation limits, residuals and explicit failure or unavailability |
| Event or collective action | Actual support and weights, same-snapshot proposal, live policy/history, complete work and successor law; continuous closure alone does not admit an event |
| Memory, reduction or observation | Hidden initialization/input, actual observation map, consumed internal correlations and finite prediction errors; equal summaries need not predict equal futures |
| Frozen evidence reader | Read-only primitive/source reconstruction, original failures and verdicts, archive integrity and no-producer guards; never regenerate evidence to make a check pass |
| CLI, SDK or export adapter | Wiring separately from costly scientific execution, strict JSON/availability, shared kernels, cold imports and source/configuration provenance |

For the organized-source word, independent passivity, joint mean/form budgets
and scalar capacity recurrence have separate owners. Include asymmetric states,
unequal positive capacities and nonzero means. Exact event work, sequential
binary64 capacity products and complete represented execution are distinct.
A scalar capacity count is not repeated-word execution or autonomous renewal.

Do not replay the retained collective pressure-handoff producer during routine
regression: its original unresolved interval-width outcome remains evidence.
Likewise, the prepared-envelope, relative-probe and maintained-successor
instruments keep their frozen protocols, budgets and response permissions.
Select their read-only evidence consumers for documentation or parser changes.
The [research program's current question](theory/RESEARCH_PROGRAM.md#research-current-question)
alone schedules new research evaluation under its stated admission conditions.

### Boundaries that need explicit regression coverage

| Boundary | Required distinction and controls |
| --- | --- |
| Primitive admission | Reject Boolean/nonfinite physical scalars, malformed support, stale state and unrepresentable arithmetic before a solver, cache or reserved sample is consumed. Preserve each owner's domain and work caps. |
| Rebuilt evidence | Alter primitive source/law fields independently of cached bounds and favorable flags. Recompute all consumed derived fields; equality of projected values is not source authentication. |
| Exact geometry | Test zero resultants, circular cuts, strict equality and unresolved denominators. Rounded pi, a small residual or overlapping intervals does not establish an exact equilibrium, symmetry or antipodal state. |
| Correlated uncertainty | Retain source balls, mean/parity correlations, phase lifts and observation budgets. Coordinate boxes and projections cannot silently replace the set consumed downstream. Include small positive errors below an interval grid. |
| Complete evolution | Check both form and phase rows, transformed clocks, source terms, conserved means and actual support weights. Derive expected rows independently from edges, including asymmetric and multiply connected cases. |
| Reduction and memory | Vary hidden/internal state at fixed collective observations. Retain initial conditions, fast transients, port association, generated discarded modes, memory and nonlinear remainder. Tangent invariance need not close the nonlinear law. |
| Events and work | Check the actual pre-event state, jump, storage work and changed mean leaf. Continuous loss cannot fund an event without a reservoir law. An admitted jump or controller does not establish autonomous occurrence. |
| Formation and maintenance | Separately check initial absence, entry, whole-window identity, boundary exchange, retention and later response. Exact invariant-family membership or local stability does not prove acquisition. |
| Partial and all-time claims | Preserve completed horizon, original requested horizon, channel-specific resolution and unavailable bounds. Finite tracking, convergence and cross-flow contraction are different claims; a failed sufficient margin is not an observed trajectory failure. |
| Controls and alternatives | Match the complete source, law, clock and information budget. Keep counterexamples to omitted premises, including low-storage nonconsensus states, phase-blind response and same-observation/different-future states. |
| Classification | Verify independent critical states, Hessian directions and domain boundaries. Numerical case enumeration does not replace a completeness proof; positive-loss results cannot be transferred to zero loss. |
| Observation and export | Preserve unavailable fields, exact fractions and source associations. Test read-only behavior, actual report types, atomic output and cold imports separately from expensive scientific execution. |

For collective formation, a common center or bounded distance on a finite
support cannot alone distinguish a composite from ordinary passage. Retain
actual relative geometry, primitive phase and internal/boundary state;
constituent shapes and trajectories may change. Require an independently
specified signal floor, an initially absent identity and a discriminating
continued response without resetting the acquired state.

A validated reduction must dominate its approximation and preparation errors
on the claimed horizon. Keep full-form and phase margins separate, check strict
first-exit or Picard conditions, and retain operator order in noncommuting
convolutions. Failed certification leaves that claim unavailable. It does not
justify changing an evaluated allowance or replaying a frozen producer.

Model-specific coordinate caps, coefficients and acceptance inequalities belong
to their mathematical/contract owners. Read those premises when selecting
coverage; the shared checklist does not broaden any theorem's domain.

## Current checks and retained evidence

Distinguish three kinds of validation when a research owner changes:

- **Current-source contracts:** shared engine, SDK or CLI behavior, including
  numerical admission, unsupported domains, read-only behavior and atomicity.
- **Mathematical controls:** independent identities, counterexamples and exact
  coefficient probes under their hypotheses. Rational probes do not replace
  the actual irrational constants in an ideal theorem.
- **Retained evidence audits:** frozen inputs, source fingerprints, saved
  intervals/checkpoints and original verdicts, without producer replay.
  Current-source regression is separate from historical execution evidence.

The [evidence workflow](docs/guides/RESEARCH_EVIDENCE.md) owns artifact mechanics
and restoration; the [benchmark guide](benchmarks/README.md#running-and-reporting)
owns declared producer invocation. Source archives and content digests associate
records with declared code; they do not authenticate chronology or independently
revalidate omitted numerical steps. Follow the particular result owner's
retained-execution premises.

For example, the [local-recovery evidence reader](tests/physics/test_relational_local_recovery.py)
checks committed records without replaying their producer:

```sh
python -m pytest tests/physics/test_relational_local_recovery.py -q
```

Evidence readers supply reusable test mechanics, not an alternative source of
mathematical conclusions. Reuse parsed
records through module fixtures and isolate mutations. Synthetic intervals and
stubbed producers test consumer logic, not the execution of the historical run.

Never rewrite a retained original failure, partial result or inconclusive
verdict. Records that no active question consumes are retired under the
retention policy in [AGENTS.md](AGENTS.md), not kept for their own sake.
An export-recovery recomputation keeps its separate source and history; a later
successful record cannot become a successful first attempt. New analytical
handoffs or tighter current bounds leave the original evaluated response intact.
Missing committed artifacts fail their audit. Optional local records may cause
an explicit skip, never an inferred pass or automatic regeneration.

Local execution is serial by default. The main CI scheduling policy is
`python -m pytest -n 2 --dist loadfile`, retaining `not slow`. Files stay on one
worker to reuse module fixtures; workers isolate Python state. Timing benchmarks
need a separate serial run.

Choose an affected directory, module or test for bounded validation:

```sh
python -m pytest tests/core_physics -q
python -m pytest tests/operators/test_u3_hard_invariant.py -q
python -m pytest tests/sdk -q
python -m pytest tests/cli -q
python -m pytest tests/sdk --collect-only -q
```

To include all retained slow tests, use `python -m pytest tests -o addopts=""`.
To select only marked slow tests, pass their paths and `-m slow`. Inspect
`python -m pytest --markers` and collection: a registered marker can select no
tests. Standalone scripts need the editable installation or an explicit
`PYTHONPATH=src`; pytest's source-path configuration does not reach them.

## Organization

[tests/](tests) contains top-level modules and subject directories. Search for
the affected API rather than maintaining another inventory of individual tests.
Core nodal behavior is in [core_physics/](tests/core_physics), operators in
[operators/](tests/operators), specialized certificates in
[physics/](tests/physics) and public network usage in [sdk/](tests/sdk).
[CLI integration](tests/cli) checks the same study recipe through Python and
the module entry point, including malformed input, diagnostic availability,
output replacement and logging isolation. Catalog checks do not execute a study.
[conftest.py](tests/conftest.py) owns shared fixtures and per-test state resets.
The [core scope map](tests/core_physics/README.md) identifies the engine tests
that replace retired self-contained illustrations.

Consolidation removes work, not just collected test identifiers. Test each
invalid boundary at its shared owner, then retain distinct consumer-wiring,
rollback and representation cases instead of repeating the entire Cartesian
product at every wrapper. Reuse an expensive producer only when its results
are read without mutation; keep independent numerical oracles and negative
controls. Do not turn removed parameter grids into hidden loops or replace
meaningful assertions with finiteness checks. Operator labels alone do not
justify energy-sign or conservation assertions with arbitrary tolerances.

Research producers under [benchmarks/](benchmarks/README.md) have declared entry
points and provenance requirements; a default pytest run does not implicitly
cover them. Do not regenerate retained evidence for an unrelated change.

For examples with `run_protocol` and `build_report`, reuse the real report through
a module fixture for numerical and scope checks. The shared
[example helper](tests/example_protocol_helpers.py) checks `main` separately with
a sentinel protocol and synthetic report, without rerunning a scientific producer.

Reusable independent oracles belong in test support modules rather than in
another collected test suite. The retired [pair oracle helper](https://github.com/fermga/TNFR-Python-Engine/blob/4160b01ccd293ff710b42ac6c50017b49211db22/tests/physics/_sine_pair_oracles.py) was one: it shared fine support, exact jets and high-precision reductions without importing
production certificates or pytest fixtures. Each consuming suite retains its
own complete-law assumptions, preparation budgets and module-scoped reports.
When optimizing a shared certificate kernel, compare complete exact projections
on representative available and unavailable cases as well as these independent
controls; timing differences alone cannot establish unchanged evidence.

[Runtime facade tests](tests/physics/test_runtime_facade_imports.py) own the two
cold import orders for the P2/REMESH example families; those checks still use
fresh processes and resolve the actual public APIs.

Cold subprocesses that test this checkout explicitly request the
`source_tree_environment` fixture from [conftest.py](tests/conftest.py) and pass
it as `subprocess.run(..., env=source_tree_environment)`. It copies the process
environment and prepends pytest's configured source paths to `PYTHONPATH`,
without changing the parent's environment. Pytest's `pythonpath` setting only
updates its own interpreter; a fresh Python process can otherwise import a
different installed package. Keep the fixture opt-in: tests of installed-package
discovery or intentional import isolation retain their declared environments.
Working directories, timeouts and optimized-mode flags remain test-specific.

The [Makefile](Makefile) target `make test` uses the routine engine selection;
`make test-all` includes the retained research suites, still excluding `slow`.
`make dev-test` adds coverage over `src`, including compatibility shims. Research
producers use the individually documented entry points in the
[benchmark guide](benchmarks/README.md), not a directory-wide pytest campaign.
`make validate` checks importability, references, documentation integrity and
SDK tests.

## Structural regression evidence

Assert the contract of the changed path. Record representation, graph/support,
coefficients, primitive triad, input history, step size and operator sequence as
relevant. An operator jump and a continuous solver step need different expected
results. For a full grammar word, verify initiation, closure and contextual
admission; distinguish fragments explicitly.

Do not assume all operators increase coherence or that SHA freezes every later
EPI update. Its capacity attenuation, pure-EPI diffusion and a multichannel
trajectory have different scopes. Inspect the
[operator contracts](src/tnfr/operators/operator_contracts.py) and
[grammar scope](theory/DIAGNOSTIC_AND_GRAMMAR_SCOPE.md) before asserting an invariant.
Initialization may set fixture state directly; test subsequent evolution through
the API under review.

When stochastic behavior changes, control the RNG and record its seed, initial
state and execution order. A seed alone does not fix timestamps, external data
or every backend. When relevant, compare available tetrad fields with estimator
provenance and unavailable-field reasons. Diagnostic scores are not acceptance
thresholds unless that specific policy is being tested.

## Backends and optional dependencies

[tests/conftest.py](tests/conftest.py) accepts `--math-backend` and
`TNFR_TEST_MATH_BACKEND`. The command-line option takes precedence; the
selected value sets `TNFR_MATH_BACKEND` and clears the backend cache before
collection.

```sh
python -m pytest tests/mathematics/test_backends.py --math-backend=numpy -q -rs
```

Install `compute-jax` or `compute-torch` before requesting those optional
adapters. Explicit per-test backend requests are not replaced by the session
setting. Review skip reasons with `-rs` and report adapters actually exercised.
NumPy is required by the shared conftest; a missing installation is not evidence
of successful NumPy-free execution.

## Code quality and documentation checks

Install tools needed for the check; options are configured in
[pyproject.toml](pyproject.toml):

```sh
python -m pip install -e ".[dev-minimal,test-quality,typecheck]"
python -m black --check src/tnfr
python -m flake8 src
python -m pydocstyle src/tnfr
python -m mypy src/tnfr
python -m pyright src/tnfr
```

Mypy checks the Python version of the interpreter running the command, using
the dependency stubs installed in that environment. CI checks the supported
floor on Python 3.10. To reproduce the typing job, create and activate a
Python 3.10 virtual environment and set `PYTHONPATH` to the checkout's
`src` directory, as in [CI](.github/workflows/ci.yml).

```sh
python -m pip install ".[test,typecheck]"
python -m mypy src/tnfr
python -m mypy src/tnfr/operators/network_stage.py src/tnfr/operators/resonance.py src/tnfr/operators/dissonance_selection.py src/tnfr/operators/__init__.pyi
python -m pytest -q tests/mathematics/test_backend_typing.py
```

CI requires the whole-engine mypy check, the staged-operator check and the
backend consumer test. The consumer test exercises accepted and rejected
uses of the public API.

For the SymPy declarations,
[typings/README.md](typings/README.md) gives the runtime comparison command.

Pass affected files for a focused edit where supported. Black and isort use
88 columns; pydocstyle uses NumPy conventions. CI's advisory checks are listed
in [the workflow guide](.github/WORKFLOWS.md). `make format` modifies files;
it is not a read-only validation step.

The lazy `physics` namespace has one maintained export map and a generated
typing facade. After changing that map, run
`python scripts/generate_physics_stub.py --write`; validate it with
`python scripts/generate_physics_stub.py --check`. The generator reads the
source AST without importing TNFR, and the
[facade tests](tests/physics/test_physics_facade_imports.py) check typed exports,
runtime object identity and cold import boundaries.

For shared relational report export, select
`tests/sdk/test_relational_reports.py`. Preserve actual-class and subclass
admission, rejection of objects that only expose `to_dict`, native label
validation, exact fractions and unavailable fields. The cold-process control
must show that report owners load on the first export and that export imports
no research owner. Use guarded zero-horizon reports
or synthetic wiring for producer-backed types; an SDK export test must not
regenerate a selected scientific response.

Optional pre-commit setup requires installing `pre-commit` separately before
`pre-commit install`. [.pre-commit-config.yaml](.pre-commit-config.yaml)
configures Black, isort, pydocstyle and a local Bandit-command guard. That guard
uses Bash, which must be available on Windows. The hooks do not perform a code
review; CI's formatting gate checks all tracked files selected by those hooks.

For Markdown-only changes, use the relevant reference check. For site or
documentation-infrastructure changes, also run integrity and build checks:

The foundation record checker runs at the start of documentation integrity,
including CI. It validates the four pillar entries, their evidence hashes and
review associations and the program's declared activity. It gates no task:
open pillars and a physical-mapping activity pass. Run its independent
contract checks when changing it:

```sh
python scripts/check_research_prerequisites.py
python -m pytest tests/scripts/test_research_prerequisites.py -q
```

The
[research program](theory/RESEARCH_PROGRAM.md#foundation-record)
owns the substantive closure and review criteria. Machine checks validate
declared associations, hashes and review completeness; they do not establish
the scientific truth of a submitted proof.

The remaining documentation checks are a fast local gate, run before every
documentation commit:

```sh
python scripts/verify_internal_references.py --ci
python scripts/check_documentation.py
```

and the strict site build:

```sh
python -m pip install -e ".[docs]"
python scripts/prepare_docs.py
python -m mkdocs build --strict
```

The [documentation workflow](.github/workflows/docs.yml) runs both stages on
every push or pull request touching Markdown or documentation tooling. Run the
strict build locally when changing `mkdocs.yml`, navigation, catalogs, staging
scripts or rendered Markdown features; otherwise the fast gate suffices before
committing and the workflow result is the strict-build evidence. Report which
stage was run locally.

The reference checker accepts `--dirs` followed by files or directories,
including logical research chapter paths, to bound the check; an unknown
selected path fails instead of silently checking nothing. The staging script
validates the modular catalog and canonical chapter files before replacing
`build/docs-source/`, then stages the small program, chapters at their original
routes and other repository owners.
MkDocs renders that generated source into `site/`. Chapter links and frozen
evidence associations retain their original contexts. Edit canonical research
chapters directly, or use the optional reader workflow in
[Contributing](CONTRIBUTING.md#documentation), never either generated tree.
The documentation
stager queries Git once for recursive source trees: tracked files remain
eligible even when an ignore pattern matches, and untracked nonignored work
remains eligible. Git-ignored generated artifacts are omitted. The existing
extension and directory rules still apply within the repository; names of
parent directories do not exclude maintained sources. An extracted source tree
without Git metadata uses those positive rules alone; a failed inventory in a Git
checkout stops before replacing the previous stage. Staged inputs other than
Markdown are hard links to their sources when the filesystem supports them, so
retained evidence is not duplicated under `build/docs-source/`; staged Markdown
is copied, and every staging write replaces its target instead of writing
through a link. Unsupported filesystems fall back to copies.

The documentation integrity check also validates the theory catalog, its
generated navigation, operator contracts, grammar roles and glossary cards/index.
Its size check gives each chapter and maintained guide a 256-KiB budget and the
program a 64-KiB budget, both in bytes with normalized line endings. Research storage changes need the `tests/scripts/test_research_book*.py` contracts plus
the affected documentation and retained-evidence readers, without replaying
scientific producers.
Regenerate views with
`python scripts/check_documentation.py --write-generated` after changing their
source declarations, then rerun the read-only check.
It executes the Python block in the README's Quick start section and compares
its captured output with that section's declared output. Publication metadata
uses the same strict JSON reader as the engine, including duplicate-key rejection.

## Package content and size checks

Use the release extra and inspect both built package formats before publication:

```sh
python -m pip install -e ".[release]"
python -m build
python scripts/check_distribution.py dist
python -m twine check dist/*
```

The distribution check compares package modules, stubs and schemas with the
checkout, admits only the intended archive paths and rejects linked or
malformed members. Its report exposes compressed and expanded sizes. Default
review budgets are 10 MiB compressed per archive, 32 MiB expanded per archive
and 1 MiB per file. A budget is a packaging review threshold, not a mathematical
or performance limit; inspect unexpected contents before deliberately changing
the configured limits. Use `--help` for the supported overrides.

This checks the wheel and source distribution built for PyPI. Repository
source archives and the documentation site have different contents and size
requirements; see [publication payloads](.github/WORKFLOWS.md#published-payloads).
Retained frozen scientific evidence keeps its original bytes and dependencies.
Removing it merely to meet a package budget would not validate the package.

### Lightweight development bundle

Every release also delivers `TNFR-<version>-light-development.zip` and its
`.zip.sha256` sidecar as GitHub release assets. This is the minimum development
handoff for another agent: code, theory, ontology, documentation, instructions,
examples and tests from the selected commit, without Git history or installed
dependencies. The builder derives the version from that commit, not the live
working tree, and excludes bulky `docs/assets/` evidence while retaining the
site's `mathjax.js`. Omitted evidence remains in the full repository/Zenodo
archive and is individually recorded for retrieval; omission from the bundle is
not retirement and does not authorize regenerating frozen results.

Build an initial candidate from a committed tree with Python 3.11+ and Git:

```sh
python scripts/build_development_bundle.py --revision HEAD --output-dir artifacts/development-bundle
```

For publication, set `--revision` to the exact release commit/tag and pass
`--expected-tag` with the actual release tag. The tag must be `v` followed by
the version declared by that tree. Keep this output separate from `dist/`;
the bundle is not a PyPI distribution.

Before accepting each release bundle:

1. Verify the archive and sidecar, selected commit/version, byte-exact retained
   files, mirrored agent instructions and the declared omitted-evidence manifest.
2. Extract into a fresh directory. Read generated `START_HERE.md` and `AGENTS.md`
   and run `python scripts/development_bundle_evidence.py verify` there.
   The standard-library helper checks retained files and reports missing
   evidence explicitly; its `list` and `fetch` commands support retrieval of
   original evidence by pinned revision and SHA256.
3. Follow onboarding to install dependencies and run the README example and
   affected contract checks. Report the actual environment and selection;
   checksum verification does not execute the engine or validate research.
   Research checks needing omitted files require those files to be retrieved
   first. Do not substitute missing evidence with regenerated responses.

The [publication workflow](.github/WORKFLOWS.md#package-publication) independently
builds the bundle and verifies its extracted contents without installing engine
dependencies. A manual run retains it as an Actions artifact; a release run also
attaches the ZIP and sidecar to the release. The source archive and existing
Zenodo integration remain the full evidence distribution; no separate Zenodo
deposit is required for this development handoff.

### Release tools

The release command, the version bump, the About-box synchronization, the
publication gate and the asset attachment have their controls in the routine
gate. After changing one of them or the publication workflow, select:

```sh
python -m pytest tests/scripts/test_release.py tests/scripts/test_bump_version.py tests/scripts/test_sync_repository_about.py tests/scripts/test_check_release_gate.py tests/scripts/test_attach_release_assets.py -q
```

The bump controls run on copies of the real version owners and check the
ordering that refuses an earlier target against the recorded release order.
The release controls drive the command against an in-memory model of the
checkout's Git state, GitHub, the package index and the archive. They assert
the order of the changes, that a stopped run continues without repeating a
step and that a publication which cannot be confirmed is not recorded. The
gate, attachment and About-box controls answer for the `gh` client with
declared runs, assets and repository texts. None of them makes a network
request or publishes anything, and none executes the workflow: a change to its
YAML is only exercised by the next manual build-only run or release.

`python scripts/release.py <published version>` reads the real services and
changes nothing. Run it after changing the command to check its readers
against a release that already exists.

## Security checks

Follow [SECURITY.md](SECURITY.md) for reporting and trust boundaries:

```sh
python -m pip install -e ".[security]"
python -m pip_audit
python -m bandit -r src -c bandit.yaml
```

The dependency audit covers installed packages, including extras actually
installed; it does not automatically cover every optional dependency. Bandit's
configured exception is recorded in [bandit.yaml](bandit.yaml). A clean report
does not guarantee that dependencies or code contain no vulnerabilities.

## Validation workflow and reporting

1. Identify the affected contract and existing owners. Reproduce a suspected bug
   before the fix when feasible; distinguish a new counterexample from a measured
   baseline.
2. Add meaningful regression coverage when behavior or an important boundary
   changes. A small documentation correction need not add numerical tests.
3. Run affected checks. Broaden to dependents, optional backends or the default
   suite when changed scope or a failure justifies it. Do not rerun unrelated
   expensive research producers as a routine checklist item.
4. Report actual commands, interpreter and relevant dependency versions,
   pass/fail/skip counts, warnings and untested scope. Do not label a failure
   pre-existing without baseline evidence.

The `structural_rng` fixture supplies NumPy's generator with seed zero.
`structural_tolerances` supplies atol=1e-12 and rtol=1e-10; these are not
exact-theorem eligibility gates. Choose scale-appropriate numerical tolerances
and keep them distinct from represented exact equality. The autouse cleanup
resets selected global state; restore additional state your test changes.

Coverage is feedback, not proof of a physical invariant. With test dependencies
installed, a selected run can generate a report:

```sh
python -m pytest tests/sdk --cov=tnfr --cov-report=term-missing
```

The current project configuration does not enforce a coverage percentage.
The Python 3.11 CI job instead uses `--cov=src` to retain the whole source-directory
scope, with `-n 2 --dist loadfile`. Pytest-cov combines the workers' data and
produces terminal and XML reports. Do not wrap distributed pytest with
`coverage run`: that alone measures the controller instead of combining worker
execution. Coverage of Python subprocesses launched inside tests is a separate
configuration and is not enabled here.
