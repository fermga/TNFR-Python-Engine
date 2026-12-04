# Repository scripts

This directory contains maintained entry points for documentation, reproducibility,
validation, and research workflows. Every listed command resolves to a file in the
current repository.

## Documentation and repository maintenance

| Script | Purpose |
| --- | --- |
| `check_documentation.py` | Check the agent mirror, version references, operator contracts and grammar roles, public examples, technical/theory catalogs and navigation, glossary cards/index, and documentation build inputs. |
| `check_distribution.py` | Inspect completed wheel/sdist payloads against current package source and explicit publication size budgets, without extraction. |
| `generate_physics_stub.py` | Check the typed physics facade against its sole runtime export registry without importing the engine; `--write` regenerates that facade after a registry change. |
| `check_glossary.py` | Validate the canonical glossary's concept cards and generated index; no separate CLI or engine law registry. |
| `research_book.py` | Read the modular research catalog and canonical chapters, with legacy monolithic compatibility; list, extract or atomically replace one chapter. |
| `verify_internal_references.py` | Validate repository-relative Markdown targets and GitHub-style heading fragments. |
| `check_research_prerequisites.py` | Check the foundation record: the four pillars and the reviewed evidence that it binds by digest. It is an integrity check, and neither a proof checker nor a gate on any task. |
| `prepare_docs.py` | Build the deterministic MkDocs source tree under `build/docs-source`, hard-linking non-Markdown inputs when possible. |
| `clean_repository.py` | Preflight declared generated directories and package metadata before deletion; reject redirected paths and retain frozen source under `build/`. `--caches` adds tool and source bytecode caches and the source directories left without files, `--dry-run` lists targets and `--report` summarizes local disk usage without removing anything. |

Run `python scripts/check_distribution.py dist` after building distributions.
The [package checks](../TESTING.md#package-content-and-size-checks) define the
payload policy and configurable review budgets. `--json` prints a machine-readable
report to stdout; keep saved audit reports outside the distribution directory.

Run the complete documentation gate with:

```bash
make docs
```

## Release

| Script | Purpose |
| --- | --- |
| `release.py` | Print each step of a release as done or pending. With a version and `--execute`, run the pending steps: version owners and release commit, workflow validation, tag, GitHub release, publication workflow, confirmation of the release files, PyPI and the Zenodo record, publication record in the notes and the About box. Every step first reads what exists, so a stopped run continues. |
| `bump_version.py` | Print the current version and the next one, or with `--next` move every version owner to that release number and date. It writes nothing when a marker is missing, repeated or left over, and creates no commit, tag or release. |
| `sync_repository_about.py` | Compare the repository's About box with the description, documentation address and keywords of `pyproject.toml`; `--apply` writes the description, the website and the topics. |
| `check_release_gate.py` | Publication gate of the release workflow: the tag must be `v<version>` and the latest CI run of the exact commit must have succeeded. |
| `attach_release_assets.py` | Attach built files and an optional `SHA256SUMS` to an existing GitHub release; verify assets that already exist and never replace them. |
| `build_development_bundle.py` | Build the versioned development snapshot of a release from committed Git blobs, with the manifest that lets its omitted research evidence be retrieved and verified. |
| `development_bundle_evidence.py` | Verify a development bundle, or restore the release evidence that it omits, with the standard library alone. Hashes establish equality of bytes, and not authenticity. |

The [release checklist](../.github/WORKFLOWS.md#release-checklist) orders these
steps. The first three run locally through `git` and the maintainer's `gh`
client; `release.py` changes nothing without `--execute`. The last two run
inside the publication workflow through the runner's `gh` client; they are not
local release commands.

The reference check covers maintained Markdown and skips ignored `artifacts/`,
`output/`, `outputs/` and `results/` captures, whose paths and assertions retain
their original context. Local
research evidence is identified explicitly instead of linked as published content.

The reference check also resolves this repository's GitHub `blob/main` and
`tree/main` links against the checkout. It resolves reference-style links and
ignores Markdown examples inside fenced code blocks.
External websites and frozen run captures are outside this local check.

The operator table in `docs/API_CONTRACTS.md` and the logical grammar chapter's
role table are generated from their shared registries. Technical navigation
reads `docs/README.md`; theory navigation and its repository index are generated
from `theory/research_catalog.json`. The glossary index reads concept cards in
`theory/GLOSSARY.md`. Edit canonical chapters directly, or use the optional
`research_book.py` extract/replace workflow; do not edit generated navigation.
Keep `theory/RESEARCH_PROGRAM.md` within its 64-KiB budget. After an intentional contract, chapter
metadata or concept-card change, run
`python scripts/check_documentation.py --write-generated` and review the diff.
The ordinary gate verifies these generated views and complete catalog coverage;
it does not update documentation silently or maintain a second owner registry.

The [glossary template](../theory/GLOSSARY.md#card-template-and-admission-checks)
records definition, domain, premises, dependencies, maintained owners, evidence,
implementation, tests and limits. Its validator rejects malformed cards,
circular prerequisites and unsupported classification combinations. It checks
the existence of cited evidence, not its scientific truth, and does not run the
linked research tests or promote a concept automatically.

This validates references and executable examples before running a strict MkDocs
build. Generated documentation sources and the rendered `site/` directory are not
canonical sources.
Staging preserves fenced and inline code examples verbatim while rewriting
rendered local links. Staging and cleanup share the generated-directory guard;
neither follows a redirected output directory into source or another tree.
Cleanup removes only `build/docs-source` and `build/lib` within `build/`.
Other children can contain frozen evaluators or local preparations and are
retained; the parent directory is not a disposable output.

## Reproducibility and research

| Script | Purpose |
| --- | --- |
| `rebuild_failure_manifest.py` | Recover the latest failure record per integer input from an explicitly selected artifact directory; validate inputs before replacing the index. |
| `replay/register_manifest.py` | Register replay metadata for a stored run. |
| `run_self_optimization.py` | Execute the manifest-driven self-optimization workflow. |
| `run_self_opt_validation.py` | Run current-code regression suites selected by recommendation operation type; it does not apply or evaluate the recommendations. |

Use `--help` on scripts that expose command-line options. Reproducible runs retain source/configuration, inputs, seed, node/target order,
precision/backend, law, clock, events and residuals as applicable. The
[research evidence guide](../docs/guides/RESEARCH_EVIDENCE.md) owns artifact
admission and the distinction between inspection, preparation and execution.

Failure-manifest recovery requires `--artifacts-dir` and `--manifest`;
`--expected-count` optionally checks the number of distinct inputs. It does not
assume a historical run date, a GPU campaign or consecutive input numbers.
The resulting index compacts repeated inputs to their latest record; source
artifacts retain the complete captured history.

Manifest recovery, replay registration and recommendation discovery use the
shared JSON decoder: duplicate keys, nonfinite numbers and nonzero fractional
literals lost to represented zero reject, including in nested metadata.
These commands require the installed checkout described in [Testing](../TESTING.md).
Recovery validates every matching source artifact before writing its index.
Recommendation discovery skips well-formed JSON that is not a recommendation,
but malformed JSON stops the run before any mapped test suite executes.
Unknown valid operation names remain pending; an invalid present name cannot
fall through to another field.

Replay registration admits the selected inline/archive policy, partition list
and present telemetry before calculating its digest and ranges. Missing or null
telemetry is omitted from a range; it is not a measured zero. Range means use
the shared finite reduction. The file-list digest covers the ordered names,
not the contents of the named partition files or the truth of summary metadata.

Generated manifest, registration and self-optimization reports use shared
atomic writers. Invalid encoding or values cannot truncate an existing report.
Recovery/registration outputs and self-optimization summaries cannot replace
their input artifacts; a regression report cannot replace a discovered
recommendation payload. These path checks precede optimization or suite execution.

The self-optimization runner admits consumed partition metadata and telemetry
before dispatching that partition. Missing or null observations stay unavailable;
present malformed sequences or observations produce an explicit failed partition.
An explicitly supplied nodal-state sequence takes precedence over the metadata
sequence, including an empty list or null. Unused archive metadata is retained
without acquiring numerical meaning. Cross-partition means omit unavailable
observations; a nodal-field mean requires every supplied sample. Shared finite
reductions preserve representable means and cancellation, while unrepresentable
differences fail explicitly. CLI progress goes to stderr; stdout contains the
strict JSON summary.

Partitions supply an explicit serialized graph. The SDK wrapper uses these checkout scripts;
an installation lacking the scripts receives an explicit checkout requirement.
Its assessment is a dry run: it does not dispatch the proposed operators and
its `promotable` mapping is empty.

Self-optimization snapshots represent an unavailable coherence-length estimate
as `telemetry.canonical.xi_c: null`, with `xi_c_available: false` and
`xi_c_provenance` from the shared estimator. Finite estimates retain their value
and fit/fallback provenance. Invalid primitive state or other invalid diagnostic
output yields `telemetry: null` with `telemetry_error`; it is not converted into
an unavailable coherence-length estimate.

Dry-run payloads use strict JSON and hash the exact stored UTF-8 bytes, including
their line endings. The payload and its `.sha256` sidecar are each written
atomically, but are not a joint filesystem transaction. Serialization failure
preserves both existing files; the digest detects changed bytes, not source
authenticity or scientific validity.

Structural-balance checks use the shared
[conservation diagnostics](../src/tnfr/physics/conservation.py) and
[contract tests](../tests/core_physics/test_conservation_laws.py). A measured
nonzero residual must remain a nonzero residual; a private phase/pressure
smoothing script cannot verify the nodal law or a general conservation theorem.
The [scope record](../theory/research/archive/README.md#foundation-reassessment-2026-09-20)
owns the retired validation entry point and its replacement.

## Related commands

- `make validate` checks imports, documentation integrity, and the SDK test area.
- `make self-optimize` and `make self-optimize-validate` run the manifest workflow.
- `pip install -e ".[security]"` installs the tools required by `make security`.

The regression report uses `validated`/`regressed` status labels
for suite exit codes and explicitly reports its `validation_scope`. A passing
mapped suite is not evidence that a recommendation was applied or improved the
network. The default operation mapping is empty; operations remain pending
until an appropriate regression suite is explicitly configured. The archived
lab's arithmetic tests are not an automatic validation target.

See [ARCHITECTURE.md](../ARCHITECTURE.md), [TESTING.md](../TESTING.md), and
[SECURITY.md](../SECURITY.md) for the governing contracts.
