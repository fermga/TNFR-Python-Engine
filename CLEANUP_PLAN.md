# Second cleanup and optimization: working plan

Temporary working file. It is not part of the documentation set and it is
deleted by the last step. Paths are written in backticks on purpose (no
Markdown links), so the reference checker ignores it.

**Resumen en español.** Estamos haciendo una segunda limpieza del repositorio:
(1) retirar todo lo que no trate directamente de la estructura y la dinámica
del paradigma TNFR, (2) simplificar la documentación y (3) rediseñar los
límites de tamaño de los documentos. Nada se ha confirmado (commit) ni
publicado. Para continuar: leer las secciones 1 a 4 una vez, ir al primer paso
sin marcar de la sección 5 y anotar cada avance en la sección 6.

## 0. How to resume

1. Read sections 1 to 4 once. They hold the mandate, the safety rules and the
   decision rules; do not re-derive them.
2. Go to section 5 and continue at the first unchecked step. Each step states
   what to do and the check that closes it. Do not tick a step without running
   its check.
3. After every step append one line to section 6 (date, step, result, anything
   surprising). If you stop in the middle of a step, say exactly where.
4. Take a snapshot (section 2) after each completed phase.
5. Nothing is committed, pushed, tagged or released unless the user asks.
6. **No release before this plan is complete** (user decision, 2026-12-01,
   directive 4 below). That means no version bump, no `v<version>` tag, no
   GitHub release, no PyPI upload and no Zenodo version until every step of
   section 5 through E6 is ticked. A request to release while steps remain
   open is answered by naming the open steps, not by releasing.

## 1. Mandate

User directives, verbatim:

1. "hagamos una segunda limpieza y optimizacion del repo esta vez con permiso
   para eliminar todo lo que a estas alturas de nuestro conocimiento del repo
   ya sea inutil u obsoleto. pon especial enfasis tambien en optimizar la
   documentacion y esos limites que algun otro agente impuso sin perder
   simplicidad ni claridad sobre el repo y el paradigma"
2. "puedes eliminar tambien todo lo que no tenga que ver directamente con la
   estructura y dinamica del paradigma tnfr, el resto son investigaciones que
   ya se podran abordar cuando el paradigma este completamente desarrollado"
3. "idealmente deja un plan de limpieza y optimizacion que podamos ir siguiendo
   por si nos quedamos sin creditos en esta sesion ..."
4. "no hagas la nueva release de gh hasta que el plan de limpieza este
   completo, dejalo declarado" (2026-12-01, second session). The release that
   follows the cleanup is 0.0.5: the user increments one digit per release.

Scope that stays: NFR state and identity, the nodal equation and its
parameters, the 13 operators and the grammar, the native relational flow,
structural fields and diagnostics, collective organization through operators,
the foundations and the four pillars, the engine with its contracts and tests.

Scope that is retired (recoverable, see section 2): the normalized-sine
comparison corpus, organized / mixed / localized source-port studies, physical
correspondences, variational and gauge auxiliary models, arithmetic, Riemann
and number theory, applications, parked lines, the observational-interface
application, and engine modules that nothing reaches.

## 2. State and safety

- Repository `C:\TNFR-Python-Engine`, branch `main`, HEAD
  `4160b01ccd293ff710b42ac6c50017b49211db22`, equal to `origin/main`.
- The working tree also carries the **uncommitted, fully verified result of
  the previous task** (audit fixes, the joint Coupling repair evaluation with
  verdict `repaired_as_predicted`, the ring question as the program's current
  question). Do not discard it. All gates were green on that state.
- Backup of that state, taken before this cleanup started:
  `refs/backup/pre-second-cleanup-20261201` =
  `f418cfd58b6b3591893c325713808fd2c735f2cd` (local ref, not pushed).
  - Restore one path: `git checkout refs/backup/pre-second-cleanup-20261201 -- <path>`
  - Inspect: `git --no-pager show refs/backup/pre-second-cleanup-20261201:<path>`
- Snapshot procedure (does not touch the index, the branch or the stash):

  ```powershell
  $env:GIT_INDEX_FILE = "$env:TEMP\tnfr-backup-index"
  git read-tree HEAD; git add -A 2>$null
  $tree = git write-tree
  $commit = git commit-tree $tree -p HEAD -m "backup: <label>"
  git update-ref refs/backup/<label> $commit
  Remove-Item Env:GIT_INDEX_FILE; Remove-Item "$env:TEMP\tnfr-backup-index"
  ```

- Retired material is linked by **permalink to the pushed HEAD**:
  `https://github.com/fermga/TNFR-Python-Engine/blob/4160b01ccd293ff710b42ac6c50017b49211db22/<path>#anchor`.
  The recovery index is `theory/research/archive/README.md`.

Never edit or delete:

- `theory/nodal/NATIVE_FOUNDATIONAL_ACCOUNT.md` and
  `theory/research_prerequisites.json` (hash-pinned pillar evidence), and
  `artifacts/native-*` (tracked pillar evidence and reviews).
- Every file the pinned account links, in particular
  `src/tnfr/dynamics/{adaptation,relational}.py`,
  `src/tnfr/operators/{_coupling_stage_kernel,coupling,factor_contracts,network_stage}.py`,
  `src/tnfr/operators/preconditions/__init__.py`,
  `src/tnfr/research/native_capacity_selection.py`.
- `tests/operators/_triangle_joint_repair_rule.py` (frozen; its reader requires
  an empty source drift) and the rest of the joint-repair line:
  `tests/operators/test_acquired_triangle_joint_repair.py`,
  `tests/operators/test_triangle_joint_repair_evidence.py`,
  `src/tnfr/research/resonance_coupling.py`, `theory/COUPLING_COMPOSITION.md`.
- Untracked or ignored local content: `bibliografia/`, local `artifacts/`,
  `.venv313/`.
- `AGENTS.md` and `.github/agents/my-agent.md` must stay byte-identical.

Environment:

- Always `.\.venv313\Scripts\python.exe` (CPython 3.13). Use `-B` for ad hoc
  scripts. `core.autocrlf=true`: most working files are CRLF; preserve each
  file's line ending when scripting. `theory/RESEARCH_PROGRAM.md`,
  `theory/research_catalog.json` and `docs/API_CONTRACTS.md` are LF.
- Never run pytest with an empty file list (it runs the whole suite). The full
  routine gate takes about 11 minutes; run it alone.
- black and isort must be run in chunks over existing tracked files.
- The two `python.exe` processes of the VS Code flake8 extension are not ours.

## 3. Decision rules

**Chapters.** Keep exactly the 60 chapters listed in section 7; retire the
other 176 of `theory/research_catalog.json`.

**Engine source.** Auxiliary modules match

```
^tnfr\.(riemann|factorization|primality|_optional_apps)(\.|$)
|^tnfr\.physics\._?(relational_sine|sine|organized|mixed|c\d|localized|variational|gauge)
|^tnfr\.physics\.phase_cycle_geometry$
```

Anything that imports an auxiliary module, directly or not, is tainted and is
retired. A source module stays when it is untainted and reachable by imports
from: the public API (`tnfr`, `tnfr.sdk.*`, `tnfr.cli.*`), a link in a kept
chapter, an execution-map row of a kept chapter, a link in the pinned account,
`tests/operators/` or `scripts/`. Everything else is retired.

**Tests.** A test stays when everything it imports stays and it reads no
retired file by path. Tests of retired modules go with them.

**Benchmarks and examples.** Keep those linked by a kept chapter (text or
execution-map row) and untainted, `examples/01_foundations/`, and the engine
performance instruments `benchmarks/{graph_fixtures,nodal_lookup_scaling,stable_node_offset_scaling}.py`.
Retire the rest and all of `applications/`.

**Assets and tracked artifacts.** Keep what a remaining tracked text file
references, plus everything in the never-touch list. Decide this after the
documentation is aligned (step C8), not before.

**Links from kept documents to retired files.** Theory chapters: rewrite the
link as a permalink, or delete the sentence when it only inventories retired
work. Engine documentation: remove the section that describes a retired API.
A negative result stays only as one concise sentence where it prevents
repeating work on an active question.

**Size limits (decided design, step D).** Two byte budgets replace the current
rules (4,000 physical lines per owner, 96 KiB for the program):

- every maintained Markdown owner: 256 KiB. Bytes measure reading cost; a
  physical-line cap is gamed by long lines and pinned five active operator
  chapters at 3,9xx lines. All 60 kept chapters already fit (largest:
  `EMISSION_EPISODES` 234 KiB).
- `theory/RESEARCH_PROGRAM.md`: 64 KiB of narrative. The generated chapter
  routes (38% of its bytes today) move to the generated `theory/README.md`.

No exemptions and no second metric. Splitting a chapter is done by model and
responsibility only when it needs room, never to satisfy a counter.

## 4. Tooling in `.cleanup/`

- `cleanup_plan.py`: recomputes the plan from the working tree with the rules
  of section 3 (`python -B .cleanup\cleanup_plan.py --write`). **Run it only
  before step A2.** After files are deleted its result is no longer the plan.
- `plan.json`: the frozen plan (`keep_chapters`, `retire_chapters`,
  `src_keep`, `src_retire`, `other_keep`, `other_retire`). Step A1 freezes it.
- `retired_paths.txt`: every path removed by this cleanup, one per line,
  appended by each deleting step. It drives the permalink rewrite (C3) and the
  recovery record (C9).
- `linked_by.json`, `unused_cluster.json`: analysis data (who links what; the
  engine modules that are only re-exported).

## 5. Steps

Legend: `[x]` done and checked, `[~]` in progress, `[ ]` pending.

### Phase A. Retire out-of-scope research

- [x] A0. Remove the auxiliary facets from the SDK: in `src/tnfr/sdk/simple.py`
  the symplectic, particle, gauge, sine-pair, factorization and primality
  methods and report classes; in `src/tnfr/sdk/__init__.py` their three
  exports. (`Network.winding` stays.) Both files parse; tests not yet rerun.
- [x] A1. Freeze the lists. Apply the instrument rule and the guards in the
  tool, run it, then write `plan.json` and `retired_paths.txt`. Guards: no
  retired path is named in `theory/research_prerequisites.json`, in the pinned
  account (except the four chapter targets of step C1) or in the never-touch
  list; no `conftest.py` or shared test helper used by a kept test is retired.
  Check: the tool prints no violation; counts recorded in section 6.
- [x] A2. Delete retired Python files (source, tests, benchmarks, examples,
  applications, scripts) from `plan.json`, then whole directories that are out
  of scope: `src/tnfr/{riemann,factorization,primality,parallel,sparse,multiscale,visualization,services,recipes}`
  (not `schemas/`: `grammar.json` is package data required by `scripts/check_distribution.py`),
  `src/core`, `src/tetrad_evaluator.py`, `applications/`, `tests/parallel`,
  `examples/{03_riemann_zeta,04_riemann_L_twisted,05_type_hygiene,07_number_theory,10_applications}`.
  Remove directories left empty and `__pycache__` leftovers.
  Check: `git status --porcelain | Measure-Object`; no kept file deleted
  (compare with `plan.json`).
- [x] A3. Repair the engine after the deletions:
  - string registries that the import graph cannot see:
    `src/tnfr/sdk/relational_reports.py` (`_OWNER_MANAGED_REPORTS`),
    `src/tnfr/physics/__init__.py` (lazy export table), `src/tnfr/__init__.py`;
  - package `__init__` files that re-export retired modules
    (`mathematics`, `dynamics`, `research`, `validation`, `telemetry`,
    `config`, `constants`, `engines/constants`, `tools`, `metrics`);
  - `pyproject.toml` (console script `tnfr-is-prime`, extras only used by
    retired packages, `testpaths`, mypy overrides), `MANIFEST.in`
    (`scripts/tnfr_is_prime.py`), CLI commands, `.github/` workflows,
    `Makefile`, stub files (`*.pyi`) of retired modules.
  Check: `python -B -c "import tnfr, tnfr.sdk, tnfr.cli"`; every module under
  `src/tnfr` imports (walk and import); `python -m flake8 src`;
  `python -m mypy src/tnfr`.
- [x] A4. Retire the tests bound to retired files by path (examples run by
  path, benchmark producers, retired chapters or assets). Find them with
  `python -m pytest --collect-only -q -p no:cacheprovider` (collection errors)
  and by searching kept tests for the paths in `retired_paths.txt`. Prune
  `tests/consumed_trajectories.txt` of deleted nodes. Rewrite, do not delete,
  `tests/sdk` tests that mix kept and retired facets.
  Check: collection has no error.
- [x] A5. Delete the retired chapters (`plan.json` `retire_chapters`), the
  sine contracts and guides `docs/contracts/relational/SINE_*.md` and
  `docs/guides/relational/SINE_*.md`, and
  `TNFR_lineas_de_investigacion.txt`. Append to `retired_paths.txt`.
  Check: the 60 kept chapters and the never-touch list exist.
- [x] A6. Snapshot taken as `refs/backup/second-cleanup-A-python` (after A4, before the chapters were deleted).

### Phase B. Engine facets outside the scope

Each item: read the consumers first, remove the facet and its tests together,
then run the tests of the touched packages.

- [~] B1. Arithmetic inside the engine: `mathematics/{number_theory,optimized_primality,arithmetic_pressure,padic_tower}.py`,
  `dynamics/adelic.py`, `tools/tnfr_is_prime_cli.py`. Known consumers:
  `mathematics/__init__.py` (re-export near line 50),
  `physics/structural_morphism.py` (`audit_structural_morphisms`, p-adic part
  near lines 747-823), `dynamics/optimization_orchestrator.py` (adelic enum
  member, options, profile, strategy selection, `_execute_adelic_optimization`,
  statistics), `engines/pattern_discovery/mathematical_patterns.py`
  (`_arithmetic_context`), `tests/test_adelic_phase_coherence.py`.
- [ ] B2. Observational-interface application:
  `validation/{structural_interface,temporal_interface,multichannel_interface,interface_baselines,signal_confrontation}.py`,
  their exports in `validation/__init__.py`, `docs/STRUCTURAL_INTERFACE_THEORY.md`,
  tests `tests/test_{structural_interface_*,temporal_interface,multichannel_interface,signal_confrontation*,external_phase_gate_validation,breast_cancer_phase_gate_demo,wine_quality_phase_gate_demo}.py`.
  `validation/phase_gate.py`: keep only if an engine path uses it as the U3
  phase gate; otherwise it goes with the application.
- [ ] B3. Symplectic sector. Decided: it is auxiliary (the SDK docstring called
  it "auxiliary ambient symplectic model ... does not derive this model from
  the nodal flow"; its glossary card lost its evidence with
  `TNFR_VARIATIONAL_PRINCIPLE`). Remove `physics/symplectic_substrate.py`, the
  optional sector of `physics/fields.py` (near lines 957-1092),
  `physics/metriplectic.py` if it cannot stand without it, their tests, and
  section 7.2 of `FUNDAMENTAL_THEORY.md`. The SDK facet stays removed.
- [ ] B4. `physics/emergent_particles.py`: `physics/fields.py` imports
  `winding_number` from it. Keep the structural winding and profile helpers;
  remove particle-catalog labels only if they separate cleanly.
- [ ] B5. `tnfr.research.frozen_source`: the restore and inspect adapters only
  serve retired freeze schemas. Remove them with
  `scripts/restore_frozen_source.py`, its tests and guide sections. Keep
  `working_source_drift` and `artifact_io`.
- [ ] B6. Kept modules that lost every direct test in A2: decide each one
  (retire with its owner link as permalink, or add a focused test):
  `physics/regional_phase_lock.py` (owner `FORCED_PHASE_LOCKING`),
  `operators/nodal_remainder_runtime.py`, `sdk/relational_reports.py` (rewrite
  its test after pruning the registry), `dynamics/{advanced_cache_optimizer,distributed_fft,unified_mathematical_cache_orchestrator}.py`,
  `utils/{cache_layers,unified_cache}.py`.
- [ ] B7. Check: `python -m pytest -n 2 --dist loadfile -q -p no:cacheprovider tests/sdk tests/cli tests/mathematics tests/engines`
  plus the tests of every touched package. Snapshot `refs/backup/second-cleanup-B`.

### Phase C. Align the documentation

- [x] C1. `theory/research_catalog.json`: 60 chapters, fewer and simpler
  groups, and compatibility aliases for the four retired targets the pinned
  account links: `theory/PHYSICAL_REGIME_CORRESPONDENCES.md`,
  `theory/nodal/SINE_COLLECTIVE_PRESSURE_HANDOFF.md`,
  `theory/nodal/SINE_CONSTITUTIVE_INFORMATION.md` (anchor
  `global-closure-pressure-comparison`), `theory/nodal/SINE_PRESSURE_COMPLETION.md`.
  Aliases live in `scripts/research_book.py` (`Alias`, `_alias_body`); if an
  alias page cannot carry an anchor, add that small generic capability there
  instead of touching the pinned file. Drop the three old aliases if no
  retained frozen document links them. Then
  `python scripts/check_documentation.py --write-generated`.
- [x] C2. `theory/THEORY_TO_EXECUTION.md`: remove the rows of retired chapters
  (about 198 of 302) and rows whose every target is retired.
- [x] C3. Rewrite links from kept documents to paths in `retired_paths.txt`
  as permalinks (script; preserve line endings). About 270 in chapters; the
  heaviest are `EMERGENT_ONTOLOGY` (50), `DIAGNOSTIC_AND_GRAMMAR_SCOPE` (32),
  `OPERATOR_MECHANISMS` (25), `BIBLIOGRAPHIC_METHODS` (24),
  `STRUCTURAL_OPERATORS` (14), `NODAL_PARAMETER_FOUNDATIONS` (14).
- [x] C4. In those heavy chapters, delete sections that only inventory retired
  investigations. Keep definitions, proofs and results of the kept scope.
- [x] C5. `theory/GLOSSARY.md`: remove or re-point the concept cards whose
  evidence is retired (`scripts/check_glossary.py` requires a local,
  non-archive evidence link per card).
- [x] C6. Engine documentation: remove sections on retired APIs from
  `docs/API_CONTRACTS.md`, `docs/contracts/RELATIONAL_DYNAMICS.md`,
  `docs/guides/REGIONAL_AND_RELATIONAL.md`, `docs/CLI_AND_SDK.md`,
  `docs/README.md` (catalog), `ARCHITECTURE.md`, `TESTING.md`,
  `CONTRIBUTING.md`, `scripts/README.md`, `.github/WORKFLOWS.md`; rewrite
  `examples/README.md` and `benchmarks/README.md` for what remains.
- [x] C7. `README.md` (the resonance paragraph, the capability table, physical
  links) and `AGENTS.md` with its mirror: section 1 (the physical assessment
  owner is retired; the prerequisite gate stays), section 3 (the normalized-sine
  comparison row), section 6 (limits, routes, retention), link definitions.
- [x] C8. Assets and artifacts: delete `docs/assets/**` and tracked
  `artifacts/**` that no remaining tracked text file references, keeping the
  never-touch list. Clean `.gitattributes` patterns that match nothing.
- [x] C9. Recovery record: add this cleanup to
  `theory/research/archive/README.md` (what was retired, recovery commit, how
  to restore). That file is raw-bytes CRLF.
- [ ] C10. Root files and configuration with no remaining use: check
  `.semgrep.yaml`, `bandit.yaml`, `pyrightconfig.json`,
  `.pre-commit-config.yaml`, `Makefile`, `.env.example`, `typings/`.
- [x] C11. Check: `python scripts/check_documentation.py`,
  `python scripts/verify_internal_references.py --ci`,
  `python scripts/check_research_prerequisites.py` (4 of 4 resolved, physical
  mapping still blocked). Snapshot `refs/backup/second-cleanup-C`.

### Phase D. Limits and the research program

- [x] D1. `scripts/check_documentation.py`: replace
  `MAX_DOCUMENTATION_OWNER_LINES` and the 96 KiB program budget with the two
  byte budgets of section 3 (constants near lines 216-217,
  `check_documentation_size` near line 291); update its tests in
  `tests/scripts`.
- [x] D2. DROPPED (see log): the generated routes shrank to 8 KB with 60 chapters, so they stay in the program. Original text: move the generated chapter routes out of
  `theory/RESEARCH_PROGRAM.md` into the generated `theory/README.md`
  (`scripts/research_book.py`).
- [x] D3. Rewrite the program narrative compactly. Keep: objective, reading
  route, supported capabilities, the selection criterion, the current
  question (ring fixed support under leaf-requested Coupling), milestones, the
  four pillars and the prerequisite gate, F1-F4, the P1-P5 note. Remove stale
  sections (two-port exclusion selection, closed passive contact, the
  consolidation sequence, preserved-results inventories, hierarchy narrative).
- [x] D4. State the new limits once in `AGENTS.md` (and mirror) and
  `CONTRIBUTING.md`; remove the old wording everywhere.
- [x] D5. Check: the documentation gate of C11.

### Phase E. Verification and close

First pass, on the state before B1b. Closed on 2026-12-01 after the extra
checks and repairs recorded in the log (the commands below alone were not
enough); the user decides whether to commit that state before the engine
items continue.

- [x] E1. Format and lint: black and isort in chunks, `python -m flake8 src`,
  `python -m mypy src/tnfr`.
- [x] E2. `python -m pytest -n 2 --dist loadfile -q -p no:cacheprovider`
  (full routine gate, alone).
- [x] E3. Documentation: `python scripts/check_documentation.py --write-generated`,
  then the three checks of C11, then `python scripts/prepare_docs.py` and
  `python -m mkdocs build --strict`.
- [x] E4. Distribution: `python -m build --no-isolation --outdir <temp>` and
  `python scripts/check_distribution.py <temp>`.
- [x] E5. `AGENTS.md` and `.github/agents/my-agent.md` identical; no stray
  temporary files; `python scripts/clean_repository.py --report`.

Second pass, after B1b to B6 and C10. Same commands as E1 to E5, plus the
development-bundle dry run described in the log:

- [ ] E1 again (format and lint over the files touched since the first pass,
  then `flake8 src` and `mypy src/tnfr`).
- [ ] E2 again (full routine gate, alone). The routine gate is not enough:
  also run `python -m pytest tests --collect-only -q -p no:cacheprovider`
  (CI does), the three scans `.cleanup/{stale_mentions,dangling_names,check_import_names}.py`,
  and the suites outside the gate,
  `python -m pytest tests/mathematics tests/physics tests/research -n 2 --dist loadfile -q -p no:cacheprovider`
  (about 23 minutes; 11 setup errors in two files predate the cleanup, see
  the log).
- [ ] E3 again.
- [ ] E4 again.
- [ ] E5 again.
- [ ] E6. Report to the user: what was retired and how to recover it, what
  changed in the limits, what was not verified, decisions left to them.
  Remove the maintenance notice from `AGENTS.md` and its mirror, then delete
  this file and `.cleanup/`. The report also says that the plan is complete,
  so the release the user has in mind (0.0.5) is now allowed, and that it
  still needs their explicit request. It follows the release checklist in
  `.github/WORKFLOWS.md` and the "Releases" paragraph of `AGENTS.md` section 7:
  bump the version in every owner, commit, push, CI green on that exact
  commit, annotated tag `v0.0.5`, GitHub release (it triggers PyPI and
  Zenodo), then attach wheel, sdist and `SHA256SUMS` and confirm the DOI.
  Before tagging, confirm with the user what PyPI lists: the tag history has
  an old `v9.5.1`. Before the release also settle the sentence of `AGENTS.md`
  section 5 that cites the frozen October consolidation record as the
  description of a fresh checkout.

### Phase F. Optional engine consolidation (only after E is green)

- [ ] F1. `.cleanup/unused_cluster.json` lists 89 engine modules (about 34,000
  lines) that core paths reach only through package re-exports: FFT, cache and
  GPU layers, self-optimization engines, `security/{database,subprocess,validation}`,
  backends, parts of `validation` and `metrics`. Many are public API surface,
  so this is not a deletion list. For each cluster: delete it only when no
  core path imports it, no maintained document presents it as supported (or
  that text is removed) and its tests go with it. Otherwise report it to the
  user as a candidate.

## 6. Progress log

- 2026-12-01. Inventory, link graph and import graph built. Backup ref
  created. A0 done.
- 2026-12-01. Plan computed with chapter-link seeds: 60 chapters keep / 176
  retire; source 528 keep / 418 retire; tests 988 keep / 635 retire;
  benchmarks 39 / 121; examples 34 / 115 (before the A1 refinements). Kept
  chapters hold about 270 links to retired targets outside the execution map
  and the glossary, almost all cross-references, so the kept set is coherent.
  Only eight kept modules lose all their direct tests (B6). This plan written.
  A1 follows.
- 2026-12-01. A1 done: lists frozen in `.cleanup/plan.json` (source 529 keep /
  417 retire; tests 1000 keep / 623 retire plus 13 path-bound tests in
  `.cleanup/path_bound_tests.txt`; benchmarks 55 / 105; examples 35 / 114;
  `applications/` whole). No guard violation. Instrument rule as applied: keep
  when a kept chapter mentions the file, or a kept test uses it and no retired
  chapter owns it, minus the out-of-scope name pattern in the tool.
- 2026-12-01. A2 done: 1,296 files deleted (20.4 MB), 32 empty directories
  removed, no kept file missing. Paths logged in `.cleanup/retired_paths.txt`.
  The package does not import yet (registries and re-exports still name
  retired modules). A3 follows.
- 2026-12-01. A3 done: pruned the lazy export table of `physics/__init__.py`
  (259 entries, stub regenerated with `scripts/generate_physics_stub.py --write`)
  and `_OWNER_MANAGED_REPORTS` in `sdk/relational_reports.py` (140 entries);
  `sdk/__init__.pyi`; two stale `testpaths` in `pyproject.toml`. Every module
  under `src/tnfr` imports; `flake8 src` clean; `mypy src/tnfr` clean on 529
  files. `.cleanup/check_imports.py` repeats this check ("core" string hits
  are false positives). Left for B1: console script `tnfr-is-prime`,
  `MANIFEST.in` entry, matplotlib extras.
- 2026-12-01. A4 done. Full routine gate after A2: 14,695 passed, 3 failed
  (two tested the retired compat shims `constants/{init,metric}.py`, one the
  SDK stub); fixed. `tests/sdk/test_simple_advanced.py` pruned of retired
  facets. 28 mixed test files restored from the backup ref with only their
  retired parts removed (`.cleanup/salvage_tests.py`, list in
  `.cleanup/salvaged_tests.txt`; 746 tests pass), which brings back three
  routine-gate files. 68 research-suite tests owned only by retired chapters
  removed (retention policy: evidence and tests go with their line), keeping
  the three that are the only direct cover of a kept module.
  `tests/consumed_trajectories.txt` needed no change.
- 2026-12-01. A5, C1, C2, C3, C5 done. 189 documents deleted (176 chapters,
  12 sine contracts and guides, the portfolio pointer). Catalog: 60 chapters
  in 9 groups; four compatibility aliases for the pinned account's retired
  targets; the three old aliases and their stubs removed. The alias page now
  also points to the recovery records (`scripts/research_book.py`,
  `RECOVERY_INDEX`). Execution map: 202 rows and three empty sections removed
  (193 KB to 44 KB). `.cleanup/prune_docs.py directories` removed 666
  anchor-alias entries and 23 scope-table rows whose owner is retired; no
  kept document used those anchors. `.cleanup/prune_docs.py glossary` dropped
  14 concept cards (sine-law, resonance, pulse, arithmetic, symplectic,
  measurement-bridge and others) and repaired dependencies.
  `.cleanup/rewrite_links.py --apply` turned 818 remaining links into
  permalinks. The archived receiver study was removed (its only users were
  retired). `check_documentation.py` passes; `verify_internal_references.py`
  reports 4 broken links: three in the program (fixed by D3) and one in the
  archive README (fixed by C9).
  Notes for whoever continues: (1) `check_research_prerequisites.py` also
  carries the 96 KiB program admission (`_bytes(path, 96 * 1024)`), so D1 must
  change it too; (2) D2 is dropped; (3) `plan.json` is the A1 freeze, later
  steps retired more, so use `retired_paths.txt` as the record.
  D3 and C9 follow.
- 2026-12-01. D3 and C9 done. Program front rebuilt by
  `.cleanup/rewrite_program.py` (verified sections kept verbatim: current
  question, milestones, open foundation, pillars, prerequisite, operator
  specification list, F1-F4, physical stages): 113 KB with permalinks to
  46 KB (front 38 KB, generated routes 8 KB). All anchors that other files
  use are preserved. The program already states the new budgets (64 KiB and
  256 KiB), so **D1 must follow** to make the checker agree. Recovery record
  added to `theory/research/archive/README.md` (`#scope-reduction-2026-12-01`).
  Gates: `check_documentation.py` passes, `verify_internal_references.py --ci`
  passes (5,194 references), prerequisites 4 of 4 with physical mapping
  blocked. Snapshot `refs/backup/second-cleanup-docs-1`.
  D1 follows.
- 2026-12-01. D1, D4, C4 done. Checker: `MAX_DOCUMENTATION_OWNER_BYTES = 256 KiB`
  for every maintained owner and `MAX_RESEARCH_PROGRAM_BYTES = 64 KiB`, both
  measured with normalized line endings; `check_research_prerequisites.py`
  uses the same 64 KiB (`PROGRAM_ADMISSION_BYTES`). Tests updated in
  `tests/scripts` (280 pass). The limit and scope statements were updated in
  `AGENTS.md` (sections 1, 3 and 6, mirror identical), `CONTRIBUTING.md`,
  `TESTING.md`, `ARCHITECTURE.md`, `docs/README.md`, `scripts/README.md`.
  C4: removed seven sections that only summarized retired work (ontology 1.3
  and 1.4 and the operator-study table of 1.6; four sections of
  `DIAGNOSTIC_AND_GRAMMAR_SCOPE`), 529 lines. Sections that mix kept results
  with retired references keep their permalinks; a later editorial pass can
  shorten them (`python -B .cleanup/dead_link_sections.py <file>` no longer
  finds them once rewritten; search for `blob/4160b01` instead).
  C6 to C8 follow.
- 2026-12-01. C6, C7, C8 done; B1 half done.
  C8: removed `docs/assets/{collective_pressure_handoff,sine_metric_connection,organized_computable_prediction,organized_observed_prediction}`
  and `artifacts/parent-child-cut-direct-response-20261023` (32.8 MB, no
  remaining user) and six stale `.gitattributes` patterns; 11 more tests of
  retired lines (`test_c6_winding_*`, `test_sine_*`, `test_organized_*`) and
  `tests/sine_evidence_helpers.py` removed after checking none was the only
  cover of a kept module. Kept assets: every group a remaining file references,
  plus `artifacts/native-*` and `artifacts/bibliography-*`.
  C6/C7: `benchmarks/README.md` and `examples/README.md` rewritten for what
  remains; the sine adapter section and rows removed from `ARCHITECTURE.md`;
  12 sine rows removed from the `docs/README.md` catalog; application,
  primality, factorization, cookbook and HTTP-dispatcher passages removed
  from `README.md`, `TESTING.md`, `SECURITY.md`, `docs/API_CONTRACTS.md`
  (new section "Retired application surfaces"), `docs/CLI_AND_SDK.md`,
  `.github/WORKFLOWS.md`, `scripts/README.md`, `mkdocs.yml`,
  `scripts/prepare_docs.py`. Documentation gates pass (5,175 references).
  B1a done: removed `tools/tnfr_is_prime_cli.py`, `scripts/tnfr_is_prime.py`,
  `mathematics/{optimized_primality,arithmetic_pressure}.py`, their two test
  files, the `tnfr-is-prime` console script, the `MANIFEST.in` entry and the
  two expectations in `scripts/check_distribution.py`.
  **B1b is NOT done and is the main open engine item.** `number_theory.py`,
  `padic_tower.py` and `dynamics/adelic.py` are imported by engine services:
  - `dynamics/optimization_orchestrator.py`: import (l.47), enum member
    `ADELIC_CACHE` (l.74), option `adelic_interpolation_tolerance` (l.92),
    attribute `adelic_engine` (l.312, 317), strategy selection (l.355-357),
    scoring (l.432-435), dispatch (l.484-485), method
    `_execute_adelic_optimization` (l.766-884), statistics (l.1109), module
    docstring (l.4); `dynamics/self_optimizing_engine.py` l.1085 maps
    `"cache"` to that strategy; `constants/canonical.py` l.251-253 holds two
    adelic constants. `OPT_ORCH_ARITHMETIC_BOOST_CANONICAL` has other users
    and stays.
  - `engines/pattern_discovery/mathematical_patterns.py`: guarded import
    (l.98-109), `_ARITHMETIC_CONTEXT` (l.118), `_arithmetic_context()`
    (l.201-216) and two `arithmetic_summary` blocks (near l.422 and l.577,
    consumed near l.480 and l.616).
  - `mathematics/__init__.py`: re-exports (l.50-61, l.233-247).
  - `physics/structural_morphism.py` `audit_structural_morphisms` (l.755-792)
    uses the p-adic tower as its coarse-graining and lift examples. Replace
    them with a generic quotient (for example the antipodal quotient of a
    cycle) before deleting `padic_tower.py`; do not just drop the two cases.
  - `physics/structural_diffusion.py` l.1862, 1871: docstring references.
  - tests to delete: `tests/mathematics/test_{number_theory_canonical,number_theory_optional_sympy,residue_networks,padic_exact_product,padic_tower}.py`,
    `tests/test_adelic_phase_coherence.py`; tests to prune:
    `tests/mathematics/test_integer_admission.py`,
    `tests/physics/test_structural_{morphism,reduction}.py`,
    `tests/test_optimization_orchestrator_evidence.py`,
    `tests/test_followup_circular_phase_semantics.py`,
    `tests/test_structural_observation_metadata.py`,
    `tests/sdk/test_simple_advanced.py`, `tests/research/test_research_infrastructure.py`.
  `ARCHITECTURE.md` ("Research modules") states this interim position.
  Phase E on the current state follows.
- 2026-12-01, HANDOFF. The session ended here; this entry is the exact state.
  E1 done: black clean on the 1,689 maintained Python files; isort clean when
  run with `--filter-files` (the configuration skips `benchmarks`,
  `docs/assets` and `artifacts`; passing files explicitly without that flag
  reports false failures); `flake8 src` clean; `mypy src/tnfr` clean on 526
  files.
  E2 run once: 15,337 passed, 384 skipped, 2 failed. Both failures were in
  `tests/scripts/test_research_book_references.py` and came from an extension
  of the alias page made in C1 (an extra link to the recovery index, absent in
  synthetic workspaces). The extension was reverted in
  `scripts/research_book.py`; `tests/scripts` passes again (648 passed, 4
  skipped). **The full gate has not been rerun after that revert**; only that
  file and the regenerated alias stubs changed since.
  Not run yet: E3 (`scripts/prepare_docs.py`, `mkdocs build --strict`), E4
  (distribution build and `scripts/check_distribution.py`), E5, and the
  development bundle (`scripts/build_development_bundle.py`).
  Passing now: `check_documentation.py`, `verify_internal_references.py --ci`
  (5,171 references), prerequisites 4 of 4 with physical mapping blocked,
  `import tnfr`. `AGENTS.md` and its mirror are identical and still carry the
  maintenance notice. Working tree: 1,592 deleted, 159 modified, 6 untracked
  entries, nothing committed. Snapshot `refs/backup/second-cleanup-handoff`.
  **Next, in this order:**
  1. E2 again, then E3, E4, E5. That closes a fully verified state: tell the
     user, who decides whether to commit it.
  2. B1b (sites listed in the previous entry).
  3. B2, then B3, then B4, B5, B6.
  4. C10.
  5. Phase E again, then E6. F1 only if the user asks for it.
  Noticed and not done:
  - `src/tnfr/physics/phase_response.py` still defines `SineStarMomentClosure`
    and `sdk/relational_reports.py` registers it. The module is linked by kept
    chapters; decide with B2/B3 whether that class belongs to the retired line.
  - `docs/guides/RESEARCH_EVIDENCE.md` still explains restoring frozen sources
    of retired protocols (5 permalinks); it goes with B5.
  - `docs/contracts/OPERATOR_EVENTS.md`, `docs/contracts/relational/OBSERVATION_AND_INFORMATION.md`,
    `docs/guides/REGIONAL_AND_RELATIONAL.md` and several chapters still carry
    permalinks to retired work inside mixed sections. They are valid links;
    shortening those passages is editorial. Search for `blob/4160b01`.
  - `AGENTS.md` section 5 cites the frozen
    `artifacts/github-consolidation-20261030/PUBLIC_EVIDENCE_README.md` as the
    description of what a fresh checkout contains. That record predates this
    cleanup: check whether the sentence still holds and, if not, reword the
    sentence. Never edit the frozen record.
  - `pyproject.toml` keeps the `viz` and `viz-basic` extras; matplotlib is
    used only by two examples.
  - `tests/physics` keeps tests that no chapter links (`.cleanup/test_ownership.json`,
    key `unowned`). They test kept modules and were left alone.
- 2026-12-01, second session. Phase E first pass run as the plan wrote it. The
  next entry shows that this was not yet a fully verified state: the routine
  gate does not cover the complete test tree that CI collects.
  Start state checked first: HEAD `4160b01`, 1,757 uncommitted
  entries, four backup refs, `.venv313` CPython 3.13.6 importing `tnfr` from
  `src/`; the tree equalled the handoff snapshot except for this file.
  - E2: 15,339 passed, 384 skipped, 0 failed, twice (617 s and 626 s). The
    second run is on the exact final tree `94f78846bbec45df39f15a1748008745fa8bd77a`
    (tree hash with a temporary index; it includes this file and `.cleanup/`
    as they were before this entry).
  - E3: `check_documentation.py --write-generated` changed nothing; the three
    checks pass (5,171 references; prerequisites 4 of 4, physical mapping
    blocked, and `--require-physical-mapping` exits 1 as it must).
    **`scripts/prepare_docs.py` failed**: `ROOT_FILES` still listed the alias
    `TNFR_lineas_de_investigacion.txt` that C1 dropped and A5 deleted. Fixed by
    removing that entry (catalog aliases are staged through `documents()`), and
    the fixture of `tests/scripts/test_research_book_documentation.py` lost its
    special case. `tests/scripts`: 648 passed, 4 skipped. `mkdocs build --strict`
    passes (17 s). Its 536 INFO lines are raw `<a id="...">` anchors that
    MkDocs does not index and the repository checker validates; not a defect.
  - E4: `python -m build --no-isolation` builds both archives;
    `check_distribution.py` passes (wheel 2.61 MiB, 652 files: 526 Python,
    118 stubs, 1 schema); `twine check` passes.
  - E5: `AGENTS.md` and its mirror identical (SHA-256 `862B5D11...`); the six
    untracked entries are this file, `.cleanup/`, the three joint-repair tests
    and `theory/OPERATOR_MECHANISMS.md`; `clean_repository.py --report` runs.
    Ignored local directories `tmp/` (23 MB) and `publish/` (1 MB) exist and
    were not touched.
  - Development bundle dry run: `scripts/build_development_bundle.py` needs a
    commit, so it was run with `--revision` set to an unreferenced commit of
    the working tree (`git commit-tree <tree> -p HEAD`) and an output directory
    outside the repository. Built (38.9 MB, 2,160 files, 38 omitted evidence
    files) and `development_bundle_evidence.py verify` passes in a fresh
    extraction. That bundle still contains this file and `.cleanup/`.
  - Snapshot `refs/backup/second-cleanup-E-verified`.
  **Next:** the user was told and decides whether to commit this state. Then
  B1b, B2, B3, B4, B5, B6, C10, the second pass of phase E and E6.
  Design already worked out for B1b (read-only preparation, nothing applied):
  - `physics/structural_morphism.py` `audit_structural_morphisms`: replace the
    p-adic coarse-graining and lift cases by the antipodal quotient of a cycle,
    `C6 -> C3`: `lift = np.tile(np.eye(3), (2, 1))`, projection `lift.T / 2`,
    generators `lap(nx.cycle_graph(6))` and `lap(nx.cycle_graph(3))` (the
    aggregated conductance is a uniform triangle, so its random-walk Laplacian
    is the one of `C3`). The module's own `_build_reversible_partition_geometry`
    gives the same matrices and can serve as the independent check in the test.
  - `tests/physics/test_structural_morphism.py`: four tests use the tower
    (`test_intertwiner_preserves_nodal_flow`,
    `test_padic_scale_maps_are_coarse_graining_and_lift`, `test_predicates`,
    the audit); switch them to the same quotient.
  - `tests/physics/test_structural_reduction.py`
    `test_composed_reductions_bound_transport_and_observer_error`: replace the
    tower `27 -> 9 -> 3` by `C12 -> C6 -> C3` (two antipodal quotients); check
    numerically that the potential-kernel residual stays positive.
  - `ROOT_FILES` of `scripts/prepare_docs.py` also names `Makefile`,
    `bandit.yaml` and `.pre-commit-config.yaml`: if C10 removes any of them,
    remove it there too.
- 2026-12-01, second session, continued. **The routine gate is not the whole
  verification.** `testpaths` selects 571 test files (15,723 tests); `tests/`
  holds 916 (23,164). CI runs `python -m pytest tests --collect-only -q`
  (`ci.yml`), and TESTING.md keeps the other suites as executable evidence
  (`make test-all`). Steps A4 and E2 only looked at the routine selection.
  Findings on the complete tree and what was done:
  - Four collection errors, all in `tests/physics`. Two kept tests imported a
    helper from a retired test: `test_mutation_source_work_scope.py` (control
    of `PRIMITIVE_PHASE_CLOSURE`) now defines `_full_phase_geometry` itself,
    which only uses kept modules; `test_structural_clock_scope.py` (control of
    `FORCED_SOURCE_AND_CLOCK`) lost its one test of the retired cotangent
    closure. Two tests reached retired modules through the lazy
    `tnfr.physics` facade, which the import graph of A1 cannot see.
  - **Blind spots of the A1 reachability rule**: names served by
    `_EXPORT_MODULES` (lazy facade) and paths or function names that a kept
    chapter writes in backticks instead of linking. Criterion applied: an
    untainted retired module comes back when a kept owner still consumes or
    specifies it; a module of the auxiliary pattern never comes back and its
    mentions become permalinks. Restored from HEAD with their lazy exports and
    tests: `physics/phase_scaling.py` (`STRUCTURAL_STABILITY_AND_DYNAMICS`
    section 2.6 names it as implementation; test `test_phase_scaling.py`),
    `physics/event_duration.py` (example 165, cited by the same chapter,
    imports it; tests `test_event_duration_relaxation.py`,
    `test_operator_event_relaxation_example.py`),
    `physics/spectral_conservation.py` (`STRUCTURAL_CONSERVATION_THEOREM`
    section 9.2 specifies two of its functions; tests
    `test_spectral_conservation.py`, `test_spectral_observation_admission.py`,
    `test_spectral_projection_reuse.py`). The two chapters now link the
    modules. Retired instead: `tests/physics/test_topology_transitions.py`
    (its module `physics/topology_transitions.py` has no kept owner).
    `.cleanup/retired_paths.txt` was updated in both directions. The user was
    told and can reverse any of the three restores.
  - Suites outside the routine gate (`tests/mathematics tests/physics
    tests/research`, 22.5 min): 9,268 passed, 141 skipped, 2 failed, 11 errors.
    The 2 failures tested the SDK symplectic facet removed in A0 and were
    deleted from `tests/physics/test_symplectic_substrate.py` (B3 removes the
    rest). **The 11 errors predate the cleanup**: they occur identically in the
    backup tree and in a clean extraction of HEAD (`git archive` into a
    temporary directory). `test_native_block_composition.py` (8): its observer
    of the private `_preflight_glyph_batch` asserts one admission per batch,
    and `_readmit_glyph_batch` now admits again after the hooks; stale test
    instrumentation. `test_runtime_p2_reception_stage.py` (3): with a negative
    zero EPI source, `execute_operator_event_schedule(...,
    include_stage_certificates=True)` raises "glyph-stage evidence proof fields
    are not intact"; looks like an engine edge-case defect. Not touched;
    reported to the user.
  - Text that named retired work without a link (the reference checker only
    reads links) was aligned in `TESTING.md` (the C6 section, two stale
    commands), `docs/CLI_AND_SDK.md` (computational hub, the `tnfr-is-prime`
    section), `docs/API_CONTRACTS.md` (dissipative, finite-field and primality
    paragraphs; rows for `tnfr.config.security`, `tnfr.cache`, `tnfr.io`),
    `SECURITY.md`, `ARCHITECTURE.md`, `scripts/README.md`, `.env.example`
    (Redis inputs of the retired helper), `docs/TORCH_BACKEND.md`, the two
    relational contracts, six engine docstrings, `utils/cache.py` doctests,
    example 135, two tests, and the chapters `REMESH_INFINITY_DERIVATION`
    (the Fourier diagnostic lived in `riemann/`), `STRUCTURAL_CONSERVATION_THEOREM`,
    `BIBLIOGRAPHIC_METHODS`, `EXTENDED_FIELDS_AND_DERIVED_QUANTITIES` and
    `nodal/PHASE_FORM_EXCHANGE`.
  - New tools in `.cleanup/`, all read-only apart from their report file:
    `stale_mentions.py` (paths and dotted module names of retired files outside
    permalinks; bare generic basenames such as `protocol.json` are noise),
    `dangling_names.py` (public names only retired modules defined that kept
    text still cites; `Obligation`, `Gaussian`, `Expression`, `evaluate_protocol`,
    `SAMPLE_STEP`, `STEP_COUNT` and `refresh_pressure` are false positives),
    `check_import_names.py` (every `from tnfr... import name` at any depth
    resolves; 16,142 statements, 0 unresolved). **Run all three after every
    deleting step from now on**, together with
    `python -m pytest tests --collect-only -q -p no:cacheprovider`.
  - Left for their own steps: `TESTING.md` names `tests/sdk/test_relational_reports.py`
    (B6 rewrites that test); `ARCHITECTURE.md` "Research modules" and
    `tests/research/test_research_infrastructure.py` line 199 (B1b);
    `docs/STRUCTURAL_INTERFACE_THEORY.md` (B2); `physics/symplectic_substrate.py`
    docstrings (B3).
  - Release: the user wants a GitHub release after the cleanup (it triggers
    PyPI and Zenodo). Agreed order: finish B and C10, second pass of E, E6,
    then bump the version in every owner, commit, push, CI green, annotated
    tag. The next version is **0.0.5** (the user increments one digit per
    release). The version is static in `pyproject.toml` and `_version.py` and
    the workflow requires tag `v<version>`. Tags include an old `v9.5.1` from
    an earlier numbering: check what PyPI lists before tagging. Nothing of
    this is started.
- 2026-12-01, second session. **Verified state** on tree
  `040cc85ad363227196939d9da451a3f255f24749` (tree hash with a temporary
  index; only this file changed afterwards). Everything below ran on it:
  - routine gate: 15,339 passed, 384 skipped, 0 failed (642 s);
  - suites outside the gate: 9,645 passed, 141 skipped, 0 failed, 11 errors,
    exactly the eleven that predate the cleanup (1,371 s);
  - `python -m pytest tests --collect-only -q`: 23,539 tests, no error;
  - `.cleanup/check_import_names.py`: 16,142 import statements, 0 unresolved;
  - black and isort on the 27 Python files touched, `flake8 src`,
    `mypy src/tnfr` (529 files) and the staged-operator mypy check of `ci.yml`:
    clean. `tests/physics/test_event_duration_relaxation.py` has an unused
    `numpy` import in its HEAD bytes; restored unchanged;
  - `check_documentation.py --write-generated` changed nothing; the three
    documentation checks pass (5,174 references; 4 of 4, mapping blocked);
    `prepare_docs.py` and `mkdocs build --strict` pass;
  - `python -m build --no-isolation`, `check_distribution.py` (wheel 2.63 MiB,
    655 files: 529 Python, 118 stubs, 1 schema) and `twine check` pass;
  - development bundle dry run from an unreferenced commit of the working
    tree: built and verified in a fresh extraction (2,173 files);
  - `AGENTS.md` and its mirror identical.
  Not verified: CI itself (nothing is pushed; local runs are CPython 3.13 on
  Windows, CI covers 3.10 to 3.13 on Linux), `pre-commit run --all-files`
  as a command (its black and isort hooks were run directly), pydocstyle,
  pyright and vulture (advisory in CI), `pip-audit` and `actionlint`.
  Working tree against HEAD: 1,585 deleted, 174 modified, 6 untracked.
  Snapshot `refs/backup/second-cleanup-E-verified-full`.
  **Next:** the user decides whether to commit this state. Then B1b (design in
  the entry above), B2, B3, B4, B5, B6, C10, the second pass of E and E6.

## 7. Reference data

**The 60 kept chapters** (paths under `theory/`, extension `.md`):

`CONCEPTUAL_CORE`, `FUNDAMENTAL_THEORY`, `NODAL_PARAMETER_FOUNDATIONS`,
`GLOSSARY`, `EMERGENT_ONTOLOGY`, `TNFR_SCALE_GEOMETRY_AND_BRIDGE`,
`STRUCTURAL_OPERATORS`, `OPERATOR_MECHANISMS`, `OPERATOR_EXPRESSIVITY`,
`COUPLING_COMPOSITION`, `REMESH_STRUCTURE_AND_MEMORY`, `NUL_SYNTHESIS`,
`UNIFIED_GRAMMAR_RULES`, `DIAGNOSTIC_AND_GRAMMAR_SCOPE`,
`MINIMAL_STRUCTURAL_DEGREES`, `COHERENCE_OBSERVATION_FOUNDATIONS`,
`STRUCTURAL_CONSERVATION_THEOREM`, `STRUCTURAL_STABILITY_AND_DYNAMICS`,
`EXTENDED_FIELDS_AND_DERIVED_QUANTITIES`, `TNFR_DIFFUSION_STABILITY_THEOREM`,
`TNFR_DIRECTED_NONNORMAL_DYNAMICS`, `DERIVED_EPI_MEMORY`,
`CAPACITY_LOCALIZATION_BALANCE`, `CYCLE_SUPPORT_DYNAMICS`,
`CYCLE_MEMORY_RELAXATION`, `FORCED_SUPPORT_BALANCE`,
`REMESH_INFINITY_DERIVATION`, `NATIVE_OPERATOR_DYNAMICS`, `EMISSION_EPISODES`,
`NATIVE_COLLECTIVE_CALCULUS`, `NATIVE_AGGREGATE_OPERATORS`,
`THOL_PRESSURE_FEEDBACK`, `THOL_BIRTH_AND_TRANSPORT`, `THEORY_TO_EXECUTION`,
`BIBLIOGRAPHIC_METHODS`; and under `nodal/`: `NATIVE_FOUNDATIONAL_ACCOUNT`,
`NATIVE_ACQUIRED_RESPONSE`, `RELATION_FOUNDATIONS`,
`PRESSURE_CONSTITUTIVE_SCOPE`, `JOINT_PARAMETER_RESPONSE`,
`OPERATOR_PULSE_CLOSURE`, `RELATIONAL_SUPPORT_EVENTS`,
`INHERITED_FORM_DYNAMICS`, `PHASE_FORM_EXCHANGE`, `PRIMITIVE_PHASE_CLOSURE`,
`DERIVED_FORM_PHASE`, `RELATIONAL_EXCHANGE_ADMISSION`,
`RELATIONAL_RESPONSE_IDENTIFICATION`, `RELATIONAL_RECOVERY_AND_INTERACTION`,
`RELATIONAL_DOMAIN_AND_CAPTURE`, `RELATIONAL_FORMATION_CONTROLS`,
`RELATIONAL_PATTERN_COMPOSITION`, `RELATIONAL_EFFECTIVE_CONNECTIONS`,
`RELATIONAL_NATIVE_FORMATION`, `RELATIONAL_PATTERN_MEMORY`,
`RELATIONAL_MEDIATOR_DYNAMICS`, `RELATIONAL_PHASE_MEMORY`,
`FORCED_SOURCE_AND_CLOCK`, `FORCED_PHASE_LOCKING`,
`FORCED_WINDING_AND_WRITERS`.

`theory/RESEARCH_PROGRAM.md`, `theory/README.md` (generated),
`theory/research_catalog.json`, `theory/research_prerequisites.json` and
`theory/research/archive/README.md` also stay.

Retired on purpose although they sound foundational: `RESONANCE_FOUNDATIONS`
(its results are sine-law results; the README paragraph "What resonance means
here" must be rewritten), `GLOBAL_PULSE_HYPOTHESIS`,
`RELATIONAL_RETURN_PATH_GEOMETRY` (its module `physics/phase_cycle_geometry.py`
is built on the sine law), `COUPLING_WINDING_PERSISTENCE`,
`COHERENT_PATTERN_CONTACT`, `CHILD_COUPLING_FEEDBACK`,
`TNFR_VARIATIONAL_PRINCIPLE`, `GAUGE_SYMMETRY_AND_UNIFICATION`,
`PHYSICAL_REGIME_CORRESPONDENCES`, the arithmetic chapters, `theory/research/*`.

**Tainted modules that kept chapters link** (their links become permalinks):
`physics/_sine_preparation` (`STRUCTURAL_OPERATORS`), `physics/gauge`
(`INHERITED_FORM_DYNAMICS`), `physics/phase_chart`
(`FORCED_WINDING_AND_WRITERS`), `physics/phase_cycle_geometry`
(`FORCED_PHASE_LOCKING`), `physics/phase_resultant_sectors`
(`RELATIONAL_DOMAIN_AND_CAPTURE`), `physics/relational_sine_support`
(`RELATION_FOUNDATIONS`), `physics/variational` (`FUNDAMENTAL_THEORY`).

**Collective operator tests.** About 25 files in `tests/operators`
(`test_collective_*`, `test_organized_*`, `test_mixed_coupling_handoff`,
`test_weighted_star_canonical_contact` and a few more) prepare their objects
with the sine law and are retired with it. The operator source they exercise
keeps other direct tests; no kept chapter owns them.

**Sizes measured on the kept chapters** (KiB): `EMISSION_EPISODES` 234,
`OPERATOR_PULSE_CLOSURE` 231, `NUL_SYNTHESIS` 222, `NATIVE_OPERATOR_DYNAMICS`
213, `NATIVE_COLLECTIVE_CALCULUS` 200, `THEORY_TO_EXECUTION` 188 (shrinks in
C2), `NATIVE_FOUNDATIONAL_ACCOUNT` 183 (frozen), `BIBLIOGRAPHIC_METHODS` 180,
`STRUCTURAL_OPERATORS` 175; all others at most 130. Program: 92 KiB, of which
the narrative is about 57 KiB.

## 8. Prompt used for the handoff

The user was given this prompt for the next agent (Spanish, as written):

> Continúa la segunda limpieza del repositorio `C:\TNFR-Python-Engine`. No
> empieces de cero: el trabajo está a medias y documentado en `CLEANUP_PLAN.md`
> (raíz). Lee sus secciones 0 a 4, luego la 5 (pasos) y la 6 (registro; la
> última entrada, HANDOFF, dice exactamente dónde quedó) y sigue el orden que
> indica. Comprueba antes el estado (`git status`, `git for-each-ref refs/backup`,
> `import tnfr`, las dos comprobaciones de documentación). No confirmes ni
> publiques nada sin que el usuario lo pida.
