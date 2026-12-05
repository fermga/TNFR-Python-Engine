# Benchmark and research instrument guide

This directory contains performance measurements, conditional model probes,
reserved-response producers and read-only record audits. These roles are
not interchangeable. The [theory catalog](../theory/README.md) owns mathematical
claims; the [research program](../theory/RESEARCH_PROGRAM.md#research-current-question)
is the sole task queue. A retained instrument is not automatically an active
research campaign.

## Instrument families and owners

### Engine, response and evidence

| Question | Instruments | Owner and scope |
| --- | --- | --- |
| Does a held source retain information absent from regional contrast/rate? | [Source-relative response](source_relative_form_response.py) | [Derived form](../theory/nodal/DERIVED_FORM_PHASE.md#source-relative-future-response); supplied affine law and zero-source ablation |
| How do supplied joint form/phase laws differ? | [Constitutive probes](phase_form_exchange_comparison.py) | [Relational exchange](../theory/nodal/RELATIONAL_RESPONSE_IDENTIFICATION.md#finite-modal-exchange-discriminator), the retired [cotangent scope](https://github.com/fermga/TNFR-Python-Engine/blob/4160b01ccd293ff710b42ac6c50017b49211db22/theory/TNFR_VARIATIONAL_PRINCIPLE.md#cotangent-c8-finite-response); probes and trajectories are distinct |
| How does capacity change the response? | [Capacity producer](relational_capacity_response.py), [record audit](relational_capacity_audit.py) | [Capacity response](../theory/nodal/RELATIONAL_RESPONSE_IDENTIFICATION.md#finite-capacity-intervention-response); the audit does not rerun trajectories |
| Can a prepared temporal readout identify chi with bounded error? | [P2 acquisition](relational_coefficient_acquisition.py), [read-only audit](../src/tnfr/research/relational_acquisition.py) | [Temporal admission](../theory/nodal/RELATIONAL_RESPONSE_IDENTIFICATION.md#coefficient-temporal-acquisition); known-source software control, prior-derived nonlinear bounds and native Euler defects, not blind physical calibration |
| Can bounded phase samples distinguish the two named capacity laws? | [K3 sampling response](relational_capacity_sampling_response.py) | [Frozen interval-Taylor method](../theory/nodal/RELATIONAL_RESPONSE_IDENTIFICATION.md#capacity-discriminator-sampled-response); supplied models, certified sample errors and shared observations, not unknown physical-law selection |
| Does a prepared pattern recover or transmit deformation? | [Local recovery](relational_local_recovery.py), [regional interaction](relational_region_interaction.py) | [Joint-law owner](../theory/nodal/RELATIONAL_EXCHANGE_ADMISSION.md); supplied support and reference geometry |
| Which observations close, and what hidden state carries memory? | [Local composition](relational_local_composition.py), [memory coefficients](relational_memory_prediction.py), [reserved response](relational_memory_response.py) | [Composition](../theory/nodal/RELATIONAL_PATTERN_COMPOSITION.md), [memory](../theory/nodal/RELATIONAL_PATTERN_MEMORY.md); fixed rational probes and finite/continuous error have separate scopes |
| Does an intermediary transmit a capacity-dependent response? | [Mediated response](relational_mediation_response.py) | [Finite mediator protocol](../theory/nodal/RELATIONAL_MEDIATOR_DYNAMICS.md#finite-mediated-response); shared tangent memory versus omitted or instantaneous memory, with a frozen-capacity control |
| Does a finite trajectory change sector or enter a sufficient basin? | [Formation response](relational_formation_response.py), [capture response](relational_capture_response.py), [endpoint audit](relational_capture_audit.py) | [Capture scope](../theory/nodal/RELATIONAL_DOMAIN_AND_CAPTURE.md#relational-upper-corner-response); endpoint evidence is not a whole-path error bound |
| Is an ideal continuous transit enclosed rigorously? | [Transit proof](relational_transit_proof.py) | [Validated transit](../theory/nodal/RELATIONAL_FORMATION_CONTROLS.md#relational-validated-transit); also zero-form and reversed-form controls, with their own frozen protocols |
| What holds for directed transport? | [transients](directed_transient_u2.py) | [Directed transport](../theory/TNFR_DIRECTED_NONNORMAL_DYNAMICS.md); conditional matrix/metric comparisons |
| How do support cycles relax, and what do Coupling and Recursivity keep on them? | [Cycle support](cycle_support_dynamics.py), [cycle memory](cycle_memory_relaxation.py), [winding persistence](canonical_winding_persistence.py) | [Cycle support](../theory/CYCLE_SUPPORT_DYNAMICS.md), [memory relaxation](../theory/CYCLE_MEMORY_RELAXATION.md); finite observations on declared cycles |
| Which memory does a group of EPI nodes derive? | [Derived memory](derived_epi_memory.py) | [Derived EPI memory](../theory/DERIVED_EPI_MEMORY.md); exact references and one declared runtime witness |
| How does capacity condition the form balance on a cycle? | [Capacity localization](capacity_localization.py) | [Capacity balance](../theory/CAPACITY_LOCALIZATION_BALANCE.md); declared operators and laws |

### Performance

| Role | Instruments | Boundary |
| --- | --- | --- |
| Actual performance | [Node lookup](nodal_lookup_scaling.py), [offset batching](stable_node_offset_scaling.py) | Source, seed, workload, timings and trajectory hashes; no universal speedup claim |

The complete source inventory can be read without importing or running scripts:

```bash
rg --files benchmarks -g '*.py'
```

Paths remain stable where tests, imports and frozen source manifests consume
them. Grouping the instruments here avoids moving a scientific producer merely
to make a directory look tidier. Inspect the source and its owner before using
an unlisted family member; do not batch-execute this inventory.

## Reuse the mechanism appropriate to the question

Use the [SDK](../docs/CLI_AND_SDK.md) for operator studies and its
[regional/relational guide](../docs/guides/REGIONAL_AND_RELATIONAL.md) for shared
observations, explicit joint evolution and capture admission. Benchmarks add
preparations, comparisons and evidence, not a second production solver.

Prefer a read-only record audit when the needed trajectory already exists.
An audit separates record consistency, the original decision and compatibility
with current source/runtime. An audit whose records are not versioned is
unavailable in a fresh checkout. Sparse checkpoints cannot authenticate omitted
steps or reconstruct a continuous integral. A content digest does not establish
physical acquisition, trustworthy chronology or a complete transitive dependency
archive unless that archive is explicitly included.

Use [derived memory](../theory/DERIVED_EPI_MEMORY.md) and the
[scale bridge](../theory/TNFR_SCALE_GEOMETRY_AND_BRIDGE.md) for closure questions.
An observation of winding, a standing mode or a supplied potential does not
identify a physical particle.

## Running and reporting

Install the repository in editable mode, then run the selected instrument from
the repository root. Dependencies and command-line support differ by module:

```bash
python -m pip install -e ".[dev-minimal]"
python -m benchmarks.nodal_lookup_scaling --sizes 10 --repeats 2
python -m benchmarks.stable_node_offset_scaling --sizes 6 --repeats 2 --scoped
```

These small examples exercise timing/report plumbing; meaningful performance
comparisons require identical input, source, hardware, backend, warm-up and
measurement scope. Retain absolute times and trajectory agreement, not just a
speed ratio. `--wheel` selects a separate baseline without installing it.
`pytest benchmarks --benchmark-only` is not a supported directory-wide suite;
scientific regression tests live under `tests/`. The optional `test-performance`
extra supplies a third-party plugin only when explicitly requested.

### Freeze before evaluating a reserved response

The following producers accept `--prepare --output PATH`; evaluation uses the
same command and path without `--prepare`:

| Producer module under `benchmarks` | Role |
| --- | --- |
| `source_relative_form_response` | Held-source prediction and ablation |
| `phase_form_exchange_comparison` | Prepared constitutive probes, not a trajectory |
| `relational_capacity_response` | Capacity intervention |
| `relational_coefficient_acquisition` | One known-source P2 acquisition; full retained state/error chain and source archive |
| `relational_capacity_sampling_response` | Four fixed K3 candidate/arm cases; single-origin Taylor enclosures and frozen sample/contrast error gates |
| `relational_local_recovery` | Prepared local recovery |
| `relational_region_interaction` | Transmitted regional response |
| `relational_formation_response`, `relational_capture_response` | Finite sector/endpoint responses |
| `relational_memory_response` | Matched-grid memory prediction and full-engine comparison |
| `relational_mediation_response` | Matched-grid mediator-capacity intervention; retained memory versus instantaneous and omitted-memory controls |
| `relational_transit_proof` | Continuous proof audit; `--zero-form` and `--reverse-form` are mutually exclusive controls |

For example, use a fresh path for a current-source regression:

```bash
python -m benchmarks.relational_capacity_response --prepare --output artifacts/relational-capacity/result.json
python -m benchmarks.relational_capacity_response --output artifacts/relational-capacity/result.json
```

Preparation and evaluation are separate invocations. Keep sibling prediction
or protocol files and any source archives together.

Admission binds declared inputs and recorded source/runtime fingerprints;
changing source bytes, line
endings or dependency versions can invalidate a replay. Prepare a new pair
rather than rewrite the first experiment. Use the CLI rather than feeding raw
JSON into producer functions that expect native exact-rational mappings.

`docs/assets/` contains immutable first predictions, responses and source
archives linked by each theorem owner. New output belongs in `artifacts/`.
The commands above describe instrument use, not an instruction to replay every
retained experiment. Consult the research program before a new scientific run;
documentation, interface and admission checks normally reuse saved evidence
or independent bounded fixtures.
Failed decisions must remain visible; an inconclusive certificate is not a
pass. The later continuous transit certificate does not replace the earlier
finite-executor verdict. Consensus (`target_sector=0`) and unavailable evidence
are different results; do not interpret the sector as a Boolean.

For every new numerical claim, retain source/configuration, input construction,
seed, backend/precision, law or operator sequence, raw artifact and provenance.
Separate calibration from evaluation and disclose supplied labels or factors.
Finite measurements establish their measured scope, not universal physical laws.

### Read-only temporal-acquisition audit

Inspect the existing P2 response without regenerating it:

```bash
python -m tnfr.research.relational_acquisition artifacts/research/relational_coefficient_acquisition/result.json
```

This command reads the sibling protocol and archive, then reconstructs saved
contrast/error evidence through the [shared auditor](../src/tnfr/research/relational_acquisition.py).
It has no prepare/evaluate mode and writes no artifacts. Exit 0 means record
consistency, **not** that the experiment passed; `recorded_passed` and
`reconstructed_passed` retain the original verdict separately. Exit 1 denotes
inconsistent evidence and 2 missing/unavailable files. Local artifacts may be
absent after cloning; their absence is not permission to replay the producer.
The [contract](../docs/contracts/relational/OBSERVATION_AND_INFORMATION.md#relational-acquisition-audit)
owns admission, work limits and the authentication boundary.

## Retired instruments

The [retirement record](../theory/research/archive/README.md#benchmark-instrument-cleanup-2026-09-27)
and [recovery manifest](https://github.com/fermga/TNFR-Python-Engine/blob/279054b8694a9bf5fd3a7e67da65847a3e36d749/theory/research/archive/BENCHMARK_CLEANUP_2026-09-27.json)
identify unsupported timing comparisons, obsolete threshold/U2 investigations
and orphan utilities removed in this audit. Useful mathematical results,
negative boundaries, maintained tests and frozen evidence remain with their
owners; retirement does not assert that every alternative model is impossible.

On 2026-12-01 the instruments of investigations outside the structure and
dynamics of the paradigm were retired with their lines: the sine, organized,
localized, C6 winding, arithmetic, Riemann, auxiliary geometry and
observational-interface families. The
[recovery records](../theory/research/archive/README.md#recovery-records)
name the commit that keeps them.

On 2026-12-04 the producers and audits of Self-organization and the
producers that imported their helpers left the tree with the
[operator studies](../theory/research/archive/README.md#operator-studies-2026-12-04)
of the earlier formalization.
