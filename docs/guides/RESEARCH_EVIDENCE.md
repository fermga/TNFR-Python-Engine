# Research evidence

Use this guide to inspect retained research artifacts and to continue from
them under a changed source. An audit, a freeze, a prepared
workspace and an evaluated response are different records. The
[research program](../../theory/RESEARCH_PROGRAM.md#research-current-question)
selects the active question. Acquisition and physical identification require
their own evidence.

## Shared owners and scientific responsibilities

| Owner | Responsibility | What remains outside it |
| --- | --- | --- |
| [`utils.io`](../../src/tnfr/utils/io.py) | Strict JSON syntax/value admission and shared file-writing mechanics | Scientific record schemas and exact rational tags |
| [`research.artifact_io`](../../src/tnfr/research/artifact_io.py) | Tagged exact records, bounded reads and hashes, receipts, exact ZIP inventory checks and exclusive JSON creation | Model laws, preparation, derivative validity and scientific stopping criteria |
| [`mathematics._validated_taylor`](../../src/tnfr/mathematics/_validated_taylor.py) | Shared source-box Taylor construction and separate reconstruction of retained polynomial/remainder arithmetic | A reconstruction alone does not regenerate derivatives or prove Picard inclusion |
| Model-specific research readers | Re-admit consumed source, law, clock, event and observation primitives; rebuild their declared bounds | Authentication of an archived execution or replay of omitted calculations |
| [`research.frozen_source`](../../src/tnfr/research/frozen_source.py) | Name archived sources that a working tree no longer reproduces | Restoring a source revision, executing an archived evaluator or certifying a runtime |
| Frozen protocol and source archive | Immutable declaration and source association for one experiment | Automatic authority to execute, revise or retry that experiment |

Current consumers share maintained mechanics. Archived helpers remain the
historical implementation that belongs to their protocol; do not update their
imports, serialization, hashes or criteria when refactoring current code.
Compatibility imports can delegate to a shared owner without rewriting any
archived file. Distinct existing schemas, including string-rational formats,
retain their own admission rather than being silently converted to another
format.

`decode_exact_tree` reconstructs fraction tags and retains ordinary finite
metadata, including Boolean flags. A consumer must still call `exact_record`
for an exact coordinate; decoding a tree does not admit a Boolean or float as
that coordinate. Small exact values need no float materialization:

```python
from fractions import Fraction as Q
from tnfr.research.artifact_io import (
    decode_exact_tree,
    encode_exact_tree,
    exact_record,
)

record = decode_exact_tree(encode_exact_tree({"duration": Q(1, 64), "complete": False}))
assert exact_record(record["duration"]) == Q(1, 64)
assert record["complete"] is False
```

`write_json_once` creates a new research record exclusively and preserves an
existing or partially written file after failure. It is distinct from the SDK's
atomic replacement writer for ordinary exports. Sharing JSON admission does not
merge those write policies or make an incomplete record complete.

## Inspect evidence without executing it

Read a declared protocol, manifest or receipt through the strict JSON owner.
Admit exact tags before constructing fractions or comparing values: Boolean
integers, invalid denominators, nonfinite numbers and malformed intervals cannot
gain validity through equality with an expected value. Resource limits belong
to the selected consumer; a bounded read is not permission to allocate an
arbitrary decompressed archive.

Check the expected files, sizes, digests and exact ZIP inventory. Reject duplicate
or unsafe names and unsupported archive encodings; never extract an unchecked
archive. Hashes bind bytes to the declaration being checked. They do not
authenticate chronology, prove that a program produced those bytes or certify
an unverified mathematical premise.

Isolated evaluator-wiring tests must independently admit the pinned archive and
member bytes before parsing or compiling their function definitions. A separate
freeze audit may not run in the same test selection. Keep these mocked controls
distinct from importing an archived module or invoking its scientific producer.

Reconstruct each consumed derived field from the admitted primitive evidence.
A stored passing flag, cached interval or reported total cannot replace that
calculation. Retained Taylor arithmetic can be checked without regenerating
derivative coefficients: the validity of those stored derivative enclosures
remains an explicit premise unless the selected audit independently checks it.
Source correlation, full-state handoffs, law and event checks remain with the
model-specific reader. Each reader also reconciles the producer method,
stopping reasons, failed-step records and reconstructed availability summary;
consistent endpoint arithmetic does not admit contradictory failure metadata.

Inspect incomplete and unsuccessful records as such. Missing observations are
unavailable, not zero; a completed prefix is not the requested endpoint.
Scientific consistency, numerical completion and a passing discrimination
criterion are separate conclusions. The [testing guide](../../TESTING.md)
owns the affected audit and independent-control selections.

## Restore the declared source before a later execution

A source archive can contain selected snapshots while naming an immutable base
revision for all other dependencies. Replaying such a freeze needs that full
revision in an isolated workspace, with the archive's explicitly admitted
overlays and non-source files applied on top. Copying only listed snapshots
over the current package can leave unrecorded dependencies from a different
implementation.

Verify the restored base, exact archive inventory, admitted overlays, protocol
and prior-artifact associations. Preserve every archived byte. Where a protocol
permits CRLF/LF normalization for comparison with a Git checkout, that permission
does not change the hashes of the archived bytes themselves. Do not widen such
a rule to arbitrary whitespace or code equivalence.

Restoration must not import or execute the archived evaluator, run acquisition,
install a law, create an attempt or produce a response. It also does not establish
that the required interpreter and dependency versions are available. Those are
separate execution preconditions declared by the frozen protocol. Keep the
original evidence unchanged and preserve an incomplete restoration if its
preparation fails; do not merge a partial workspace into a running experiment.
A refactored current checkout can audit a freeze but cannot substitute its
runtime for the declared one.

The tree keeps no restoration utility. The inspect and restore adapters served
five freeze formats of retired lines and left with them; they are recoverable
with the
[former entry point](https://github.com/fermga/TNFR-Python-Engine/blob/4160b01ccd293ff710b42ac6c50017b49211db22/scripts/restore_frozen_source.py).
A new freeze that must be replayed declares its own adapter instead of reusing
guessed field semantics.

<a id="continue-from-retained-records"></a>
## Continue from retained records under a changed source

Replaying a frozen evaluation needs its declared source, as above. A new
evaluation that only consumes retained records as inputs or controls has its
own protocol and source. For it, three statements stay separate:

1. **The records are authentic.** Check each retained file against its pinned
   digest. This does not depend on the working tree.
2. **Which sources changed.** `working_source_drift` compares archived members
   with the working tree after CRLF/LF normalization and names every file that
   differs or is missing. The answer is the same on every checkout. Reformatted
   code is drift: no other whitespace or code equivalence is admitted. Record
   the drift; it invalidates neither the records nor the new evaluation.
3. **The current engine reproduces the consumed behavior.** Establish this with
   controls that rerun or re-derive retained outcomes under the new source and
   compare discrete content exactly and floats within the declared tolerance.
   A failed control leaves the new question undetermined.

A raw digest of working-tree bytes mixes these statements. It also changes with
checkout line-ending conversion, so the same commit can pass on one machine and
fail on another. The retired [triangle continuation](https://github.com/fermga/TNFR-Python-Engine/blob/984bdd57ad7477991e1181bb669f63a24d1f47e1/theory/COUPLING_COMPOSITION.md#triangle-evidence-for-continuation)
applied this separation.

Freeze the new source so that the same separation holds later. Archive every
file the evaluation reads, imports or declares, with a manifest of member
digests and the Git base it was prepared on. Those digests authenticate the
archived bytes and nothing else. Immediately before the attempt opens, compare
the archive with the working tree through `working_source_drift` and require an
empty result, so that the executed source is the frozen one on any checkout.
Committing an engine change before the freeze keeps the runtime equal to a Git
revision and leaves only supplements to archive. An uncommitted runtime needs
the complete package in the archive.

<a id="recorded-review-scope"></a>
### What a recorded review establishes

A recorded review is written before execution by a reviewer who did not prepare
the protocol, and it binds the digests of what was read. Here that reviewer is
usually another agent working in a separate context. The review checks the
derivation, the controls and that nothing evaluated the reserved response in
advance. It is an internal consistency control. It is not external peer review,
and it adds no evidence for a premise that neither author nor reviewer examined.

## Preserve the first outcome

Only a separately admitted evaluation may invoke its archived entry point.
Retain the required exclusive intent/attempt record before the first scientific
call and refuse replacement of an existing attempt or outcome. Keep failure,
partial evidence, an inconclusive interval and export failure distinct. Do not
change source, precision, work limits or decision rules to repair a reserved
outcome; a correction requires separately identified evidence.

An export-error record preserves the failure metadata and points to the retained
attempt. Any partial output remains unchanged. It does not establish that the
complete in-memory report was successfully written.

The [benchmark lifecycle](../../benchmarks/README.md#running-and-reporting)
and each protocol own their declared execution procedure. This guide centralizes
maintenance responsibilities; it does not introduce a second experiment queue
or a universal schema for every scientific result.
