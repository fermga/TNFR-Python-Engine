"""Step D3 of CLEANUP_PLAN.md: rebuild the research program front.

Keeps verbatim the verified sections (current question, milestones, open
foundation, pillars, prerequisite, operator specification list, F1-F4,
physical stages) and replaces the narrative around them. Run once from the
repository root: python -B .cleanup/rewrite_program.py
"""

import dataclasses
import pathlib
import sys

sys.path.insert(0, ".")
from scripts import research_book as rb  # noqa: E402

PERMA = "https://github.com/fermga/TNFR-Python-Engine/blob/4160b01ccd293ff710b42ac6c50017b49211db22/"
PATH = pathlib.Path("theory/RESEARCH_PROGRAM.md")


def between(lines, start_marker, end_marker):
    start = next(i for i, line in enumerate(lines) if line.strip() == start_marker)
    end = next(i for i in range(start + 1, len(lines)) if lines[i].strip() == end_marker)
    return lines[start:end]


def paragraph(lines, first_words):
    start = next(i for i, line in enumerate(lines) if line.startswith(first_words))
    end = start
    while end < len(lines) and lines[end].strip():
        end += 1
    return lines[start:end]


def main():
    data = PATH.read_bytes()
    assert b"\r\n" not in data
    front = rb._authored_front(data)
    old = front.split("\n")

    current = between(old, '<a id="research-current-question"></a>', '<a id="foundational-pillars"></a>')
    pillars = between(old, '<a id="foundational-pillars"></a>', '<a id="foundation-resolution-order"></a>')
    admission = between(old, '<a id="research-admission"></a>', '<a id="research-deferred-dependencies"></a>')
    thirteen = between(old, "## The thirteen actions as capabilities, not a prescribed itinerary", '<a id="research-selection"></a>')
    selection = between(old, '<a id="research-selection"></a>', '<a id="research-current-question"></a>')
    instrument = paragraph(old, "An organized object is an instrument")
    account = paragraph(old, "This program and its linked chapters form one maintained research account.")
    reading_intro = paragraph(old, "Start with the [conceptual core](CONCEPTUAL_CORE.md)")
    stages = between(old, "| Stage | Obligation |", "No dataset has passed this complete bridge. The")
    spec_start = next(i for i, line in enumerate(old) if line.startswith("1. Use the all-thirteen audit"))
    spec_end = next(i for i in range(spec_start, len(old)) if old[i].startswith("The [nonuniform reading]"))
    specification = old[spec_start:spec_end]
    while specification and not specification[-1].strip():
        specification.pop()

    # selection: replace the two paragraphs on arithmetic/geometric sources and the symmetry check
    s_start = next(i for i, line in enumerate(selection) if line.startswith("Number theory and geometric constructions"))
    s_end = next(i for i, line in enumerate(selection) if line.startswith("For the selected question:"))
    selection[s_start:s_end] = """Arithmetic, geometric and physical constructions are deferred sources of
precise hypotheses, not active lines. One re-enters through this same
comparison when it names the exact relation or invariant it tests, separates
encoded premises from derived selection and states which missing
organizational capability it addresses. Do not select a preferred number,
shape or ratio because it resembles the desired outcome.

One check applies to every candidate. Examine the symmetries of the complete
law, prepared state, intervention and observation together: a mode reached by
the probe need not be visible to the readout, and an imposed asymmetry is not
spontaneous selection. Re-establish that statement for the actual model before
reusing a result elsewhere.
""".split("\n")

    head = f"""# TNFR research program: organization, dynamics and predictive state

<a id="research-objective"></a>
## Scientific objective

Determine which justified states, laws and interactions allow organized
structures to form, persist, change and compose, and which information predicts
their response. The engine, conditional mathematics and retained experiments
make these questions concrete. Universal realization, autonomous hierarchy,
a uniquely selected fundamental law and physical identification remain open.

The [operator/grammar constitutive premise](FUNDAMENTAL_THEORY.md#operator-grammar-constitutive-premise)
applies to every canonical structural and dynamical operation, including any
continuous or collective representation. Auxiliary equations can test useful
conditional possibilities; a canonical claim additionally requires their
operator realization or a justified revision of the formalization. Neither
current code nor a useful emergent pattern settles that obligation.

The [matter-emergence hypothesis](EMERGENT_ONTOLOGY.md#matter-emergence-hypothesis)
asks whether one complete dynamics can account for the formation, identity
and interaction of matter. It orients the work and is not under evaluation:
physical comparison waits for the structure and dynamics of the paradigm and
for the [joint readiness review](#physical-mapping-prerequisite).

Resume at the [active foundation question](#research-current-question).
The [milestones in collective organization](#milestones-in-collective-organization) give the supporting evidence.

{chr(10).join(instrument)}

{chr(10).join(account)}

<a id="historical-aliases-and-maintenance"></a>
**Scope of the maintained tree.** The tree keeps what concerns the structure
and dynamics of the paradigm directly: state and laws, the thirteen operators
and their grammar, the native relational flow, structural diagnostics,
collective organization through operators and the four foundation pillars.
Investigations that rest on further supplied premises were retired on
2026-12-01 and wait until that base is developed: the normalized-sine
comparison with its hierarchy and source-port studies, localized transport,
variational and gauge models, physical correspondences, arithmetic and
applications. Their results are not premises of the current question. The
[recovery records](research/archive/README.md#recovery-records) name the
commit that holds each one. Reopening a line restores its chapter, evidence
and tests together and passes the [selection](#research-selection) below.

## Reading the research as one program

{chr(10).join(reading_intro)}

| Part | Scientific question and technical entry |
| --- | --- |
| State and complete laws | Which coordinates and independent premises determine evolution? [Parameter foundations](NODAL_PARAMETER_FOUNDATIONS.md), [relation foundations](nodal/RELATION_FOUNDATIONS.md) |
| Organization and identity | What is acquired, how long does it persist, and what counts as its transformation? [Ontology](EMERGENT_ONTOLOGY.md), [acquired response](nodal/NATIVE_ACQUIRED_RESPONSE.md) |
| Interaction and composition | Which constituent and boundary information survives contact? [Relational composition](nodal/RELATIONAL_PATTERN_COMPOSITION.md), [Coupling composition](COUPLING_COMPOSITION.md) |
| Structural actions and grammar | Which actions and ordered words descend to an organization? [Operator contracts](OPERATOR_MECHANISMS.md#collective-operator-descent), [grammar](UNIFIED_GRAMMAR_RULES.md) |
| Scale and predictive state | When can constituents be grouped, eliminated or approximated? [Scale and bridge](TNFR_SCALE_GEOMETRY_AND_BRIDGE.md), [relational memory](nodal/RELATIONAL_PATTERN_MEMORY.md) |
| Observation and discrimination | Which alternatives can an admitted reading distinguish? [Diagnostic scope](DIAGNOSTIC_AND_GRAMMAR_SCOPE.md), [minimal-state boundary](MINIMAL_STRUCTURAL_DEGREES.md) |
| Mathematical and computational methods | Which proof, representation and numerical allowance establish the claim? The corresponding technical derivations, shared kernels and [testing guide](../TESTING.md) |

Read each study with its complete model. The general operator runtime, the
native relational flow and the continuous integrator have distinct pressure,
phase, capacity, support and clock contracts. Their shared language supports
comparison; a transfer of a theorem requires matching its premises.

<a id="research-current-state"></a>
## What the repository currently supports

The strongest reusable capabilities concern explicit mathematical objects,
not an empirically validated universal realization. Distinguish a theorem on
a domain, one retained event or numerical response, and an executable policy.

| Capability | Established scope and remaining boundary |
| --- | --- |
| Structural transformation | All thirteen operators have executable contracts and admitted stages. Their [expressivity](OPERATOR_EXPRESSIVITY.md) is established for particular actions and continuations. Autonomous occurrence and generation of a collective remain open. |
| Native formation and recovery | Under the native relational law, capture, prepared acquisition, recovery, composition and memory have proofs and obstructions on their declared domains. Source, identity, loss and uncertainty belong to each model; preparation is not generally autonomous. [Formation controls](nodal/RELATIONAL_FORMATION_CONTROLS.md), [recovery and interaction](nodal/RELATIONAL_RECOVERY_AND_INTERACTION.md) |
| Collective operator results | A paired domain on which two constituent Resonance (RA) actions equal one aggregate action, with a counterexample outside it; timed joint Emission (AL) and recovery on a pair; one-batch Coupling (UM) repair of an acquired triangle. [Milestones](#milestones-in-collective-organization) |
| Predictive information | Two networks with equal full tetrads and initial EPI rates can respond differently to an addressed operator. On a held, unforced, unclipped interval, a calibrated pressure change identifies capacity. [Observation and intervention](CONCEPTUAL_CORE.md#observing-probing-and-organizing) |
| Foundation record | Four reviewed resolutions bind one prepared, event-free two-ring model under a continuous law. They consume no operator, selector or grammar. [Recorded scope](#recorded-resolution-scope) |
| Certified computation | Shared primitive admission, outward arithmetic, proof readers and retained protocols support reproducible conditional results. A passing implementation test is not a physical measurement. |

Hierarchy is an open capability. Self-organization (THOL) has executable
[birth and transport](THOL_BIRTH_AND_TRANSPORT.md) and
[pressure feedback](THOL_PRESSURE_FEEDBACK.md) contracts with scoped results.
The earlier hierarchy evidence, a child that acquired its own history and
completed a birth word, was obtained on the retired comparison source and is
not a premise here. Generation of an autonomous hierarchy remains open.

{chr(10).join(thirteen).rstrip()}

{chr(10).join(selection).rstrip()}

{chr(10).join(current).rstrip()}

{chr(10).join(pillars).rstrip()}

<a id="sole-active-question-implement-and-integrate-canonical-structural-operators"></a>
### Canonical operator integration and its current evidence

Canonical implementation and integration of the thirteen structural
operators is the first development priority. The [current question](#research-current-question)
selects one missing capability and its discriminator.

The [common state/action specification](STRUCTURAL_OPERATORS.md#structural-state-action-specification)
connects source state, admission, actual transformation, inherited state and
continued participation. The [source and implementation audit](OPERATOR_MECHANISMS.md#operator-canonical-coverage-audit)
is complete within its selected manuscript passages and engine boundaries.
All thirteen have executable registrations and snapshot stages; several
historical roles exceed their scalar/graph realizations. Reception filtering,
expansion/proliferation, contraction/synthesis, mutation of richer form and
cross-scale recursion need explicit representation and continuation decisions.
The audit did not prove canonical completeness.

The [causal audit](OPERATOR_MECHANISMS.md#continuous-operator-realization-audit)
establishes that the weighted contact equations neither invoke the operators
nor inherit their admission. Positive contact growth can violate the U3
candidate gate of Coupling (UM); even compatible existing-edge reinforcement
is not its current map. Resonance (RA) and the joint continuous field have
distinct phase rows. The weighted acquisition proofs remain useful conditional
mathematics, but their autonomy and passivity do not close this dependency.

The [integration ledger](OPERATOR_MECHANISMS.md#operator-integration-ledger)
lists the completed integrations with their retained boundaries. The
[capability table](OPERATOR_MECHANISMS.md#operator-demonstrated-capabilities)
states what a proposed new operator mechanism must explain. None of those
results supplies autonomous occurrence. For a
[composite NFR](EMERGENT_ONTOLOGY.md#collective-grammar-readiness) the members
must support a collective state, its own admissible action and a subsequent
prediction.

When extending operator integration or transferring a result from an
auxiliary law, use the following specification.

{chr(10).join(specification)}

A new scientific evaluation requires its own prospective admission, source
freeze and budget. Historical producers with exhausted budgets remain closed.

{chr(10).join(admission).rstrip()}

<a id="research-evidence-boundary"></a>
## Frozen evidence and resource constraints

Never rewrite a retained source archive, prospective declaration, response,
failure or verdict; corrections have separate records. Hashes associate bytes;
they do not authenticate acquisition or chronology. Routine regression and
editorial reorganization do not regenerate research producers. Under the
retention policy in [AGENTS.md](../AGENTS.md), evidence that no active question
consumes is retired with its line. The
[evidence guide](../docs/guides/RESEARCH_EVIDENCE.md) and
[recovery records](research/archive/README.md#recovery-records) describe
retained evidence and how to restore a retired source.

Completed studies keep their own exact budgets in their technical chapters
and immutable protocols. An allowance cannot be borrowed from a different
source or observation. Unavailable within budget is not a negative physical
result; a failed sufficient certificate is not a nonexistence proof.

## Physical comparison: a separate admission

These downstream stages are inactive until the [four foundation prerequisites](#physical-mapping-prerequisite)
and the task-specific readiness review pass. Their historical P1-P5 labels
refer to physical evaluation stages, not to the four foundational pillars.
In result names such as the two-P2 seed, P2 denotes the two-node path graph.

{chr(10).join(stages).rstrip()}

No dataset has passed this complete bridge. The retired
[physical atlas]({PERMA}theory/PHYSICAL_REGIME_CORRESPONDENCES.md)
was a comparison library; restoring it is part of admitting a physical task.
Name a supported measurable property before selecting a comparison; EPI need
not itself be a sensor reading. Use workstation-accessible terrestrial data or
separately admitted ordinary laboratory protocols. Astronomical, satellite and
large-facility campaigns remain outside scope. Independently calibrated
geometry and clock can support a scoped comparison; deriving all spacetime is
not its prerequisite.

## Working with the research chapters

This program owns the objective, current task and scientific admission. Each
linked technical chapter is a separate maintained Markdown file with one
definition or proof owner. Open those files directly in the editor. The
metadata-only `research_catalog.json` supplies chapter order and generated
navigation. The compiled site is another view of the same sources.

Edit this program for priority decisions and the corresponding chapter for
its definitions, proofs or examples. Preserve frozen prospective prefixes,
counterexamples and evidence associations. Do not restore parallel plans or
edit generated site pages. Four generated compatibility views remain because
the frozen [foundational account](nodal/NATIVE_FOUNDATIONAL_ACCOUNT.md) links
retired chapters; they hold no content and no instructions.

After changing chapter metadata or concept cards, regenerate checked views:

```powershell
python scripts/check_documentation.py --write-generated
python scripts/verify_internal_references.py --ci
python scripts/prepare_docs.py
python -m mkdocs build --strict
```

Two size budgets apply, both in bytes: 64 KiB for this program and 256 KiB
for each technical chapter and maintained guide. Split a chapter by model and
responsibility when it needs room. `scripts/research_book.py` provides chapter
lookup and optional extract/replace commands, but direct editing of the
canonical chapter file is the ordinary workflow.

## Theory to execution

The [theory-to-execution map](THEORY_TO_EXECUTION.md) connects mathematical
owners with shared implementation and representative tests. The chapter list
below is generated navigation.
"""
    assert head.count("research-activity") == 1, head.count("research-activity")
    book = rb._metadata(pathlib.Path("."))
    rendered = rb.render_program(dataclasses.replace(book, front=head))
    PATH.write_bytes(rendered)
    print("front bytes:", len(front.encode()), "->", len(head.encode()), "| program bytes:", len(data), "->", len(rendered))


if __name__ == "__main__":
    main()
