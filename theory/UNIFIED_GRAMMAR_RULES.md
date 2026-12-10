# TNFR Grammar: Structural Foundations and Execution Contracts

## Purpose and authority

This document specifies the six registered grammar contracts U1–U6. Canonical
TNFR structure and dynamics are the scientific target to justify: neither a
manuscript assertion nor agreement with an implementation proves necessity.
Here, a canonical runtime rule means the shared declared execution contract,
not a uniquely derived law of emergent organization. The operator
classifications come from the contract predicates in
[physics_derivation.py](../src/tnfr/config/physics_derivation.py), are re-exported
by [grammar_types.py](../src/tnfr/operators/grammar_types.py), and are materialized
in [grammar_canon.py](../src/tnfr/operators/grammar_canon.py). Validation is exposed
through [grammar.py](../src/tnfr/operators/grammar.py).

Under the [constitutive premise](FUNDAMENTAL_THEORY.md#operator-grammar-constitutive-premise),
revised on 2026-12-09, the grammar of the canon is the language of its
reference law: the words that the events of that law write for a unit
([statement](PULSE_FOUNDATIONS.md#pulse-grammar)). The contracts U1–U6 below
are read on those words and stay executable checks of every registered
stage. They select no occurrence, and the canon does not use them as a gate
on the law. On the set as it stands a word is made of three blocks:
Emission, Emission with Silence, and Expansion with Coherence. The
incremental grammar admits every such word and exercises one rule on them,
U2, which the Coherence after each Expansion meets
([Proposition P3](PULSE_FOUNDATIONS.md#pulse-language)).

For the words of supplied sequences and for the selectors of the earlier
formalization, the contracts are admission contracts as this chapter
specifies them, and a derivation of a continuous or collective description
must retain or justify the elimination of the relevant admission and
composition state. They are a concrete formalization to assess, not a proof
that every configured threshold, selector or monitoring policy is
fundamental. The
[continuous contact audit](OPERATOR_MECHANISMS.md#continuous-operator-realization-audit)
identifies a continuous law that realizes no operator.

The nodal equation

    ∂EPI/∂t = ν_f · ΔNFR

supplies the dynamical interpretation of form, capacity, and pressure. The
grammar adds initialization, operator-composition, coupling, and monitoring
contracts. These are mandatory engine requirements; they are not all theorems
of the bare differential identity. Precise hypotheses and finite-graph
counterexamples are centralized in
[Mathematical Scope of Structural Diagnostics and Grammar](DIAGNOSTIC_AND_GRAMMAR_SCOPE.md).

U1–U5 govern operator sequences and their context. U3 also requires actual
phase verification by operator preconditions. U6 is a read-only potential
monitor. Passing a word validator does not certify every operator
precondition, an infinite-horizon convergence theorem, or a future U6 reading.
The [rule-by-rule derivation audit](DIAGNOSTIC_AND_GRAMMAR_SCOPE.md#8-grammar-derivation-premises-language-and-trajectories)
separates exact structural content, additional contracts and selected policies.
Its strict-U3 and exactly closed U5 counterexamples delimit two implications
that cannot be promoted from grammar acceptance.

Applying this language to a collective NFR additionally requires
[admission and ordered-word descent](OPERATOR_MECHANISMS.md#collective-grammar-descent)
on its retained execution state. An exact continuous quotient does not by
itself retain grammar debt, target/history information or monitor baselines.
The [object-readiness assessment](EMERGENT_ONTOLOGY.md#collective-grammar-readiness)
separates existing collective constructions from this additional obligation.

<a id="source-grammar-and-notation"></a>
## Source notation, competing prescriptions and structural necessity

### Ordered writing and execution identifiers

Lead explanations with registered English names, for example Emission (AL),
Reception (EN) and Coherence (IL). Use the registry's display names in headings
and teaching text, and its lowercase tokens in executable API examples.
`TNFR.operators()` supplies both names and codes; do not maintain a parallel
translation table. Compact words and formulas may use the simple glyph codes
without apostrophes. Thus `Emission → Coherence → Silence` can be abbreviated
`AL → IL → SHA`; the arrow denotes composition from left to right.
Use `AL → SHA`, not `AL/SHA`, when describing those two ordered events.
The manuscript uses a slash inside brackets for alternatives, so it must not
silently stand for ordered composition. API arguments remain the executable
tokens or supported glyph lists; this display convention adds no operator.

Distinguish three records: the intended structural expression, the admitted
concrete operator word with its explicit context, and its measured execution
trace. A formatted word proves neither admissibility nor a future dynamical
property. `TNFR.explain_sequence(..., context={"compatibility_profile": "core"})`
reports ordered English names in `operators`, the requested runtime policy
and compact glyph notation in `notation`. Its default
is `core`; manuscript syntax, live state and trajectories are unassessed.
It does not parse branch, hierarchy, timing or simultaneous-execution syntax.

### Source identity and verified discrepancies

The [retained May 2025 manuscript][grammar-source] has 378 physical pages,
2,803,734 bytes and SHA-256
`5ba0f4a2da2d01e550e7004c3c09c6927e6620826052df84cd28babbcbd34fc3`.
Its printed and physical page numbers coincide in the sections below.
The recovery revision is `6e1ffb8ffbadb667b11230c6af9f670d5f9d48b7`, blob
`7768e02c12e0db5395d5a99d0df67d6a4ac59098`. The
[retirement record](https://github.com/fermga/TNFR-Python-Engine/blob/279054b8694a9bf5fd3a7e67da65847a3e36d749/theory/research/archive/DEEP_CLEANUP_2026-10-06.json) preserves
that source; retirement from the live theory tree does not discard its useful
proposals. Current mathematical corrections retain their own owners.

A separately inspected March 2025 edition has 106 physical pages with paired
printed pages, 2,543,350 bytes and different prescriptions in chapter 18.
It must not be silently merged with the May edition: its printed page 83
requires Mutation to follow Self-organization rather than direct Dissonance,
whereas May page 134 prescribes preceding Dissonance. The maintained comparison
below uses the identified May source and simple glyph transcription.

| Source claim or construction | Reading against present structure and execution |
| --- | --- |
| Pages 132–134: ordered composition, phase, rhythm and noncommutativity | Preserve order and actual context. Noncommutativity is a property of specified event maps, not a theorem that every pair differs on every state. Phase compatibility and structural time need their own admitted evidence. |
| Page 135: required development lists IL, THOL or UM; page 137 R2 requires IL or THOL | These are different predicates: UM alone satisfies the first list but not the second. `FORMAL_SYNTAX_SCHEMA` retains the source slots as metadata, not an execution validator. |
| Page 143 gives `NAV → UM → RA → SHA`; page 150 rejects that same sequence for missing IL/THOL | The source cannot be translated into one universal pass/fail predicate without resolving context or revising a prescription. Page 142 also lists `AL → SHA → NUL` without either stabilizer. |
| Pages 134–137 close with SHA/NUL; pages 138–142 include NAV-ending or open examples | Runtime closure has its own shared role set. NUL does not become an admitted runtime closure by transcription; an allowed endpoint does not prove equilibrium or continued identity. |
| Page 135 admits inherited dissonance, REMESH starts and active nested structures | Retained history, initialization and target context matter. A label cannot supply missing live mutation evidence or waive another contract. |
| Pages 134–146 describe `THOL[...]`, alternatives, parallel branches and stateful modules | Grouping is richer than a flat token list. Scope, target, selector, child/boundary state and merge semantics must be retained and admitted before execution or descent. |
| Pages 163–164 propose rhythm, duration and sound attributes | They motivate explicit timing and observation models. They do not derive a laboratory clock, numerical dwell time, capacity law or physical action from a sound. |

This is a source-to-contract comparison, not a second operator catalog or a
replacement rule set. The manuscript's expressive examples and operational
exceptions are useful research proposals; they are not interchangeable with
proved invariants, executable contracts or observed physical effects.

### What the retained dynamical result does establish

The retired [relative probe](https://github.com/fermga/TNFR-Python-Engine/blob/279054b8694a9bf5fd3a7e67da65847a3e36d749/theory/research/RELATIVE_COUPLING_PROBE.md) executes
`AL → SHA` under explicitly declared `core` admission. It fails the literal
required-development slot on page 135 and blanket stabilizer rule on page 137;
the explicitly selected `legacy` adjacency policy also rejects that pair. Its original
contact `AL → UM → SHA` supplies UM development but still lacks IL/THOL.
These distinctions qualify the word's admission; they do not alter its recorded
event effects or the conditional mathematics of the supplied continuation.

In each probe branch, the actual full-state weighted-sine law conserves storage
below the protected-star barrier, including the declared post-word uncertainty
box. Both original identities therefore persist without inserting IL or THOL.
This is a conditional counterexample to *universal necessity of an explicit
IL/THOL token for that identity-maintenance property in this model*. It does
not establish acquisition, attraction, convergence, arbitrary perturbation
recovery, all grammar requirements or unique fundamental-law selection.
The restoring or conserving structure can belong to the continued law itself;
calling an operator a stabilizer does not prove its presence is necessary or
sufficient for every notion of stability.

Do not repair a recorded sequence by silently adding IL: that changes its
events, history, work and possibly the continued law. Frozen source and evidence
remain unchanged. A future comparison first names the property, complete law,
state domain and observation, then tests a candidate grammatical restriction
through a derivation or counterexample. Runtime acceptance proves implemented
admission only; the same scrutiny applies to both source and engine rules.

### Reuse for composite expressions

The [collective descent contract](OPERATOR_MECHANISMS.md#collective-grammar-descent)
already requires sufficient constituent, boundary and execution state. It is
the correct starting point for `THOL[...]` or a composite NFR: preserve internal
words and inherited context rather than interpreting brackets as evidence of
an emergent node. A branch requires a declared selector and occurrence argument;
simultaneous proposals require the actual shared snapshot/commit contract.
Order, timing, retained memory and scale are distinct inputs, not typography.

Existing [typed program tokens](../src/tnfr/tokens.py),
[block expansion](../src/tnfr/flatten.py) and
[program execution](../src/tnfr/execution.py) retain a narrower, explicit
contract. A THOL block expands sequentially with one opening operation and
non-operator enter/exit markers for each body repetition. Closure adds a glyph
only when requested; every explicit registered closure is emitted and remains
subject to live admission. Each exit restores the enclosing TARGET scope;
brackets do not infer a child target. Positive non-Boolean integer counts,
ordered input, acyclic nesting and expansion budgets are admitted before graph
mutation. Syntax admission does not prove complete-word or live-state admission.

Execution uses the direct glyph path and rejects blocked requested glyphs
instead of substituting another operator. Its step function runs after each
glyph; WAIT requests extra calls, not seconds. The default step can itself
select operators and update phase/capacity. It therefore does not implement an
event-free dwell or derive a physical clock. Accepted prefixes and callback
effects are not rolled back on a later failure. This is not the atomic stage
path used by the retained probe, nor a parser for source alternatives, parallel
branches or emergent parent formation. The [API migration](../docs/API_CONTRACTS.md)
records the removal of implicit closure and target leakage.

Stabilizer reconciliation also has reusable mathematics: the
retired [single-parent IL admission](https://github.com/fermga/TNFR-Python-Engine/blob/4160b01ccd293ff710b42ac6c50017b49211db22/theory/nodal/SINE_SUCCESSOR_NONSTATIONARY.md#successor-single-parent-il-admission)
and [pressure-refresh equivalence](https://github.com/fermga/TNFR-Python-Engine/blob/4160b01ccd293ff710b42ac6c50017b49211db22/theory/nodal/SINE_COLLECTIVE_PRESSURE_HANDOFF.md#collective-pressure-refresh-equivalence)
distinguish a pressure-only direct IL map from the public/staged map,
which can reset phase and change storage. Inserting a staged IL is not justified
as a neutral textual repair. Re-admit its actual resultant, phase branch,
history, work and continuation before comparing structural effects.

For each proposed source restriction, record its intended structural property,
model hypotheses, proof or discriminating counterexample, and execution path.
That separates derived restrictions, conditional sufficient recipes and
implementation policies. The [research program](RESEARCH_PROGRAM.md#research-current-question)
alone schedules that work; the source examples activate no campaign.

The [NFR realization and occurrence audit](OPERATOR_MECHANISMS.md#nfr-operator-realization-and-occurrence)
owns the related source passages on who or what realizes an operator. Grammar
admits transformations on retained nodal state; it does not by itself explain
their occurrence or replace an NFR's relational state with a token string.

[grammar-source]: https://github.com/fermga/TNFR-Python-Engine/blob/6e1ffb8ffbadb667b11230c6af9f670d5f9d48b7/theory/TNFR.pdf

## 1. Canonical operator roles

Executable identifiers are lowercase English tokens (`emission`, `reception`,
...). Title-case names label public classes; glyphs are internal symbols.
The following view is generated from `grammar_canon.py` and the operator
contracts. Update it with `python scripts/check_documentation.py --write-generated`;
the documentation gate checks agreement with the runtime role registry.

<!-- BEGIN GENERATED GRAMMAR ROLES -->

| Role | Operators | Rule |
| --- | --- | --- |
| generator | `emission` (AL), `transition` (NAV), `recursivity` (REMESH) | U1a |
| closure | `dissonance` (OZ), `silence` (SHA), `transition` (NAV), `recursivity` (REMESH) | U1b |
| stabilizer | `coherence` (IL), `self_organization` (THOL) | U2 |
| destabilizer | `dissonance` (OZ), `expansion` (VAL), `mutation` (ZHIR) | U2 |
| coupling | `coupling` (UM), `resonance` (RA) | U3 |
| trigger | `dissonance` (OZ), `mutation` (ZHIR) | U4a |
| handler | `coherence` (IL), `self_organization` (THOL) | U4a |
| transformer | `self_organization` (THOL), `mutation` (ZHIR) | U4b |
| recursive | `recursivity` (REMESH) | U5 |

<!-- END GENERATED GRAMMAR ROLES -->

Transition is not a U2 destabilizer: its contract describes a controlled regime
change. Contraction is not a runtime closure. Consumers must import the shared
role sets rather than reproduce them. Source quotations exposed by
`grammar_canon.py` are provenance metadata and do not override these roles.

These roles classify sequence obligations. The operator's primary dynamical
channel is a separate classification in
[operator_contracts.py](../src/tnfr/operators/operator_contracts.py): capacity
ν_f, pressure ΔNFR, phase, or form. Sharing a grammatical role does not imply
identical gains or measured field responses.

## 2. U1 — Structural initiation and closure

### U1a: Initialization

A sequence starting new structure requires a generator from
{Emission, Transition, Recursivity}. Emission supplies new form, Transition
activates latent form, and Recursivity uses an available structural echo.
Each still has its own execution preconditions.

This requirement is an initialization contract. EPI = 0 does not by itself make
the nodal derivative undefined: finite ν_f = 1 and ΔNFR = 1 give ∂EPI/∂t = 1,
including at zero. A derivation of an initialization restriction therefore
needs the operator contract, not only the numerical value of EPI.

The context-aware sequence API supports an already initialized structure through
the initial_epi_nonzero context flag. The structural execution entry point
derives this context from the target graph/node. This contextual start
allowance does not waive other sequence or operator requirements.
Finite signed nonzero scalar EPI counts as existing form, including its
uniform-real BEPI representation. Zero of either sign does not; malformed
provided values must not be converted into initialization permission.
Context flags use the shared Boolean parser: supported false strings do
not grant initialization or a diagnostic waiver, and unknown Boolean
strings reject. Unregistered operator identifiers are rejected, not treated
as neutral steps.

### U1b: Closure

A normal sequence ends with {Silence, Transition, Recursivity, Dissonance}.
These are supported closure modes:

- Silence reduces reorganization capacity and supports latency.
- Transition hands off to a controlled regime.
- Recursivity closes through a structural echo.
- Dissonance permits intentional activation/tension at the endpoint.

A closure token identifies an allowed endpoint. It does not assert that every
endpoint is an equilibrium or that a finite sequence proves asymptotic
stability. The narrow Dissonance–Mutation probe allowance in the context-aware
validator requires explicit diagnostic context; it is not a generally valid
production word.

## 3. U2 — Stabilization and boundedness policy

On a continuous segment, integrating the nodal equation gives

    EPI(t) − EPI(t₀) = ∫[t₀,t] ν_f(s) ΔNFR(s) ds.

Local integrability of the supplied time-dependent product defines its
finite-horizon accumulated change. Existence and uniqueness for a
state-dependent constitutive law require separate hypotheses; see the
[integrability distinctions](DIAGNOSTIC_AND_GRAMMAR_SCOPE.md#1-existence-boundedness-and-convergence).
On an infinite horizon,
bounded partial integrals, convergence of the improper integral, and absolute
integrability are different conditions. For example, EPI(t) = sin(t) is bounded
but does not converge, and ΔNFR(t) = 1/(1+t) with ν_f = 1 tends to zero while
its integral diverges.
EPI-writing operator events are separate zero-duration jumps. A complete
hybrid trajectory adds their actual increments to this integral; the
[flow/jump and energy identities](DIAGNOSTIC_AND_GRAMMAR_SCOPE.md#9-u2-and-u4-in-the-actual-flowjump-model)
state the required assumptions. An operator count cannot replace those terms.

U2 controls declared destabilizing actions through the following policy:

1. A sequence containing {Dissonance, Mutation, Expansion} must contain
   {Coherence, Self-organization}.
2. A destabilizer adds one unit of uncompensated debt. A stabilizer removes one
   outstanding unit, with a floor of zero; neutral operations leave debt fixed.
3. No executed prefix may exceed the canonical debt capacity **2**. A later
   stabilizer does not repair an earlier over-capacity prefix, and earlier
   stabilization cannot prepay future debt.
4. Recursivity combined with a destabilizer also requires a stabilizer because
   recursive amplification retains the same stabilization obligation.

The accounting kernel is
[grammar_debt.py](../src/tnfr/operators/grammar_debt.py). It measures operator
obligations, not instantaneous physical pressure. Persistent execution context
preserves debt that is older than a bounded retained trace.

Coherence attenuates stored pressure under its contract. Self-organization
applies signed acceleration-dependent pressure reorganization, whose magnitude
can rise or fall; its stabilizer classification is not a contraction theorem.
Proving convergence for repeated actions additionally requires a pressure law,
gain and frequency bounds, elapsed times, and a suitable norm. The absence of
named stabilizers does not imply positive feedback: pure EPI diffusion itself
has a restoring pressure −L_rw EPI. Conversely, the mere presence of a
stabilizer is not an analytic convergence proof.

## 4. U3 — Resonant coupling

Coupling and Resonance require phase compatibility before an actual coupling:

    |wrap(φ_i − φ_j)| ≤ Δφ_max,    Δφ_max = π/2 by default.

Wrapping respects the circular phase geometry. The choice of π/2 is the
canonical coupling gate. A sequence-level role check records this obligation;
the graph-specific phase comparison belongs to operator preconditions. Operator
execution must preserve this separation and must not replace a real phase
check with acceptance of a word.
The ordinary UM and RA paths consume existing neighbors. The bounded
[potential-pair UM action](STRUCTURAL_OPERATORS.md#coupling-potential-pair)
can create a link to an explicitly supplied isolated partner, including when
the target already has support. Compatible outgoing neighbors and the
mandatory partner enter the shared UM map, with initial and final U3
admission. Live request-aware grammar reads this same domain; an old
incompatible neighbor neither excludes a compatible requested partner nor
admits an incompatible one. Other grammar rules remain in force. This
extends the action's source domain, not its phase limit. RA still requires
realized support, and supplied access does not establish autonomous selection.
For positive phasor amplitudes the pi/2 gate is equivalent to a nonnegative
pairwise interference cross term. That compatibility criterion is a declared
premise, not forced by the scalar EPI equation. U3 gates participating UM/RA
relations; it does not filter the canonical pressure support. Strict U3 on
every edge does not imply a full-rank phase-source derivative, and passing
an instantaneous gate does not prove it remains satisfied under later motion.
The [exact double-star witness](DIAGNOSTIC_AND_GRAMMAR_SCOPE.md#10-u3-exact-geometric-content-and-a-strict-gate-counterexample)
has an extra tangent obstructed at second order, so it supplies no finite
relative-motion mechanism.

## 5. U4 — Bifurcation dynamics

### U4a: Triggers need handlers

Each Dissonance or Mutation requires a handler from
{Coherence, Self-organization} in its context: among the six operations the
node retains before the trigger, or later in the same validated word. The
policy pairs operations that can induce reorganization with a contracted
stabilization mechanism. A trigger token does not prove a numerical threshold
was crossed; its execution and telemetry determine that outcome.

The word validator and the incremental check apply this one rule. Checked on
a word alone, it is the incremental rule for a node that starts the word
without retained history, so an admitted word is not stopped by U4a while it
executes; retained history can only add handlers to the context. A handler
that lies further back than the context does not count: it acted on an
earlier state of the node. The context length,
`HANDLER_CONTEXT_WINDOW = 6`, is the incremental context of the engine. It is
a selected recency policy and not a value of the scalar calibration below,
which gives the three-operation window of U4b and U5. A promised later
handler is a property of the word: if execution stops before reaching it, the
trigger has already executed without it.

### U4b: Transformers need context

Mutation (ZHIR) and Self-organization (THOL) require an accepted OZ, VAL or
ZHIR among the previous **three operations**. Mutation also requires an
earlier Coherence (IL). The engine remembers that IL even after eviction
from the recent trace. An earlier ZHIR can therefore supply the recent
destabilizer for another ZHIR, subject to U2 debt, the remaining grammar and
the new event's independent growth and capacity checks.

The numerical window and U2 capacity use one scalar calibration:

    ρ = 1,    q = 1 − ν_f dt ρ,
    window = first n with qⁿ < 1/(π+1),
    capacity = floor(1/(ν_f dt ρ)).

For ν_f = 1 and dt = 0.5 these give **3** and **2**, respectively. The public
functions derive_bifurcation_window_from_physics and
derive_u2_debt_capacity_from_physics preserve those formulas and values.

The calibration uses the mean-rate surrogate ρ = 1. On loopless graphs without
isolates, mean eigenvalue trace(L_rw)/N = 1, but an individual diffusion mode
decays by 1 − ν_f dt λ_k. On a 21-node path the Fiedler mode retains about
0.981646 of its amplitude after three such steps and requires 231 steps to
fall below 1/(π+1). Thus the grammar window is a recency policy calibrated to a
surrogate, not a uniform relaxation time for all graphs and perturbations.
The calibration admits only a finite positive represented rate at most one;
its 64-position cap carries no Euler-stability or target-crossing guarantee.
See [the scope note, §2](DIAGNOSTIC_AND_GRAMMAR_SCOPE.md#2-modal-relaxation-and-the-grammar-calibration).

## 6. U5 — Multi-scale coherence

Nested EPIs retain their identity and need stabilization at each participating
scale. The sequence validator checks declared Recursivity depth: depth greater
than one requires Coherence or Self-organization within the same three-operation
window before or after the Recursivity operation. Runtime depth validation and
the operator's nesting contract remain necessary.

A hierarchy with a differentiable representation EPI_parent = f(EPI_children)
satisfies the chain-rule identity

    ν_parent ΔNFR_parent = Σ_i (∂f/∂EPI_child_i) ν_i ΔNFR_i.

This identity assumes the representation f exists and that the parent dynamics
is compatible with it. It does not by itself imply a coherence inequality.
The canonical coherence kernel is 1/(1+|ΔNFR|+|dEPI|), rather than 1/|ΔNFR|.
A quantitative target such as C_parent ≥ α Σ_i C_child_i therefore requires
a specified hierarchy, coupling weights, normalization, and admissible α.

The grammar's scale-stabilizer requirement operationalizes preservation of
nested structure. It does not prove that target for every arbitrary hierarchy.
A stronger [exact quotient counterexample](DIAGNOSTIC_AND_GRAMMAR_SCOPE.md#11-u5-exact-scale-dynamics-and-coherence-ordering-are-separate)
shows that even autonomous scale closure can have parent coherence below the
mean child coherence. Nesting, reduced-dynamics closure and a coherence
inequality are separate properties.
A word can satisfy U2 and U4b while missing U5: Emission, deep Recursivity,
Silence contains no destabilizer or transformer, yet lacks a nearby scale
stabilizer.

## 7. U6 — Structural potential confinement telemetry

Structural potential aggregates pressure through the canonical inverse-square
distance kernel:

    Φ_s(i) = Σ_(reachable j ≠ i, 0 < d(i,j) < infinity) ΔNFR_j / d(i,j)².

The field API defaults to full-graph numerical evaluation rather than a
truncated neighborhood approximation; this is not exact rational arithmetic.
U6 compares before/after potential
telemetry using U6_STRUCTURAL_POTENTIAL_LIMIT = **π/2**. The related per-node
warning value PHI_S_VON_KOCH_THRESHOLD = **π/4** is distinct from the drift
check. Monitor reports must specify their node aggregation and baseline.
The implemented drift is exactly `mean_i |Phi_after(i)-Phi_reference(i)|`,
not a maximum, signed mean, per-node bound or integral over time. Both
snapshots must contain exactly the current graph nodes; unavailable baselines
are reported as unavailable rather than a passing zero drift. A threshold
also presupposes the declared distance convention, since rescaling all
distances by a multiplies this potential by a^-2.

These values are selected π-scaled safety policies, not universal upper bounds
derived from angular wrapping. On K₄, zero phase and unit pressure give Φ_s = 3
at every node. For a fixed graph kernel B, the actual general bound is

    ||Φ_s||∞ ≤ ||B||∞ ||ΔNFR||∞.

A proof of confinement must bound pressure and graph geometry; graph changes
also change B. Writing thresholds as fractions of π does not supply those
hypotheses. The earlier experimental threshold 2.0 is not the current U6
policy, and empirical correlations on particular protocols do not establish
topology-independent confinement.

U6 is read-only. Crossing its threshold flags a potential-confinement policy
violation for that measurement; it is not, by itself, a theorem of fragmentation.
Passing U1–U5 does not guarantee the field will remain below the threshold.

## 8. Composition and implementation

Named macros are structural fragments, not necessarily complete words:

| Fragment | Operators |
|----------|-----------|
| Bootstrap | Emission, Coupling, Coherence |
| Stabilize | Coherence, Silence |
| Explore | Dissonance, Mutation, Coherence |
| Propagate | Resonance, Coupling |

A typical complete word is Emission, Coupling, Coherence, Silence; Coupling
still needs compatible phases. The Explore fragment also needs a supported
start and closure plus prior Coherence for Mutation.

Nesting and branching are governed by their existing operators and contracts.
They do not introduce extra canonical operators or a new U7/U8 rule. There are
six currently supported rules; this catalog statement does not prove that
every possible dynamical risk is expressible by six word constraints.

| Responsibility | Source |
|----------------|--------|
| Operator roles and calibration | [physics_derivation.py](../src/tnfr/config/physics_derivation.py) |
| Re-exported sets and window | [grammar_types.py](../src/tnfr/operators/grammar_types.py) |
| Declarative grammar and basis registries | [grammar_canon.py](../src/tnfr/operators/grammar_canon.py) |
| Public validation facade | [grammar.py](../src/tnfr/operators/grammar.py) |
| Operator-list validation | [grammar_core.py](../src/tnfr/operators/grammar_core.py) |
| Context-aware name/glyph validation | [grammar_patterns.py](../src/tnfr/operators/grammar_patterns.py) |
| Causal debt and prior Coherence | [grammar_debt.py](../src/tnfr/operators/grammar_debt.py) |
| Dynamic selection and application | [grammar_dynamics.py](../src/tnfr/operators/grammar_dynamics.py), [grammar_application.py](../src/tnfr/operators/grammar_application.py) |
| Validated execution boundary | [grammar_execution.py](../src/tnfr/operators/grammar_execution.py) |
| Scoped sequential programs | [tokens.py](../src/tnfr/tokens.py), [flatten.py](../src/tnfr/flatten.py), [execution.py](../src/tnfr/execution.py) |
| Admitted candidate generation | [sequence_generator.py](../src/tnfr/tools/sequence_generator.py) |
| Finite represented EPI execution evidence | [grammar_evidence.py](../src/tnfr/operators/grammar_evidence.py) |
| Read-only grammar and evidence reporting | [grammar_observations.py](../src/tnfr/operators/grammar_observations.py) |
| Live operator preconditions | [preconditions](../src/tnfr/operators/preconditions/__init__.py) |
| Reference-relative U6 observation | [grammar_u6.py](../src/tnfr/operators/grammar_u6.py) |
| Field measurements | [fields.py](../src/tnfr/physics/fields.py) |

Consumers reuse these role predicates and registries rather than maintaining
independent operator sets. Word validation and live state admission remain
separate steps in this source chain.

The legacy C1/RC1 initiation rules map to U1, C2/RC2 to U2, RC3 to U3, and
C3/RC4 to U4. U5 covers declared hierarchy and U6 covers potential telemetry.
Historical proposed spacing rules do not override this registry.

**Word admission.** `GrammarValidator` owns canonical operator-word checks;
[validate_sequence_optimized](../src/tnfr/operators/grammar_memoization.py)
memoizes only static preflight and delegates with the original operator
instances, retaining their recursion-depth metadata. Public
`validate_sequence`, `parse_sequence` and executable `ValidatedSequence`
delegate to its shared checks. Their default `compatibility_profile="core"`
preserves U1–U5 requirements, including the calibrated U2/U4 policies.
Explicit `"legacy"` additionally applies the same historical adjacency and
THOL-terminal preferences to name and typed words. For example,
`AL → VAL → THOL → NAV` passes core validation but fails that extra terminal
preference. Context is normalized before admission; actual typed instances
retain their recursion metadata. String words carry only default depth.

`run_sequence` obtains initialization from admitted live signed form, including
uniform-real BEPI, rather than trusting a caller flag. It and the network word
runner admit actual typed words once. The public `SequenceSemanticValidator`
is a compatibility report adapter to the shared facade; its former independent
blocking rules and unused private checks have been retired. Historical semantic
configuration flags cannot disable grammar or restore a second rule set.
Antipattern scores remain advisory. The initialized diagnostic `OZ → ZHIR`
fragment is labeled as a waiver and cannot authorize an executable word.
Word validation receives no observed graph and emits no field measurements;
use the field readers with explicit state for telemetry. The obsolete
`collect_unified_telemetry` argument to `validate_grammar` is removed; see the
[API migration](../docs/API_CONTRACTS.md#removed-unsupported-helpers).

**Rejection policy.** Graph setting `GRAMMAR_REJECTION_MODE="raise"` rejects a
blocked live request without calculating or executing a replacement. Its
absent/default `"fallback"` mode retains the existing substitution policy.
A validated word and an explicit program glyph always reject a blocked step,
regardless of this setting.
Both modes reuse the same incremental checks and executor; independent
selector policies remain unchanged. Neither mode derives a next operator.

**Retained context.** Missing persistent debt or prior-IL state may be
reconstructed from an admitted retained trace; invalid present state rejects.
Bounded trace reconstruction cannot recover evicted context. Execution shares
`require_grammar_state` before its state writes, and recording validates the
requested identifier before changing history. The
[API migration](../docs/API_CONTRACTS.md#grammar-history-and-selector-admission)
specifies admitted containers and authoritative counters. This intentionally
replaces silent history sanitization and invalid-counter fallback.

The native selector's incremental checks cover U1 initiation, U2, U3 and U4.
They do not validate a complete word's closure, U5 depth or U6 trajectory.
Lag memory and scheduling are supplied policy state, separate from grammar
permission. The [actual occurrence comparison](NATIVE_OPERATOR_DYNAMICS.md#native-selector-memory-and-occurrence)
shows why identical physical coordinates and proposals do not suffice when
this memory is discarded. Removed legacy Mutation/THOL threshold declarations
neither define a second grammar nor override the live contracts.
The [decision-clock result](NATIVE_OPERATOR_DYNAMICS.md#native-selector-clock-admission)
also requires the supplied decision schedule: additional outer runtime calls
can select Emission earlier at the same final time. Internal flow subdivision
and fixed event times have separate contracts. Grammar permits or rejects an
event; it does not identify a numerical call count with an endogenous rhythm.
The [disconnected-context comparison](NATIVE_OPERATOR_DYNAMICS.md#native-selector-environment-inputs)
additionally identifies graph-wide diagnostic inputs to actual selection.
Equal local grammar and primitive nodal state can lead to Coherence or Dissonance
under different graph-normalized Si. Their immediate stored-pressure writes
are distinct from a subsequent constitutive refresh. Grammar admission does
not remove a controller's declared environmental input.

**Generation.** Domain templates and pattern signatures propose candidates;
every offered word passes the shared validator under its recorded context.
Length and requested-pattern constraints remain mandatory, including registered
recipe fallbacks. Unsatisfied hard constraints reject; a lower-health fallback
is explicitly reported. Health scores rank admitted proposals and prove no
application outcome or future dynamics. Templates remain unvalidated fragments,
not a second canonical word catalog.

**Basis and execution evidence.** Immutable `GRAMMAR_BASES` records describe
each rule's identities, conditional theorems, contracts and policies, including
hypotheses, configured choices and owners. Those descriptions do not verify
hypotheses or grant execution permission. Separately,
`assess_structural_grammar_evidence` accepts an intact typed executor result
and reads its finite represented EPI composition in a common disagreement
metric. Supported bounds certify represented-map nonincrease or contraction;
missing evidence remains unavailable. This supplies no full-channel or tetrad
trajectory theorem, prospective admission or repeated-schedule guarantee.
The [structural grammar scope](DIAGNOSTIC_AND_GRAMMAR_SCOPE.md#13-structural-grammar-refactor-and-the-full-nodal-system)
centralizes the mathematical boundaries and remaining derivation obligations.

**Observation scope.** `observe_grammar` separates current-snapshot U3 outcomes
from other incremental rejections; isolated provisional nodes are unassessed,
while actual Coupling preconditions reject them. Its legacy `contract_satisfied`
and `u6_checked` arguments are caller declarations, not verified evidence.
Optional typed execution evidence concerns its own historical trace and does
not authenticate the supplied current graph. A preview is not a simulated
future phase trajectory. Registry equality tests establish consistent policies
across consumers, not their physical necessity or completeness.

## 9. Verification and reporting

Verification has separate targets:

- **Grammar contracts:** generators, closures, causal debt, transformer context,
  hierarchy depth, explicit phase checks, and context-specific allowances.
- **Operator contracts:** verify each declared local postcondition on its
  actual execution path, including optional side effects and unavailable
  evidence. Pressure attenuation, phase-gated propagation, capacity attenuation
  and conditional child creation are distinct from future stability.
- **Analytic claims:** explicit graph, pressure law, frequency assumptions,
  integrator, norm, and gain bounds. Validate the claimed quantity rather than
  substituting a surrogate.
- **Telemetry:** record C(t), Si, ν_f in Hz_str, phase, ΔNFR, and the tetrad with
  seeds, operator sequence, and before/after field baselines.

The implementation owners are listed in §8. The following focused tests
distinguish registry consistency, live execution and read-only observation:

| Contract | Principal tests |
| --- | --- |
| Role registry and consumer consistency | [Grammar canon](../tests/operators/test_grammar_canon.py), [consumer consistency](../tests/operators/test_grammar_canonical_consistency.py) |
| U1–U4 context and history | [Grammar dynamics](../tests/operators/test_grammar_dynamics.py) |
| Shared word profiles, metadata and live initialization | [String parity](../tests/operators/test_grammar_string_parity.py), [typed words](../tests/operators/test_validated_sequence_execution.py), [structural admission](../tests/operators/test_structural_word_admission.py), [SDK reporting](../tests/sdk/test_explain_sequence_profiles.py) |
| Explicit scopes, closures, counts and strict program requests | [Program execution](../tests/test_program_execution.py) |
| Admitted generation and mandatory constraints | [Generator admission](../tests/test_sequence_generator_admission.py) |
| U3 rejection before mutation | [Hard U3 invariant](../tests/operators/test_u3_hard_invariant.py) |
| Operator postconditions on their declared paths | [Operator contracts](../tests/operators/test_operator_contracts.py) |
| Reference-relative U6 drift and aligned-support admission | [U6 observations](../tests/operators/test_grammar_u6_observations.py) |
| Phase-sector bounds and field computability | [Tetrad bounds](../tests/physics/test_tetrad_bounds.py) |

The field-computability tests do not exercise U6's reference-relative monitor.
Passing this finite coverage does not establish unrestricted asymptotic
stability or physical validation.

The numerical policies and operator sets remain fixed by their existing source
definitions. Tests of those values establish compatibility. They do not close
the open mathematical sufficiency questions identified in the scope note.

## References

- [AGENTS.md](../AGENTS.md): synthesized canonical guidance.
- [Structural operators](STRUCTURAL_OPERATORS.md): operator contracts and composition.
- [Structural field tetrad](../docs/STRUCTURAL_FIELDS_TETRAD.md): field definitions.
- [Diagnostic and grammar scope](DIAGNOSTIC_AND_GRAMMAR_SCOPE.md): hypotheses and witnesses.
- [Testing](../TESTING.md): repository validation workflow.
