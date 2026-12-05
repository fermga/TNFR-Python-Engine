# Expressivity and limits of the structural operators

The thirteen operators suffice for several mechanisms that the historical
manuscript proposed, including retained latency, directed reception and
history-dependent birth. Their sufficiency for acquiring and maintaining a
collective NFR under its own dynamics remains open. The following comparisons
examine what a transformation can express under the live grammar and which
part of the requested behavior still needs a law.

## What counts as the same action?

Fix the admissible preparations, boundary observables, available inputs,
clock and target family. Replacing one operator by a word requires the
replacement to be admitted, to produce the same observed response, and to
leave equivalent successors for every allowed continuation. Coincidence on
one channel at one step is a weaker observation. Universal generation and
minimality of the alphabet are separate claims. Neither follows from the
thirteen successful public contract probes.

Three readings sharpen this comparison. Moore motivates distinguishing
internal states by a common subsequent input and its output. Goebel,
Sanfelice and Teel, definition 2.6, separate the jump domain, jump map and
flow in the definition of a hybrid solution. Typed graph rewriting requires
the objects and relations that a rule consumes or preserves to be specified.
Here the state is attributed, can carry continuous history and can acquire
new members. The deductions below use the TNFR maps on their stated domains.
[Moore, pp. 129–132](https://www.cs.cmu.edu/~cdm/resources/Moore1956-gedanken-experiments.pdf)
· [Local readings on hybrid dynamics and graph transformation](BIBLIOGRAPHIC_METHODS.md#hybrid-solutions-and-guarded-lifecycle-composition)

## Separating the actions

| Operators | What separates their roles | Consequence for the canon |
| --- | --- | --- |
| AL, EN, OZ, UM, RA | In the fixed-support scalar sector with convex mixing, inactive bounds and no intermediate flow, EN and RA keep every form inside the previous global form interval. UM and OZ preserve EPI at the event. Induction gives the same interval bound for any admitted finite word consisting of those four actions. An admitted, unsaturated AL at the upper endpoint can raise that endpoint. | AL supplies an independent capability relative to this restricted family. OZ writes pressure and IL can handle the resulting grammar debt. A later form change depends on the ensuing law and elapsed time. |
| EN, RA, UM | In the directed path A→B→C with forms (1/4, 1/2, 3/4), equal phases, common kind and gain 1/2, EN at B reads A and ends at 3/8. RA at B reads the compatible successor C and ends at 5/8. UM acts on compatible phases and preserves form. | Declare the addressed target, direction and admitted donors. The historical RA image of a source changing surrounding phases (TNFR.pdf pp. 97–99) requires a subsequent recipient action or an explicit broadcast model to realize on this interface. |
| IL, OZ, VAL, NUL | The grammar credits IL as a handler. VAL increases capacity and opens U2 debt. Under the default capacity-only comparison NUL can reduce capacity again while leaving the preceding VAL debt live. OZ amplification and admissible jitter have different pressure checks. | Keep the signed pressure, capacity and outstanding obligation available separately. A numerical return of one coordinate cannot cancel an event in the grammar. |
| SHA, NUL, NAV | A common NAV continuation distinguishes two histories that have identical instantaneous EPI, phase, capacity and pressure. The three possible destinations of the latent NAV branch are demonstrated below. | Retain the latency bit in any representation expected to predict this continuation. Classify the NAV destination from its actual successor. |
| THOL, ZHIR | Equal current coordinates and equal last EPI velocity can coexist with unequal accelerations. THOL can create a child on just one such history, although both histories admit ZHIR. Newly created ancestry supplies a parent reference. Communication with the child still needs an admitted relation. | Preserve the older sample for THOL. Keep the signed velocity trigger and U4b history for ZHIR. Existing IL memory and a recent OZ, VAL or ZHIR play different roles. |
| REMESH, EN | The temporal REMESH map reads two lags of each member's own EPI. The order of delayed REMESH and actual EN decides whether another member's old EPI reaches the receiver in the same two operations. | A delayed same-member memory and transport over a relation already compose. Calling this a collective memory requires a specified readout and a demonstrated later response. |

[Mechanism and activation audit](OPERATOR_MECHANISMS.md#operator-mechanism-and-activation-audit)
· [U2 and U4 rules](UNIFIED_GRAMMAR_RULES.md)
· [Executable separating experiments](../tests/operators/test_operator_expressivity.py)

Three further invariants help interpret the overlap within AL, EN, OZ, UM and
RA. Start with common positive capacity, with scalar operators and no
intermediate flow. AL, EN and OZ preserve each capacity, and synchronizing a
pair of identical capacities through UM preserves their common value. RA
can increase it on an incident field of sufficient level. For stored pressure,
AL, EN and RA preserve it and UM's admitted relief contracts its magnitude.
An enabled OZ amplification can increase a nonzero maximum magnitude.
Finally, the explicitly addressed UM creating request can join a compatible
isolated partner. The other four actions retain the edge set. Each is a
separation on the stated interface. Enlarging the alphabet or introducing
continuous evolution requires a new argument.
[Coupling admission and creating request](STRUCTURAL_OPERATORS.md#coupling-potential-pair)

## A calculation for memory across a relation

Take two mutually connected nodes, donor A and receiver B. Hold the two lag
snapshots fixed during the comparison, admit both operations, use the same
hard mixing gain at both nodes and remain inside the clipping bounds. In
ideal arithmetic the explicit network echo is
`R(x)_i = q x_i + b_i`, with `q=(1−α)²` and
`b_i=α(1−α)H_local,i + α H_global,i`. EN with gain m at B gives
`E(x)_B=(1−m)x_B+m x_A`. Substitution yields

```text
E(R(x))_B − R(E(x))_B = m (b_A − b_B).
```

Thus equal delayed contributions erase this particular order effect. With
both current and local-lag forms 1/4, α=1/4, m=1/2, and global-lag forms
3/4 at A and −1/4 at B, echo then EN yields 1/4 at B. EN then echo yields
1/8. In the matched control only A's global-lag form changes to −1/4, and
both orders yield 1/8. The engine reproduces these dyadic values exactly.
This supplies a positive construction of remote memory influence and an
independent control. Both operations and their order were requested. The
construction supplies neither an autonomous revisit nor a rule that writes
a collective memory across scales. [Delayed memory contract](https://github.com/fermga/TNFR-Python-Engine/blob/984bdd57ad7477991e1181bb669f63a24d1f47e1/theory/REMESH_STRUCTURE_AND_MEMORY.md)

## The present state and the admissible next response

Start from EPI 0.75, zero phase and pressure, capacity 0.3 and recorded
AL→IL. With the default SHA/NUL capacity factors and form scaling disabled,
SHA and NUL give identical four coordinates. NAV advances phase by 0.1 on the
SHA branch and 0.2 on the NUL branch. Their capacities also diverge. The
different outcomes identify information lost by projecting away the silence
record. They do not make those four coordinates unusable for other questions.
With EPI 0.75 and initial capacities 0.03, 0.30 and 0.90, SHA selects latency
in all three runs. After NAV the observed regimes are respectively latent,
active and resonant. This corrects the former source-to-active labels.
[Transition implementation](../src/tnfr/operators/transition.py)

The historical account described NAV as irreversible (TNFR.pdf p. 122,
fig. 2.13). Specify the observation first. On a fixed source branch, away
from sign boundaries, take deterministic zero jitter, no refresh and ideal
real arithmetic. If a multiplies capacity, κ retains handler pressure and
η is the pressure-mixing gain, the non-strict four-coordinate reset has
Jacobian determinant `a κ (1−η)`. The local phase shift has derivative one.
This branch is locally invertible for aκ(1−η) ≠ 0. With the strict handler,
the new pressure uses the incoming capacity and loses the old pressure on
this projection. At x=0.75, v=0.3 and η=1/2, pressures 0.1 and 0.2 both
give 0.24 in the strict active branch. The event log can still distinguish
the histories. A claim about irreversibility therefore needs the retained
state, branch and observation precision. [NAV reset equations](https://github.com/fermga/TNFR-Python-Engine/blob/4160b01ccd293ff710b42ac6c50017b49211db22/theory/nodal/SINE_COLLECTIVE_TRANSITION.md#2-selected-primary-reset-and-raw-pressure) (retired)

At unit sample spacing, compare EPI histories (1/4, 3/8, 1/2) and
(3/8, 3/8, 1/2) with the same current local state, neighbour and IL→OZ
context. Both last slopes are 1/8. The second differences are 0 and 1/8.
At a birth threshold of 1/16 the second history alone creates a third node.
With THOL gain 1/4 and initial pressure 1/4, the two parent pressures become
1/4 and 9/32. Both graphs still have one edge. This identifies a concrete extra state
requirement for a predictive collective NFR. Whether its own trajectory
acquires that history is a different experiment. [THOL pressure law](https://github.com/fermga/TNFR-Python-Engine/blob/984bdd57ad7477991e1181bb669f63a24d1f47e1/theory/THOL_PRESSURE_FEEDBACK.md)

## What a finite structural word cannot do

Consider finite words of successful built-in public glyph calls on an ordinary
graph, with no user callbacks, auxiliary graph edits or flow between letters.
Observe the identities of the original graph members. Each scalar, phase,
memory and regime update retains these identifiers. UM can admit new links.
The public THOL birth adds a new identifier and preserves the parent and
the previous members. The REMESH glyph records an advisory. These cases
exhaust the public alphabet, so induction on word length gives
`V_initial ⊆ V_after_word`. The explicit delayed network echo also preserves
support. In this interface no word realizes deletion of a named incumbent.
This argument concerns vertex identities, not the possible loss of coherence
or the dissolution of an organization whose members survive.

The separate derived-member VAL construction also preserves the old identifiers.
The separately invoked topological community remesh can replace graph
members. Treating it as the effect of one REMESH glyph would invalidate the
premise. Nor does removal itself realize the historical NUL intuition of
reabsorption with retained memory (TNFR.pdf pp. 109–112). For that claim the
proposed collective must predict a subsequent response at its ports. The
[retained NUL/EN construction](https://github.com/fermga/TNFR-Python-Engine/blob/984bdd57ad7477991e1181bb669f63a24d1f47e1/theory/NUL_SYNTHESIS.md) is one partial realization.
[Topological and temporal REMESH implementations](../src/tnfr/operators/remesh.py)

## Decision and next discriminating test

Retain all thirteen operators. The examples distinguish useful roles on
specified domains. They leave open whether a smaller generating family would
suffice on some restricted domain and whether a larger one would be needed
for an independently specified observable.

One practical use of the alphabet is to distinguish preparations that look
identical. Both an admitted THOL and an admitted OZ can expose which member
has the larger capacity even when the complete tetrad agrees across the two
assignments. The observed EPI response depends on the nodal law over a
positive interval. The test therefore joins operator admission, field
observation and continuous evolution in a single comparison.
[Addressed and common pressure tests](https://github.com/fermga/TNFR-Python-Engine/blob/984bdd57ad7477991e1181bb669f63a24d1f47e1/theory/THOL_PRESSURE_FEEDBACK.md#potential-calibrated-capacity)

Two constitutive choices deserve experiments before changing a reset.
First, RA can increase capacity at uniform nonzero form and phase. With
positive capacity, amplification gain 1/4, and uniform forms 1/4 versus
2⁻³², only the former activates the default incident-level test. A
contrast-driven hypothesis would predict zero amplification in both. Preserve
both preparations as controls when deciding what TNFR means by excitation.
[RA experiments](../tests/operators/test_resonance_coherence_tracking.py)

Second, a deterministic selector that respects permutations cannot single out
one node from a fully symmetric state in a transitive network. If every
permutation in the symmetry group fixes the state, equivariance requires it
to fix the selected output as well. A distinguished singleton fails that
test. A supplied address, different local histories or an explicitly modeled
random choice alters the premises. This qualifies the historical AL intuition
of breaking homogeneity (TNFR.pdf p. 80) and makes the source of a first pulse
testable. [Symmetry and state](BIBLIOGRAPHIC_METHODS.md#bibliographic-symmetry-state)

In the [prepared triangle](https://github.com/fermga/TNFR-Python-Engine/blob/984bdd57ad7477991e1181bb669f63a24d1f47e1/theory/nodal/OPERATOR_PULSE_CLOSURE.md#triangle-organization-feedback)
a local Dissonance was admitted and delivered zero contributions. This
distinguishes the ability to execute a reset from the ability to initiate
reciprocal influence. The [research program](RESEARCH_PROGRAM.md#research-current-question)
owns the outstanding question and its control.
