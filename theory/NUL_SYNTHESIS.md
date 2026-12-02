# Contraction, retained synthesis and response sufficiency

This chapter owns the actual Contraction (NUL)/Reception (EN) fragment,
its concentration law, amplification/contraction composition and the
information needed for continued interaction.
The [operator specification](STRUCTURAL_OPERATORS.md#retained-member-scale-actions)
owns the member/port interface and instantaneous scalar-reduction obstruction.
The [research program](RESEARCH_PROGRAM.md#research-current-question) selects
the next implementation question.

Symbols are local to each section. In particular `u` is the binary64 spacing
that its section declares, `2^-54` near 3/8 in some sections and `2^-53` in
others, and a formula is read with the definitions of its own section.

<a id="retained-synthesis-concentration"></a>
## Retained concentration through actual NUL and EN

Historical NUL synthesis motivates integration toward a core while retaining
diversity and memory. Neither a scalar average nor a renamed coordinate chart
executes that function. The [retained concentration interface](../src/tnfr/operators/retained_synthesis.py)
defines a bounded, supplied operator fragment: actual simultaneous NUL on an
ordered pair `(core, member)`, then actual EN at the core with that member as
its sole explicitly selected input. NUL alone is the matched comparison.
This uses existing actions and factors, not an unrecorded change to NUL or a
new token. The current domains remain `0<f<1` for `NUL_scale` and `0<m<=1`
for `EN_mix`; an EN event with zero mixing is not an admitted control.

`capture_retained_pair` retains the owner-bound member/port observation and
adds exact rational `form_mean` q and `form_contrast` d from its admitted
binary64 forms. The ordered roles need no inferred ancestry. The real-value
identities `xp=q+d`, `xc=q-d` do not make q,d a complete state: capacities,
pressure, phases, kinds, individual contexts and ports remain in their
original records. The additional `reception_kinds` retains the strings
actually read by EN: an absent kind gives `''`, whereas an explicit `None`
gives `'None'`. This differs from the generic retained member view, which
normalizes both to `''`; execution re-admits the extra channel against live
aliases without changing EN's existing semantics. Two floats cannot always
store the exact chart. With `xp` the least positive subnormal and `xc=0`, both halves are
nonzero exact rationals but round to zero as floats. Original records also
retain signed-zero association that a rational zero cannot encode.

`execute_retained_synthesis_stage` re-admits the pair and requires a realized
member-to-core arc or their undirected edge. A core-to-member arc alone is
insufficient; the fragment neither inserts a reverse edge nor invokes UM.
Runtime uses the actual nodes and kernels, never forms reconstructed from a
rounded chart. The core's selected EN omits external donors from this one
read without removing their ports. All own grammar and strict policies still
apply. No callback, source override or replacement glyph is accepted.

One graph-owned transaction covers both substages and their observations.
Support/edge data, phases and nonmember state remain unchanged; core EN also
preserves the member's post-NUL state. Each actual event updates only its own
targets' context. The result retains `before`, `contracted`, `after`, the real
contraction result and the real reception result. These are associated state
and execution summaries, not a checkpoint or authenticated invocation proof.
No hierarchy, member deletion, autonomous occurrence or elapsed flow is added.

#### Concentration and its information boundary

In the ideal same-kind scalar branch with edge-aware form scaling and inactive
projection, write `xp=q+d`, `xc=q-d`. NUL alone gives `(f*q,f*d)`; the compound
fragment instead gives

```
xp' = f*((1-m)*xp+m*xc),  xc' = f*xc
q'  = f*(q-m*d),         d'  = f*(1-m)*d.
```

Its extra core response versus NUL alone is `-2*f*m*d`. Subsequent admitted
RA at an external peer with only the core as form donor and mixing r changes
by `-2*r*f*m*d`. Thus the added internal EN has a distinct causal effect.
The absolute form contrast contracts. For nonzero forms of the same sign,
`rho=d/q` lies in `(-1,1)` and becomes `(1-m)*rho/(1-m*rho)`, also decreasing
its magnitude when nonzero. Opposite signs or zero mean do not inherit that
normalized guarantee; neither statement is a universal coherence theorem.

When edge awareness is disabled, the form factor in these equations is one,
while capacities still scale by f and stored pressures by its reciprocal.
Active projection, kind changes and represented rounding retain their actual
maps. Exact rational endpoint observations do not certify an exact binary64
matrix identity for arbitrary coefficients. Phase is held by both actions;
the ideal stored product `nu*p` is preserved by NUL, without implying its
preservation after an independent pressure refresh or across form jumps.

The ideal form determinant is `f^2*(1-m)`. At `m=1` both current forms equal
`f*xc`, erasing the previous core form from that pair. A before-record does
not make the live reset invertible or derive an internal memory law. For
`m<1` the ideal form map is invertible, but that does not invert context,
clipping or admission. Common NUL and EN commute in ideal unclipped form
coordinates; their different event orders still have different histories and
can encounter different intermediate admission. No order is uniquely derived.

Same mean is insufficient even for this fragment. `(xp,xc)=(3/4,1/4)` and
`(1/4,3/4)` share q but, at `f=1/2,m=1/4`, give core forms `5/16` and `3/16`.
An external peer can distinguish them. Sum of forms changes by
`2*(f-1)*q-2*f*m*d`; no conserved scalar resource or energy is assumed.
The member remains addressable with its own state and ports, but preservation
of every past form contrast or historical reabsorption has not been proved.

The [interface controls](../tests/operators/test_retained_synthesis.py)
cover association, exact chart, direction, protected state and rollback.
The [finite continuation controls](../tests/operators/test_retained_synthesis_continuation.py)
use actual derived VAL and UM preparation, NUL-only comparison and subsequent
RA. On the supplied dyadic source `(3/4,1/4)`, two compound actions with
`f=1/2,m=1/4` and explicit `DNFR_RECEPTION_MAX=3/4` give `(5/16,1/8)` then
`(17/128,1/16)`. The core pressure rises from `1/8` to `1/4` then `1/2`;
the unchanged default EN ceiling instead rejects the first post-NUL EN.
The selected ceiling is a supplied policy, not a concentration theorem.
In general, enabled strict EN admission requires the actual post-NUL signed
pressure below that ceiling (ideally `p_core/f < DNFR_RECEPTION_MAX`), besides
its other conditions. This is not an absolute-pressure bound.
A third attempt in the admitted control fails
the unchanged default NUL member-EPI threshold `1/10` and restores the source.
This is policy rejection, not nonexistence of the member. Neither NUL nor EN
discharges the core's preceding VAL debt. These finite interventions establish
an elementary concentration mechanism, not persistent organization or complete
canonical synthesis.

<a id="nul-future-response"></a>
## Concentration and a response-sufficient representation

The historical TNFR.pdf pp109-112 describes reabsorption while retaining the
constituents' diversity and active memory. Its unspecified `merge_structures`
does not define a deletion rule, conservation identity or sufficient successor
state. Three operations must be distinguished: actual concentration can change
a response; encapsulation can retain an interior behind an interface; a lossy
reduction discards information. Calling each of these synthesis does not make
their contracts interchangeable. The existing retained fragment implements the
first and retains state needed to investigate the second.

For a declared family of partial actions T_a and observation pi, exact effective
replacement requires the permitted action domains and observed successors to
factor through pi. In particular, `pi(s)=pi(t)` must imply the same admissibility
and, when admitted, `pi(T_a(s))=pi(T_a(t))` for each allowed action. Iteration then
preserves the corresponding observations along finite allowed words. An
external-output version must specify its boundary actions and observations at
every prefix. One equal output is insufficient. This is the
[contextual replacement criterion](STRUCTURAL_OPERATORS.md#operator-contextual-rewriting)
specialized to the intended synthesis, not an engine certificate or a proof
that the present pair observation is a minimal complete state.

### Equal first output can conceal a later response difference

Fix the undirected path `peer--core--child`, same-kind positive scalar forms,
compatible phases, the actual policies and each action's grammar admission.
Let x,c,v be the forms after the concentration fragment. In the unclipped
restriction, execute Resonance (RA) at the peer with factor r, ordinary Reception
(EN) at the core with factor m, and another RA at the peer:

```text
v1 = (1-r)*v + r*x
x1 = (1-m)*x + (m/2)*(v1+c)
v2 = (1-r)*v1 + r*x1.
```

For two such states with common x,v, a retained-child difference dc leaves the
first boundary output v1 identical but changes v2 by `r*m*dc/2`. Therefore the
current exported core form and even one exact boundary response cannot replace
the child for this future word. This temporal obstruction does not repeat the
instantaneous rank-two result, prohibit a restricted quotient, or exclude a
representation that retains sufficient internal state or memory.

The [finite response controls](../tests/operators/test_nul_synthesis_response.py)
use declared initial pairs A=(3/4,1/4) and B=(1/2,1/2), peer 3/8, and actual
NUL/selected EN with f=m=1/2. Both initial means are 1/2, but the complete states
differ. The fragment gives (core,child)=(1/4,1/8) versus (1/4,1/4). With future
r=m=1/2, the independent exact predictions are:

| Boundary word prefix | A | B |
| --- | --- | --- |
| First peer RA, v1 | 5/16 | 5/16 |
| Subsequent core EN, x1 | 15/64 | 17/64 |
| Second peer RA, v2 | 35/128 | 37/128 |

The final difference is 1/64. These controls execute the actual owners with
strict admission; the forms are not advanced by a replacement matrix. Other
RA effects, including capacity, retain the real implementation. The equations
are a conditional form-channel identity; exact dyadic control arithmetic does
not establish exact equality for arbitrary binary64 policies.

<a id="nul-acquired-child-continuation"></a>
### An actually born child can enter the concentration fragment

The same response fixture also connects existing operators end to end. Actual
IL/OZ/AL produces the physical source history for eligible THOL birth; the
[live association consumer](STRUCTURAL_OPERATORS.md#coupling-birth-association-access)
obtains the isolated child for actual UM. The source and its chronology are
owned by the [birth continuation](THOL_PRESSURE_FEEDBACK.md#thol-state-derived-access).
The child has its own fresh context, not the parent's measured history.

Three actual parent IL actions reduce pressure from 9/16 to 9/128. NUL at f=1/2
gives 9/64, below the unchanged default EN ceiling 0.15. The pre-NUL child form
15/128 also exceeds the unchanged NUL form floor 0.1. No lowered threshold or
pressure assignment forces admission. Selected core EN uses m=1/2. The actual
NUL-only comparison retains the same source, support and preparation:

| Observation | NUL only | NUL then selected EN |
| --- | --- | --- |
| Core after fragment | 25/128 | 65/512 |
| Child after fragment | 15/256 | 15/256 |
| Peer after RA | 73/256 | 257/1024 |
| Core after ordinary EN | 47/256 | 577/4096 |
| Peer after second RA | 15/64 | 1605/8192 |

The initial peer form is 3/8 and subsequent r=m=1/2. These are distinct admitted
responses under the same declared continuation. NUL's actual capacity and
reciprocal-pressure changes, retained ports, phase, child identity and own
context remain part of the executed state. Instantaneous actions do not add
elapsed time or current physical samples; old samples can be stale after form
jumps. Source preparation, invocation occasions and coefficients are supplied.
This integration establishes neither persistent concentration nor autonomous
occurrence, but extends synthesis participation to an actually born child.

<a id="nul-own-memory"></a>
### Numerical agreement does not erase own grammatical memory

The [independent memory controls](../tests/operators/test_nul_synthesis_memory.py)
start with a declared equal-form pair and acquire different child context
through actual Coherence (IL). Both branches first execute IL at the core;
this common preparation supplies no handler context to the child.
With both forms 1/2, capacities 1, zero pressure and phase, actual NUL(f=1/2)
and full selected EN(m=1) leave both forms 1/4 and capacities 1/2. In one matched
branch, an actual child IL at zero pressure and zero phase-locking gain retains
these primitive coordinates and support while adding its own handler context.

A subsequent actual Dissonance (OZ) request has the same numerical domain in
both branches: form 1/4 and capacity 1/2 satisfy the ordinary floors and pressure
zero satisfies its ceiling. The branch without child IL must reject U4a;
the branch with its own IL can execute. NUL's separate role as a resolver in
OZ's bounded overload policy does not make NUL an IL/THOL grammar handler.
The admitted OZ retains its real near-zero pressure rule, not a presumed zero
product. Rejection must preserve the pre-request state and must not substitute
another glyph. This is acquired grammar memory affecting a later action,
not a proof that arbitrary past form information was retained.

The useful design conclusion is to retain internal state, addressed ports and
own action context until a specified replacement preserves the requested
continuations. Neither current form agreement nor a first matching response
authorizes pooling histories or removing constituents. A complete encapsulated
NFR, its autonomous action selection and any justified lossy reduction remain
separate implementation and mathematical obligations.

<a id="retained-addressed-input"></a>
## Addressed external input with retained interior state

The [retained Reception consumer](../src/tnfr/operators/retained_reception.py)
adds an executable input boundary to the retained organization. Its input
addresses are derived from member order and each member's incoming neighbor
order, excluding every internal neighbor. A caller selects an ordinal and an
invocation occasion; the consumer resolves the actual member and external
source, then executes the existing Reception (EN) stage. It accepts no separate
target/source pair. An address is an interface to an actual constituent, not
a macro-node coordinate, a new operator or an inferred occurrence law.

Direction and state ownership matter. A reverse-only directed arc supplies no
input, and parallel edges retain their attributes but represent one unique
donor. The owner-bound observation must still match all member state, own
context and incident support when consumed. A changed member or incident edge
requires a new capture. External donor form and kind are deliberately live:
the shared EN snapshot reads them at invocation. A passive address table is
neither live authorization nor a cached input payload. The returned after
observation can support another invocation after fresh admission; a consumed
before observation becomes stale when the member's own context changes.

Only the addressed member receives EN. Its own grammar and the actual EN
admission policy remain authoritative; other members supply no grammar credit.
The operation preserves every other node, support, phase, target capacity and
target pressure. Target form/kind, its own event bookkeeping and ordinary graph
telemetry may change. One graph-owned transaction covers the action and its
postconditions. Later Resonance (RA) is a separately admitted action, outside
that transaction. The [API contract](../docs/API_CONTRACTS.md#retained-addressed-input)
owns exact options, rejection and association boundaries.

### Independent interior and live-input response

The [four finite controls](../tests/operators/test_retained_input_continuation.py)
use a declared directed graph with retained members `(core, child)`, internal
arcs in both directions, `donor -> child` and `peer -> core`. Address zero is
`(core, peer)` and address one is `(child, donor)`. The label `child` here is
a supplied member role, not a newly claimed THOL birth. Actual IL acquires
core, child and peer context. Actual NUL at f=1/2 followed by selected core EN
at m=1/2 prepares initial form pairs A=(3/4,1/4) and B=(1/2,1/2) into
`(x,c)=(1/4,1/8)` and `(1/4,1/4)`. Capacities become 1/2; pressure and phase
remain zero. The peer form is v=3/8 and the external donor begins at d=1/4.

After capture, a matched donor-only intervention executes instantaneous
Emission (AL) with boost 1/8, producing d=3/8. This changes no member state
and leaves the retained input address admissible. It supplies no elapsed time,
flow-derived rate or acceleration sample. A finite-duration episode would
have a different history boundary and cannot silently replace this jump.

Addressed EN at the child uses only the live donor, despite the child's
additional internal incoming neighbor. Actual RA then acts at the core and
finally at the peer, reading their respective outgoing singleton neighbors.
With the declared same-kind scalar domain, inactive projection and blends
m=r=s=1/2, the ideal affine maps are

```
c_new = (1-m)*c + m*d
x_new = (1-r)*x + r*c_new
v_new = (1-s)*v + s*x_new.
```

The following dyadic controls are exactly represented; the formulas do not
assert exact real arithmetic for arbitrary binary64 inputs.

| Interior | Donor AL | Live donor | Child after EN | Core after RA | Peer after RA |
| --- | --- | --- | --- | --- | --- |
| A | absent | 1/4 | 3/16 | 7/32 | 19/64 |
| B | absent | 1/4 | 1/4 | 1/4 | 5/16 |
| A | present | 3/8 | 1/4 | 1/4 | 5/16 |
| B | present | 3/8 | 5/16 | 9/32 | 21/64 |

Subtracting these affine rows gives
`Delta(v_new)=s*r*(1-m)*Delta(c)` at fixed x,v,d, and
`Delta(v_new)=s*r*m*Delta(d)` at fixed x,v,c. Each selected difference is
1/64. Thus equal exported core form does not determine this response, while
freezing the donor payload would erase a distinct input effect. This is a
conditional response discriminator, not a universal minimal-state theorem.

The tests retain actual RA capacity amplification: final core capacity 9/16,
peer capacity 9/8 and child capacity 1/2. Histories remain individual: the core
has IL,NUL,EN,RA; the child IL,NUL,EN; the peer IL,RA; the donor has no action
or its own AL. No copied history, pooled debt or temporal sample supplies
admission. The [interface controls](../tests/operators/test_retained_input_ports.py)
separately cover addresses, live kind/form, stale records, policies and
rollback. This specifies the bounded input-routing function, while autonomous
collective identity, complete synthesis and cross-scale replacement remain open.

<a id="amplification-contraction-maintenance"></a>
## Amplification, contraction and participant-supported maintenance

The [reciprocal return](REMESH_STRUCTURE_AND_MEMORY.md#reciprocal-maintenance-boundary)
exposes capacity growth under repeated Resonance (RA). Contraction (NUL)
modifies more than capacity, so a compensating factor must be assessed through
the complete action. The existing neighbor, pointwise and Coupling (UM) stages
already compose these operators with live grammar; no additional operator or
replacement evolution law is needed for the following conditional analysis.

### Complete RA--NUL rows and the neutral-capacity obstruction

Consider a same-kind positive scalar target `(x,c,p,theta)` with one compatible
neighbor of form u and phase phi. There is no inter-event flow or pressure
refresh. All stages use their actual strict preconditions and own grammar,
with substitution rejected. Assume active RA amplification (`u > 1e-9`),
mixing `0<m<=1`, amplification `a>0`, phase coefficient `0<beta<=1`,
NUL factor `0<f<1`, edge-aware form scaling and inactive hard clipping.
On a circular chart with `d=theta-phi` strictly inside the U3 sector,
one actual RA followed by NUL has ideal numerical rows

```
x' = f*((1-m)*x + m*u),   c' = q*c,   q = f*(1+a),
p' = p/f,                d' = (1-beta)*d.
```

Support and the neighbor's primitive state remain unchanged in this fragment.
Only the target records its own RA,NUL events. Each prefix must retain the
active trigger, sign/kind, representability, configured phase and strict
capacity/form/pressure/density bounds. NUL's minimum capacity is strict;
its form threshold is signed, whereas RA's uses magnitude. Passing an entry
guard does not establish admission of a later request.

For a fixed neighbor, the ideal form row contracts toward
`f*m*u/(1-f*(1-m))`. This does not control capacity or pressure. Conditional on
remaining in this branch, `c_k=q**k*c_0`: q below one loses any uniform positive
lower bound, q above one loses any finite upper bound, and q equal to one
retains every initial capacity without attraction. Independently,
`p_k=p_0/f**k`. A nonzero pressure therefore leaves any fixed pressure bound;
the exact plane p=0 is not robust against pressure perturbations. In particular,
the neutral choice `f=1/(1+a)` preserves capacity while amplifying pressure. The engine defaults, `f=1-1/(4*pi)` and `a=1/(8*pi)`, give `q=f*(1+a)`, about `0.957`: they sit in the loss class, with the stored pressure multiplied by `1/f`, about `1.086`, in each round; the neutral factor for that `a` would be about `0.962`.
The stored nodal product across the fragment is `(1+a)*c*p`, even though NUL
alone preserves that product ideally. These are obstructions to the stated
maintenance domain, not claims about execution after a guard has rejected.

The same capacity/pressure obstruction survives disabling edge-aware form
scaling; only the form factor f disappears. Active clipping, multiple or
changing neighbors, trigger switching and refreshed pressure need their actual
maps. Neither a positive form fixed point nor a zero-pressure fixture closes
those alternative models.

### Renewal through a live participant and pressure relief

Take a two-node undirected graph and apply the supplied word RA,NUL,UM,IL
only to the receiver. The neighbor has live form u=3/4 and capacity M=1;
those coordinates remain unchanged because these actual actions do not write
them. Bidirectional UM does move its phase. No state is reset between words,
no resource is debited from the neighbor by UM, and no conservation law is
inferred from capacity blending. The neighbor and its individual history are
retained parts of the state, not values reconstructed from the receiver.

Use the admitted supplied factors
`m=1/2`, `a=1/8`, `f=1/2`, `beta=1/2`, UM phase push 1/2,
UM capacity blend 1/4 and pressure reduction 1/4, and IL pressure retention
1/2 with phase-locking coefficient 1/2. Functional links are disabled;
UM requests the [incident-relation contract](COUPLING_COMPOSITION.md#ordinary-coupling-relation-preservation).
The constants select a testable member of the operator family, not a unique
fundamental law. One complete ideal word gives

```
x'   = x/4 + 3/16,
c'   = (27/64)*c + 1/4,
d'   = d/8,
phi' = phi + d/8                  (modulo the common circular chart),
p'   = (3/4 + abs(d)/(16*pi))*p.
```

UM reads capacity after NUL. Its pressure multiplier uses the actual merged
phase gap d/4 and the implemented linear affinity `1-abs(gap)/pi`; IL then
halves that pressure and halves the residual phase gap. The reference phase
advance is a real secondary UM write, without an own UM occurrence there.

For the numerical return region
`1/4<=x<=1/2`, `1/4<=c<=1`, `abs(p)<=3/16`, `abs(d)<=1/4`,
the form image is `[1/4,5/16]`, the capacity image is `[91/256,43/64]`,
and the pressure multiplier lies between 3/4 and `3/4+1/(64*pi)<1`.
Every phase prefix decreases the sole edge gap. At NUL entry, form is at
least 1/2, capacity at least 9/32 and density at most 3/8, meeting its default
signed-form, strict-capacity and density guards. At UM entry, form is at
least 1/4 and capacity at least 9/64, above its default minima 0.05 and 0.01.
At IL entry both are strictly positive, as its default activity policy
requires; pressure is below its advisory threshold. RA entry also meets its
default form, capacity and pressure bounds. No global preservation result
for RA on a larger graph follows from this two-node proof.

The ideal rows attract toward x=1/4, c=16/37, p=0 and relative phase zero.
Both phases converge: the neighbor's total chart displacement is d_initial/7.
The strict pressure and capacity contraction inequalities tolerate small factor
changes, with a nearby form region and every prefix readmitted; maintenance
is not based on an exact inverse-capacity equality.
This is a conditional numerical return with continuing own context, not a fixed
point of the extended history state. The word, support and occurrence schedule
are supplied; preparation and infinite represented-arithmetic execution remain
separate from the ideal return argument.

Preparation uses one actual simultaneous IL on both nodes, with phase
coefficient zero and pressure retention 1/2. RA,NUL,UM retain zero U2 debt;
final IL supplies its normal stabilizing context. Each target records only
its own occurrences, with growing event count and the ordinary bounded history
suffix. These are incrementally admitted continuation sequences. Terminal IL
does not supply a standalone whole-word U1 closure; stage admission does not
assert that separate whole-word property.

### The source and closed-population boundaries

If actual NUL first contracts the neighbor, its form and capacity become
`u=3/8`, `M=1/2`, changing the next receiver return. UM must use that live M,
and RA that live u. From `x=3/8,c=1/2`, the uncontracted source gives
`x'=9/32,c'=59/128`; the contracted source gives `x'=3/16,c'=43/128`.
These are distinct complete preparations, not a later change to a frozen law.

If instead every node in a finite closed population receives the same active
RA gain and NUL factor before UM, all capacities first acquire q. UM capacity
proposals are convex combinations of those post-NUL capacities, and IL does
not change them. Thus `max(c_after)<=q*max(c_before)`. For q=9/16, repeated
complete rounds cannot retain a uniformly positive capacity scale throughout
that population. In the symmetric two-node case each capacity is exactly
`q**k*c_0` ideally; the form also halves each round in this branch. This is a
law-specific obstruction, not a theorem excluding all closed TNFR organizations.
Different roles, active branches, factors, ordering or state-dependent
occurrence require a new complete return and admission argument.

The reference-supported return therefore identifies useful participation of
four actual operators while exposing the missing closed-system dependency.
It establishes neither autonomous occurrence nor acquired collective identity,
memory-preserving synthesis, a universal balance or physical identification.

### Evaluated finite composition

The [seven composition controls](../tests/operators/test_amplification_contraction_continuation.py)
passed together with 75 selected synthetic regressions: 82 passed, with no
failures or skips. The prospective protocol, source archive, independent
reviews, log and JUnit result remain in the local directory
`artifacts/amplification-contraction-20261103/`. Production sources stayed
unchanged before and during the run; no earlier research producer was replayed.

The loss, neutral and growth cases matched their separate declared gains and
pressure preparations. Neutral capacity left pressure 3/4, so the next actual
RA rejected its default 1/2 ceiling while retaining the completed prefix.
The two renewed cases matched every predicted numerical row and own context,
including nonzero donor phase participation without borrowed UM credit.
Their receiver capacities were 59/128 then 3641/8192. Contracting the live
donor changed the one-return capacity from 59/128 to 43/128 and form from
9/32 to 3/16. Treating both equal participants instead left capacities 9/32
then 81/512: UM did not supply an undepleted reference.

The run used eight two-node preparations, 52 stage requests, 67 successful
target occurrences and one expected rejected RA. Exact dyadic comparisons
and the declared absolute 2e-14 phase/pressure tolerance passed. This finite
correspondence supports the implemented composition; the preceding ideal
invariant-region proof retains its own assumptions and does not establish
infinite binary64 execution. History and diagnostic storage continue evolving.

Future viability work must distinguish conservation, neutral bounded families
and attracting responses. A neutral family can tolerate perturbations of its
initial state without selecting one absolute scale; sensitivity to factors is
a different question. RA--NUL alone fails the nonzero-pressure requirement,
but that obstruction cannot be assigned unchanged to a composition containing
actual pressure relief. State-dependent admissibility and occurrence also
remain different: an eligible action need not be selected by the current NFR
selector, and an empty admissible set must not be concealed by a substitute.

<a id="operator-viability-and-ordered-return"></a>
## Admission, reference preservation and ordered return

The [partial-action criterion](OPERATOR_MECHANISMS.md#collective-grammar-descent)
already includes consumed participant state, own grammar, policy and execution
path. For a declared family F of marked actions, write
`A_F(s)={a in F: s in D_a}` for actual admission and
`V_K,F(s)={a in A_F(s): T_a(s) in K}` for one-step preservation of a reference
region K. Incremental grammar admission alone is weaker than membership in
`A_F(s)`. A returned proposal alone proves neither predicate.

An ordered return instead requires every actual prefix to be admitted in its
declared execution envelope E and its terminal state to belong to K. Prefixes
may leave K. This uses the existing composite domain
`D_a intersect inverse_image(T_a,D_b)`, not a second grammar or executor.
A required response, such as a future actual Resonance (RA) reading a live
participant, is another explicit obligation. Finite reachability, existence
of an infinite continuation and success for every choice have different
quantifiers. A rejected RA does not imply that no canonical action is available.

For an observation Q to decide preservation of a marked action, admission
and the truth of `T_a(s) in K` must agree for all compared states with equal
Q. Exact response requires the stronger existing action-descent condition.
The current Default selector's Si/normalized-pressure/acceleration projection
does not generally meet this preservation requirement. Its heuristic is not
specified to certify an arbitrary reference domain. Native lag priorities and
direct-glyph execution are separate consumers; applying a Default proposal
through an atomic neighbor stage is an explicitly supplied composition.

### A complete reference family and its one-step conditions

Retain the previous two-node support, same-kind positive scalar forms, factors
and strict stage paths. Write receiver coordinates `(x,c,p,theta)`, participant
coordinates `(u,M,p_D,phi)` and wrapped gap `d=theta-phi`. Define S by

```
1/4 <= x <= 1/2,    1/4 <= c <= 1,
abs(p) <= 3/16,    abs(d) <= 1/4,
3/8 <= u <= 3/4,   1/2 <= M <= 1,   abs(p_D) <= 1/8.
```

S also retains the supplied ordered support and edge data, scalar kinds,
fixed clock, configured policies, finite selector diagnostics and the evolving
own-context family with actual prior IL and zero U2 debt. The common phase is
free. Each stage reads live state; no stored field refresh or flow is added.
Legal event counts and history suffixes evolve, so S is not a fixed complete
checkpoint. Its numerical bounds specify a reference obligation, not a
definition of NFR existence or a maximal viability kernel.

With the stated factors, all four requested stages meet their entry guards
on S under these context premises. Their ideal one-step preservation conditions
on the admitted circular branch are:

| Actual action at the receiver | Additional condition for remaining in S |
| --- | --- |
| Resonance (RA) | `x+u<=1` and `c<=8/9` |
| Contraction (NUL) | `x=1/2`, `c>=1/2` and `abs(p)<=3/32` |
| Coupling (UM), preserving incident relations | None within S |
| Coherence (IL) | None within S |

RA gives `(x+u)/2,9*c/8,p,d/2`. NUL gives `x/2,c/2,2*p,d`.
UM leaves form unchanged, blends capacity to `3*c/4+M/4`, halves the relative
phase gap and multiplies pressure by `3/4+abs(d)/(8*pi)`. Its secondary phase
write at the participant supplies no own UM occurrence. IL retains form and
capacity while halving pressure and relative phase. Substituting these rows
in the bounds proves the table. Their sign, U3, form, capacity and pressure
guards are independently met; in particular the initial NUL density is at
most 3/4 and its strict capacity floor is below 1/4.

Thus this domain has no empty all-operator action set: IL remains available
and preserves S. Empty preservation for a restricted menu, or the temporary
unavailability of a specified RA response, would be narrower claims.
The other nine roles retain their [individual contracts](OPERATOR_MECHANISMS.md#operator-mechanism-and-activation-audit).
Support/type-changing actions need corresponding before/after domains;
excluding them from this fixed-support control does not make them inviable.

### Noncommuting form transport and live prefix admission

Compare the supplied words `F = RA -> NUL -> UM -> IL` and
`R = NUL -> RA -> UM -> IL` on S. Their ideal numerical rows are

```
x_F = x/4 + u/4,       x_R = x/4 + u/2,
c_F = c_R = 27*c/64 + M/4,
p_F = p_R = (3/4 + abs(d)/(16*pi))*p,
d_F = d_R = d/8,       phi_F = phi_R = phi+d/8.
```

The common-phase update is modulo `2*pi`. The form difference is `u/4`:
the live participant input enters on different
sides of the receiver's contraction. Equal remaining numerical outputs do
not identify complete successors, because their own histories retain different
orders. No inverse or reversibility claim follows.

Reverse-order RA consumes `x/2,c/2,2*p`; it requires, among its other guards,
`x/2>=RA_MIN_SOURCE_EPI`, `c/2>=RA_MIN_VF` and
`abs(p)<=RA_MAX_DISSONANCE/2`. Under the default strict thresholds these
inequalities hold throughout S. NUL must first meet its own entry conditions;
neither admission may be borrowed from the opposite order. The two words fit
the prefix envelope `1/8<=x<=3/4`, `1/8<=c<=3/2`, `abs(p)<=3/8`, with S's
remaining premises. This envelope concerns these words, not arbitrary choices.

Return to S requires `x+u>=1` for F or `x+2*u>=1` for R (the second holds on all of S, where `x>=1/4` and `u>=3/8`, so the form-return domain of R contains that of F), and in either case
`27*c+16*M>=16`; the other endpoint bounds follow on S. Thus changing order
changes the return domain without changing an operator law. For example,
`x=3/8,c=1/2,u=3/8,M=1/2` yields forms `3/16` versus `9/32` and the common
capacity `43/128`. Only R returns to S. With `u=3/4,M=1`, both return, although
F first reaches form `9/16>1/2` and R first reaches `3/16<1/4`. Requiring every
prefix to lie in S would exclude these admitted returns.

Leaving S alone establishes neither disappearance nor failure of every
continuation: the lower donor admits a different form region in the earlier
return law. Likewise, equal selector inputs can conceal distinct preservation:
with `x=1/4,u=3/4`, RA maps capacities `1/2` and `1` to `9/16` and `9/8`.
Both execute; only the first respects S's chosen capacity ceiling. A pressure
gate can also be repaired through an actual operator: IL takes `p=3/4` to
`3/8`, opening RA's default `1/2` ceiling without restoring S's tighter bound.
These are distinct structural obligations, not reasons to alter the selector
or substitute a successful glyph after rejection.

### Evaluated admission and order controls

The [four finite controls](../tests/operators/test_operator_viability_continuation.py)
passed with 65 selected synthetic admission/decision-trace regressions:
69 passed, no failures or skips. The prospective protocol, reviewed source
archive, complete log and JUnit evidence are retained locally in
`artifacts/operator-viability-20261103/`. The single frozen run left production
and evaluated sources unchanged; no historical producer was replayed.

Two real Default prepare/select/clear calls consumed equal normalized metrics
`(3/8,1/8,0)` and proposed RA. The actual registry-selected stages admitted both
capacities and produced `9/16` and `9/8`, confirming distinct preservation of S.
The separate grammar check admitted the high-pressure RA candidate, while its
actual strict stage rejected atomically without an occurrence. The completed
preparation remained. One actual IL then enabled RA with final pressure `3/8`,
still outside S. The run retained two advisory warnings: initial IL pressure
above its warning bound and consecutive IL. Neither is a grammar or strict
execution rejection; they were not suppressed or converted into extra actions.

Both matched-order controls met their predicted form, capacity, pressure and
phase rows, every prefix envelope check and each own-history assertion. The
lower donor returned to S only under NUL-first order; the upper donor returned
under both orders after intermediate departures from S. The participant's UM
phase write produced no own UM credit. Distinct receiver histories remained
even when capacity, pressure and phases agreed.

The new controls used seven fresh two-node preparations, 28 stage requests,
34 successful target occurrences and one expected rejected RA. Exact dyadic
assertions and the declared absolute `2e-14` phase/pressure tolerance passed.
This is finite correspondence with the preceding ideal conditions, not a
uniform represented-arithmetic theorem, maximal viability kernel or autonomous
choice law. Each stage is atomic; the supplied word is not one transaction.
The numerical controls activate IL, RA, NUL and UM, while the other operators
retain their individual domains and unresolved roles in the common ledger.

<a id="reciprocal-collective-maintenance"></a>
## Reciprocal maintenance with both members active

Take two NFRs sharing a supplied undirected unit edge. Both receive every
stage of the prescribed sequence Resonance (RA), Contraction (NUL), Coupling
(UM), Coherence (IL), Emission (AL). Each stage forms both proposals from its
own starting snapshot. Each member reads the other during RA, UM and IL, and
each must pass its own AL admission. Thus the form supplied by AL and the
capacity redistributed by UM can be accounted for separately.

Write `x_i,c_i,p_i` for signed scalar form, capacity and stored pressure.
Let `mu=(x_A+x_B)/2`, `d=wrap(theta_A-theta_B)`, and let `psi` be the midpoint
of the shorter phase arc, modulo `2*pi`. At entry require

```
1/8 <= x_i <= 3/8,   1/2 <= c_i <= 1,
abs(p_i) <= 3/16,    abs(d) <= 1/4.
```

The two forms have the same kind. The stages use the strict default admission
thresholds, enabled incremental grammar, exact requested operators and hard
form bounds `[-1,1]`. The runtime clock stays fixed, with no inter-event flow
or pressure refresh. Both nodes acquire their initial own history through an
actual IL stage with pressure retention 1/2 and phase coefficient zero.
Admit the ordinary generated context at each prefix, starting with zero U2
debt and no prior emission or latency records.

### One complete return

RA mixes each form halfway toward its neighbor, doubles each capacity on the
active amplification branch, and moves each phase one quarter of the way
toward the other. Both RA forms equal `mu` and the new phase gap is `d/2`.
Edge-aware NUL with factor 1/2 then gives each member form `mu/2`, its
original capacity, and pressure `2*p_i` through the derived reciprocal.

Use bidirectional UM with phase push 1/2, capacity blending 1/4, pressure
reduction 1/4, functional links disabled and incident-relation preservation.
Each target proposes moving both phases halfway toward their common midpoint.
The stage averages the two coincident displacements for each member, giving a
merged gap of `d/4`. UM reads the other member's current capacity and uses the
merged gap for its pressure affinity `1-abs(d/4)/pi`. IL halves this stored
pressure and moves each phase one quarter toward its neighbor. Finally each
admitted AL adds the supplied boost `b=1/8` to its own form. The complete
ideal return for `j` the other member is

```
x_i' = mu/2 + b,                c_i' = (3*c_i + c_j)/4,
p_i' = (3/4 + abs(d)/(16*pi))*p_i,
d'   = d/8,                     psi' = psi (mod 2*pi).
```

**Admission and return.** Each RA source exceeds its default form minimum
0.1, has capacity above 0.01 and pressure magnitude below 0.5. Its live
neighbor's form exceeds the amplification trigger. NUL receives form at
least 1/8, capacity at least 1 and density at most `(3/16)/(1/8)=3/2`
against the default ceiling 10. At UM entry the form is at least 1/16
(above 0.05), capacity is at least 1/2, and pressure magnitude is at most
3/8. Every phase prefix contracts the gap or preserves it, retaining the sole
U3 relation. IL receives positive form and capacity. Each AL reads form
`mu/2 <= 3/16 < 1/2` and capacity at least its basal threshold 1/2 by convex
blending. Its output lies in `[3/16,5/16]` within the entry interval and
away from clipping. Capacity remains in `[1/2,1]` at word endpoints and
`3/4+1/(64*pi)<1` bounds the magnitude of the pressure multiplier.

These inequalities prove numerical return on the stated ideal domain. In the
associated grammar family, each member records one occurrence per successful
stage and retains its prior IL and zero U2 debt. The first AL initializes its
own emission lineage, and later ALs increment its activation count. The
origin timestamp belongs to lifecycle metadata. The complete checkpoint
continues to change even as its primary coordinates converge in ideal
arithmetic. This proof concerns the return indexed by supplied events.
Unlimited binary64 execution and persistence over elapsed time each require
additional hypotheses on arithmetic and event timing, respectively.

### What is sustained and what supplies it

The ideal form contrast vanishes at the first RA. The return mean obeys
`mu'-1/4=(mu-1/4)/2`, so the prescribed boost selects the limiting form 1/4.
For a general boost on this unclipped branch the balance is `mu'=mu/2+b`
and its fixed value is `2*b`, subject to renewed admission. Each member
receives `b` per return even at the fixed value. The source of that increment
and the occasion for invoking AL remain supplied.

UM conserves the mean capacity and halves the capacity difference on each
complete return. Thus each pair approaches equality at its own initial mean.
For example, means 3/4 and 7/8 label different limiting pairs under the same
law. Together with the preserved phase midpoint, these neutral coordinates
index the attracting family of numerical endpoints. This capacity balance
depends on the chosen RA gain `a=1` and NUL factor `f=1/2`. Varying them
on the same admitted active branch multiplies the mean by `q=f*(1+a)` per
return. A fixed `q<1` loses a positive lower bound and a fixed `q>1`
exceeds any finite upper bound if the return continues. A subsequent
admission failure stops the recurrence.

Two cases distinguish the renewal and its admission. Omitting AL makes
`mu'=mu/2` while retaining the capacity balance. From initial forms
`(3/8,1/4)`, the predicted successive forms of both members are `5/32`
and `5/64`. The next RA encounters its 0.1 form floor. Keeping AL but
starting from capacities `(1,1/4)` gives post-UM capacities `(13/16,7/16)`.
Their mean exceeds 1/2, yet the second member fails AL's basal gate. Atomic
all-target admission then retains the preceding IL endpoint for both members.
These statements concern this fixed composition and support. Establishing
acquisition of the pair or maintenance under a state-generated sequence
requires the corresponding preparation and occurrence mechanisms.

### Finite engine comparison

The two positive preparations started with forms (3/8,1/4), pressures
(3/16,-1/8) and phases (1/4,0). Both members reached form 9/32 after the
first round and 17/64 after the second. From capacities (1/2,1), the second
round gave (11/16,13/16), preserving mean 3/4. From (3/4,1), it gave
(27/32,29/32), preserving mean 7/8. Both preparations reached phase gap
1/256 from 1/4. Each member retained its original emission provenance and
recorded two AL activations. Both pressure signs followed the predicted
attenuation at every stage.

Omitting AL produced the predicted form 5/64 and a strict rejection of the
third RA. In the basal-capacity control, the second member's 7/16 blocked
the joint AL. Both rejected stages preserved the graph state reached by
the completed prefix. The [engine controls](../tests/operators/test_reciprocal_collective_maintenance.py)
cover four preparations and 38 requests, including 36 successful two-member
stages. All four controls and 30 selected regressions passed in the frozen
0.0.4 checkout. The local protocol, source and JUnit record are in
`artifacts/reciprocal-collective-maintenance-20261127/`.

<a id="reciprocal-emission-source"></a>
## Form supplied by an Emission episode

Keep the two members, the admission policies and the reciprocal RA, NUL, UM,
IL prefix above. Replace the instantaneous AL boost by one joint Emission
episode of common duration `T>0` in structural time. The prefix consists of
instantaneous events. During the episode each target integrates its own
constant form rate with its capacity, pressure, phase and support held and
with no additional forcing. Its AL lineage and grammar record advance once
on completion. The elapsed interval and its form samples belong to the
[episode contract](EMISSION_EPISODES.md#emission-episode-semigroup).

### One admitted episode

Use a superscript `+` for the prefix endpoint. Both members enter the episode
with form `y=mu/2`. The prefix gives

```
c_i^+ = (3*c_i+c_j)/4,        d^+ = d/8,
p_i^+ = g(d)*p_i,             g(d) = 3/4 + abs(d)/(16*pi).
r_i   = c_i^+ * p_i^+,        x_i' = y + T*r_i.
```

The returned capacity, pressure and phase equal their prefix values. Each
member must admit AL at its own initial and proposed final state. Under
the default thresholds, this requires `c_i^+ >= 1/2` and both forms strictly
below the latent ceiling `L=1/2`. Each target must have `r_i>0`. Positive
capacity and the positive prefix multiplier preserve the sign of pressure,
so the preceding preparation with pressures `(3/16,-1/8)` already excludes
the joint episode for every positive duration.

With both rates positive and the prefix admitted on the stated chart, the
ideal episode window is `0<T<min_i((L-y)/r_i)`. Positivity and monotonicity
then put the entire form segment in the unclipped chart. For the next joint
RA to pass its positive-form floor `R=0.1`, one also needs
`T >= max_i((R-y)/r_i)`. These inequalities describe the form and rate
constraints. The executor additionally requires live own-context admission,
the canonical held-flow configuration, representable rates and positive
increments, and agreement of the integrated endpoints with the prospective
AL proposals. A rejected episode restores its entry checkpoint, including
the clock. Earlier successful prefix stages retain their effects.

The form mean after completion is `mu' = mu/2 + T*mean(r)`, and the form
difference is `x_A'-x_B'=T*(r_A-r_B)`. Write bars for pair means. Then
`mean(r) = bar(c^+)*bar(p^+) + (c_A^+-c_B^+)*(p_A^+-p_B^+)/4`.
The last term retains which pressure belongs to which capacity. Matching
the earlier uniform boost `b=1/8` at both nodes requires equal positive rates
and the admitted duration `T=b/r_A`. Matching the mean alone allows unequal
member gains and can change which member admits the next action.

### Repeated balance with bounded duration

Consider any sequence of durations `0<T_k<=T_max<infinity`, allowing
different choices at different rounds. For a contradiction, assume arbitrarily
many consecutive rounds succeed on the same positive, unclipped prefix branch
starting from the numerical domain above with positive pressures. Capacity
mixing keeps every `c_i` bounded by the initial maximum `C`. The gap
contracts, so with `P=max_i p_i(0)` and `g_max=3/4+1/(64*pi)<1`,
the pressure entering episode k is at most `P*g_max^(k+1)` for k starting
at zero. Its mean form increment is therefore at most `B*g_max^(k+1)`,
where `B=T_max*C*P`. Iterating the mean row for n completed rounds gives

```
0 < mu_n <= 2^(-n)*mu_0 + B*g_max*(g_max^n-2^(-n))/(g_max-1/2).
```

The right side tends to zero. Choose a finite n for which it is below
`R=0.1`. If that many rounds complete, at least one positive member has
form below R, preventing the next joint RA. Any earlier rejection already
ends the sequence. This proves an obstruction to indefinite reciprocal
participation under the stated law for every bounded duration schedule.
The proof uses ideal arithmetic only up to the first failed premise.

The source requirement can also be read directly from the same mean balance.
Write `b_k=T_k*mean(r_k)` for the actual mean increment at episode k. To
sustain both members above R across n rounds one needs
`sum(b_k) = mu_n-mu_0 + (1/2)*sum(mu_k)`, with both sums over
`k=0,...,n-1`. Thus a lasting positive floor requires a lasting mean supply
of at least `R/2` per round in the long-run average. Here the pressure decay
makes the total supply finite. A mechanism that regenerates pressure would
need its own operator, admission and successor balance. The choice of episode
occasions and durations remains a separate law.

### Finite reciprocal episode controls

The two members began with distinct forms (3/8,5/16), capacities (1/2,1),
equal phases and positive prepared pressures (1/16,1/8). The first prefix
gave both a form of 11/64. During a common interval of one structural time
unit their respective gains were 15/512 and 21/256. In the second interval
the gains fell to 99/4096 and 117/2048, leaving forms 565/4096 and 350/2048.
Each member recorded one AL activation per interval. At time one, after the
intervening instantaneous form changes, the second episode restarted each
member's flow history at its actual entry form of 233/2048.

Two fresh preparations tested the boundaries. Reversing the second member's
pressure made its own rate negative and blocked the joint episode. With both
pressures positive, increasing the first duration to four would take the
second member exactly to 1/2. The strict endpoint guard also rejected this
request. Both refusals preserved the entry checkpoint and clock after the
completed prefix. The three controls and twelve synthetic episode-admission
regressions passed. The protocol, reviewed source and JUnit output are retained
locally in `artifacts/reciprocal-emission-source-20261127/`.
[Executable controls](../tests/operators/test_reciprocal_emission_source.py).

<a id="reciprocal-dissonance-renewal"></a>
## Pressure renewal by Dissonance before Contraction

Can the pair continue to emit over bounded intervals using pressure supplied
by its own operators? Insert a simultaneous Dissonance (OZ) stage **after RA
and before NUL** in the preceding episode construction. RA first pools form
and narrows the phase gap. OZ then acts on both original signed pressures
and reads that post-RA gap. Keep the unit edge, the common positive form
kind, the RA, NUL, UM and IL factors above, and the same held-flow episode.
Disable OZ noise. Let `k>1` be the chosen OZ gain.

### Signed return and its admission

Write `D=abs(d)/2` for the separation at OZ, `H>0` for its phase threshold
(default `pi/2`) and `h>=0` for its minimum transfer (default `0.05`). In
phase-weighted mode the following map gives the entire primary return.
Subscript j denotes the other member. A disabled propagation switch sets
both outgoing transfers to zero.

```
L_i = k*p_i if abs(p_i)>1e-9, else 0.1
b_i = abs(L_i-p_i)*max(0,1-D/H)
s_i = b_i if propagation is enabled and b_i>0 and b_i>=h, else 0
Z_i = L_i+s_j

p_i' = g(d)*Z_i,               g(d) = 3/4 + abs(d)/(16*pi)
c_i' = (3*c_i+c_j)/4,         r_i = c_i'*p_i'
x_i' = mu/2 + T*r_i,           mu' = mu/2 + T*mean(r)
d'   = d/8,                    psi' = psi (mod 2*pi).
```

In particular, equality at a positive transfer cutoff passes. Incoming
pressure is a positive increment computed from the **magnitude of the
source's local change**. Both proposals read the same snapshot. A negative
target with `abs(p_i)>1e-9` acquires a positive rate exactly when
`s_j>k*abs(p_i)` on this positive-capacity chart. At equality its rate
vanishes and the joint episode rejects. The near-zero branch also covers
small negative inputs and supplies the fixed positive scale 0.1. Treating
that branch as multiplicative would give the wrong result even at zero.
[Local OZ law](../src/tnfr/operators/__init__.py),
[outgoing transfer](../src/tnfr/dynamics/propagation.py) and
[simultaneous reduction](../src/tnfr/operators/_dissonance_stage_kernel.py).

For explicit admission, take a prepared entry with `0.1<=x_i<1/2`,
`mu>=0.2`, `1/2<=c_i<=1`, `abs(p_i)<=1/2` and `abs(d)<=1/4`.
Both RA sources admit, both donors exceed the strict amplification trigger,
and both retain their kind. OZ receives form `mu`, capacity `2*c_i` and
pressure `p_i`, within its signed form floor 0.2, capacity floor 0.1 and
magnitude ceiling 0.8. NUL requires `abs(Z_i)/mu<=10`. Its other guards
hold since `mu>=0.2` and `2*c_i>0.1`. UM then reads form `mu/2>=0.1`,
capacity `c_i>=1/2` and the same U3-admissible peer. The merged phase and
capacity admit IL. The two AL entries share form `y=mu/2<1/2`, and each
post-UM capacity meets its basal floor 1/2.

To complete the round and return to this entry chart, both `p_i'` must
lie in `(0,1/2]`. For positive `T`, the remaining form conditions are

```
T >= max_i((0.1-y)/r_i),      T >= (0.2-y)/mean(r),
T <  min_i((0.5-y)/r_i).
```

The second lower bound is the **next** OZ floor after the next RA pools
the two returned forms. The upper bound is strict for each AL endpoint.
The episode also requires a represented advancing clock, positive represented
increments and agreement of the held-flow and prospective AL endpoints.
Each member starts with its own preparatory IL, zero U2 debt and valid
lineage state. That IL supplies a recent U4a handler for the first OZ.
On subsequent rounds the last IL remains recent through AL and RA. OZ
opens one unit of U2 debt. NUL clears the bounded OZ overload condition,
UM carries the debt, and IL pays it before AL. These two history rules use
different evidence. Grammar and support are checked on each live target.

### A bounded positive return

Set `d=0`, `k=7/6`, `c_A=c_B=1/2`, `T=1` and retain the default transfer
cutoff. Allow both pressures and both forms to vary independently in
`[5/16,7/16]`. Every outgoing local change `p_i/6>=5/96>0.05` propagates.
The pressure return reduces to

```
p_i' = (7*p_i+p_j)/8,         x_i' = (mu+p_i')/2.
```

Both rows are convex averages within the interval. At NUL the density is at
most `(7/12)/(5/16)=28/15<10`. All remaining inequalities above hold,
including the form ceiling and the next OZ floor. Induction gives an
ideal-arithmetic return with each own rate at least `5/32` for every unit
episode. The pressure contrast contracts by 3/4 per round, and the initial
mean pressure `m` is conserved. The mean form obeys `mu'=(mu+m)/2`, so
both forms and pressures converge to the prepared mean `m`. Each round
still consumes structural time and advances the two AL lineages.

This balance also tolerates small initial phase differences. Let
`u=abs(d)/pi`. At the same gain and default phase threshold the active
mean-pressure multiplier is
`lambda=(3/4+u/16)*(4/3-u/6)=1-u/24-u^2/96`, with `u'=u/8`.
For `u_0<=1/16`, initial pressures in `[21/64,3/8]` and initial forms in
`[5/16,7/16]`, the sum of the successive losses `1-lambda` is at most
`u_0/21+2*u_0^2/189<1/256`. Each positive pressure row has sum `lambda`,
so its minimum stays above `(255/256)*(21/64)` by the product bound
`prod(1-a_k)>=1-sum(a_k)`. Even at the largest gap this gives an outgoing
transfer above `(255/256)*(21/64)*(15/16)/6>0.05`. Induction therefore
keeps both directions active. The maximum pressure stays at most 3/8,
and the same form interval and admission bounds hold. The limiting mean
pressure in this case retains the finite attenuation from the transient gap.

### Which part supplies the balance?

For aligned positive pressures above the seed band, if both directions
propagate the mean multiplier is `(3/4)*(2*k-1)`. The contrast multiplier
is 3/4. With local OZ alone the multiplier is `(3/4)*k` on each pressure.
Thus at `k=7/6` the local word retains only 7/8, while the incoming
increments exactly replace the mean loss. A different local gain, `k=4/3`,
would itself preserve each pressure with propagation disabled. With the
other word factors held fixed, the runtime default OZ gain `1+1/pi` gives
local decay and growth of the fully transferred mean. For equal aligned
pressures above the seed band, transfer begins at `p=h/(k-1)` for `h>0`.
At the default gain, amplitudes just below that boundary decrease and those
at or above it increase. The cutoff therefore separates two directions of
motion away from the boundary.

Above the fully active neutral gain 7/6, the minimum grows at least by the
row sum whenever both transfers start active. They remain above cutoff as
pressures grow, until a finite admission bound fails. Below 7/6, positive
pressures in the multiplicative regime are bounded above by successive
powers of that row sum, also when some transfers are suppressed. That bound
applies up to rejection or entry into the seed band. Threshold crossings,
sign changes and the supplied seed require the piecewise map above. The
neutral family thus identifies an exact balance and its dependence on gain.
Its amplitude, capacities, support, operator occasions and episode duration
are supplied by preparation or policy. How the pair could select a positive
pressure scale and call these operators from its own state remains open.

### Finite comparison on the engine

The equal-phase pair started with forms `(3/8,21/64)`, pressures
`(21/64,3/8)` and capacity 1/2 each. Both directed contributions crossed the
default cutoff. After two unit episodes the members had pressures
`(693/2048,747/2048)` and forms `(1413/4096,1467/4096)`. The mean pressure
stayed at 45/128 and the pressure difference retained 3/4 of its value each
round. With the same state and gain but local OZ only, six episodes completed.
The seventh RA still passed. Its pooled form was `12291705/67108864`
(about 0.18316), below the OZ floor of 0.2. The refused OZ preserved the
successful RA, both members' grammar state and the clock at six.

The cutoff and sign controls resolve where the renewal came from. With
pressures `(3/32,3/16)` and unit capacities, the outgoing increments were
`(1/64,1/32)`. At a cutoff of 1/64 both passed. At 3/128 only B reached A,
and B's final form fell from 85/256 to 41/128. Starting A at a negative
pressure of -3/128 instead, B's incoming 1/32 overcame A's local -7/256.
A then emitted at a positive rate of 3/1024. Suppressing that receipt
blocked the joint episode and preserved its entry checkpoint. In the
separate near-zero control, A started at `-2^-30`, acquired the engine's
seed 0.1 and sent `0.1+2^-30`. That control ends at OZ.

The seven preparations and nine synthetic regressions passed across two
recorded evaluations. The first passed fifteen cases and exposed an
incorrect exception assertion in the remaining test. A one-case correction
verified the public OZ refusal and rollback with the original inputs and
predictions. The finite observations use aligned phases. The small-gap
extension and indefinite ideal return above have analytical proofs. The
source freezes, reviews and JUnit results are retained locally under
`artifacts/reciprocal-dissonance-renewal-20261127/`.
[Executable controls](../tests/operators/test_reciprocal_dissonance_renewal.py).

<a id="reciprocal-dissonance-omission"></a>
## How one omitted Dissonance changes the next returns

Keep the preceding aligned pair on its unit edge, with each initial form and
pressure in `[5/16,7/16]`, both capacities 1/2, OZ gain 7/6 and unit episode
duration. At one supplied occasion both members perform RA, NUL, UM, IL and
held-rate AL, omitting OZ alone. Then resume the full word with OZ propagation
enabled and its default cutoff `h=0.05`. Compare states at the same elapsed
time. The omitted event changes the count and contents of each member's
operator history. No OZ debt arises on that round, and its actual IL supplies
a recent handler for the resumed OZ.

### Which preparations retain joint Emission?

Write `p_i` for the stored pressure just before the omission, after RA. RA
has pooled both forms and doubled both capacities, preserving pressure and
the common phase. The omission leaves `q_i=3*p_i/4` at the episode and gives
`x_i'=(mu+q_i)/2`, where `mu` is the entering mean form. Thus each
`q_i` lies in `[15/64,21/64]`. During subsequent ordinary rounds a member
sends exactly when its pressure `q_i>=t`, with `t=6*h=3/10` in ideal
arithmetic. The actual comparison in the engine uses the represented
positive local change and cutoff. With `D_i=1` for a sender and zero
otherwise, the resumed return on this positive multiplicative branch is

```
q_i' = (7*q_i+D_j*q_j)/8,       x_i' = (mu+q_i')/2,
mean(q') = mean(q) - ((1-D_A)*q_A+(1-D_B)*q_B)/16.
```

If both pressures reach the cutoff, the pressure rows are convex averages.
Both continue to send, their difference contracts by 3/4 each round, and their
mean stays at three quarters of the original pressure mean. Forms converge
to this reduced mean. If neither member reaches the cutoff, both pressures
retain only 7/8 per round and stay below it.

If just one member sends, denote its pressure by `u>=t` and its peer's by
`v<t`. Put `a=7/8`, `b=1/8` and `M=21/64`. The sender receives nothing,
so `u'=a*u<=a*M<t`. The receiver has `v'=a*v+b*u<a*t+b*M` and may
cross the cutoff. If it sends in the next round, its pressure becomes
`v''=a*v'<a*(a*t+b*M)<t`. The first member can then reach at most
`u''=a^2*u+b*v'<=(a^2+b^2)*M+a*b*t<t`. Thus even a reversal of the
transmitting direction ends within two rounds, after which neither sends.
This bound uses the upper edge of the preparation interval.

To check where execution stops, take the first state with neither donor
active. The pressure maximum is at most `M` and the form mean at most 7/16.
After `n` further successful rounds the form mean therefore satisfies

```
mu_n <= 2^(-n)*(7/16) + (7/6)*M*((7/8)^n-2^(-n)).
```

This bound follows by summing `mu'=(mu+mean(q'))/2`. At `n=6` its
right-hand side is below 0.2. During the at most two one-direction rounds
and six subsequent rounds each pressure stays at least
`(15/64)*(7/8)^8>0.08`, well above the OZ seed band. The bound stops
at refusal. There is no need to extrapolate the decay into the seed branch.

In the omission round all guards follow from the starting box. On resumption
pressures stay positive and at most `M`, so RA's pressure ceiling holds.
While `mu>=0.2`, OZ admits, NUL reads density at most `(4/3)*M/0.2<10`,
and the same capacities, phases, grammar and support admit UM and IL.
The AL entry and endpoint are strictly below 1/2 and the held rates are
positive. Every such endpoint has form strictly above 0.1, which admits
the next RA even if its pooled form falls below 0.2. That next OZ then
refuses. On the two-sender branch the pressure floor `t` and form averaging
keep the pooled form above 0.2 indefinitely in ideal arithmetic.

Consequently the criterion **before the omission** for sustaining both
emissions is `min(p_A,p_B)>=2/5` on this family. Every other initial
pressure pair meets the OZ refusal in finitely many resumed rounds. No arm
restores its original pressure mean: the omission has already reduced it by
one quarter and the subsequent mean balance only preserves or reduces it.

### What the pair would have to observe

The mean alone loses the decisive information. Take the same initial forms
`(13/32,13/32)`. Uniform pressure `(13/32,13/32)` meets the criterion.
The pair `(3/8,7/16)` has exactly the same mean. After the omission only B
sends on the first resumed OZ, which leaves both pressures at `147/512<t`
by the end of the round. Even one member's own reading can be identical
across different outcomes: keep B at 7/16 and move A across 2/5. Individual
stored pressures and the admitted unit relation suffice to distinguish these
cases under the stated factors, schedule and full entry guards.

The existing native path reads a different pressure at this decision point.
Immediately after the common RA both forms, capacities, phases and degrees
match. All neighbor-difference terms in the default pressure refresh vanish
on the pair at phase zero. That refresh discards the two stored amplitudes.
With default fresh Si and equal positive capacities, the base selector
chooses IL on both nodes. Lag overrides can request AL or EN. This path
supplies neither the OZ request nor the atomic two-target transfer used
here. The cutoff test describes the consequence of a prescribed omission.
Choosing whether to call OZ from the members' state requires a separate
occurrence law and execution path.
[Default pressure law](NODAL_PARAMETER_FOUNDATIONS.md#21-the-implemented-pressure-is-a-specified-relational-map),
[selector restriction](DIAGNOSTIC_AND_GRAMMAR_SCOPE.md#uniform-capacity-and-default-selector-reachability),
[runtime marks and refresh](NATIVE_OPERATOR_DYNAMICS.md#native-selector-environment-inputs).

### Finite omission controls

The engine executed the shortened word once on each of three fresh pairs.
Each member completed the first unit Emission episode with zero OZ occurrences
and zero U2 debt. Resumed rounds used ordinary propagating OZ on both nodes.
During preparation IL issued three advisory messages on raw pressures
13/16 (both members of the uniform high pair) and 7/8 (B in the mixed pair).
IL admitted each preparation and halved the stored pressure before the first RA.
The last column records the observed horizon. The analytical criterion above
establishes the subsequent behavior of the ideal map.

| Prepared pressures (A, B) | First resumed OZ receipts | Observed endpoint |
| --- | --- | --- |
| (3/8, 3/8) | Neither member received a transfer | Five episodes completed. The sixth RA gave pooled form 50421/262144, below the OZ floor of 0.2. |
| (13/32, 13/32) | Each received a transfer from its peer | Two resumed episodes retained pressure 39/128 at both members. At time three their forms reached 325/1024. |
| (3/8, 7/16) | Only A received a transfer, from B | Both pressures returned at 147/512 after this episode. Four more episodes had no transfers. The seventh RA gave pooled form 819959/4194304, below the OZ floor. |

The last two pairs had identical initial forms, capacities, phases and mean
pressure. Their first resumed episodes already distinguished the individual
donors. Both refusals preserved the preceding RA, each member's grammar
state and the clock. All three controls and five existing selector regressions
passed. The source freeze, prospective review and JUnit output are retained
locally under `artifacts/reciprocal-oz-omission-20261127/`.
[Engine controls](../tests/operators/test_reciprocal_dissonance_omission.py)
and [bibliographic method](BIBLIOGRAPHIC_METHODS.md#bibliographic-omission-and-occurrence).

<a id="reciprocal-retained-pressure-decision"></a>
## A joint OZ request from the members' stored pressures

At each supplied opportunity immediately after RA, let the pair choose
between one simultaneous OZ and omitting OZ. The two actions share the same
subsequent NUL, UM, IL and unit-duration AL. Keep the unit edge, aligned
phase zero, equal entering capacities 1/2, OZ gain 7/6, transfer cutoff
0.05, unrefreshed stored pressure and strict grammar of the preceding
construction. The objective is to keep both members emitting at every unit
episode. Give omission priority whenever it permits this indefinitely.
The priority is an additional choice: always requesting OZ also meets the
emission objective on the domain below.

### A domain that includes the return from abstention

Work first in ideal arithmetic. At round entry allow both pressures and
both forms in `[t,U]`, with `t=3/10` and `U=7/16`. This enlarges the
previous initial box to include pressure retained after an omission. Each
member reads its own pressure `p_i` after RA and asks for joint OZ if
`p_i<a`, where `a=4t/3=2/5`. Execute OZ once on both targets if either
member requests it. If both can afford the omission, proceed directly to
NUL. Exchanging the member labels exchanges their votes and preserves the
joint decision. A single member's vote for execution still requires the
other member to admit the OZ stage.

Write `mu` for the starting form mean and `p_i'` for the pressure at the
held episode. Each permitted decision has an explicit return:

| Pair decision | Returned pressure at member i | Source of pressure |
| --- | --- | --- |
| Execute OZ | `p_i'=(7*p_i+p_j)/8` | Both local changes reach the present cutoff, including equality at t. |
| Omit OZ | `p_i'=3*p_i/4` | Since both pressures are at least a, the returned pressures still reach t at the next opportunity. |

In both rows `x_i'=(mu+p_i')/2`, so all four coordinates return to
`[t,U]`. The held rates `p_i'/2` are at least 3/20. RA pools the forms
and doubles the capacities. OZ, when requested, sees form at least t and
pressure at most U. The pressure at NUL is at most `4U/3` with OZ and U
without it, giving density at most `4U/(3t)<10`. NUL returns both capacities
to 1/2. Aligned UM and IL then leave positive form `mu/2` at AL entry,
and the final form is at most U, strictly below the AL ceiling. During
execution each target's actual recent IL admits OZ, which adds one U2 unit
until IL discharges it. Omission produces no OZ occurrence, transfer or debt.
The subsequent actual IL supplies recent context in either case. Together
these checks admit repeated decisions under the prepared support and histories.

### When a request is necessary

Suppose an alternative policy omits OZ when some `p_i<a`. Immediately
afterwards `q_i=3*p_i/4` belongs to `[9/40,M]`, with `M=21/64`, and at
least one member is below t. Could further choices still maintain emission?
Above the seed band the complete OZ pressure map
`E_i(q)=(7*q_i+q_j*1[q_j>=t])/8` increases weakly with every pressure
and dominates the omission map `S_i(q)=3*q_i/4` coordinate by coordinate.
The form update also increases with the incoming form mean and new pressure.
Consequently iterating E algebraically bounds from above the pressures and
forms of any *admitted* future sequence of executions and omissions.
The bounding iteration can be calculated without claiming execution of
an inadmissible stage.

The one-donor estimate in the [omission proof](#reciprocal-dissonance-omission)
uses only the upper bound M and the cutoff t. Within two steps the bounding
iteration has both donors below t. Starting there, after eleven steps its
form mean is at most

```
2^(-11)*U + (7/6)*M*((7/8)^11-2^(-11)) < 0.1.
```

Up to these thirteen steps, every still-admitted path has pressures at
least `(9/40)*(3/4)^13>0.005`: on each step either action retains at least
3/4 of each positive pressure. This induction keeps both actual and bounding
rows above the seed band. By the indicated endpoint at least one member
would have form below 0.1, preventing the next joint RA. An earlier refusal
already stops the path. Thus on this box omitting with one pressure below a
precludes indefinite participation even when all later OZ decisions are free.

### How often can the pair omit OZ?

Let `m=(p_A+p_B)/2` and `b=abs(p_A-p_B)/2` at the first decision. Before
the first omission, full OZ rounds preserve m and contract b by 3/4. The
earliest possible omission is at the opportunity following the least
integer `n>=0` for which `m-b*(3/4)^n>=a`. If `m>a`, this n is finite.
If `m=a`, only the exactly uniform pair can omit at a finite opportunity.
If `m<a`, continued emission requires OZ every time. After a viable
omission, both pressures lie in `[t,21/64]`, entirely below a. Further
full OZ rounds are convex averages inside that interval. Any viable
schedule on the original box can therefore omit at most once.

For uniform pressure 13/32 the first opportunity permits omission. For
pressures `(3/8,7/16)` with the same mean, `m-a=1/160` and `b=1/32`.
Here `(3/4)^5>1/5>(3/4)^6`, so six joint executions make omission viable
at the seventh opportunity. If omission occurs, the limiting mean pressure
is `3m/4`. Otherwise it is m. The number of omissions is bounded even
over an arbitrarily long ideal run. This policy changes the timing of a
single omission and the retained pressure scale. The pair's initial scale,
the objective, the other stages and the opportunity clock remain supplied.

At most one omission gives a vanishing long-run fraction of skipped OZ
opportunities. The thresholds and infinite-time distinctions above belong
to the ideal map. The engine operates on represented pressures, local
increments and phase-weighted transfers. A finite trajectory near equality
can depend on rounding, especially when `m=a` and the contrast becomes
small.

### Decision at the supplied opportunity

The opt-in `execute_pressure_requested_dissonance` reads both retained
pressures and compares each with the caller's `request_below`. Use the
represented value 0.4 for this experiment. A member votes for OZ when its
stored pressure is strictly less than the represented cut; equality lets
that member omit. One or two positive votes request one exact OZ stage on
both targets. Two votes to omit leave both members and their histories
untouched. A different supplied cut defines a different policy. The
invariance and necessity proofs above require the derived value on the
declared family.

The default native refresh after RA maps both stored pressures to zero on
these aligned pairs. This separate entry point must be called before that
refresh. A recent RA in each history provides context; the caller must also
establish the prescribed sequence and which pressure law has run since RA.
Individual transfers still pass the engine's comparison on each actual
represented increment.
[Retained-pressure decision](../src/tnfr/operators/dissonance_selection.py),
[two-target OZ proposal](../src/tnfr/operators/_dissonance_stage_kernel.py),
[transfer admission](../src/tnfr/dynamics/propagation.py) and
[native selection boundary](NATIVE_OPERATOR_DYNAMICS.md#native-selector-environment-inputs).

### Decisions observed in the engine

Both pairs entered with form 13/32 at each member and mean pressure 13/32.
They used the same dispatcher, threshold and surrounding word. The recorded
individual requests and committed events were:

| Prepared pressure (A, B) | Opportunities and actual actions | Completed unit episodes |
| --- | --- | --- |
| (13/32, 13/32) | Neither requested at the first opportunity. Both requested at the second and third. | 3 |
| (3/8, 7/16) | A alone requested at each of the first six opportunities. Neither requested at the seventh. Both requested at the eighth. | 8 |

At each abstention the complete graph checkpoint, including both own
histories and the clock, was preserved. Whenever either member requested
OZ, both recorded one OZ and received one transfer. NUL and UM retained
each member's U2 debt until IL discharged it. Reversing target order on
the first asymmetric request preserved each member's received pressure.
Both pairs sustained positive held Emission over their observed intervals
and retained mean pressure 39/128 after the omission.

The eight request controls and seven shared-stage regression cases passed.
They covered a represented-equality abstention, a repeat call after an
executed OZ, a refusal at the second member, malformed pressure, disabled
grammar and an overridden OZ implementation. The run reported IL's advisory
warnings when its input pressure exceeded 0.8. The source freeze, independent
review and JUnit output are retained locally under
`artifacts/reciprocal-oz-decision-20261127/`.
[Executable controls](../tests/operators/test_pressure_requested_dissonance.py).

<a id="reciprocal-default-gain-switching"></a>
## Recurring OZ requests at the default Dissonance gain

Keep the preceding two-member word, its post-RA decision, the strict request
cut `a=2/5`, transfer cutoff 0.05, equal phase zero and unit AL duration.
Change only the deterministic OZ factor from 7/6 to the engine default
`k=(pi+1)/pi`. All other factors retain their selected values, including
IL retention 1/2. With `q=3/4`, write `A=q*(2*k-1)=q*(1+2/pi)`, about
1.227465. These are the ideal coefficients. The implementation uses the
represented gain and checks each actual local increment for transmission.
[Default gain](../src/tnfr/constants/canonical.py) and
[request rule](../src/tnfr/operators/dissonance_selection.py).

### Pressure, form and admission on each return

Let `m=(p_A+p_B)/2`, `b=abs(p_A-p_B)/2` and `mu=(x_A+x_B)/2` at round
entry. RA preserves both pressures while pooling form and doubling both
capacities. If `m-b<a`, at least one member requests one simultaneous OZ
on both. On the positive multiplicative branch, donor j transmits when
`p_j/pi>=0.05`. Each member then returns at
`p_i'=q*(k*p_i+(k-1)*p_j*1[p_j>=0.05*pi])`. When both members abstain,
the shortened word returns `p_i'=q*p_i`. The signed and near-zero branches
follow the [full OZ map](#reciprocal-dissonance-renewal). When both donors
clear the cutoff, the two decisions have the following consequences.

| Decision | Mean pressure | Half-difference | Form and held rate |
| --- | --- | --- | --- |
| Execute OZ | `m'=A*m` | `b'=q*b` | `r_i=p_i'/2`, `x_i'=(mu+p_i')/2` |
| Abstain | `m'=q*m` | `b'=q*b` | Same rate and form rows |

Take initial forms in `[q*a,1/2)`, pressures in `[q*a,1/2]` and
half-difference at most

```
B = (1/2-A*a)/(A+q) = 0.00455839... .
```

Both phases, the unit edge, initial own IL histories and starting capacities
1/2 have the preceding preparation. The following induction verifies the
fully transmitting premise and every successor guard. The smallest outgoing
increment on an execution is at least `q*a/pi>0.05`. The smallest returned
pressure after OZ is at least A times the incoming minimum, since the
positive matrix has row sum A. A request means `m<a+b`, so the largest
returned pressure satisfies `A*m+q*b<A*a+(A+q)*B=1/2`. An abstention
instead produces pressures between `q*a=3/10` and `q/2=3/8`. The
half-difference shrinks by q on both branches. The form row averages two
positive quantities in the admitted band and stays strictly below 1/2.

RA has forms above 0.1 and pressures of magnitude at most 1/2. When
requested, OZ sees pooled form at least 0.3, capacity one and pressure
below its ceiling 0.8. NUL input pressure is `p_i'/q` on both branches,
so its density is at most `(1/2)/(q*0.3)=20/9<10`. NUL restores capacities
to 1/2. UM admits the aligned relation and IL admits positive form and
capacity. Each episode starts at `mu/2`, has held rate at least 3/20 and
stays below its strict form ceiling throughout. An executed OZ adds one
own U2 unit, discharged by IL after NUL and UM. Abstention bypasses that
glyph and leaves zero debt. Each round supplies a recent IL for the next
OZ. These checks give indefinite ideal participation on this domain.

The width restriction matters. Start with the previously admitted forms
`x_A=x_B=13/32` and pressures `(3/8,7/16)`. At the new gain A's request
triggers both transfers. B's returned pressure is
`A*(13/32)+q/32=0.522095...`. Its endpoint form
`(13/32+p_B')/2` is about 0.464173 and admits the first episode, as does A's.
The next joint RA then encounters its 0.5 pressure ceiling at B. The narrow
band above is sufficient. Individual wider preparations can still be
examined with the same return and guards.

### How often does the pair abstain?

For equal pressures p the interval `[q*a,A*a)` maps into itself. An allowed
initial p at or above its upper end enters it after one abstention. Below a
the map multiplies p by A. At or above a it multiplies p by q. Set
`L=log(A/q)` and use the coordinate `y=log(p/(q*a))` on `[0,L)`.
One step adds `log(A)` modulo L. Equality at the cut wraps to zero.
The fraction of omitted opportunities in the long run is therefore

```
rho = log(A)/log(A/q) = 0.416031666... .
```

For unequal pressures in the admitted band the minimum selects the branch
and the mean alone cannot predict the next action. Nevertheless both
possible mean multipliers give the same displacement modulo L. More
directly, if `S_n` is the number of abstentions in any n consecutive
opportunities beginning with mean `m_0`, then

```
log(m_n/m_0) = n*log(A) - S_n*L .
```

Bounded positive pressure gives `abs(S_n-n*rho)<=log(5/3)/L<1.037`.
For equal pressures already in the invariant half-open interval the bound
is strictly below one omission in absolute discrepancy. Thus the same
limiting fraction holds for admitted unequal pairs even when their finite
words differ. After an abstention both pressures are at most 3/8, so the
next opportunity executes. Two consecutive executions raise the minimum
to at least `(3/10)*A^2>2/5`. Consequently successive abstentions are
separated by exactly two or three opportunities.

The ideal sequence is aperiodic. To see this, let `s=A/q=1+2/pi`. If
`rho=u/v` were rational with integers `0<u<v`, the frequency formula
would imply `s^(v-u)=(4/3)^v`. Then s would be algebraic and so would
`pi=2/(s-1)`, contradicting the transcendence of pi. An eventually
periodic sequence of decisions would have rational omission frequency.
On the equal-pressure interval the irrational rotation also visits every
open subinterval arbitrarily late. Different initial pressures give
different starting positions of that rotation. The switched return
maintains an interval of pressures with a decaying member contrast.
The supplied cut fixes the interval scale, and the word still supplies
each decision opportunity and its unit of elapsed time. Infinite-time
aperiodicity is an ideal-coefficient result. Binary64 controls can verify
finite words, pressures and admission margins only.
[Rotation coding and sources](BIBLIOGRAPHIC_METHODS.md#bibliographic-pressure-rotation).

### Finite check with the configured OZ gain

The four [engine controls](../tests/operators/test_default_gain_dissonance.py)
used the existing public request and stage implementations. The proof, input
values and expected votes were frozen before evaluation. The first three
pairs started with identical forms and the same mean pressure, 205/512.
Only the OZ gain differs between the first and third rows.

| Initial pressures and gain | Completed unit AL episodes | Joint OZ executions | Abstentions |
| --- | ---: | ---: | ---: |
| Equal, default OZ | 12 | 7 | 5 |
| Half-difference 1/512, default OZ | 12 | 7 | 5 |
| Equal, neutral OZ (7/6) | 12 | 11 | 1 |
| (3/8, 7/16), default OZ | 1 | 1 | 0 |

The two default-gain pairs made different first decisions despite their
identical mean. The equal pair abstained. In the split pair only A requested
OZ and both members acted. Every predicted vote and per-member endpoint
matched, and both members emitted on all completed rounds. In the wider
pair B reached the predicted pressure of about 0.522095. The next joint
RA refused that pressure and preserved the last completed state and clock.

All four controls and three existing regressions passed. The 26 warnings
reported IL's configured advisory pressure bound of 0.8. The source archive,
independent review, environment and JUnit record are retained locally under
`artifacts/reciprocal-oz-default-gain-20261127/`. This evaluation covers
37 finite decisions at supplied occasions. The limiting rate follows from
the ideal return derived above.

<a id="contraction-loss-recovery-clock"></a>
## Recovering the form removed by Contraction

In the [default-gain pair](#reciprocal-default-gain-switching), replace
the supplied unit duration by the first positive time at which **each**
member recovers its own pre-Contraction (NUL) form. Keep the strict joint
Emission (AL) and the same supplied operator opportunities. Resonance
(RA) has already pooled the possibly unequal entering forms to a common
value `mu`. Any requested Dissonance (OZ) changes pressure. NUL then
halves form exactly on this positive, unclipped chart. Coupling (UM) and
Coherence (IL) preserve that form. At AL entry each member therefore has
form `x=mu/2` and is missing exactly `x`. Its target is the form it
actually had immediately before NUL. The two original pre-RA forms
cannot in general be reconstructed from this pool.

This inverse uses the known effective scale and an actually executed
form-preserving suffix. A glyph history alone cannot certify the
effective action, and the graph-wide densification log is unnecessary.
For example, halving a form and retaining three quarters of another
can give the same present form and different losses. The held positive
rate after IL is `r_i=nu_i*P_i=P_i/2`, where `P_i` is the member's own
returned pressure. In structural time the unique local crossing is

```
T_i = (2*x - x)/r_i = mu/P_i .
```

Strict monotonicity gives a common first crossing **if and only if**
the returned pressures coincide. Mean pressure alone cannot decide
this condition. On the admitted pressure band, both the fully
transmitting and the abstaining branches multiply the signed pressure
difference by 3/4. An initial difference survives every finite ideal
pressure return for which the word is supplied. The exact simultaneous
recovery rule already stops at the first such difference.

With equal pressures in the ideal model, the form after recovery is
always `mu`. It therefore stays in the original admission band; the
pressure recursion and the grammar guards above still apply. The elapsed
time per supplied word satisfies `2*mu <= T <= mu/(3/10)`. Consequently
successive contractions and recoveries retain a form excursion of
`mu/2` over unbounded elapsed time. This induction assumes a renewed
joint RA occasion each round. A member's ability to compute its crossing
does not establish who initiates the word or compares the two crossings.

### Exact clock admission and finite protocol

Use the represented local form and held rate as exact rationals. Require
both the duration and its sum with the represented starting clock to be
exactly representable in binary64. Ordinary AL accepts a supplied
duration; the additional equality checks belong to this recovery
criterion. For the two positive rows both members must participate in
one strict, unprojected episode. An unequal or unrepresentable candidate
stops before AL. [Episode admission](../src/tnfr/operators/emission_episode.py).

The prospective [four controls](../tests/operators/test_contraction_recovery_clock.py)
each start at time zero with a fresh aligned A--B unit edge, capacity
1/2, an actual preliminary IL, seed 83 and the above deterministic
default OZ gain. Each starts with forms `mu-1/256, mu+1/256` so the
pre-NUL target is acquired by RA. Use the existing request after joint
RA, a pressure cut of 2/5, both directed contributions on a request,
then NUL, UM and IL. Keep the canonical held Euler flow, strict grammar
and preconditions throughout. Let `u=24003/65536` and let `P*` denote
the predicted represented post-IL pressure when both enter at 3/8.

| Pooled form | Pressures after preliminary IL | Predicted local durations | Required decision |
| --- | --- | --- | --- |
| u | 127/256, 127/256 | 63/64 for both | Both recover exactly |
| u | 63/128, 1/2 | 127/128, 8001/8192 | Distinct exact crossings at the same initial mean pressure as the first row |
| u | 3/8, 3/8 | 314185447636992/394857867695455 for both | Equal but unrepresentable duration |
| P* | 3/8, 3/8 | 1 for both | Both recover exactly after actual pressure renewal |

For the last two rows source-order binary64 arithmetic gives
`P*=8292015221604555/2^54` (hexadecimal `0x1.d758b3dc180cbp-2`).
The fourth form is deliberately matched to that value. In fact, every
represented pooled form in `[0.3,0.5)` is `j/2^54`. The numerator of
`P*` is odd, so the ratio is dyadic only when that numerator divides
`j`. Its only positive multiple in this binade is itself. Thus for this
particular represented pressure, the fourth row is the unique form in
the band admitting an exact binary64 duration. With ideal coefficients
the renewed pressure would instead be `(9/32)*(1+2/pi)`. A rounded endpoint can mask
a difference between an exact crossing time and its binary approximation.

The single evaluation allows four prefixes and at most two actual AL
episodes. Check the pooled forms, pressure decisions and transfers,
executed suffixes, represented local rates, crossings and exact endpoint
and clock on completion. Stop on a failed prediction and retain the
observed response. The supplied word and comparison of the two readings
are part of the preparation.

**Observed.** All four fresh prefixes gave the predicted local times.
The first and fourth completed one held AL each. Both members recovered
their measured pre-NUL forms exactly, at clocks 63/64 and 1 respectively,
with zero endpoint residual and no pressure refresh. In the split pair
both times were individually representable and different. In the third
pair both members gave the same exact rational time and its binary64
conversion changed it. In these two cases the comparison withheld AL
and the prefix and clock were preserved. Both requested OZ stages
delivered one pressure contribution in each direction. The eight IL
warnings reported its configured advisory pressure of 0.8. Nonzero
clock origins were outside this evaluation.

The four per-case records and independently reviewed source snapshot
are retained locally in `artifacts/contraction-recovery-clock-20261129/`
(archive SHA-256 `19da834b2b8be4bb03d8c0dbc257a1ee338fa97e4cc61c41681e06b29a868534`).
This establishes when a local form deficit determines a joint duration
under the supplied word. Whether the pair can recognize a return of
its pooled form under unequal rates requires a separate occurrence law.

<a id="pooled-contraction-recovery"></a>
## Recovering the pair's mean form under unequal rates

Keep the [prepared word and its Contraction](#contraction-loss-recovery-clock).
Let `mu` be the form pooled by the opening Resonance (RA), and let `P_A,P_B`
be the positive returned pressures after Coherence (IL). Both capacities
are 1/2. During held Emission (AL), member i has form
`x_i(t)=mu/2+t*P_i/2`. With `m'=(P_A+P_B)/2`, the pair's mean form
therefore returns to `mu` for the first time at

```
T = mu/m' = 2/(1/T_A + 1/T_B),     T_i = mu/P_i .
```

When the rates differ, T lies strictly between the two individual times.
At T one member is already above its target and the other is still below.
The offsets from `mu` are opposite, of magnitude `mu*b'/(2*m')`, with
`b'=abs(P_A-P_B)/2`. A subsequent admitted joint RA averages both
forms, giving each member `mu`. If AL instead runs for `T+d`, the
new RA gives both members `mu+d*m'/2`. RA removes the difference
between members but preserves any error in the mean.

**Ideal recurrence on an interior band.** Use the
[default-gain pressure domain](#reciprocal-default-gain-switching),
initial forms in its admitted interval and a pooled `mu` in
`[1/3,9/20]`. Since `b'<=B<0.005` and `m'>=0.3`, the relative
offset is below 1/120. Both individual endpoints lie above
`119/360>0.3` and below `(9/20)*(121/120)<0.5`. The monotone AL
rows stay below the strict ceiling. The pressure map, capacity, phase,
edge and grammar from the earlier prefix still pass the next RA guards.
That RA opens the next word and is counted once. Induction preserves
the pooled reference while the pressure contrast shrinks each round.
Each supplied duration is at least `2*mu>=2/3`, so the ideal repeated
excursions have unbounded elapsed time. This conclusion assumes that
the opportunities and durations continue to be supplied. Exact binary64
clock and endpoint admission must be checked for each realized episode.

### Who can know the time before AL?

The actual [RA decision](../src/tnfr/operators/dissonance_selection.py)
returns each labeled post-RA pressure to its caller on the same call
that decides whether to execute Dissonance (OZ). Retain that reading
from the same uninterrupted prefix. On abstention and the aligned
unit edge, NUL doubles pressure, UM retains three quarters of that
pressure, and IL halves it. Thus the known suffix predicts both
returned pressures from the earlier pair of readings. The target can
be recovered as twice the member's own post-NUL form. The finite
controls below use dyadic values for which every operation is exact.
No later endpoint or new graph-wide pressure measurement enters the
prediction. A retained decision on its own gives no evidence that an
intervening write or a change of factors preserved that prediction.

On this branch, the selected reading at A includes its form, pressure,
capacity, phase, own grammar context and absence of an incoming OZ
contribution. The matched preparations below leave that reading and
A's held form trajectory identical at the same elapsed time. Changing
only B's pressure changes T. Thus no function of this reading alone can
select the correct joint time in both cases. The earlier two-member
decision distinguishes them. Its pressure pair is a passive return
value. The [strict episode](../src/tnfr/operators/emission_episode.py)
requires a duration at entry. Its
[completed flow report](../src/tnfr/operators/emission_observation.py)
is available after that choice. The prepared word currently has no
transition that consumes the two pressure readings to open AL and
dispatch another RA at this crossing.

### Prospective comparison with a transferred duration

The [engine comparison](../tests/operators/test_pooled_contraction_recovery.py)
allows three fresh aligned A--B unit edges, three joint AL episodes and
three subsequent joint RAs. Hold the preceding fixture, seed 83, phase
zero, initial capacity 1/2, strict grammar and held Euler flow. At
clock zero set `mu=23625/65536`, with incoming forms
`mu-1/256, mu+1/256`. After preliminary IL, A has pressure 251/512
in all three cases. Each opening RA pools form and yields the OZ
decision. Both members abstain in all cases. Use the live A form and
the returned pressure pair to predict T before AL. On the third
preparation deliberately supply the first preparation's duration.

| B pressure after preliminary IL | Predicted T | Supplied duration | Predicted forms after AL (A, B) | Form of each after the next RA |
| --- | --- | --- | --- | --- |
| 249/512 | 63/64 | 63/64 | (94689, 94311)/262144 | mu |
| 253/512 | 125/128 | 125/128 | (188625, 189375)/524288 | mu |
| 253/512 | 125/128 | 63/64 | (94689, 95067)/262144 | mu + 189/131072 |

Require exact represented duration, absolute clock, held member rates,
unprojected endpoints and both post-RA forms. The held episode must
record no pressure refresh. Compare A's own reading between preparations
at the AL entry and check its unchanged endpoint in the first and third
cases at the same supplied time. Stop the single evaluation on the
first failed prediction and retain its result.

**Observed.** All three prefixes, held AL episodes and successor RAs
completed. With its own recovery time fixed at 7875/8032, A undershot
the common reference at the faster partner's collective time and
overshot at the slower partner's. Each correctly timed RA restored
`23625/65536` at both members. Transferring the slower partner's time
to the faster one left A at exactly the same EPI as in the first case,
but B had grown further. The next RA wrote `47439/131072` at both
members, preserving the predicted excess of `189/131072`. The equal
local observation therefore failed to distinguish the clocks even
though the shared read predicted both. All exact endpoints and clocks
matched. The six IL warnings concerned its advisory pressure bound of
0.8. The three response records and frozen source are retained locally
in `artifacts/pooled-contraction-recovery-20261129/` (source SHA-256
`9e91cc0bbef069c4807fcaac15dd459071d620fb955b5f9c38ce95a583111197`).

**A distinct local read when OZ transmits.** In the deterministic
positive branch, a receiver retains its own pre-OZ pressure and the
named donor's increment. On the aligned unit edge with ideal gain k,
the received magnitude from B is `(k-1)*p_B`. Together with A's
own `p_A` this determines the ideal renewed mean
`(3/4)*(2*k-1)*(p_A+p_B)/2`. The incoming record is written at A.
[Strict OZ context](../src/tnfr/operators/preconditions/dissonance.py),
[local increment](../src/tnfr/operators/dissonance.py) and
[delivery to the receiver](../src/tnfr/operators/network_stage.py).

Binary64 can erase some of this information. Fix `p_A=3/8` and let
`p_B=p_A+j*2^-54` for `j=2,3`. Apply the source arithmetic to each
scalar: round the local gain products, subtract each donor's original
pressure to obtain its magnitude, then round the sum of local product
and incoming magnitude before the NUL, UM and IL factors. In both cases
A receives `0x1.e8ec8a4aeacc8p-4` and its returned pressure is
`0x1.d758b3dc180cbp-2`. The two exact means of the represented returned
pressures are `16584030443209111/2^55` and `16584030443209113/2^55`.
This is an arithmetic counterexample for the specified local reading,
independent of the three engine runs above. Distinct exact means alone
do not show that two admissible represented events differ. That requires
checking clock and endpoint admission on the compatible partner states.

<a id="dissonance-receipt-recovery"></a>
## What a fresh Dissonance receipt decides about collective recovery

Keep the [prepared pair and pooled reference](#pooled-contraction-recovery).
Both members now request Dissonance (OZ) and send a contribution across
their aligned unit edge. At receiver A the observable consists of its
own pre-OZ context, the fresh incoming record (donor, magnitude and both
weights), its subsequent form, capacity, pressure, phase, own grammar
and starting clock. Both members must stay in the strict interval for
Emission (AL). The exact recovery rule additionally requires a binary64
duration and ending clock, and exactly representable constituent endpoints
at the first return of the mean form. Ordinary AL can run for a supplied
represented time. These are different decisions on the same prepared pair.

### Exactly which partner pressures fit this receipt?

Write `u=2^-54`, the binary64 spacing near 3/8, and `p_A=3/8`.
Let `k` be the configured, represented default OZ gain and
`w=k-1=1433540284805665/4503599627370496`. Under the positive
deterministic gain the donor sends `d=round(k*p_B)-p_B`. The
subtraction is exact because its positive operands lie within a factor
of two. Fix the fresh received magnitude `d=0x1.e8ec8a4aeacc0p-4`.
In the admitted pressure interval `[0.3,0.5]` every binary64 pressure
has the form `p_B=3/8-j*u` with integer j. Since
`(w*p_A-d)/u=3/2`, the absolute product rounding error in units of u
is `abs(3/2-w*j)`, at most one throughout this pressure interval.
This first bound puts j between 1 and 8 and the product below 1/2.
Its rounding error is then at most half a unit, so

```
abs(3/2-w*j) <= 1/2  =>  1/w <= j <= 2/w  =>  j in {4,5,6}.
```

All three candidates give that magnitude on forward substitution.
Use the actual order of operations: add the received magnitude to the
locally rounded gain product, then apply the NUL, UM and IL factors in
order. For `J=8292015221604554`, the resulting pressure at A is
`J*u` in all three cases. The three partner pressures after IL are
`(J-4)*u, (J-5)*u, (J-5)*u`, respectively. These are the complete
possibilities for this receipt within the prepared band. The previous
two examples with positive offsets gave odd numerators of the mean
over `2^55` exceeding `2^53`; for any represented reference in
`[0.3,0.5)` neither could have supplied an exact duration.

### Exact action and the form observed after Resonance

Choose the common pre-Contraction form `mu=(J-2)*u`, deliberately
equal to the first of the two possible returned mean pressures, and
start at clock zero. The local decision problem now has two outcomes.

| Quantity | j = 4 | j = 5 or 6 |
| --- | --- | --- |
| First time the held mean equals mu | 1 | `(2J-4)/(2J-5)` |
| Strict form chart at that crossing | Both constituents inside | Both constituents inside |
| Exact recovery rule | Both exact endpoints, then RA | Unrepresentable time, withhold AL |

The right-hand time is one plus the reciprocal of the odd integer
16584030443209103. It rounds to one. For a **separately supplied**
ordinary time of one the exact increasing rows in the second case end
at `mu+u` and `mu-3u/2`. Their mean is short by `u/4`. Rounding
the second endpoint to even gives `mu-2u`, leaving a deficit of
`u/2` in the mean of the stored endpoints. The next equal-weight
Resonance (RA) rounds that midpoint to the even value `mu` on both
members. Thus reading the shared form only after RA can erase evidence
of an early stop.

For the exact rule A would need information distinguishing `j=4` from
`j in {5,6}`. At a proposed time T the missing comparison is whether
B's returned pressure equals `2*mu/T-P_A`. At T=1 one fresh yes/no
answer from B to that comparison suffices on this entire class and
both endpoint guards have been checked. The existing joint pressure
reading also distinguishes the cases. The OZ receipt supplies neither
that answer nor an instruction to initiate the next action. Under
ideal real arithmetic the positive donation still determines the donor
pressure uniquely.

**Prospective engine comparison.** Use the existing seed-83 pair, forms
`mu-1/256, mu+1/256`, initial capacities 1/2, clock zero, actual
preliminary IL, strict grammar, deterministic default OZ and held Euler
flow. The [three controls](../tests/operators/test_dissonance_receipt_recovery.py)
allow three fresh reciprocal OZ prefixes and at most two strict joint
AL episodes and two subsequent RAs. In all three, establish actual
two-way delivery and identical selected local evidence at A. With the
paired rates as an independent reference, require exact recovery at
T=1 for j=4 with forms `(J-1,J-3)*u` and both RA forms `mu`.
For j=5 the exact rule must preserve the prefix and leave the clock
at zero. On a separate fresh j=5 preparation supply the successful
unit duration and check the two distinct deficits above, the stored
forms `(J-1,J-4)*u`, the ending clock and actual post-RA form. Stop
the single evaluation at the first failed prediction. The j=6 result
is arithmetic only.

**Observed.** All three prefixes produced the predicted two-way transfer
and an identical selected reading at A. The exact j=4 arm completed
AL at time one and the next RA returned both members to `mu`. The exact
j=5 arm withheld AL at clock zero. In the independent ordinary j=5 arm,
the AL record gave the predicted distinct constituent endpoints. Its held
mean missed the target by `2^-56` and the mean of its stored endpoints
missed by `2^-55`. The actual subsequent RA nevertheless stored exactly
`mu` on both members. The six IL warnings reported its advisory pressure
bound of 0.8. The three per-arm records and reviewed source snapshot are
retained locally in `artifacts/dissonance-receipt-recovery-20261129/`
(source SHA-256 `ee601b3d94981b0656ea68fee9ae859117b2db7c96ba6dd4cd2cf043e09e681b`).

This leaves a finite decision problem at the receiver. Over the
admitted pressure interval, two donor inputs yielding the same received
magnitude have pressures differing by at most `2*u/w < 7*u` by the
gain-product error bound above. Hence at most seven represented donor
pressures need consideration for any such receipt. A proposed duration
could preserve the stored pooled reference for all of them even when
their exact first crossing times disagree. Whether a receiver can select
such a duration using its receipt is a separate question. A report of
the two post-RA forms alone does not establish equality of the retained
pressures or later responses.

<a id="local-stored-return"></a>
## Selecting the first stored return from one receiver's evidence

In the [fresh reciprocal Dissonance (OZ) preparation](#dissonance-receipt-recovery),
consider the EPI that a subsequent joint Resonance (RA) actually writes.
Can A select the earliest represented Emission (AL) duration for which
both members will store their common pre-Contraction reference, regardless
of which pressure B had? A knows its pre-OZ pressure, the fresh magnitude
from B, the gain, its own returned pressure, current form and clock. The
known suffix gives the reference `mu=2*x` from its current form `x`.
Both capacities are 1/2, the edge has unit weight, phases are aligned,
and pressure stays fixed during a single Euler interval. Geometry, the
supplied prefix, strict grammar, default guards and the AL/RA opportunity
are premises of this calculation.

### Why the earliest duration can be found

Use the represented default gain k and the pressure band `[0.3,0.5]`.
The gain-product rounding bound implies
`(d-u)/(k-1) <= p_B <= (d+u)/(k-1)` for incoming magnitude d and
`u=2^-54`. Intersect with the pressure band and check each represented
candidate against the exact received magnitude and the post-RA request
cut. This gives at most seven candidates. The same known suffix fixes
the pressure returned to A and gives one returned pressure for B per
candidate. Inconsistent local inputs do not describe this preparation.
If a compatible pressure would refuse the subsequent RA, a return
cannot be certified for the entire class.

For each compatible returned pressure, let `r_i=P_i/2`. At a candidate
represented duration t, write `RN` for binary64 nearest-even rounding.
In the strict positive chart the actual stored forms before and after
RA are

```
E_i(t) = RN(x + RN(t*r_i))
S(t)   = RN(E_A(t)/2 + E_B(t)/2).
```

The halves here are exact on this normal chart. Each map is nondecreasing
in t and in B's pressure. A can therefore check the smallest and largest
compatible returned pressure to decide equality for all of them. When
the RA pressure guard passes, returned pressures lie between 0.3 and
0.5. At duration 1/2 all pools are below the target, and at 2 even the
slowest unprojected pool is above it. The brackets follow from
`0.15 <= x < 0.25` and `0.15 <= r_i <= 0.25` with ample rounding
margin. They apply to the arithmetic search before enforcing the
strict form ceiling on a proposed action.

The [selector](../src/tnfr/research/pooled_receipt_clock.py) bisects the
ordered positive binary64 durations in that interval to find the first
one where the slowest pool reaches or exceeds the target. If the fastest
has already passed it, no common return exists. Otherwise examine the
shared equality interval in increasing order. Both the stored and the
exact held endpoints must remain below 1/2. The sum of starting clock
and duration must be exactly representable. Clock admission can skip
one value and accept its successor. Once a pool overshoots the target
or a row reaches the strict ceiling, monotonicity rules out every later
duration. This selects the first admissible value or establishes
abstention without a supplied successful time or error tolerance.

The stored return has a quantitative relation to the continuous nodal
rows. With both the exact and represented endpoint below 1/2, rounding
each positive gain `t*r_i` and then adding it to x each costs at most
`u/2`. Each stored endpoint differs from its held value by at most u.
Averaging the two endpoint errors preserves that bound, and rounding
the final mean costs at most another `u/2`. A successful stored return
therefore puts the held mean within `3*u/2` of the reference throughout
this chart at the selected instant.

### Prospective engine comparison

Keep the preceding seed-83 strict pair. Both input forms are
`mu-1/256,mu+1/256`, and `p_A=3/8` after preliminary IL.
Take the fresh receipt `d=0x1.e8ec8a4aeacc8p-4`. With
`p_B=3/8+j*u`, the gain rounding error has magnitude
`abs(1/2-(k-1)*j)*u`. The initial one-u bound places the product below
1/2, where its half-u bound gives `0 <= j <= 1/(k-1)`.
Forward rounding includes the tie at j=0. The full class is j=0,1,2,3.
Set `I=8292015221604555`. A's returned pressure is `I*u` throughout,
and B's is `(I+h)*u` with h=0,0,1,3 respectively. Seven fresh engine
prefixes cover the three distinct returned pressures and the following
two target forms at clock zero.

| Reference | Compatible B rate classes | Prediction from A's own reading |
| --- | --- | --- |
| 3/8 | All three | Sole common duration `T=0x1.a11eb166b1c89p-1` |
| 15/32 | All three | No common duration. The slowest class needs H, the fastest needs L, and the middle class admits both |

Here `L=0x1.04b32ee02f1d5p+0` and H is its immediate successor.
For 3/8 the predecessor of T misses the target by u on the slowest
class and reaches it on the fastest. The successor of T overshoots on
the fastest class. At T the expected individual AL endpoint offsets
from 3/8 in units of u are (0,0), (0,0), (0,1) for h=0,1,3, and the
subsequent RA gives 3/8 on both members in every case. The discrepancy
of the continuous held mean from the target, computed as
`x + T*(P_A+P_B)/4 - mu`, has magnitude below 0.32u in all three
classes. This bound describes the selected time and is not a tolerance
used to choose it.

The [controls](../tests/operators/test_local_pooled_return.py) use the
selected T on j=0,2,3, then its predecessor on separate j=0 and j=3
preparations. For 15/32, require an unchanged graph and a refusal from
the local calculation on j=0 and j=3. On those prefixes, the caller
then supplies H and L respectively to demonstrate that each extreme
can individually recover. The refusal covers the shared decision.
All seven episodes and subsequent RAs must preserve their predicted
clocks, admit both rows and give the predicted stored forms. Retain the
first failed prediction and stop. No repeat of a previous trajectory is
needed. Additional arithmetic checks concern input validity and absolute
clock admission without invoking operators.

**Observed.** The three distinct returned pressure classes all gave
exactly 3/8 at both members after the locally selected AL duration
`7338050785582217/2^53` and the next RA. At the preceding duration,
the slowest class stored `3/8-u`, while the fastest still stored 3/8.
Before rounding to the final pooled form, the exact held mean differed
from the reference by approximately `-0.29245u, -0.08877u, +0.31857u`
at the selected time. For 15/32 the local selector abstained on both
extreme preparations. Granting each its own predicted duration then
restored 15/32 in both, confirming a loss of local timing information
even though the individual recoveries were feasible.

All seven episodes used a single held interval without pressure refresh.
The fourteen IL advisories concerned the configured pressure bound of
0.8. In the scalar controls, starting at clock one removed the sole
valid duration for 3/8. For 7/16 the same clock instead admitted the
next duration on a shared interval. An incompatible own pressure was
rejected. The seven per-case observations and reviewed source are
retained locally in `artifacts/local-stored-return-20261129/` (source
SHA-256 `af39ec98651617d0c2772d25aafeba3e2190fc1d470c2039101667c2d24addad`).
Only A selected a time in this study. The caller still opened the
episode and the next RA. Agreement between two local selectors requires
considering what each member can infer from its own receipt.

<a id="bilateral-stored-return"></a>
## Agreement between two receivers and the occasion for a joint return

Keep the [local stored-return model](#local-stored-return) and apply the
same calculation separately at A and B, after the same Coherence (IL).
Write `C(i)` for all durations receiver i can certify using its own
OZ context, incoming contribution, returned pressure, form and clock.
Retain the full set: a nonzero starting clock can make some members of
an otherwise contiguous interval unusable. Comparing `min C(A)` with
`min C(B)` tests independent earliest choices. An observer who has
both sets can check their intersection, but neither member has been
given that comparison.

### A rule both members can evaluate from a reciprocal delivery

Study a deterministic, genuinely delivered exchange on the aligned unit
edge where each member's represented outgoing OZ magnitude equals its
incoming magnitude d. Both share the target, clock, capacities, suffix
and pressure band of the preceding model. Each knows its own outgoing
magnitude from its pre-OZ pressure and the gain. Let S be the complete
set of pressures that could have emitted d. Require all of S below
the request cut. Every pairing in S × S then requests OZ, sends d in
each direction, and has the same prepared history of operator types.
Each receiver can reconstruct S and the returned pressure for each of
its elements without reading the peer's state. The guarantee of reciprocal
delivery on this particular support is essential; a receipt alone says
nothing about delivery of the reverse message on a general network.

The [symmetric selector](../src/tnfr/research/pooled_receipt_clock.py)
returns the earliest member of `U = intersection of C(i) over i in S`,
or abstains if U is empty. Each receiver computes U independently.
This is also the necessary set for a deterministic rule that promises
the same safe decision at both members on **every** pairing in S × S.
Hold one member's pressure fixed and vary the other's throughout S.
The first member's selected input is unchanged, so all the other
member's outputs must agree with that one output. Repeating with the
roles reversed forces one decision across the family. A positive
decision must therefore belong to U. Pair-specific decisions after a
new exchange are outside this argument.

There is a useful consequence for the recovered form. The family
contains the diagonal pairs (i,i). On such a pair, the final Resonance
(RA) averages two identical stored AL endpoints and leaves them unchanged.
A time safe for the whole family must already return each possible
constituent's *stored* form to the target before RA. Conversely, that
condition suffices for the stored form on all cross-pairings when the
clock and strict guards pass. Small continuous rounding residuals
remain governed by the preceding bound.

### Two targets and a one-use rule at the completion of Coherence

Set `u=2^-54` and write i for post-preliminary-IL pressure
`3/8+i*u`. As in the preceding proof, `d=0x1.e8ec8a4aeacc8p-4`
has precisely four input offsets S={0,1,2,3}. The possible returned
pressures are `(8292015221604555+h)*u`, with h=0,0,1,3 in that order.
At clock zero, `L=0x1.c3e1402f40993p-1`, H is the immediate
successor of L, and `G=0x1.5b9993d594272p-1`. The subscripts on G
below indicate steps on the binary64 **duration** grid.

| Reference | C(0), C(1) | C(2) | C(3) | U |
| --- | --- | --- | --- | --- |
| 13/32 | {H} | {L,H} | {L} | empty |
| 5/16 | {G,G₊₁} | {G₋₁,G,G₊₁} | {G₋₂,G₋₁,G} | {G} |

These are complete sets under the monotone endpoint and exact-clock
checks. In the first row, pair (2,3) chooses L independently. On
(0,2) the first choices differ, although H works for both. On (0,3)
both can certify a time and their sets are disjoint. In particular,
member 2 cannot tell whether its partner is 0 or 3: the respective
two-party intersections require different singleton answers, H and L.
In the second row, even the unequal pair (0,3), whose private first
choices differ, can independently select G using the shared magnitude.

**Occurrence.** The ordinary [RA/OZ handoff](../src/tnfr/operators/dissonance_selection.py)
opens the pressure decision at a genuine RA completion. OZ writes a
named contribution to its recipient; the payload contains magnitude and
weights. The ordinary [IL stage](../src/tnfr/operators/network_stage.py)
commits and returns, and the [held AL episode](../src/tnfr/operators/emission_episode.py)
requires a duration at entry. Those operations do not dispatch a pooled
return at the final IL. Ordinary [Reception](../src/tnfr/operators/reception_selection.py)
reads eligible forms on a supplied occasion; at this cut both forms are
already equal. A different native [waiting Emission](../src/tnfr/operators/waiting_emission.py)
uses its own visit order and gain.

The [bounded experiment](../tests/operators/test_bilateral_pooled_return.py)
adds one explicit reaction to the supplied word. Immediately after
its real final IL commits, evaluate both symmetric decisions from
separate local readings. With the reaction enabled, two independently
selected copies of the same time authorize one strict joint AL and,
on its completion, one joint RA. Two abstentions stop at IL. Agreement
is an invariant of this rule on its admitted family. The in-memory
dispatcher makes the one joint call; it does not negotiate between
the private sets. This is a supplied occurrence law on a prepared
exchange, distinct from the selectors' mathematical agreement.

**Prospective controls.** Use nine fresh seed-83 pairs with forms
`mu-1/512,mu+1/512`, strict grammar, unit capacities after the
opening RA, two actual OZ transfers, NUL, aligned UM and final IL.
Swap the complete initial assignments between fixed labels. For
13/32 use (2,3), (0,2), (0,3) and their swaps. The symmetric rule
must abstain on all six. As separate controls the caller supplies
the private intersection on the first two pairs and their swaps,
checking the actual strict AL and RA endpoints. Both disjoint pairs
must remain at IL. For 5/16 compare (0,3) and (3,0) with the reaction
enabled against a separate matched (0,3) with it disabled. All three
must compute G, and only the enabled two advance their clocks and
restore 5/16. The single evaluation allows at most six AL episodes
and six successor RAs. Check both histories, clock, labels, positive
held rates, stored endpoints and the absence of pressure refresh.
Stop at the first failed prediction. Scalar contract checks run
without extra operator trajectories.

**Observed.** The nine preparations gave their predicted decisions.
At 13/32 the common-receipt rule abstained in every case. The external
comparison found L on (2,3), H on (0,2), and no intersection on (0,3);
swapping the complete initial assignments reversed the individual
readings and preserved each verdict. Four externally granted controls
completed AL and RA at L or H. The two disjoint cases remained at
clock zero with form 13/64 on both members.

At 5/16 the private first choices of 0 and 3 differed. Both independently
selected G, about 0.6789060781685079, from the reciprocal information.
The enabled IL reaction initiated one joint AL and one RA, in both label
orders. Each member already held exactly 5/16 at the end of AL, as the
diagonal argument predicted. The matched disabled arm produced the
same two timing decisions but remained at clock zero with form 5/32.
All six actual episodes had positive held rates and no pressure
refresh. The eighteen IL warnings concerned its advisory pressure
bound of 0.8. The three scalar controls passed, including a nonzero
starting clock that excludes the middle of three adjacent durations.
The nine per-arm records and reviewed source snapshot are retained
locally in `artifacts/bilateral-stored-return-20261129/` (SHA-256
`90f3b6f15016b088b7fa3f7a05e529660160bb31e07262031dfe68ef269d2041`).

This establishes one coordinated return under a specified occurrence
law on a prepared edge. All arms used the same exchanged magnitude;
the experiment did not isolate the necessity of that message against
every alternative law. It also supplied the initial prefix and tested
only one use of the reaction. After the successful return, the two
pressures exceed the 0.4 request cut, so the next pressure decision
would produce no fresh OZ receipt. A second round would require both
a new occasion and a justified account of which earlier information
remains valid.

<a id="second-stored-return"></a>
## A second return from the first Resonance and the earlier local information

Use the positive 5/16 preparation of the [bilateral comparison](#bilateral-stored-return).
The first Emission (AL) ends at clock `G=0x1.5b9993d594272p-1`.
Its terminal Resonance (RA) consumes that endpoint, pools the identical
forms and preserves each member's pressure. Its actual completion can
open the pressure vote through the [RA decision](#reciprocal-resonance-decision-handoff).
Every first returned pressure exceeds 0.4, so both members decline
Dissonance (OZ). No new contribution identifies the peer's pressure.

### Which information survives a silent vote?

At the first Coherence (IL), each member can retain its own returned
pressure, the class of possible peer pressures derived from the reciprocal
exchange, the common form at AL entry and the clock predicted for the
return. The first AL holds pressure and the subsequent RA preserves it.
Under the specified abstention, Contraction (NUL), Coupling (UM) and IL
change each possible pressure `P` to `((P * 2) * 0.75) * 0.5`, rounding
at each operation. NUL again halves the pooled form to 5/32. IL leaves
both capacities at 1/2. A local calculation can check its updated
pressure, entry form and advanced clock against its own retained data.
Its caller must establish the actual branch and uninterrupted operator
sequence. These scalar checks alone cannot establish the occasion.

In units of `2^-54`, the first pressure class is
`8292015221604555 + (0,0,1,3)`. The second class is
`6219011416203416 + (0,0,1,2)`. Every pairing of the original four
inputs remains compatible with the first common decision G and the
silent vote. Thus the diagonal pairs again require each possible
individual AL endpoint to equal 5/16 at a universally safe duration.
This also suffices since the subsequent RA averages equal endpoints.

Let `J=0x1.cf776fc770342p-1`. In the nearest-even binary64 engine the
stored endpoint is `5/32 + t * (P/2)` with separate rounding of the
product and sum. Both J and its immediate successor give 5/16 for all
three updated pressures. At J's predecessor the slowest member is one
form ulp below target. At the second successor the fastest member is
one ulp above. Monotonicity excludes every other duration. At the
advanced origin G, only J has an exactly representable absolute end,
`G+J=0x1.958881ce822dap+0`. This calculation certifies restoration
of the stored forms at the engine clock.

The original OZ receipt is one sufficient source of information.
There is a smaller alternative on this preparation. Knowing G, the
first entry 5/32 and the first rule's guarantee of an individual
stored endpoint of 5/16 lets a member invert that first AL row. Write
the first pressure as `(8292015221604555+h) * 2^-54` near the crossing.
The two adjacent excluded offsets, -2 and 4, respectively give one ulp
below and above target. All five offsets -1 through 3 hit it.
Monotonicity brackets the complete inverse in the admitted pressure
band. Silent transport maps these five to the same three distinct
second pressures. This alternative depends on the guarantee before
RA, since observing a mean alone would also allow opposite errors.

### Prospective comparison of two consecutive episodes

Use three fresh seed-83 unit edges, the first study's complete member
assignments (0,3), (3,0), (0,3), and its strict grammar, factors,
phase zero, no pressure refresh and held Euler AL. All three start the
first episode from the actual final IL with each member's independent
decision G. Use its terminal joint RA exactly once, through the existing
RA-to-OZ decision. Record the two votes and verify the original receipt
is the last one. In the first two arms an explicit one-use continuation
consumes that fresh silent completion in the same call. It starts
NUL, UM and IL, updates each member's retained class, and issues one
strict joint AL if both independently select J. Its terminal RA must
restore 5/16 to both members at G+J. The third arm disables just that
continuation. It must stop after the first RA at G with both forms at
5/16, the same votes and one AL. The preparatory RA is distinct from
the one closing each AL. No duration or second restart is supplied
between the episodes.

The [bounded comparison](../tests/operators/test_bilateral_second_return.py)
allows one fail-fast run of those three preparations, at most five joint
AL episodes and five terminal RAs. Check both histories, the first and
second starting clocks, the held rates, exact stored endpoints and
absence of pressure refresh. Scalar guards use no additional trajectories.
End after the second return or the first failed prediction.

**Observed.** Both enabled preparations completed the two episodes.
The first ended at G. Its joint RA admitted a pressure decision, both
members declined OZ, and only the original contribution remained at
each member. After NUL, UM and IL, both members independently selected
J (about 0.9052081042246771) from their local memories and live readings.
The strict second AL held their distinct rates throughout. Each stored
5/16 before its closing RA, which preserved that value at absolute
clock 1.584114182393185. The label swap exchanged the rates and
preserved both decisions. In the disabled arm the first RA produced
the same two abstentions and both forms were 5/16, but there was one
AL and the clock stopped at G. The per-member operator counts were 13
in each enabled arm and eight in the disabled arm.

All three arms and both scalar controls passed. Substituting the first
pressure or clock for the current reading was rejected. Six Coherence
advisories concerned the first prefix's pressure exceeding 0.8.
The source snapshot and per-arm JUnit records are retained locally in
`artifacts/second-stored-return-20261129/` (source ZIP SHA-256
`70d7fcf38132b03c39692dfbaa53a020d48f590ba6a982d5b4dffe18e8130a8f`).

This establishes two linked returns on the prepared edge with an
explicit one-use continuation at the first terminal RA. The one-time
choice to react was supplied in the experiment. The duration came
from each member's calculation. There was no call to restart the pair
between episodes. The result concerns stored forms and does not imply
an exact continuous crossing. On these parameters the second returned
pressures all lie below 0.4. An ensuing vote would therefore request
OZ from both members. That new vote and any third episode remain
unevaluated.

<a id="recurrent-stored-return"></a>
## A common recovery rule through renewed exchange and the first refusal

The [two-episode comparison](#second-stored-return) attached a one-use
continuation to a silent pressure vote. Keep its seed-83 prepared pair,
reference 5/16 and strict held-flow model. Supply one experimental
rule that can consume each newly completed joint Resonance (RA).
Each member votes on Dissonance (OZ) at the represented cut 0.4.
After the optional OZ, the rule issues Contraction (NUL), Coupling
(UM) and Coherence (IL). Each member then uses its own observations
to choose the earliest duration safe for its shared pressure class.
Two equal positive choices start one joint Emission (AL). Its end
supplies the next RA. Two abstentions stop at IL. The rule has no
round number, list of durations or access to the peer's private rate.

### Pressure information at each decision

RA preserves pressure. On this aligned unit edge let `k=(pi+1)/pi`
denote the engine's represented gain, and `d(p)=fl(k*p)-p` the actual
outgoing magnitude. The first equal reciprocal delivery initializes
the finite class described [above](#bilateral-stored-return). At a
later delivery both members compare the newly delivered magnitude
with their own outgoing magnitude and retain the prior pressures
that produce it. The present exchange branch requires every retained
candidate to vote for OZ. On a silent decision retain the pressures at
or above the cut. All transmitting cases below exceed the propagation
floor. Absence of a message alone could have other causes on a
different support or branch.

Write `F(p)=((p*2)*0.75)*0.5` in the engine's arithmetic order.
For a silent vote each retained candidate becomes `F(p)`. For a
delivery of magnitude d it becomes `F(fsum(fl(k*p),d))`, where
`fsum` sums the two represented operands. A receiver checks its
own pre-vote pressure, the predicted post-IL pressure, common entry
form and advanced clock. Its updated class and scheduled end are the
memory carried into any subsequent return. The caller supplies a
fresh RA completion and obtains only the contributions appended by
that decision. [Local calculation](../src/tnfr/research/pooled_receipt_clock.py)

All combinations of the retained input pressures remain possible
under this shared history of magnitudes, choices and votes. A time
safe for all pairings must take every diagonal pairing back to 5/16.
Conversely, if every individual stored endpoint is 5/16, RA preserves
the target for every combination. Since the held AL endpoint increases
monotonically with pressure and duration, checking the extreme rows
brackets the complete common plateau. The absolute clock must also
represent the exact sum of the origin and duration.

| Decision | Evidence at RA | Distinct pressures at AL entry in units of `2^-54` | Earliest universally admitted duration (binary64) |
| --- | --- | --- | --- |
| 1 | Reciprocal OZ | 8292015221604555 + {0,1,3} | `0x1.5b9993d594272p-1` |
| 2 | Silent | 6219011416203416 + {0,1,2} | `0x1.cf776fc770342p-1` |
| 3 | Reciprocal OZ | 7633617786253670 + {0,1} | `0x1.79948f1f3b704p-1` |
| 4 | Silent | 5725213339690252 + {0,1} | `0x1.f770bed44f404p-1` |
| 5 | Reciprocal OZ | 7027498014569776 + {0,2} | None at the advanced clock |

At decision 3 the new magnitude `0x1.c21a4da08ed34p-4` has the three
preimages already allowed by memory. The three adjacent common form
durations end in hexadecimal 702, 703 and 704 at exponent -1. Only
704 advances the clock exactly, to `0x1.292964af0ff2ep+1`. At
decision 4 the three form durations end in 403, 404 and 405. Only
404 gives an exact end, `0x1.a705946423c2fp+1`. At decision 5
the fresh magnitude `0x1.9e5d2d0c39914p-4` alone admits three previous
pressures. Memory excludes the highest. It would have mapped to the
same updated fast pressure as its neighbor.

### Why the fifth decision separates private information from the actual pair

For brevity write `t(h)=0x1.9a2581768d3hhp-1`, replacing the last
two hexadecimal digits by h. The table gives deviations of the stored
AL endpoint from 5/16 in units of one form ulp (`2^-54`).

| Duration | Slow member | Fast member | Stored RA of one slow and one fast | Exact absolute end |
| --- | ---: | ---: | ---: | --- |
| t(a7) | -2 | -1 | -2 | No |
| t(a8), t(a9) | -1 | 0 | 0 | No |
| t(aa), t(ab) | 0 | 0 | 0 | No |
| t(ac) | 0 | +1 | 0 | Yes |
| t(ad) | 0 | +2 | +1 | No |

By monotonicity the only common diagonal times are t(aa) and t(ab).
Both fail exact absolute-time addition. Here the end clock is above
4, so its grid is eight times coarser than the duration grid. For the
actual mixed pair the complete pooled plateau is t(a8) through t(ac).
At t(ac) the average is exactly halfway between 5/16 and the next form
before rounding. Nearest-even pooling restores stored 5/16. A fast
member receiving the same messages from a fast peer would instead
finish one ulp high. This supplies a scalar counterexample to granting
t(ac) from the present information. In exact real arithmetic the mixed
pair's ideal pooled crossing occurs at
`5629499534213120/7027498014569777`, a non-dyadic duration.

### Prospective engine comparison

The [experiment](../tests/operators/test_recurrent_pooled_return.py)
uses three fresh copies with the preceding seed, rates, prepared
forms, zero phases and capacities 1/2 before the opening RA. Compare
the active rule on complete assignments (0,3) and (3,0) with a
matched (0,3) control. In the latter, disable continuation after the
first fresh exchange with initialized memory. That RA, vote and OZ
must commit as in the active arm. The control must keep both forms at
5/16 at the second return clock and finish before the subsequent NUL.
Enabled arms must follow the five decisions above, complete four ALs
and stop after the fifth IL with both forms 5/32 at the fourth clock.
In each enabled arm count five RAs including the initial one, three
OZ exchanges and four ALs. Count three RAs, two OZ exchanges and two
ALs in the control. Check ordered member assignments, newly
appended receipts, strict histories, form, held flow and clock.

Declare one fail-fast evaluation, three graph preparations, at most
ten joint ALs and thirteen joint RAs in total. A positive fifth AL
proposal contradicts the prediction and ends the evaluation before
dispatch. Scalar controls may check the fifth clock and mixed-pair
counterfactual without executing a fifth trajectory. Retain the first
failure or the complete response. No restart, external duration or
trial of another parameter enters this comparison.

**Observed.** Each enabled arm completed four held ALs under the same
rule. Both members stored 5/16 on each return. The two renewed exchanges
delivered the predicted magnitudes, and the intervening silent votes
appended no receipts. Swapping the complete initial assignments exchanged
the ordered pressures and rates while preserving all four choices. Each
absolute clock up to the fourth return admitted exactly one universally
safe duration, leaving no earlier tie-breaking choice. At the fifth IL
each member reported `unrepresentable_clock` and an empty duration set.
After the last NUL the stored forms were 5/32. The clock remained at
3.304857777496657, with 28 operator applications per member.

The disabled control completed two ALs and the next joint RA/OZ. It
matched the first enabled arm's previous decisions, pressures, clock
and both new contributions at that boundary. It stopped before NUL at
clock 1.584114182393185, with forms 5/16 and 14 operators per member.
Ten IL advisories concerned pressures above the configured soft bound
0.8. All three graph comparisons and both scalar controls passed in the
single evaluation. The per-arm observations and reviewed source are in
`artifacts/recurrent-pooled-return-20261129/` (source ZIP SHA-256
`65a52394e6013dd3d8614c9c4fd686dd00c72db34f0ec4d587a631a31eb6c05f`).

The implemented experimental rule therefore supports repeated joint
action from a prepared start for a measured finite interval. Its
occurrence law, reciprocal delivery model and strict storage and clock
contracts are explicit premises. The mixed-pair fifth alternative was
checked arithmetically. At t(ac), either two slow members or one slow
and one fast would recover the stored pooled target. Two fast members
would miss it, and their entire individual plateau lies between adjacent
admissible absolute clock ticks. For this candidate the missing shared
fact is whether **at least one member has the slower held rate**.

<a id="fifth-coherence-readout"></a>
## A fifth pooled return using the observation produced by Coherence

The [recurrent rule](#recurrent-stored-return) stopped on a prepared
unit edge after four held Emissions (AL). In the fifth decision both
members received the same Dissonance (OZ) magnitude. After Contraction
(NUL), Coupling (UM) and Coherence (IL), the possible stored pressures
are `s=0x1.8f778e2d17530p-2` and `f=0x1.8f778e2d17532p-2`.
They differ by `2^-53`. With equal capacities 1/2 these give the slow
and fast held rates. At this cut both members have stored EPI 5/32
and the clock is `0x1.a705946423c2fp+1`.

Keep the initial forms fixed at `5/16 - 1/512` and `5/16 + 1/512`
as the other member's initial pressure changes. The fast receiver
then has the same own form, rate, clock, OZ contributions, operator word
and timing decisions in the mixed and fast/fast cases. Under the
original selector the peer could have either pressure. Assigning both
nodes the higher initial form in the fast/fast case would change the
initial pooled target and invalidate the comparison.

### An observation already recorded at the relevant stage

Each actual IL stage appends a node-tagged row to
`IL_coherence_tracking` after both pressure updates. The radius-one
field `C_dispersion_local_after` measures variation in the pressures
of the target and its immediate neighbors. On this edge both members'
neighborhoods consist of the same two nodes. The value is the auxiliary
dispersion readout, distinct from the constitutive coherence reported
as `C_structural_local_after`. The stage records both. The recurrent
timing policy consumes neither field. The new experimental handoff
delivers only the just-completed stage's own tagged dispersion value to
each selector when the original calculation refuses the clock. No
additional operator or elapsed time is required for this observation.
[Stage record](../src/tnfr/operators/_coherence_stage_kernel.py),
[stage commit](../src/tnfr/operators/network_stage.py) and
[dispersion arithmetic](../src/tnfr/metrics/common.py).

The kernel normalizes each pressure by the larger magnitude, computes
the population standard deviation of the normalized values, and
subtracts it from one. The two identical pressures give one on either
diagonal. In the mixed case the normalized slow pressure is
`0x1.ffffffffffffdp-1`, the fast pressure is one, and the stored
score is `0x1.ffffffffffffep-1 = 1 - 2^-52` in either order.
Since IL halves both these pressures exactly, the dispersion *change*
across the fifth IL is zero on all three pairings. The absolute
post-stage level supplies the distinction. Other earlier IL records
can also distinguish some preparations, but a stored reading needs
its own time and transport model.

On the two-pressure support, a member can enumerate candidate peers
using its own pressure and this one value. A mixed score identifies
the opposite pressure. A score of one identifies a peer with the same
pressure as the receiver. There is a wider two-node result for the
stored score. For distinct binary64 pressures `0.3 <= p < q <= 0.5`,
their separation is at least `2^-54`. With `u=2^-53`, the normalized
value `fl(p/q)` is at most `1-u`. It, one and their represented mean
are on the same u-grid in [0.5,1]. Subtracting the mean is exact on
this band. At least one deviation has magnitude at least u, so the
computed population variance is at least `u²/2` and the computed
standard deviation exceeds `u/2`. Subtracting it from one therefore
gives a stored score strictly below one. Thus the stage distinguishes
equal pressures from unequal ones throughout this two-member band.
Identifying the peer from this equality test still requires a
two-value candidate class. In the present mixed case a hypothetical
absolute measurement error of `2^-53` could make the score intervals
meet. The selector uses the exact recorded scalar.
[Local timing selector](../src/tnfr/research/pooled_receipt_clock.py)

| Actual pair | Fifth IL dispersion at each member | Clock-valid fifth AL duration | Stored AL endpoints in member order | Stored form after closing RA |
| --- | --- | --- | --- | --- |
| Slow, fast | `1 - 2^-52` | `t(ac)` | target, target + 1 ulp | target |
| Fast, slow | `1 - 2^-52` | `t(ac)` | target + 1 ulp, target | target |
| Slow, slow | 1 | `t(ac)` | target, target | target |
| Fast, fast | 1 | None | No fifth AL | No closing RA |

Here the target is 5/16 and
`t(ac)=0x1.9a2581768d3acp-1` (about 0.801067395898476). Using the
[fifth-decision brackets](#recurrent-stored-return), the slow diagonal
hits the target for t(aa) through t(ad), the fast diagonal for t(a8)
through t(ab), and the mixed pool for t(a8) through t(ac). Only t(ac)
advances the absolute clock exactly within the union of those plateaus.
For the mixed pair Resonance (RA) rounds the average at a midpoint to
the even target. This predicts recovery of the stored pooled EPI
although one member finishes AL above it.

### Prospective test of delivering the local observation

Use five fresh seed-83 preparations with the preceding factors,
unit edge, strict grammar, aligned phases and Euler flow with held
pressures. Run the original recurrent rule to its first clock refusal.
At the actual IL that feeds this decision bind each new record to the
target, stage scope and radius one. When delivery is enabled, let each
member independently refine its compatible peer pressures and compute
all times admitted by the existing clock and form rules. When both
choose a duration, execute one strict held AL and one closing RA.
The experiment ends there. No duration, peer reading, label-based rate
or external restart is supplied to this decision.

With delivery use initial pressure offsets (0,3), (3,0), (3,3), (0,0).
Transpose the initial forms as well for the role swap (3,0). Hold the
forms at their original labels for the other three cases. Add a separate
matched (0,3) with delivery disabled. The first four decisions must be
unchanged. Enabled mixed pairs and the slow diagonal must give the
endpoints above and advance to `0x1.06c77a60e388dp+2`. The fast
diagonal and masked mixed pair must stop at the fifth IL at 5/32 and
the fourth clock. Check unchanged local rates, support, stage histories
and the two separate mixed endpoints before RA. Record other coherence
fields only as ancillary observations. The [comparison](../tests/operators/test_fifth_coherence_readout.py)
permits one fail-fast evaluation of these five prefixes, at most 23
joint ALs and 28 joint RAs in total. One graph-free control checks
rejection of the scalar halfway between the two predicted scores.
No sixth decision or replay.

**Observed.** The two mixed assignments and the slow/slow pair selected
`t(ac)` separately at both nodes and completed the fifth AL and RA.
The clock reached 4.105925173395133. In the mixed pair, AL left the
fast member one form ulp above 5/16 and the slow member exactly at
5/16. RA then wrote 5/16 to both in each label order. The slow
diagonal reached the target individually. On the fast diagonal the
delivered score was one, the peer was identified as fast, and both
timing calculations refused. On the masked mixed pair IL still
produced the same mixed score, but both original decisions stood.
The latter two arms stopped after four ALs at 5/32 and clock
3.304857777496657.

The focal fast member's own pressures, rates, exchanged magnitudes,
shared candidate sets and clocks matched in the mixed and fast/fast
histories through the original refusal. The supplied delivery used
the target's freshly appended row without a new pressure read or a
change to the state being predicted. Thus IL produced sufficient
information before AL. Passing that observation into the timing
decision is an explicit experimental law on this edge.

The other recorded channels help localize the finding. The fifth
dispersion delta was zero in all five arms and constitutive local
coherence **after** IL was `0x1.4a8890f1a977cp-1` throughout.
Constitutive local coherence **before** IL was
`0x1.0809b36e04167p-1` for fast/fast and
`0x1.0809b36e04168p-1` otherwise. This last observation also
separated the fast diagonal in these preparations. Its action as
a timing input was not evaluated. The present observation and
midpoint recovery depend on the declared arithmetic and precision.

All five comparisons and the scalar midpoint rejection passed in the
single evaluation (23 ALs, 28 RAs). The 20 IL advisories concerned
the same soft pressure bound as in the prior prefixes. The per-arm
records and reviewed pre-evaluation source are retained locally in
`artifacts/fifth-coherence-readout-20261129/` (source ZIP SHA-256
`386fd89a9b349701cd82f379c5267b5cec16ff015f9958270837101eac8a5603`).

<a id="three-pressure-agreement"></a>
## What a three-pressure pair can decide from Coherence

Use the [second Emission entry](#second-stored-return) of the prepared
pair to test the scope of the [Coherence readout](#fifth-coherence-readout).
At this earlier decision the receipt and the silent operator suffix leave
three distinct possible pressures. Call them L, M and H in increasing
order. In units of `2^-54` they are `6219011416203416 + (0,1,2)`.
The initial pressure offsets 0 and 1 lead to L, 2 to M, and 3 to H.
Both members have capacity 1/2, entry form 5/32, target 5/16 and
clock `G=0x1.5b9993d594272p-1`. Their shared information allows all
nine ordered pairings. Each knows its own held pressure. Roles and
initial forms carry no information about the partner's pressure.

The decision is the **earliest** duration both members can select
independently with a guarantee that the next Resonance (RA) restores
5/16. Admission uses the exact sum on the absolute clock and the
stored binary64 AL endpoints and RA blend. Let `u=2^-53` and
`J=0x1.cf776fc770342p-1`. In the following table a duration offset h
denotes `J+h*u`. The score is the stored, target-tagged
`C_dispersion_local_after` of the fresh radius-one IL stage.

| Pair | Score | Full plateau for the stored pooled target (inclusive h) | Exact-clock offsets if the pair is known | Offsets both members can certify with the exact score |
| --- | --- | --- | --- | --- |
| LL | 1 | 0 through 4 | 0, 2, 4 | 0, 2, 4 |
| LM | 1−u | −1 through 4 | 0, 2, 4 | 0, 2 |
| LH | 1−2u | −1 through 2 | 0, 2 | 0, 2 |
| MM | 1 | −1 through 2 | 0, 2 | 0, 2 |
| MH | 1−u | −2 through 2 | −2, 0, 2 | 0, 2 |
| HH | 1 | −2 through 1 | −2, 0 | −2, 0 |

For equal pressures the normalized pair is (1,1). For adjacent
pressures the smaller normalized value rounds to 1−u, and for LH it
rounds to 1−3u. The [population dispersion kernel](../src/tnfr/metrics/common.py)
gives the three scores above. To reproduce the plateaus, evaluate each
held row as `5/32 + (J+h*u)*(p/2)` with rounding after the product and
sum. For offsets −3 through 5 the endpoint errors in units of the form
ulp `2^-54`, in L, M, H order, are

```text
h       -3         -2         -1       0       1       2       3       4       5
errors  -2,-1,-1   -2,-1,0    -1,0,0   0,0,0   0,0,0   0,0,1   0,1,2   0,1,2   1,2,2
```

Monotonicity and the two outer rows exclude further solutions. Only
even h permit exact absolute-clock addition in this interval. At
score 1, each member knows the peer has its own pressure. At 1−2u
only LH is possible. At 1−u, an L or H member knows its neighbor is M.
An M member sees the same score with an L or H partner, so LM and MH
must use a common decision on both histories. Their intersection is
{0,2}. In particular, the earlier offset −2 that would work on a known
MH pair cannot be promised independently by these two members.

### A bound on independently perturbed local readings

Keep pressures, the emitted IL score, clock and dynamics as before.
Each member receives its own report y of the stored score d, with
`|y−d| <= ε`. The error budget ε is known to both. Reports may take
real values between consecutive binary64 scores and vary independently,
even on the same edge. In the experiment such a midpoint is passed
as an exact rational in the observation channel. The engine continues
to use its ordinary binary64 state and clock.

For a member with pressure p, the immediately possible peers q satisfy
`|y−d(p,q)| <= ε`. Agreement imposes a further condition. On a fixed
pair, holding one member's report fixed while varying the other's
forces the decision to be constant over their allowed reports. If two
pairs share a pressure and their true scores differ by at most 2ε,
the member with that pressure can receive the same report in both.
Its decision must then agree across both pairs. Following all such
links partitions the six unordered pairs into connected components.
Every member can identify its component from its own pressure, report
and the common error model. Intersecting the clock-valid duration sets
of every pair in that component is sufficient and necessary for a
deterministic bilateral choice on every admitted history.
[Local agreement calculation](../src/tnfr/research/pooled_receipt_clock.py).

* For `0 <= ε < u/2` the three distinct score bands are disjoint.
  The final column of the table applies. Two earliest choices survive:
  J−2u for HH and J otherwise.
* At `ε = u/2 = 2^-54` adjacent bands first touch. Each diagonal links
  to an adjacent-pressure pair. LH links through L or H to an adjacent
  pair as well. All six belong to one component. Its only common
  admissible duration is J, also for larger bounds. An H member that
  actually receives a clean 1 can still identify its partner as H
  at the threshold. It must choose J to guarantee agreement for all
  allowed reports. The ability to recover the target survives losing
  the option to advance it by one absolute-clock tick.

The threshold depends on the observation model. If the error bound
is imposed **after** restricting delivered readings to binary64, no
midpoint exists between adjacent scores. The first collision then
requires ε=u. If a single noisy reading is guaranteed identical at
both members, their decisions may condition on its shared value. For
example, at ε=u/2 a shared reading of exactly 1 still isolates the
diagonals and permits the earlier HH decision. Neither convention
applies to the independent real-valued reports specified above.

### Prospective comparison at the second return

Use four fresh seed-83 unit edges with the original target, initial
forms at fixed labels `5/16 ± 1/512`, phases zero, strict grammar,
default OZ gain and held Euler flow. In each, run the first AL at the
duration supplied by the local receipt calculations. Its closing RA
opens the silent vote, followed by NUL, UM and the second IL. Route
only each member's fresh node-tagged radius-one score, possibly
perturbed, to its local timing calculation. Agreement initiates one
strict AL and closing RA. Durations are calculated before dispatch.

Compare two HH copies (initial pressure offsets 3,3). With exact
readings and zero bound both must choose J−2u. At ε=u/2 give one
member the unchanged 1 and the other the midpoint between 1 and 1−u.
Both must choose J. Compare LM and HM under exact readings, keeping
the M member at the same label and changing only the other member's
pressure (offsets 0,2 versus 3,2). Both must choose J, with the same
recorded score and own pressure at the middle member. The four
preparations must all end with both stored forms at 5/16. HH with exact
readings ends at `0x1.958881ce822d9p+0`; the other three end at the
next clock value, `0x1.958881ce822dap+0`.

The [bounded comparison](../tests/operators/test_three_pressure_readout.py)
allows one fail-fast evaluation, four preparations, eight joint ALs
and twelve joint RAs including the opening RAs. Scalar checks cover
the ordered pair table, immediately possible peers, bilateral duration
sets and errors at the boundary without new trajectories. End at the
second closing RA or the first failed prediction.

### What the second return established

All four preparations recovered the stored EPI of 5/16 at both nodes.
With exact readings, the fast pair chose the earlier duration at each
node. With a bound of `2^-54`, one node still identified its partner
as fast from its clean reading of 1. The other received the prescribed
midpoint, compatible with a middle or fast partner. Both independently
selected J. The true IL scores, pressures, entry clock and target
matched the exact arm. The two closing clocks differed by `2^-52`,
one representable step at that time in the engine.

At the fixed middle node, changing its partner from slow to fast left
its own pressure, delivered score and two possible partner pressures
unchanged. Both pairs chose J and reached the same time and stored EPI.
Across the six unordered pressure pairs with exact reports there are
five agreement components and three distinct sets of safe durations.
The answer to “are both members fast?” predicts the earliest choice
at this decision. It omits information about the complete set of
possible choices. For example, LL also admits J+4u, whereas LM does not.
Whether that single collective distinction predicts a later action
requires a test across successive operator decisions.

The ten prespecified checks passed in one evaluation, comprising six
scalar checks and four engine preparations (eight ALs and twelve RAs).
The eight IL advisories flagged the configured pressure bound at the
two nodes during preparation. The per-member readings, alternatives,
choices and closing clocks are in `artifacts/three-pressure-agreement-20261129/result.xml`.
The reviewed source was frozen before execution (source ZIP SHA-256
`7672e3478b728b2fa74dfcac38223a618d7871b57b9e06ed87f3b2fd0b60be4d`).

<a id="recovered-pair-decision"></a>
## What the recovered pair predicts about its next operator

Compare the slow/middle (LM) and fast/middle (HM) preparations from
the [three-pressure decision](#three-pressure-agreement). B is middle
in both. The earlier experimental rule supplies the second Emission
(AL) duration from two separate exact local readings. Both pairs choose
J, having recorded the same radius-one Coherence (IL) dispersion
`1−2^-53`. At this duration every individual endpoint already rounds
to 5/16. The closing Resonance (RA) therefore retains the two forms at
5/16 and the same clock `0x1.958881ce822dap+0`. It preserves the
distinct held pressures and ends the same strict operator word in each
case. The collective observation comprises these forms, this clock,
the last dispersion, duration and common grammar context. The ordered
pressures and the earlier private records are available to the executing
members but omitted from this proposed description of the pair.

### Prospective action, signals and successor

Use the existing [RA decision](#reciprocal-resonance-decision-handoff)
for the closing RA itself. Each member whose retained pressure is
strictly below the represented 0.4 requests Dissonance (OZ).
Any request commits one joint OZ. On the whole admitted three-pressure
class the margin between the cut and the highest pressure is greater
than 0.054. Thus both votes must be true for **every** ordered pair.
This implication uses the known pressure range and the point in the
word where the vote occurs. It also applies to the fast/fast pair at
its own earlier closing clock. Equal EPI alone places no such bound
on retained pressure.

The exchange tests whether equal actions also produce equal observations
at B and equal internal states. The aligned unit edge has default gain
k=`0x1.517cc1b727221p+0`. Given a pressure p, its local OZ proposal is
`fl(k*p)` and it sends the increase over p to the other member. For
L, M and H these three products differ while all outgoing increments
are the same binary64 value `0x1.c21a4da08ed34p-4`. Each target adds
its incoming increment to its own proposal using the
[simultaneous OZ reduction](../src/tnfr/operators/_dissonance_stage_kernel.py).
With round-to-nearest, ties-to-even, the successors are

| Pressure before OZ | Local amplified pressure | Stored pressure after receiving the increment |
| --- | --- | --- |
| L (`0x1.618286e512098p-2`) | `0x1.d2091a4d35be5p-2` | `0x1.2147d6daacb99p-1` |
| M (`0x1.618286e512099p-2`) | `0x1.d2091a4d35be6p-2` | `0x1.2147d6daacb9ap-1` |
| H (`0x1.618286e51209ap-2`) | `0x1.d2091a4d35be7p-2` | `0x1.2147d6daacb9ap-1` |

Consequently B should receive the same new signal and reach the same
pressure in both histories. The LM pair should finish with pressures
one binary64 step apart, and HM with equal pressures. The proposed
collective description predicts the action on this class but cannot
predict whether the pressures become equal. This compares a property
of the pair that survives exchanging member labels.

The dependence on the vote threshold can also be delimited analytically.
For the same two retained states, a hypothetical cut c would give
different joint actions exactly when L < c ≤ M. At c=M only L would vote
in LM and neither member would vote in HM. This is a sensitivity of the
decision rule at fixed states. Every engine arm here uses the original
0.4 throughout.

Use one fail-fast evaluation of the [paired comparison](../tests/operators/test_recovered_pair_decision.py)
on two fresh seed-83 unit edges. Keep the earlier preparations, forms
at fixed labels `5/16 ± 1/512`, capacities 1/2, aligned phases,
held Euler flow, default OZ gain and strict grammar. Use the original
initial pressure offsets (0,2) and (3,2). Read each member's fresh IL
record and prior local timing information to select the duration.
The closing RA of the second AL opens the vote immediately, before
refresh. Check each member's request and the joint stage, both newly
appended directed contributions, ordered successor pressures, grammar,
forms and unchanged event clock. Total budget is four ALs, six RAs
including both opening RAs and four joint OZs. Stop at that OZ or the
first failed prediction. No additional RA, continuation or replay.

### Same action and signal, different successor pressure pattern

Both preparations ended at the same clock with both stored forms at
5/16. At each second closing RA both members requested OZ. Each
received exactly one fresh contribution from the other with the
predicted magnitude. The common suffix was AL, RA, OZ, with one
pending stabilization obligation per member. No time elapsed during
the RA/OZ exchange.

The observed successor pressures matched the table. In LM, B exceeded
A by exactly `2^-53` pressure units. In HM, A and B stored equal
pressures. The middle node's pressure, vote and incoming signal were
identical between the preparations. Thus the declared collective
observation suffices for the fixed next action on this class. It
cannot tell whether the resulting pair has a pressure difference.
That distinction is internal at this boundary and depends on the
specified binary64 reduction. No later response was measured here.

The paired comparison passed once. It used both preparations, four
ALs, six RAs and four joint OZs. Four IL advisories flagged the soft
pressure bound during preparation. Per-member results and the
reviewed source are in `artifacts/recovered-pair-decision-20261129/`
(source ZIP SHA-256
`6f605042aa6551f80c185910b3b8ab713043ca88861e5b0c899fa995947a6036`).

The [recurrent suffix](#recurrent-stored-return) gives a way to ask
when this distinction could matter. Its held pressure map through
NUL, UM and IL is `F(z)=((z*2)*0.75)*0.5`. Applied to the two stored
OZ successors it yields `0x1.b1ebc24803166p-2` and
`0x1.b1ebc24803167p-2`. The radius-one IL formula then predicts a
third score of `1−2^-53` in LM and 1 in HM. Transferring a later
action from the [fifth-return comparison](#fifth-coherence-readout)
requires matching the actual intervening clocks, member-specific
memories and grammar. In particular the three-pressure duration
selector returns a decision without a continuation memory.

<a id="third-readout-fifth-return"></a>
## Can each member remember enough at the third Coherence to emit at the fifth opportunity?

The [matched recovered pairs](#recovered-pair-decision) reached the
same second return by different pressure histories. Compare slow/middle
(LM) and fast/middle (HM), keeping the middle member at B. Starting
from each real prefix, give each member one local memory register. The
question is whether a fact it can acquire at the third Coherence (IL)
is enough for the fifth timing decision when its latest reading is
unavailable. The register and its use are an explicit experimental law.
The [literature review](BIBLIOGRAPHIC_METHODS.md#bibliographic-local-predictive-memory)
specifies which information the erasure comparison must preserve.

### Carrying the actual history

Use the seed-83 unit edge, fixed-label initial forms, capacities 1/2,
zero phases, default Dissonance (OZ) gain, unrefreshed Euler flow and
strict word of the preceding comparison. Each first receipt starts
the ordinary local timing memory. At the second IL compute both
the exact three-pressure choice and the ordinary recurrent plan on
the actual silent vote. Admit transfer only if the plan's duration
equals the locally selected and executed duration and its end clock
matches the committed end. Both studied pairs should execute J. The
earlier exact fast/fast branch would fail this compatibility test.
Preserve each member's own records, the support, the grammar and
clock throughout. No replay of a stored fifth trajectory can establish
this transfer for a new initialization.

After the second closing RA and OZ, the contraction, coupling and IL
pressure map gives two ordered classes X < Y. Across the two preparations
the third IL sees XY in LM and YY in HM. A low/low diagonal XX is also
admissible on this clock from the previous LL history. Each member
knows its own pressure. An exact score of 1 means that the two
pressures are equal. The mixed score is `1−2^-53`. Thus each
independently derives the **same bit**, true exactly when its own
pressure is Y and its freshly recorded score is 1. Using only
“pressures equal” would merge XX and YY, which require different
fifth actions. No label, peer pressure or preparation identifier
is a predictor input.

The bit belongs to one continuing member history. Its existing
receipt memory supplies the expected entry form, class and committed
end clock. At the fourth decision check that both donor classes
survive the silent pressure update in the same order. At the fifth
check this again across the real reciprocal OZ update. Verify the
receiver's own pressure at each cut. Rank preservation carries the
truth value without assuming that the numerical score is conserved.
Indeed, the fifth mixed score would be `1−2^-52`.

### Clock calculation and a competing observation

The earlier [recurrent returns](#recurrent-stored-return) and
[fifth calculation](#fifth-coherence-readout) supply reference times
T3, T4 and T5 at the admitted origins. For an independent check, the
following are inclusive integer offsets about the respective T in
units of its binary64 spacing. Evaluate each held AL endpoint as
`5/32 + dt*(p/2)` with separate rounded product and sum, then
take the stored half-weight RA blend. A time must also add exactly
to the absolute clock.

| Cut and reference time | XX plateau | XY plateau | YY plateau | Offsets surviving exact clock addition (XX, XY, YY) |
| --- | --- | --- | --- | --- |
| 3, `0x1.79948f1f3b704p-1` | −2…0 | −3…0 | −3…0 | {0}, {0}, {0} |
| 4, `0x1.f770bed44f404p-1` | −1…3 | −2…3 | −2…1 | {0}, {0}, {0} |
| 5, `0x1.9a2581768d3acp-1` | −2…1 | −4…0 | −4…−1 | {0}, {0}, ∅ |

At each cut the endpoint values at offsets −6 and +6 bracket the
target strictly for every row. Monotonicity excludes further solutions.
The class labels in the table refer to the ordered pressures **at each
cut**. At the fifth, a false bit certifies T5 on the intersection of
the XX and XY rows. A true bit identifies YY, which has no admissible
duration. Without the bit the receipt-only class also includes YY
and its intersection is empty. The ordinary rule must then decline
even on the mixed pair, for which T5 would work.

The fourth IL offers another way to acquire the same fact. Its lower
and upper pressures are `0x1.4570d1b60250cp-2` and
`0x1.4570d1b60250dp-2`. The mixed score is again `1−2^-53` and both
diagonals give 1. The reader with its own pressure could distinguish
YY just as it could at the third IL. The fourth and fifth IL stages
still run in the engine. Route neither score to the
memory or timing calculation. Reading the full tracking list at the
fifth cut would defeat the erasure control.

### Prospective comparison

Use three fresh preparations. Retain the third register in LM and HM.
In a second LM preparation erase its third observation while preserving
the ordinary receipt and timing memories. In all arms compare the
local proposals before dispatch. Retained LM should execute a fifth
AL and close with RA at `0x1.06c77a60e388dp+2` and EPI 5/16. Retained
HM and erased LM should both stop at the fifth IL, at the fourth clock
`0x1.a705946423c2fp+1` with EPI 5/32. Check the intervening
durations, per-member choices, local receipts, grammar and held flow.
Compare B's ordinary fifth timing inputs across LM and HM. They must
match with the additional bit omitted. Compare the mixed arms up to
the last decision to isolate the intervention.

One fail-fast evaluation of the [local-memory tests](../tests/operators/test_pooled_pair_memory.py)
admits at most thirteen joint ALs, sixteen joint RAs including opening
RAs, and nine joint OZs. Stop each arm on its fifth refusal or the
fifth closing RA. Graph-free controls cover both diagonals, the mixed
case and invalid transport. The [register](../src/tnfr/research/pooled_pair_memory.py)
checks its local binding and the represented duration calculation.

### What remembering the third reading changed

At the third IL each member in LM read `1−2^-53` and recorded false.
Each member in HM read 1 and recorded true. The ordinary durations
agreed through the fourth AL in all three preparations. At the fifth
cut, each ordinary receipt-based calculation returned an empty duration
set. With the later IL readings hidden, the following outcomes occurred.

| Preparation | Fifth local proposals | ALs completed | Final form at each member | Final clock |
| --- | --- | --- | --- | --- |
| LM, third register retained | Both selected T5 | 5 | 5/16 | 4.105925173395133 |
| HM, third register retained | Both declined | 4 | 5/32 | 3.304857777496657 |
| LM, third register erased | Both declined | 4 | 5/32 | 3.304857777496657 |

On the successful fifth AL the slower member reached 5/16 and the
faster member reached the next representable value above it. The
closing RA restored 5/16 to both. The two mixed preparations had
identical ordinary inputs in every round. Across LM and HM, B's
ordinary inputs, including its previously carried timing memory,
matched at every cut. Its two required fifth answers differ. A
deterministic decoder restricted to those identical inputs cannot both
admit LM and reject HM. The observed bit supplies the needed distinction
while the existing timing and grammar state remains available.

This tests a decision under an explicit local memory law for one
horizon. The fourth-only calculation above supplies another possible
information source for the same decision. Establishing that an NFR
already retains such a distinction in its ordinary state requires a
specific member-local writer and reader across the intervening word.

The three prespecified test items passed in one evaluation, with
thirteen ALs, sixteen RAs and nine OZs. Twelve IL advisories flagged
pressures above the configured soft bound. The three records and
reviewed source are in `artifacts/third-readout-memory-20261129/`
(source ZIP SHA-256
`1fa45702bedc7b4e754f07abf16c2752cb3db5f54a4115619436dcb725a5d652`).

<a id="native-pair-memory"></a>
## Does the middle member retain its third Coherence reading?

In the [third-reading comparison](#third-readout-fifth-return), the
middle member B obtained different third Coherence (IL) scores in
the slow/middle (LM) and fast/middle (HM) preparations. Its ordinary
timing inputs agreed at all five decisions. The retained per-arm
records include the timing inputs and the experimental register but
omit other native fields such as B's Emission (AL) lineage. Could
some current member-local record replace the additional register?

### Where the operators write

Use the same strict staged operators on the aligned unit edge, fixed
capacities and held-pressure AL flow. A node-local reader may inspect
every value stored in B's own node mapping at the decision. Its
ordinary timing memory and the structural clock remain available.
This reader has no access to A's state, network telemetry or earlier
observations through an external buffer.

| Writer | What B retains in this word | Where the relevant distinction could enter |
| --- | --- | --- |
| [Coherence](../src/tnfr/operators/network_stage.py) | Own reduced pressure and updated phase, followed by the glyph history update | The radius-one dispersion uses neighboring pressures. The stage appends the score to the graph-wide `IL_coherence_tracking` stream with B as the target. It does not write that score into B's node mapping. |
| [Resonance and Coupling](../src/tnfr/operators/network_stage.py) | Resonance (RA) pools form and updates phase and capacity. Coupling (UM) updates phase, capacity and pressure on this preserved edge. | The first four held ALs end at 5/16 on each member in both histories. Their endpoint forms, common phases and capacities supply the same RA inputs at B. |
| [Dissonance](../src/tnfr/operators/_dissonance_stage_kernel.py) | The most recent precondition context contains B's own form, pressure, capacity, degree and validation flag. Its received events retain the sender, magnitude and weights. | With the default gain the distinct A pressures yield the same transmitted increments on the executed exchanges. The fixed edge and aligned phases give the same weights. |
| [Contraction and AL](../src/tnfr/operators/emission_episode.py) | Contraction (NUL) changes B's own fields. AL records its activation, lineage and held flow. A timestamped EPI history concerns B's own form. | With equal local rates, entry forms and actual durations, B has the same flow endpoints and derivatives. Repeated ALs increment the same activation count. |
| [Grammar](../src/tnfr/glyph_history.py) | Glyph history, operator step, prior Coherence and stabilization debt | Both preparations execute the same word through the fifth IL. These records give order and obligation without encoding the dispersion. |

The first AL also records a UTC launch timestamp in its lineage and
emission metadata. Independent run dates are external inputs. Supply
the same UTC timestamp to the AL lifecycle in both preparations,
leaving the engine's actual structural clock and all its advances
intact. This allows comparison of the complete stored node values
without deleting timestamp fields or fitting an equality tolerance.

### Prospective comparison of the complete local record

Use two fresh seed-83 unit edges, (0,2) and (3,2) initial pressure
offsets at A,B. Preserve the same initial forms, phases, capacities,
strict word, default gain, second exact IL timing choice and the
ordinary recurrence through the fifth opportunity. Bind the second
duration to the real local timing plan as before. Install no pressure
pair register. Route only the second IL score to that timing choice.
The previous study gives B's third score as `1−2^-53` in LM and 1
in HM. The fourth scores would also differ. Both acquisitions belong
to the target-tagged observation channel, which is closed to the
timing policy at cuts three, four and five.

Compare B's entire node mapping between arms immediately before and
after each of the third, fourth and fifth IL stages. Take a detached
structural signature at each boundary. Compare values, types, binary64
representations and native histories without selecting fields by
their observed outcome. Keep a separate positive control. After IL,
A's pressure should differ between arms at all three cuts, while B's
should agree. The paired positive control excludes accidentally
running the same preparation twice. Record the matching structural
clocks and the operator counts.

The prediction is a collision at all six corresponding B boundaries.
At the fifth IL B should store pressure `0x1.8f778e2d17532p-2`
and common EPI 5/32. Both ordinary timing plans should decline at
`0x1.a705946423c2fp+1`. Yet the [fifth duration table](#third-readout-fifth-return)
admits exactly one return for the mixed pair and none for the upper
diagonal. Equality of B's full local record and its ordinary timing
inputs would exclude a deterministic reader of those inputs that
correctly distinguishes both cases. A distinguishing stored field
would instead require locating its writer and lifetime.

The [paired test](../tests/operators/test_native_pair_memory.py) permits
one fail-fast evaluation with at most eight joint ALs, ten joint RAs
including the opening RAs, and six joint OZs. End at the fifth timing
decision or the first failed prediction. No fifth AL or replay.

### What the complete local comparison established

All 20 fields of B's node mapping, including their nested contents,
matched exactly at each of the six paired boundaries. This held before
and after the third IL, the fourth IL and the fifth IL. The positive
control distinguished the preparations at every boundary. After the
fifth IL, A's pressure was `0x1.8f778e2d17530p-2` in LM and
`0x1.8f778e2d17532p-2` in HM. B had the latter pressure in both.

B did keep genuine histories. Its three OZ receipts all named A as
sender and carried the same sequence of increments across the two
preparations. Its lineage counted four activations. Its final
timestamped EPI history retained the same two samples, 5/32 at the
third return clock and 5/16 at the fourth. Its current EPI after the
fifth IL was 5/32. The held AL intervals used capacity 1/2; B's last
OZ admission separately recorded capacity 1. The comparison preserved
both values at their actual positions in the word.

Both preparations stopped after four ALs. The complete native record
and the ordinary timing state at B therefore give identical inputs
where the admissibility of the fifth return differs. Even a reader
allowed every field in B's node mapping cannot select that return in
LM and decline it in HM using those inputs alone. This conclusion
concerns this member, preparation, clock and word. The earlier
tagged third IL measurement distinguished the pairs at the time it
was taken. Its graph-level archive is outside the local interface.

The single paired test passed with eight ALs, ten RAs, six OZs and
eight advisories about the configured IL pressure bound. The field
inventories at every boundary and both full words are retained in
`artifacts/native-pair-memory-20261129/result.xml`. Reviewed pre-run
source ZIP SHA-256:
`bbc83aee57f84d48224643e80877a8026bbfae2bee6f706f9f1d5d7af144952a`.

The [fifth duration table](#third-readout-fifth-return) also identifies
where information remains. A member with the lower fifth pressure can
certify T5 for either compatible neighbor: low/low and mixed both admit
exactly T5. The higher-pressure member cannot certify a duration across
both possibilities. A local offer of T5 could therefore carry a useful
distinction, provided the peer can actually receive it and verify its
origin before joint dispatch. The measured word contains no such offer.
Its last OZ contributions coincide, and ordinary Reception (EN) of the
[neighbor's current form](../src/tnfr/operators/_reception_kernel.py)
at the fifth cut would read 5/32 in either preparation.

<a id="pooled-timing-offer"></a>
## Can one member offer a safe return through Dissonance?

The [native memory comparison](#native-pair-memory) located the missing
information. At the fifth timing decision the low-pressure member can
compute a duration safe for either compatible neighbor. The high member
cannot distinguish a mixed pair from two high members under the old
rule. At the completed returns both forms are 5/16, and after contraction
they are 5/32. Reception (EN) of a neighbor's form at these boundaries
does not identify its pressure. The usual Dissonance (OZ) contributions
also have identical magnitudes in the two histories. There is, however,
an earlier opportunity within the same episode: the fourth Emission's
closing Resonance (RA) already opens a local pressure vote at each node.

### A locally certifiable request

Use the original two-member aligned unit edge, default gain and fourth
held return, with structural time `0x1.a705946423c2fp+1`. Each member
has its own actual fourth timing plan (including this end clock), its
own pressure and the same two possible donor pressures. Call these
L=`0x1.4570d1b60250cp-2` and H=`0x1.4570d1b60250dp-2`. Before the
vote each member calculates what it could promise **if** the usual
joint OZ occurs. At gain k the local increase `fl(k*p)−p` is the same
for L and H, `0x1.9e5d2d0c39914p-4`. This increment exceeds the
0.05 propagation floor. The [joint update](../src/tnfr/operators/_dissonance_stage_kernel.py)
adds the peer's increment to the local amplified pressure. NUL, UM
and IL then map the two resulting rows to the lower and upper fifth
pressures in the [duration table](#third-readout-fifth-return).

Intersect the clock-valid times across all possible peers separately
for each own pressure. For L, low/low and mixed both give the same
single duration T=`0x1.9a2581768d3acp-1`. For H, mixed admits T,
but high/high admits no time after this joint OZ. Thus only the low
member can offer T before the two members exchange any new information.
The class for which a proposal exists is the strict lower side of H.
Since L and H are adjacent represented pressures, H is the unique
binary64 threshold whose strict comparison selects just L.

At this RA opportunity use that threshold instead of the ordinary
0.4. This is an experimental change of the **request law**. The
canonical two-target OZ and its positive directed contributions are
unchanged whenever at least one member requests. The existing
[RA-to-OZ dispatcher](../src/tnfr/operators/dissonance_selection.py)
implements the disjunction of two local votes. Neither the peer's vote
nor the dispatcher's joint report is a timing input for the recipient.

### What the recipient can verify

The locally visible event is an incoming OZ contribution on the
known edge, newly appended after this vote. The numeric payload is
the pressure increment, **not a duration**. Each member knows the rule
in force, its own vote, the two possible donor pressures and the common
clock. It checks its addressed receipt and its own returned pressure.
It enumerates compatible peers for which the vote would actually have
opened the joint OZ and computes the durations they all permit. A high
member that did not request can infer from receipt that the other
member did request. A low member may also receive a contribution from
a nonvoting peer, since both targets propagate on any joint OZ. Its
earlier certificate already covered that possibility. Only equal
positive local choices can open one strict joint AL.

All three realizations of the selective rule matter. In a mixed pair
the sole low voter offers T and the high member must independently
recover T. Swapping the pressures should swap the voter. In low/low,
both can offer T and only one joint AL should follow. In high/high,
both abstain and no offer exists to certify. Under the original 0.4
rule, a high member **also** requests in a mixed pair. Its receipt
then fits a high/high history. The actual mixed exchange, pressure
increments and post-IL fields can match their selective counterparts,
while the high member's timing calculation must decline. This is a
control for the meaning of a delivered message under a known policy.
On the selective branches, the peer's own updated pressure and glyph
history also reveal whether OZ occurred. A reader that declines when
its delivery is withheld tests an explicit receipt requirement. This
comparison cannot establish that the receipt is the only source of
the distinction in the complete member-local state.

### The changed silent branch

The selective high/high arm still runs the ordinary NUL, UM and IL
after RA. Without OZ, each upper pressure becomes
`((H*2)*0.75)*0.5 = 0x1.e8293a9103794p-3`. Its ordinary unforced
rate is half this value. This is a different held-flow problem from
the original high/high branch. From EPI 5/32 and the same fourth
clock, a diagonal AL endpoint rounds to 5/16 over three adjacent
durations, `0x1.4fa07f3834d56p+0` through `0x1.4fa07f3834d58p+0`.
Evaluating the rounded product followed by the rounded sum immediately
outside this interval gives values on opposite sides of the target.
Only the first duration adds exactly to the absolute clock, ending
at `0x1.276aea001f16dp+2`. This arithmetic alternative remains a
counterfactual. The experiment tests authorization by a verified offer.
No incoming offer authorizes a silent-arm AL.

### Prospective operator comparison

Use one fail-fast evaluation with five fresh seed-83 preparations.
Use the [matched prefix](#native-pair-memory), with initial pressures
given by offsets (0,2), (2,0), (0,0), (3,2), and a second (0,2)
control. Keep initial forms fixed at their labels. Mask the third,
fourth and fifth IL scores. For each arm bind the first four actual
durations to the corresponding local memories, verifying their
structural clock. The selector may use neither member labels as a
decision variable nor a central comparison of the two actual pressures.
The first four arms use the derived request cut. The last retains 0.4.

Predict five completed ALs at `0x1.06c77a60e388dp+2` and common
EPI 5/16 in each of the first three arms. In both mixed orientations
the fifth AL alone overshoots by one form spacing at the fast member;
its closing RA restores the common form. Low/low lands at the target
at both individual endpoints. Both remaining arms stop at the fourth
clock with EPI 5/32. The fourth arm lacks an offer, while the fifth
has a real receipt but lacks bilateral certification. Check the fresh
addresses, magnitudes, local proposals, actual held states, grammar
and clocks. The [experiment](../tests/operators/test_pooled_timing_offer.py)
allows at most 23 joint ALs, 28 joint RAs including opening and
14 joint OZs. Stop at the fifth refusal, the fifth closing RA or the
first failed prediction. No replay. The
[research timing rule](../src/tnfr/research/pooled_timing_offer.py)
is opt-in for this studied handoff.

### What the receiving member verified

All five preparations followed the predicted words. Each started the
fifth decision at the same clock, 3.304857777496657. The two possible
pressures at that boundary differ by one binary64 step. In the table,
L and H denote those pressures in member order. A dash means that the
member had no locally certified offer to endorse.

| Rule and pair | Members requesting OZ | Local endorsements | Completed ALs | Final EPI of both members |
| --- | --- | --- | ---: | --- |
| Selective, L/H | First | T, T | 5 | 5/16 |
| Selective, H/L | Second | T, T | 5 | 5/16 |
| Selective, L/L | Both | T, T | 5 | 5/16 |
| Selective, H/H | Neither | —, — | 4 | 5/32 |
| Ordinary 0.4, L/H | Both | T, — | 4 | 5/32 |

In each positive pair both members independently selected
T = 0.801067395898476. The fifth closing RA ended at 4.105925173395133.
In a mixed pair the high member's AL endpoint was 0.31250000000000006
and the low member's was 0.3125. RA restored 0.3125 at both. For L/L,
both AL endpoints already equalled 0.3125.

The two L/H runs had identical incoming magnitudes, operator words
through IL, clocks, entry forms and returned pressures. Under the
selective rule H knew it had abstained. Receipt of a fresh contribution
therefore established that L had requested OZ, allowing H to verify T
from its own data. Under 0.4, H's own request could account for the
same receipt and left the peer's pressure ambiguous. Withholding the
receipt from the selective reader also prevented its endorsement in
the scalar control. The H/H run ended after its silent suffix. The
alternative duration derived above was checked arithmetically only.

The five runs executed 23 joint ALs, 28 joint RAs and 14 joint OZs.
The three tests passed with 20 IL pressure advisories at 0.921 and
0.848 against the configured 0.800 bound. The per-member records and
words are in `artifacts/pooled-timing-offer-20261129/result.xml`.
The reviewed pre-run source archive has SHA-256
`a040f2434c8e7ae3bc8bfea6ff61eda4a0a3ce47a3fcdcd9e12a6de961802ddd`.
The experiment supplied the occasion for the selective rule. Whether
the members can recognize that occasion from their local histories
remains open.

<a id="local-request-rule-selection"></a>
## Can each member recognize when to change its Dissonance request?

The [selective timing offer](#pooled-timing-offer) required the caller to
install a different request rule at the fourth closing Resonance (RA).
Retain the existing occasions for RA and ask each member to select its
rule before every vote, including the opening RA. Its inputs are its
own held pressure, the current absolute clock, the gain and its own timing
memory from the last completed Emission (AL). That memory includes the
possible pressures of its peer. Neither the peer's actual pressure nor
an episode number is an input.

Keep the ordinary strict request below 0.4 in the absence of memory or
of a reason to specialize. Consider a change only if all compatible
members would already request under 0.4 and the memory gives two distinct
donor pressures with the same positive observable contribution. Forecast
the joint Dissonance (OZ), Contraction (NUL), Coupling (UM) and Coherence
(IL) on that class. For each possible own pressure, intersect the return
durations allowed by either peer. Use the higher donor pressure as the
strict cut only if the lower donor can guarantee a time and the higher
cannot. The rule singles out an informative requester and preserves
ordinary voting elsewhere. It is an experimental policy on the prepared
unit edge. The ordinary vote after RA and the post-IL local certification
have the same meanings as in the preceding study.

### A matched change of clock origin

Use two mixed seed-83 pairs with identical label-bound forms and pressure
offsets (0,2), capacities 1/2, default gain, grammar and held Euler
flow. Initialize the structural clock before the first IL to zero in
one pair and to δ = 2⁻⁵¹ in the other. This changes only the origin used
by the exact-addition test. At all four earlier returns the absolute
times remain below 4. Adding δ translates each allowed endpoint by an
integer number of grid spacings. The earlier durations and pressure
classes therefore agree, including the actual local dispersion reading
used at the second IL in the established preparation.

At the fifth decision the common target is again 5/16, the entry is
5/32 and the ordinary OZ has the same pressure increment at both
members. For a proposed duration d and either post-IL pressure p, the
member's held endpoint is fl(5/32 + fl(d × p/2)). The closing RA takes
the half-weighted sum of the two endpoints. Let T be the fifth duration
in the [unshifted offer](#pooled-timing-offer) and u its binary64 spacing.
The table gives all integer offsets k for which d = T + ku recovers the
stored target, then filters by exact addition to the fourth closing clock.
L and H denote the lower and higher pressure classes. The first two columns
are the cut-5 row of the [earlier plateau table](#third-readout-fifth-return),
which writes X and Y for these classes.

| Pair | Offsets recovering 5/16 | With original clock | With translated clock |
| --- | --- | --- | --- |
| L/L | −2 to +1 | 0 | none |
| L/H | −4 to 0 | 0 | −4 |
| H/H | −4 to −1 | none | −4 |

The rounded endpoint and blend increase monotonically with d. The two
neighbors just outside each listed interval straddle the target, which
excludes further solutions. Both fifth end times lie above 4 where the
clock spacing is 2⁻⁵⁰. Translating the start by half that spacing changes
which candidate sums are representable. Hence on the translated clock
only H can guarantee a time for either peer, namely T − 4u. A request
of the form pressure < cut cannot isolate H. Both local selectors should
retain the ordinary rule, and both post-vote readers should decline a
joint time under that rule.

The three unfiltered rows also have a common intersection, {−2, −1}.
Both durations are representable and recover 5/16 for every pair.
Their exact sums with the start time are unavailable on either tested
absolute clock. This localizes the obstruction to a particular numerical
contract. Using either duration on a different clock would require an
execution that preserves the held interval and every operator transition.

### Prospective two-pair comparison

Apply the same [request selector](../src/tnfr/research/pooled_timing_offer.py)
at each actual decision before either vote. Compare the two locally
computed thresholds before passing the common value to the dispatcher.
Use the actual fresh addressed receipts and locally returned pressures.
Retain the ordinary timing memory only after its proposed duration was
executed and its clock verified. Preserve the second IL delivery to the
timing reader, with its selected duration checked against the ordinary
one. No IL reading enters the request selector. Forecast ordinary votes
(both, neither, both, neither) in both preparations before the last cut.
There each member should select the lower-only rule in the original pair,
and the ordinary rule in the translated pair. Both pairs should execute
the fifth OZ. Only the first should endorse a fifth AL, ending with
EPI 5/16 at both members. The second should stop with EPI 5/32.

Declare one fail-fast [paired evaluation](../tests/operators/test_adaptive_pooled_request.py)
with two graph starts, at most nine joint ALs, eleven joint RAs including
the two openings, and six joint OZs. Stop at the fifth refusal or closing
RA, or the first failed prediction. No sixth decision or replay. The
control concerns the engine's absolute binary64 clock and its exact
endpoint requirement. It makes no assumption that the origin of an
ideal continuous clock affects the underlying nodal equation.

### Observed choices under the two clock origins

Both members chose the ordinary rule at the first four decisions in both
preparations. The reasons in order were absence of an earlier plan,
ordinary abstention, a class outside the two-pressure offer, and ordinary
abstention. The two runs had identical pressure histories, timing menus,
second IL readings and operator words through the fourth AL. Their clocks
remained exactly δ apart. The durations were 0.6789060781685079,
0.9052081042246771, 0.7374615407586309 and 0.9832820543448411.

At the fifth decision both members switched to the selective rule in the
unshifted pair. L alone requested OZ. Each independently endorsed T from
its own information. The fifth AL and closing RA recovered 5/16 at both
members at time 4.105925173395133. In the translated pair each member
kept the ordinary rule. Both requested OZ and received the same respective
contributions as in the unshifted pair. Both timing menus were empty.
The translated pair ended after its fifth IL at EPI 5/32 and clock
`0x1.a705946423c30p+1`. The graph-free control confirmed all three
unfiltered plateaus and the reversal of the member able to guarantee a
duration. The translated pair did not execute the upper member's
counterfactual return.

The two runs together executed nine joint ALs, eleven joint RAs and six
joint OZs. All three tests passed with eight IL pressure advisories
(0.921 and 0.848 against the configured 0.800 bound). Ten decision
records are retained in `artifacts/local-request-rule-20261129/result.xml`.
The reviewed pre-run source ZIP has SHA-256
`cb77394984064a45fe376b240ec370103c90fe5e975fdf9a79d656ca2ca9c4d5`.
The occasion rule now responds to local history on these two preparations.
The initialization, RA opportunities, clock contract and choice of
request policies remain supplied. The opposite fifth choices with
identical pressure histories isolate sensitivity to the clock origin.

<a id="translated-fifth-return"></a>
## A fifth Emission with exact elapsed time at two clock origins

The [two-origin comparison](#local-request-rule-selection) found two
binary64 durations that recover stored EPI 5/16 for all three possible
pressure pairs after the ordinary Dissonance (OZ). Write T for the previous
offered duration and u = 2⁻⁵³ for its spacing. The two durations are
d₀ = T − 2u and d₁ = T − u. For the mixed pair, each individual rounded
Emission (AL) endpoint already equals 5/16 at either duration. This is
equality of the stored values after two rounded operations, first the
product of duration and held rate, then addition to the entry EPI 5/32.

### Which clock rows must be preserved?

Use t = e + s, where e is one fixed exact epoch and s is the signed
binary64 coordinate stored in the graph. Initialize s before the first
Coherence (IL) and use the same chart through the final Resonance (RA).
At every positive interval require s′ − s = d as an exact rational
identity between represented numbers. Lift each committed boundary to
the reference clock by exact addition. This preserves the elapsed
duration even when e + s′ cannot be stored in one binary64 number.

- The [event schedule](../src/tnfr/operators/event_timing.py) carries
  exact boundaries and rounded displays. The [held AL](../src/tnfr/operators/emission_episode.py)
  binds the actual solver clock to its exact end and owns the activation
  and grammar update. Reading only the rounded display loses this check.
- The [integrator](../src/tnfr/dynamics/integrators.py) advances a
  signed finite clock. With held capacity 1/2, held pressure, zero
  forcing and unclipped Euler flow, the EPI increment depends on the
  elapsed interval. A source using absolute time would need its own
  coordinate transformation.
- The [boundary recorder](../src/tnfr/dynamics/runtime.py) stores
  increasing structural times with local EPI. A different EPI at
  the same time starts a new history from the right-hand value. Start
  the entire history in s, retain this rule and check the native
  samples on the final interval. The closing RA blends the two held
  endpoints and advances the grammar at that same s. Operator steps
  and UTC activation labels keep their ordinary meanings. No delayed
  REMESH operation or external clock drives this preparation.

### Which of the common durations admits a fixed chart?

Take e = 5/2 for the whole comparison. At t₀ = 0 and t₀ = 2⁻⁵¹ each
of the first four declared durations adds exactly to its native start.
For d₀ = `0x1.9a2581768d3aap-1`, the fifth native ends are
`0x1.9b1de9838e233p+0` and `0x1.9b1de9838e235p+0`. Exact lifting
gives 18491443080913459/2⁵² and 18491443080913461/2⁵². Both round to
the same standalone binary64 display. Keeping the epoch and coordinate
preserves their difference of 2⁻⁵¹. The [clock conversion](../src/tnfr/research/pooled_clock_chart.py)
rejects a coordinate that would require rounding.

The other candidate cannot bind all six boundaries in **any** one
fixed, translated binary64 coordinate with the same first four durations.
Let s₀,…,s₅ be its boundary coordinates. The fifth duration d₁ has odd
numerator over 2⁵³. If |s₅| ≥ 1, s₅ is a multiple of 2⁻⁵², so s₄
would be an odd multiple of 2⁻⁵³, requiring |s₄| < 1. Yet the elapsed
time through four ALs exceeds 3 and is a multiple of 2⁻⁵¹. Thus s₀
is below −2, so both s₀ and s₄ would be multiples of 2⁻⁵¹. If instead
|s₅| < 1, the duration from s₁ to s₅ exceeds 3. Both s₀ and s₁
would then be below −2. Their difference cannot equal the first AL's
duration, which has odd numerator over 2⁵². This proof permits other
representations of time, including an exact rational clock throughout.

### Prospective comparison on the engine

Start two seed-83 mixed unit-edge pairs, initial pressure offsets (0,2),
fixed forms at their labels, capacities 1/2 and reference starts 0 and
2⁻⁵¹. Use ordinary strict requests below 0.4 at every RA. Each member
reads its own freshly delivered contribution or silence and post-IL
pressure. Try the existing common-class timing rule at the reference
boundary first. Only a refusal specifically due to exact clock
representation opens a second calculation in s. Bind the previous
executed memory to that same instant before translating its time field.
Keep its candidate pressures, own pressure and entry form. Require
both members to endorse the same positive duration before any AL.
Preserve the exact second IL reading used in the reference preparation.
No later IL readout, selective vote or episode count selects d₀.

Predict identical first four durations and the same ordinary OZ on both
fifth decisions. The reference-clock reader should refuse both pairs.
The translated reader should give the single common duration d₀ for
each member. Both actual fifth AL endpoints should be 5/16 and the
closing RA should retain both endpoint forms, the clock and the last
physical secants. Check the held rates, word, grammar, canonical stages,
native samples and exact lifted boundaries in the [paired evaluation](../tests/operators/test_elapsed_pooled_return.py).
The earlier [selective offer](#pooled-timing-offer) and [two-origin
records](#local-request-rule-selection) supply the matched historical
controls. One fail-fast run admits two fresh starts, at most ten joint
ALs, twelve joint RAs and six joint OZs. Stop at the first failed
prediction or each fifth closing RA. No sixth decision or replay.

### What survived the change of origin

Both pairs completed all five Emissions with the ordinary pressure vote.
Their forms, pressures, receipts, held rates, selected durations and words
matched at every recorded decision. At the fifth IL the reference-clock
calculation returned an empty menu at each member in both pairs. The same
local data on the translated clock gave each member the single duration
0.8010673958984758 (d₀). Both individual endpoints were exactly 5/16 in
storage before the final RA. RA preserved them and the two native
time-and-form samples of each last secant. The exact final times had the
predicted difference 2⁻⁵¹, even though their rounded displays coincided.

The two tests passed. The runs executed ten joint ALs, twelve joint RAs
and six joint OZs, with eight IL pressure advisories at 0.921 and 0.848
against the configured 0.800 bound. All ten local decision pairs, exact
boundaries and native histories are in
`artifacts/translated-fifth-return-20261129/result.xml`. Reviewed source
ZIP SHA-256 `e3b273dcd6e484544a0c01b75dcf919c0464e99cd414c65161e5c1def5f980eb`.
The fifth common action therefore survives translation between these two
origins. The need to distinguish a requesting pressure class was specific
to the previous clock and timing policy. The comparison supplies the RA
occasions and covers five ALs.

The exact real held row gives a separate test of the observable. Let x be
the common entry EPI and L < H the two post-IL pressures. The exact mean
after AL and RA is x + d(p₁ + p₂)/4. Even with an unrestricted real d,
a single duration cannot return both diagonal pairs to 2x exactly.
The smallest worst-case absolute error is x(H − L)/(H + L), attained at
d = 4x/(L + H). The two diagonal errors are then equal and opposite and
bound every intermediate pair. This is the
[mean-return time](#pooled-contraction-recovery) `T=mu/m'` with `mu=2x`, and
the error is its member offset `mu*b'/(2*m')`: a diagonal pair moves as one
of its members. At these pressures the bound is
5/224879936466232864, about 2.22 × 10⁻¹⁷ EPI. This calculation explains
how every stored pair can reach the same bin while its underlying
unrounded errors differ. The [pressure intervention](EMISSION_EPISODES.md#fifth-return-pressure-robustness)
derives the exact and one-spacing recovery margins and compares individual
forms with the actual closing RA under balanced and common pressure changes.

<a id="reciprocal-resonance-decision-handoff"></a>
## One OZ decision at completion of a joint Resonance

In the preceding word the caller supplies RA and then separately asks both
members whether to execute OZ. Can the completion of the first action supply
that second occasion? A stage report records the glyph, schedule and count.
Two individual histories ending in RA can also result from two distinct
actions. Neither observation identifies a fresh joint commit on these two
targets with its pressures still retained. The causal witness available
here is the return of the exact stage within the same invocation.

Consider the opt-in operation `execute_resonance_with_dissonance_decision`.
Fix a simple undirected unit edge with two distinct targets, a finite
positive cut, strict operator preconditions and incremental grammar in
raise mode. Validate those common arguments before requesting RA. Supply
one actual two-target RA with proposals from the same stage-start
snapshot. Require exact execution before allowing a sequential fallback
or a replacement to write. Upon successful return, evaluate the existing
pressure request exactly once, on the same ordered targets. The built-in
RA retains stored pressures. This composition supplies no pressure refresh
or intervening operator. The claim assumes one writer and excludes
graph-mutating user hooks or monitors while the call is in progress.

Let `s` be the initial execution state and `r=RA(s)` its committed
successor. In the request domain at r, a member votes when its retained
pressure is strictly below the cut. The two-target OZ attempts to execute
when at least one member votes. The observable effects follow from the
two stages' individual commit boundaries.

| Condition | Last committed state | Occurrences on the pair |
| --- | --- | --- |
| Common arguments invalid or joint RA refused | s | Neither RA nor OZ |
| RA succeeds, both members abstain | r | One joint RA |
| RA succeeds, request reading or selected OZ fails | r | One joint RA |
| RA succeeds and the requested joint OZ succeeds | OZ(r) | One joint RA followed by one joint OZ |

On a successful return, `.resonance` reports the accepted RA and
`.decision` reports the two readings, votes and optional OZ stage.
Abstention adds no glyph, debt or request-triggered write to r. A refusal
is distinguishable from abstention by its exception. Reading a report
again has no effect. Invoking the composition again requires executing
a new RA, regardless of past reports or histories. The separate
[post-RA dispatcher](#reciprocal-retained-pressure-decision) remains
available for callers explicitly supplying their own occasions.

This gives a prospective comparison on two separately prepared copies.
Compare the composed call with an explicit successful joint RA immediately
followed by the ordinary request. Match ordered votes, stage outcomes and
declared effects on both members for the one-request and no-request cases. For a
refused second action compare with a reference stopped immediately after
RA. A failed RA must leave the initial snapshot intact and never reach
the request. Prior local RA histories, including histories on both targets,
must provide no way to skip the fresh stage in this composition.

On the preceding aligned pressure chart the joint request reads
`min(p_A,p_B)=m-b`, where b is the absolute half-difference. This mark
survives exchange of the members. Naming the sole voter additionally
requires its member association. Equal means already produced different
votes in the [default-gain comparison](#reciprocal-default-gain-switching).
For a [collective NFR](EMERGENT_ONTOLOGY.md#collective-grammar-readiness)
one must further specify the persisting identity and show that admission
and projected successors agree for every fine state represented by the
same proposed collective state, for each claimed interaction and prefix.
[Ordered-action criterion](OPERATOR_MECHANISMS.md#collective-grammar-descent).
A fractal inheritance claim also needs the corresponding construction
and a specified property preserved across scales. Here the caller still
initiates RA and supplies the cut. The block determines neither elapsed
time nor the occurrence of the next RA.

### Engine comparison at a completed joint RA

The [public composition](../src/tnfr/operators/dissonance_selection.py) and
its explicit two-call reference used the default OZ gain in all three
matched preparations. Both returned the same votes and structural effects.

| Pressures in member order A, B | Target order | Votes in target order | Joint outcome |
| --- | --- | --- | --- |
| 13/32, 13/32 | A, B | false, false | RA alone |
| 3/8, 7/16 | B, A | false, true | RA then one OZ |
| 3/8, 3/8 | A, B | true, true | RA then one OZ |

The forwarding probe counted exactly one pressure-decision read per target
in the supplied order. Re-reading the report caused no reads. Two earlier
single-target RAs left both histories ending in RA. When a fresh joint RA
failed its pressure guard, the integrated route made zero decision reads and
preserved the checkpoint. The manual dispatcher could still use those same
histories at a caller-supplied occasion. In the separate late-refusal
control, RA returned forms 5/16 and 3/16. The second member failed the OZ
form floor of 0.2. Both retained their completed RA and neither recorded OZ.
Elapsed time stayed zero throughout the new controls.

The nine [handoff controls](../tests/operators/test_resonance_requested_dissonance.py)
and seven compatibility regressions passed. The run reported 13 advisory IL
pressure warnings during preparation. The independent review, raw sources,
environment and JUnit output are retained locally under
`artifacts/reciprocal-ra-oz-handoff-20261127/`.

<a id="reciprocal-collective-state"></a>
## What the closed pair can predict as one object

Sample immediately before the joint Resonance (RA), after preparation or
completion of the preceding unit Emission (AL) episode. The observations
are the joint decision, admission in the selected order, unordered held
rates and the next sampled state. Let

```text
mu = (x_A+x_B)/2,    m = (p_A+p_B)/2,    b = |p_A-p_B|/2.
```

Work first in exact arithmetic on the [default-gain invariant
domain](#reciprocal-default-gain-switching). Each entry form lies in
`[3/10,1/2)`, each pressure in `[3/10,1/2]`, and `b <= B` as defined
there. Retain the closed unit edge, the common scalar form kind, both
capacities 1/2, zero phases, the specified coefficients and strict grammar.
Use the prepared own histories and valid lifecycle state, or their admitted
continuations through this same word. The caller supplies a fresh joint RA,
the cut and the unit of structural time. No pressure refresh occurs. The
[joint handoff](#reciprocal-resonance-decision-handoff) supplies the OZ
occasion. To report an absolute timestamp one must also retain the origin
and number of elapsed units. A finite engine call must be able to advance
its represented clock by that unit and realize the held endpoint.

**Descent at the round boundary.** Write `q=3/4`, `a=2/5`,
`k=1+1/pi` and `A=q*(2*k-1)`. The two ordered pressure values by size
are `m-b` and `m+b`. The request count is the number of those two
values strictly below a, counting both members in a tie. There is one
joint Dissonance (OZ) iff this count is positive. In particular, equality
at the lower pressure means abstention. With `m'` the returned mean,

| Predicted quantity | At least one request | Both abstain |
| --- | --- | --- |
| Mean pressure `m'` | `A*m` | `q*m` |
| Pressure half-difference `b'` | `q*b` | `q*b` |
| Mean form `mu'` | `(mu+m')/2` | `(mu+m')/2` |

To see why no hidden form assignment changes a prefix, take any two lifts
with the same triple in this domain. Both incoming forms pass their own RA
guards and both donors activate amplification. RA pools the forms to
`mu`, raises both capacities to one and preserves both pressures. This
eliminates the initial form contrast even when it was correlated with
pressure in just one lift. On the requested branch each donor transmits
its positive increment, so the resulting pressure on member i is
`z_i=k*p_i+(k-1)*p_j`. On abstention `z_i=p_i`. The choice and the
unordered pair of values are the same on both lifts. Subtracting the two
pressure rows gives `z_A-z_B=p_A-p_B` on either branch.

Contraction (NUL) now gives form `mu/2`, capacity 1/2 and pressure
`2*z_i`. Aligned Coupling (UM) preserves the edge and capacities and
gives pressure `2*q*z_i`. Coherence (IL) halves it to `p_i'=q*z_i`.
The [prefix bounds](#reciprocal-default-gain-switching) apply to **each**
lift. In particular the selected OZ has an own recent handler, any new
unit of U2 debt is discharged by IL, and the two AL entries and endpoints
pass their individual guards. At elapsed time `0 <= s <= 1` in the held
episode the unordered forms are

```text
{ mu/2 + s*(m'-b')/2,  mu/2 + s*(m'+b')/2 }.
```

The two slopes are the held nodal products. Their mean integrated for
one unit gives the mean-form row above. The endpoints lie back in the
entry domain with the required grammar context. The same argument can
therefore be iterated for the prescribed rounds in ideal arithmetic.
This verifies the [ordered-action criterion](OPERATOR_MECHANISMS.md#collective-grammar-descent)
for the specified outputs. The action always targets both members. To
report which named member requested it, one also needs the association
of the lower or higher pressure to that port. A swap of labels reverses
a sole vote and preserves the joint decision.

**Limits of the state description.** The incoming mean form alone cannot
certify membership of two arbitrary forms in the entry domain. The proof
starts after that membership and the own grammar contexts are established.
Changing the capacities can change the mean held product through the
[capacity-pressure association](#reciprocal-emission-source). Changing the
word can expose form contrasts before pooling. Detailed histories, lineage
counts and named incoming forms require additional information if they are
requested as outputs.

**A numerical boundary that changes the action.** A program storing only
three rounded binary64 numbers cannot use this exact-arithmetic theorem as
a universal decision rule. Let `c=float(0.4)` denote the engine's cut and
`u=2^-54` its local spacing. At identical forms compare retained pressures
`(c-u,c)` and `(c,c+u)`. Both binary64 averages round to c by the
ties-to-even rule, and both absolute half-differences are exactly `u/2`.
The first pair requests and the second abstains because the dispatcher
compares the original pressures strictly with c. Exact dyadic means and
contrasts distinguish the inputs. Retaining the two original pressure
values in sorted order also preserves the engine's joint decision at the
cut. This last statement concerns the decision only. The endpoint formulas
use ideal arithmetic and the finite comparisons require their own tolerance.

### One-round engine observations

The [prospective controls](../tests/operators/test_reciprocal_collective_state.py)
used seven fresh preparations. Four completed the full selected word
including one held unit AL episode. All four had mean form 3/8 and mean
pressure 205/512 at entry. The table reports the engine endpoints in
the order (mean form, mean pressure, absolute pressure half-difference).

| Entry | Member requesting OZ | Observed endpoint |
| --- | --- | --- |
| Equal forms and pressures | Neither | (0.337646484375, 0.30029296875, 0) |
| Unequal forms, pressure half-difference 1/512 | A | (0.433232705080, 0.491465410159, 0.00146484375) |
| Same preparation with A and B exchanged | B | Same as preceding row |
| Equal forms, same split pressures in original order | A | Same as preceding row |

The tests checked prefixes, held rates, member endpoints and projected
return with absolute tolerance `2e-15` and zero relative tolerance for
numerical comparisons. The three split runs also recorded identical
binary64 projected endpoints in this comparison. Two further preparations
gave identical rounded triples at the strict cut and opposite votes
as predicted. A seventh kept the split entry coordinates and supplied
two additional Expansion (VAL) history entries on B. Its U2 debt was
already two. RA committed on both members, then the requested OZ refused
on grammar grounds. Both retained their RA and the clock stayed at zero.
This last input tests an alternative supplied history.

All three tests passed in the single reviewed attempt, with 13 advisory
IL pressure warnings. Raw source bytes, protocol and independent review,
environment, per-case observations and execution log are retained locally in
`artifacts/reciprocal-collective-state-20261127/`.

<a id="reciprocal-addressed-coherence"></a>
## When Coherence acts on one member

Can the [round-boundary state](#reciprocal-collective-state) predict a
response at a particular port? Start anywhere on the same prepared
ideal domain. Before the next joint Resonance (RA), supply one pointwise
Coherence (IL) on A with pressure retention 1/2. Keep the phase alignment,
coefficients, own grammar contexts, unit edge, one-writer execution and
held unit Emission (AL) clock of that domain. B receives no extra IL.
The port and its occasion are external inputs on an existing pair.

**Immediate response.** Write `mu` for entry mean form, `m` for entry
mean pressure and `d=(p_A-p_B)/2` for the signed pressure half-difference.
The old unlabeled state carries `b=abs(d)`. The
[pointwise IL](../src/tnfr/operators/_coherence_stage_kernel.py)
gives retained pressures

```text
u = (m+d)/2   on A,       v = m-d   on B.
```

Forms and capacities are unchanged and the aligned phase proposal has
zero displacement. Only A acquires the extra IL in its own history; its
structural event index advances, the graph clock does not. The resulting
mean pressure is `(3*m-d)/4`, and its absolute half-difference is
`(m-3*d)/4` because `v>u` on the entry domain. Exchanging unequal
entry pressures while keeping the port fixed therefore changes even
the **unlabeled mean response**. Knowing whether A carried the higher
or lower pressure restores the missing association for these predictions;
at a tie the choice is immaterial. This says nothing about reconstructing
the individual incoming forms from their mean.

The same intervention makes the missing information observable. If M is
the aggregate mean immediately after the extra IL and m its value before,
only A has lost pressure, so `m-M=p_A/4`. Thus `p_A=4*(m-M)` and
`p_B=2*m-p_A`. These are the two **entry** pressures. They can be
recovered without reading either member individually, using two means,
a known port and its known retention factor. The inference needs no
intervening pressure update. If both means have absolute error at most
epsilon, the reconstructed pressure at A has error at most `8*epsilon`
before any further arithmetic rounding.

**Admission and pressure transfer.** Each incoming form lies in
`[3/10,1/2)`, both capacities start at 1/2, `3/20 <= u <= 1/4`
and `3/10 <= v <= 1/2`. The extra IL satisfies its own guards.
Joint RA admits both sources, pools form to `mu`, doubles both
capacities, and preserves u and v. A always requests Dissonance (OZ)
at the strict cut 2/5. B requests exactly when `v < 2/5`. The request
executes a single joint OZ; both members have recent own IL and zero
U2 debt at the decision. Pooled form exceeds the OZ floor and both
pressures lie below its ceiling.

Let `h=1/pi`, `k=1+h`, `q=3/4` and let `e=1` when `h*u >= 0.05`,
otherwise zero. Both OZ proposals read one snapshot. B always transmits
because `h*v >= 0.3/pi > 0.05`. A transmits only if its original
pressure was at least `pi/10`. Following the [OZ transfer law](#reciprocal-dissonance-renewal),
the post-OZ pressures z and the post-IL pressures P are

```text
z_A = k*u + h*v,      z_B = k*v + e*h*u,
P_A = q*z_A,          P_B = q*z_B.
```

Each z is positive and at most `k/2+h/4`. Contraction (NUL)
therefore sees density at most `(k/2+h/4)/0.3 < 2.47` against the
ceiling 10. It halves form to `mu/2`, restores capacities to 1/2 and
doubles z. Both aligned members admit the relation-preserving Coupling
(UM), giving pressures `2*q*z_i`. Their joint IL gives P, discharging
the OZ debt on each member. The earlier IL at A gives B no own credit.
All these events are instantaneous on the selected clock.

**Which round completes?** B always has the larger returned pressure.
With both transfers, `z_B-z_A=v-u >= 1/20`. With A's transfer absent,
`u < pi/20`, so `z_B-z_A=v-k*u > 3/10-(pi+1)/20 > 1/20`.
The positive held form rates at the two AL ports are `P_i/2`. Their
common starting form is `mu/2`; the larger prospective endpoint is at
B. Thus the ideal unit episode passes its strict form ceiling exactly
when

```text
mu + P_B < 1.
```

On success `x_i'=(mu+P_i)/2`, both members record AL and the clock
advances by one. At equality or above, AL refuses before completion,
leaving the preceding committed IL and the pre-episode clock. The actual
executor also requires representable clock advance, positive increments
and its held-flow/endpoint checks. It compares the represented outgoing
OZ increment with the cutoff; the ideal threshold is not a replacement
for that runtime comparison.

Every successful round has returned pressure half-difference at least
`q/40=0.01875`. This exceeds the undisturbed invariant bound
`B=0.00455839...` throughout the original domain. The single-port input
therefore prevents an immediate return to that domain even on branches
where every structural action and the full held episode succeed. A later
return would require its own admission and recovery argument. The
mathematical object tested here is a prepared pair with a specified
input and observable response; its preparation and next RA occasion
remain supplied.

### What the addressed engine comparison observed

The [three controls](../tests/operators/test_reciprocal_addressed_coherence.py)
used six fresh preparations. In all six the two observed means recovered
both entry pressures exactly for these binary64 dyadic inputs. The two
swaps held entry mean form, mean pressure and absolute pressure contrast
fixed. The port stayed at A in both orientations.

| Pressures initially at A, B | Members requesting OZ | Donors transmitting | Pressure half-difference after the unit episode |
| --- | --- | --- | ---: |
| 204/512, 206/512 | A | Both | 0.076172 |
| 206/512, 204/512 | Both | Both | 0.073975 |
| 80/256, 81/256 | Both | B | 0.041408 |
| 81/256, 80/256 | Both | Both | 0.057861 |

All four used forms 3/8 and completed AL. In the two high-pressure
preparations both initial pressures were 127/256 and B reached the same
stored pressure, approximately 0.549721. With both initial forms 127/256,
B's proposed form 0.522907 exceeded the AL ceiling 1/2. AL refused and
the clock remained zero. With both initial forms 3/8, AL completed and
the clock reached one; the next fresh RA refused B's stored pressure.
The tests compared the complete checkpoint across each refused operation.
Five held episodes completed; all five exceeded the original contrast
bound. The three tests passed on the sole reviewed attempt with 16
warnings. The frozen sources, review, environment, exact JUnit observations
and log are retained locally in `artifacts/reciprocal-addressed-coherence-20261127/`.

One historical distinction matters for subsequent recovery. Starting
from the same own event index on both members, the extra IL puts A one
step ahead. Every later committed joint stage increments both indices
once, preserving that offset. Re-entry into the original pressure and
form bounds could therefore establish a recovered operating regime only
after checking all consumed guards. It cannot erase the intervening
event from the two lifetime counts.

<a id="reciprocal-port-recovery"></a>
## Recovery after removing the single-port intervention

Keep the [addressed Coherence preparation](#reciprocal-addressed-coherence)
and supply the original joint rounds thereafter. There is no further
single-member action, tuning, pressure refresh or change of clock. The
first addressed round can already refuse Emission (AL), as established
above. Otherwise call its completed boundary `n=0`. Count only further
completed rounds in n. Recovery means re-entry into the
[invariant operating domain](#reciprocal-default-gain-switching) with
the same support, factors, capacity, phase and sufficient own grammar
context for continued operation. The two lifetime event counts retain
their one-step offset.

**A decision from the round-boundary state.** Work in ideal arithmetic.
Keep the mean form `mu`, mean pressure `m`, and absolute pressure
half-difference `b`; write `l=m-b`, `H=m+b`. The preceding AL ended
with each form equal to half the preceding mean form plus half its own
returned pressure. Thus the two current forms are `mu-b/2` and
`mu+b/2`, including at n=0. This relation need not hold before the
addressed preparation. Write `q=3/4`, `a=2/5`, `G=q*(1+2/pi)`
and `B=(1/2-G*a)/(G+q)`; `G` is the coefficient that the
[default-gain section](#reciprocal-default-gain-switching) and the
[round boundary](#reciprocal-collective-state) call `A`.

1. Test re-entry at the boundary: both forms in `[0.3,0.5)`, both
   pressures in `[0.3,0.5]`, and `b<=B`. Once this holds, the
   invariant-domain proof applies to the ordinary word.
2. Otherwise, if `H>0.5`, the fresh joint Resonance (RA) refuses
   before opening a decision. For `H<=0.5` RA admits, pools forms
   and retains the pressures. The joint Dissonance (OZ) executes iff
   `l<a`. Set `m'=G*m` on execution or `m'=q*m` on abstention;
   set `b'=q*b` in either case. Every resumed execution has two
   transmitting donors, including after a one-donor addressed round.
3. After Contraction (NUL), Coupling (UM) and Coherence (IL), the
   stored pressures are `m'±b'`. If `mu+m'+b'>=1`, AL refuses at
   its strict prospective form ceiling. The preceding joint IL is
   committed and model time stays at this episode's start. Otherwise
   both members complete the unit episode. Advance to
   `((mu+m')/2,m',b')`, retaining the actual histories and clock.

**Why the branches exhaust the prepared domain.** Let the pressures
just after the single-port IL be `u=p_A/2` and `v=p_B`. At n=0 B
has the larger returned pressure. The lower is at least
`q*(0.15+0.45/pi)>0.21`, and both endpoint forms exceed 0.25.
On a resumed execution with two transmitting donors, the lesser pressure
returns at `G*l+(G-q)*b >= G*l`. An abstention instead returns at
least `q*a=0.3`. Since `0.21/pi>0.05`, induction gives both the
two-donor premise and the lower bound for every resumed opportunity.
In particular, `l>0.25` after one completed round and `l>=0.3`
after two, since `G^2*0.21>0.3`. The latter bound then persists.
The form update averages the current mean and each returned pressure;
both forms stay above 0.25 at every admitted boundary.

These bounds verify the other prefixes as well. Both RA sources exceed
the form floor and activate amplification. RA brings capacity to one
on both members. Requested OZ has pooled form above 0.25 and admissible
pressures. Before NUL, either branch has pressure at most
`(1+2/pi)/2`, giving density below 3.28 against the ceiling 10.
NUL restores capacity 1/2. UM preserves the aligned unit relation, and
joint IL leaves two positive held rates. Each member retains its own
recent IL through AL and RA for the next requested OZ. Each actual OZ
adds one unit of U2 debt, NUL clears its overload condition and IL
discharges the debt before AL. An abstention adds no debt. Own event
indices advance at each commit; the guards here do not require their
equality. The valid AL lineage and the held unit flow carry forward.

**Finite decision bound.** After an abstention the upper pressure is at
most `q/2=0.375<a`. Hence if ordinary rounds three and four both
complete, at least one executes OZ. On that execution the new minimum
pressure is at least `0.3*G`, so the new lower form exceeds
`(0.25+0.3*G)/2>0.3`. Subsequent accepted rounds preserve this lower
form bound. Their AL guard supplies the strict upper form bound.

The initial pressure width also has a uniform bound. The addressed
return gives `b_0 <= q*(v-u)/2`; disabling A's transfer only reduces
this ordered difference. Since `v-u=p_B/2+(p_B-p_A)/2 <= 0.25+B`,
`b_n=q^n*b_0` and `q^11*q*(0.25+B)/2 < 0.00404 < B`.
Consequently, by eleven further completed rounds every entry requirement
holds except possibly `H<=0.5`. If that last condition fails, the
next supplied RA actually refuses. This gives a finite classification
for every ideal preparation on the declared domain: recovery, an AL
refusal, or an RA refusal. The horizon counts completed rounds and can
include one additional RA attempt without any further clock advance.
A recovered pair stays within the operating domain under the supplied
ordinary word. This classifies an observable regime; it does not fix a
common orbit, initiate the rounds or restore lifetime counts. For engine
execution, the represented comparisons and advancing clock still apply.

**Prospective matched preparations.** Start with both forms 3/8 and
both pressures s. For the two s values below, both addressed donors
transmit, so at n=0 `m_0=3*G*s/4`, `b_0=3*s/16`. After e ordinary
executions and n-e abstentions, `m_n=m_0*G^e*q^(n-e)` and
`b_n=b_0*q^n`. Use these identities with the strict request cut to
choose two adjacent dyadic inputs that bracket the **fifth** opportunity.
Both predict execution, execution, abstention and execution for the
first four ordinary rounds. For `s=84/256`, the next lower pressure is
about 0.399518 and triggers OZ; the upper returned pressure exceeds 1/2
after the admitted AL. For `s=85/256`, the corresponding lower
pressure is about 0.404274 and both abstain. The predicted first return
is after ten ordinary rounds; a further ordinary round checks continued
admission. The same constitutive gains, grammar and interventions apply
to both preparations.

### First recovery and first refusal in the engine

Both [prospective controls](../tests/operators/test_reciprocal_port_recovery.py)
passed. In round five after the disturbance, the lower pressure was
above 0.4 on the higher-pressure preparation and below 0.4 on the other.
In the first case both members abstained. In the second A alone requested
OZ and both acted. The following endpoints were observed:

| Equal initial pressure | Further completed rounds | Decision at the boundary |
| --- | ---: | --- |
| 85/256 | 9 | Half-difference 0.00467446, still above B |
| 85/256 | 10 | First recovery: pressures (0.32728134, 0.33429303), forms (0.37218622, 0.37569207), half-difference 0.00350585 |
| 85/256 | 11 | Both members completed another round inside the operating domain |
| 84/256 | 5 | B reached pressure 0.52888868. The sixth ordinary RA refused and preserved the time-six checkpoint |

At first recovery the own event counts were 64 and 63; the confirmation
round advanced them to 70 and 69. In the refused preparation the contrast
also fell throughout its completed rounds. The contrast alone therefore
cannot certify recovery. The two cases used 18 completed held episodes in
total, counting the two addressed episodes. The single reviewed run
reported 20 warnings. Its source archive, independent review, log and
per-round JUnit observations are retained locally in
`artifacts/reciprocal-port-recovery-20261127/`. The eleven-round bound
comes from the ideal proof above and the binary64 results cover these
two initial preparations.
