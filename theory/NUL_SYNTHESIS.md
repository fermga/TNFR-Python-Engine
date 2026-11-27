# Contraction, retained synthesis and response sufficiency

This chapter owns the actual Contraction (NUL)/Reception (EN) fragment,
its concentration law, amplification/contraction composition and the
information needed for continued interaction.
The [operator specification](STRUCTURAL_OPERATORS.md#retained-member-scale-actions)
owns the member/port interface and instantaneous scalar-reduction obstruction.
The [research program](RESEARCH_PROGRAM.md#research-current-question) selects
the next implementation question.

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
the neutral choice `f=1/(1+a)` preserves capacity while amplifying pressure.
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

The [partial-action criterion](STRUCTURAL_OPERATORS.md#collective-grammar-descent)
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
The other nine roles retain their [individual contracts](STRUCTURAL_OPERATORS.md#operator-mechanism-and-activation-audit).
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

Return to S requires `x+u>=1` for F or `x+2*u>=1` for R, and in either case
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
[Ordered-action criterion](STRUCTURAL_OPERATORS.md#collective-grammar-descent).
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
This verifies the [ordered-action criterion](STRUCTURAL_OPERATORS.md#collective-grammar-descent)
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
and `B=(1/2-G*a)/(G+q)`.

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

