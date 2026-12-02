# Coupling participation between connected organizations

This chapter owns the bounded explicit Coupling (UM) request between members
of two supplied connected organizations and its continued operator response.
The [structural operator owner](STRUCTURAL_OPERATORS.md#coupling-potential-pair)
retains the isolated-partner map and ordinary functional-link policy. The
[research program](RESEARCH_PROGRAM.md#research-current-question) selects the
current implementation question. A connected component is support, not by
itself a proved collective identity or autonomous organization.

<a id="connected-coupling-request"></a>
## A mandatory connected participant

Ordinary UM already can select a connected nonneighbor as a functional-link
candidate. Its possible new edge does not put that candidate into the same
invocation's phase consensus and capacity/pressure adjustment. The explicit
`potential_partner` interface supplies mandatory participation, originally for
an isolated partner. The additional opt-in
`potential_scope="disjoint_components"` extends that request to two distinct
complete connected components, each containing at least two node identities.
Here complete means the whole component, not a clique.

This domain uses undirected non-multigraphs. A self-loop alone is not a
two-member component; loops within a larger component remain support.
Zero-weight edges still count as support. Both supplied endpoints must exist,
the new relation must be absent and functional links enabled. Directed graphs,
parallel-edge graphs and an additional link inside one existing component are
outside this scope. Default `potential_scope="isolated"` retains the earlier
isolated-partner domain, including a target with existing neighbors. No
temporary deletion, provisional edge or new operator realizes the extension.

For a request at A with partner B, let K be A's ordinary compatible neighbors
in their retained order followed by B. The existing shared UM numerical map
acts on this augmented set. In the bidirectional branch its circular consensus
uses the phases of A and K. The target and those participants move toward that
consensus with the configured phase-push coefficient. In the other branch,
only A moves toward the consensus of K. Capacity synchronization and pressure
relief belong to A. The existing post-movement affinity determines the weight
of the one requested edge, which must be admitted or the request rejects.

Only A is an operator target. Its own live grammar and activity policy govern
execution and it acquires one actual UM occurrence. B and the old neighbors
retain their own histories and counters; secondary phase writes are not
fabricated UM events. The input identities, occasion and coefficients remain
supplied. This does not derive autonomous access, a mutual decision procedure
or a collective occurrence law.

<a id="connected-coupling-collateral-boundary"></a>
## Why the existing participant check is insufficient

The new partner has existing relations that can be damaged by its phase
adjustment. The same applies to A's old neighbors when UM moves their phases.
Checking only A against K does not protect those secondary relations.

Consider old edges A--a and B--b, with phases
`(theta_A,theta_a,theta_B,theta_b)=(0,0,1,5/2)`. Initial old-edge gaps are
0 and 3/2; the proposed A--B gap is 1. All pass the usual pi/2 bound.
For bidirectional phase push 1/2, the shared participant consensus is

```
c = atan2(sin(1), 2+cos(1)),       0 < c < 1/2.
theta_A' = theta_a' = c/2,
theta_B' = (1+c)/2,               theta_b' = 5/2.
```

The bound follows from
`sin(1)/(2+cos(1)) < sin(1)/(1+cos(1)) = tan(1/2)` on the monotone atan
branch. A--a remains aligned and A--B has gap 1/2, so the participant-only
check passes. But B'--b has gap greater than 7/4, exceeding pi/2. The proposed
action would invalidate a previously admitted old relation. Merely removing
the partner-isolation restriction therefore does not justify the extension.

Let W contain every node the proposal may write a phase to: A alone in the
unidirectional branch, otherwise A and K. A numerical zero displacement does
not remove a node from this declared write set. The extended request admits
finite phase and the effective shared UM U3 limit on every old edge incident
to W and on the requested relation, both initially and after the represented
phase proposal. Other endpoints are boundary reads; they are not extra
consensus inputs. Unrelated distant edges and phases are not consumed by this
local check. This is a bounded preservation condition, not global U3 validity.

After the usual postchecks and any separately supplied callback, the live
boundary must still satisfy the original limit (and any stricter live limit)
for the original W. Changed flags or a widened policy cannot erase that
obligation. Existing node identities, support and edge attributes remain
preserved, with exactly the one admitted new edge. A failure rolls back the
whole graph-owned invocation. External callback effects are outside that
transaction contract. Pure numerical predictions below use no callback.

<a id="connected-coupling-response"></a>
## Continued response distinguishes an edge from Coupling

The [finite continuation controls](../tests/operators/test_connected_organization_continuation.py)
prepare two declared pairs A--a and B--b. Actual Coherence (IL), followed by
retained Contraction (NUL) on each pair, supplies the following state without
copying successful history or pooling context:

| Quantity | A | a | B | b |
| --- | --- | --- | --- | --- |
| EPI | 1/4 | 1/8 | 1/4 | 1/4 |
| Capacity | 1/2 | 1/2 | 1 | 1 |
| Pressure | 3/16 | 0 | 0 | 0 |
| Phase | 0 | 0 | 0 | 0 |
| Own word | IL,NUL | IL,NUL | IL,NUL | IL,NUL |

Initial forms are `(1/2,1/4,1/2,1/2)`, capacities `(1,1,2,2)` and A pressure
3/16. IL pressure retention is 1/2 with zero phase-locking coefficient; NUL
scale 1/2 and its shared reciprocal restore A pressure to 3/16. The explicit
default densification alias is removed before that scale is resolved. No
activity floor or reception ceiling is relaxed. The clock remains zero.

The three matched arms use actual requested UM, an explicitly noncanonical
support-only comparator adding the same unit-weight A--B edge, and no contact.
The comparator supplies no operator or grammatical credit. In the UM arm the
participant set is `(a,B)`. At zero phases, equal endpoint form and Si=0 the
existing affinity gives weight 1. With capacity synchronization 1/4 and pressure
reduction 1/4, the exact target changes are

```
nu_A' = 1/2 + (1/4)*(3/4 - 1/2) = 9/16,
p_A'  = (3/16)*(1 - 1/4)         = 9/64.
```

Forms and phases stay unchanged. The other nodes acquire neither capacity nor
pressure writes nor a UM occurrence. Both comparison arms keep A capacity 1/2
and pressure 3/16. Actual UM and the support-only arm have identical edge data.

Next, actual instantaneous Emission (AL) at B adds 1/8 in every arm, producing
B form 3/8 with its own context. Actual selected-source Reception (EN) at A,
sole source B and mixing 1/2, is admitted after UM: pressure 9/64 is below the
unchanged EN ceiling 0.15. It gives A form 5/16. In the support-only arm, the
same realized input cannot supply the missing pressure relief: pressure 3/16
rejects EN. The no-contact arm lacks both realized input and an admitted
pressure. Rejections preserve their pre-attempt states and append no EN.

Finally, actual Resonance (RA) at a reads its sole neighbor A with blend 1/2:

| Arm | A after EN attempt | a after RA | A capacity | A pressure |
| --- | --- | --- | --- | --- |
| Actual UM | 5/16 | 7/32 | 9/16 | 9/64 |
| Support only | 1/4 | 3/16 | 1/2 | 3/16 |
| No contact | 1/4 | 3/16 | 1/2 | 3/16 |

The response difference is 1/32. These dyadic values are exactly represented
in the declared branch; they are not an arbitrary binary64 exactness theorem.
RA also changes a's capacity to 9/16. The actual final target word is
IL,NUL,UM,EN versus IL,NUL in the controls. The other words are a: IL,NUL,RA;
B: IL,NUL,AL; b: IL,NUL. The admitted link and the constitutive pressure/capacity
effects together permit the stated continuation. No increased coherence score
or matching edge count substitutes for that causal distinction.

The [boundary controls](../tests/operators/test_connected_organization_coupling.py)
cover domain, collateral U3, source admission, execution paths and rollback.
These results concern one requested action and finite continuation. Persistent
joint identity, reciprocal action selection, overlapping organizations, richer
form and cross-scale recursion remain separate obligations. The
[API contract](../docs/API_CONTRACTS.md#connected-organization-coupling) specifies
the executable request without assigning a physical interpretation.

<a id="ordinary-coupling-relation-preservation"></a>
## Preserving existing relations during ordinary Coupling

The [reciprocal return](REMESH_STRUCTURE_AND_MEMORY.md#reciprocal-maintenance-boundary)
shows that ordinary UM can improve its target-participant phase differences
while moving a secondary participant across an external relation's U3 bound.
The optional `preserve_relations=True` request addresses that specific
composition gap through the existing UM proposal, merger and atomic stage.
It changes the admission predicate, not the numerical phase, capacity or
pressure law. Omitted or false requests retain the legacy action.
The enabled atomic request also retains the existing transaction's metadata
admission domain; preserving edge data does not admit arbitrary Python objects.

The initial supported domain is ordinary canonical UM on an undirected
non-multigraph, with nonempty targets and functional links disabled. Existing
self-loops and zero-weight edges count as support. Multiple targets share the
existing snapshot-rank-ordered displacement reducer. Potential-partner
creation and alternative potential scopes are separate contracts. Unsupported
domains, invalid Boolean requests and substituted execution reject rather
than silently supplying a weaker operation. The configured grammar remains
authoritative; the flag does not confer grammar credit or choose occurrence.

### The sufficient state and preservation predicate

Let `(V,E)` be the invocation-entry support and `L0` its effective UM phase
limit. Retain node identities, old edge attributes, phase inputs, flags and
this limit before preflight. Readmit the original source before committing,
so a changed validation input cannot become a later successful baseline.

From the actual target proposals define

```
W = union of every proposed phase-write node,
B = {(u,v) in E : u in W or v in W}.
```

W includes zero displacements and writes that cancel when merged. In the
bidirectional branch it includes the actual compatible secondary recipients;
in the one-way branch only target writers enter W. B includes their complete
incident support, even an old neighbor filtered from the numerical consensus.
Boundary-only endpoints remain observations for admission, not new inputs to
the UM phase consensus or capacity mean. Unrelated finite incompatible edges
outside B need not pass this local predicate. The ordinary kernel still
consumes all snapshot phases; malformed distant phase values are not promised
to be ignored.

The enabled action requires finite authoritative phases and wrapped gap at
most L0 on every relation of B initially and after the **joint merged** phase
proposal. Postchecks, monitors and optional refresh then execute through the
existing transaction. Before returning, the same original B must satisfy
`min(L0,Llive)`, where Llive is the readmitted effective current UM limit.
Support, edge attributes and node identities must remain unchanged. A widened
policy cannot relax L0; a tighter live policy is used and may pass or reject.
Changing bidirectionality cannot erase the already bound write set.

Consequently, successful return entails preservation of the admitted incident
relations at entry, proposal and returned endpoint. This is a checked finite
execution contract, not a theorem about every intermediate callback state,
continuous interpolation or later event. It supplies no capacity conservation,
bounded maintenance or self-organized selection law. Only actual targets gain
their normal own UM occurrence; secondary phase participation grants none.
The boundary contract does not make arbitrary history or metadata writes by
callbacks immutable. Any failure restores graph-owned invocation state;
external callback effects and earlier completed invocations remain separate.

### Two discriminating geometries

On the chain A--R--W, supply phases `(1/4,0,-pi/2+1/32)` and bidirectional
push 1/2 at A. The two-participant consensus is 1/8, giving A phase 3/16
and R phase 1/16. The initial external gap `pi/2-1/32` becomes
`pi/2+1/32`. Legacy ordinary UM can commit its local map. The preservation
request instead rejects the joint proposal and restores the invocation.
This three-node admission source is independent of the earlier lifecycle
experiment; no earlier trajectory needs replaying.

The accepted multiple-target case also matters. On A--R--B with R--W,
set A=1/2, B=-1/2, R=0 and W=-pi/2+1/16. Simultaneous requests at A and B
propose R displacements +1/8 and -1/8. The actual merger cancels them, so R
stays at zero and the external relation remains valid. A/B move to +/-3/8.
Rejecting each local proposal's external endpoint separately would discard
this valid joint action. The final predicate therefore belongs after the
existing merger, while initial admission still uses the original support.

The [preservation controls](../tests/operators/test_coupling_relation_preservation.py)
exercise these geometries, actual own context, public/dispatcher routing,
filtered and zero-displacement boundaries, loops/zero weights, unsupported
domains and atomic rejection of later phase/policy/support changes. Numerical
comparisons retain their finite represented-arithmetic scope. The
[API contract](../docs/API_CONTRACTS.md#ordinary-coupling-relation-preservation)
owns the callable interface and its limits.

### Evaluated scope

The 24 new finite cases and the selected ordinary, potential-partner,
connected-organization and public-word regressions resolve 292 distinct
controls. The first invocation passed 289 and failed the three positive-route
variants before UM: their fixture embedded a NetworkX graph in edge metadata,
outside the existing transaction's admitted copy domain. A separately reviewed
fixture correction replaced that object with supported cyclic dictionaries;
the three affected variants then passed. Production code and the other 289
cases were unchanged. The retained record therefore contains 295 executions,
including the three initial failures, rather than one wholly passing run.
The local records `controls-v1-result.json` and `controls-v2-result.json` in
`artifacts/coupling-boundary-20261103/` retain both attempts; their frozen
sources and independent reviews remain alongside them. These local records
are not bundled into the documentation website.

This closes the optional incident-relation contract for the declared UM
domain. It does not resolve the reciprocal return's capacity growth or prove
bounded complete maintenance. Amplification, contraction and any renewal must
compose through their actual form, capacity, pressure, phase and memory rows;
exact cancellation of capacity factors alone cannot establish that result.

<a id="acquired-lateral-edge-opportunity"></a>
## Can Coupling create a connection that gives a third NFR an action?

### Prediction from one open path

The [lateral-edge comparison](DIAGNOSTIC_AND_GRAMMAR_SCOPE.md#batch-arrival-lateral-edge)
supplied two different supports. Here all three preparations start on the
unit path A-C-B with the same A,B,C visit order. The previous B phase of
2*pi/3 lay outside A's ordinary UM phase gate. Use B at pi/12 and A and C
at zero. Use positive capacities (17/32,6,1), pressures (1/2,0,5/512),
EPI at A of 1/4 and at C of 11/32. Keep the same valid words and grammar,
seed 43, model time 1, binary64 and no flow. The two main arms differ
only in B's EPI: 1/4 (matching A) or 11/32. The third arm uses 1/4 but
disables functional-link creation for UM, restoring the common setting
before the later batch.

Measure population Si on the path and supply one exact strict ordinary
UM on A. Its only existing neighbor is C. B is the sole nonneighbor
available to its ordinary search; the caller supplies no potential partner.
Keep the default bidirectional update, capacity synchronization and pressure
relief. A and C already share phase, so their phases should stay fixed.
In all arms A should reach capacity `v=17/32+(1-17/32)/(4*pi)` and
pressure `p=(1-1/(2*pi))/2`, with all forms unchanged. The
[shared coupling kernel](../src/tnfr/operators/_coupling_stage_kernel.py)
uses the stored pre-UM Si when scoring a candidate (an absent one is rebuilt from the same stage state under the default `UM_ABSENT_SI_POLICY`; this protocol measures it first). Here A and B have
Si approximately 0.25031647 and 0.98473721 in both main arms, phase
affinity 11/12 and different form similarities. The compatibility scores
should fall on opposite sides of the unchanged 0.75854699 threshold.

| Initial B form and UM policy | Predicted A-B after UM | Predicted A action in the following batch | Predicted closing action |
| --- | --- | --- | --- |
| 1/4, usual links | New edge, weight about 0.77473 | OZ | NAV on C |
| 11/32, usual links | Absent, score about 0.73525 | NAV | None |
| 1/4, links suppressed for UM | Absent | NAV | None |

Offer the [batch-arrival law](EMISSION_EPISODES.md#batch-arrival-recipient-action)
to each actual UM successor. The selector reads phases on the realized
neighbors. The weight of the generated edge is retained. With A still
the pressure maximum and B still the capacity maximum, A's new Si should
be `alpha*v/6+23*beta/24` on the closed support, versus `alpha*v/6+beta`
on the path, about 0.24740 and 0.25503. B should execute IL and C should
execute RA during every batch. In the closed arm, OZ should deliver
`(g-1)*p*v` (about 0.07609) to aligned C on edge A-C. B now lies
inside the phase gate, but its larger capacity, phase gap and generated
edge weight keep its prospective increment below 0.05. One fresh
contribution should therefore open NAV only on C. The two open arms
should never enter the local selector. A's pressure maxima after its
different actions need not agree.

Read actual UM admission, created edges, weights, forms, phases, capacity,
pressure, words and time. Compare the two equal-form arms immediately
after UM and then the three real population traces, fresh contributions,
receiver responses and waits. B's EPI can also enter C's ordinary RA
because B and C are connected in every arm. The equal-form control
isolates the connection's role in the **additional opportunity**; equality
of C's final EPI between the unequal-form arms is not a prediction.
Stop each arm on batch return or at the first discrepancy. Freeze before
one fail-fast run with three preparations, three UM dispatches, three
batches, nine primary dispatches and at most one closing action.

### Initial acquisition stop and corrected Si reader

The first evaluator attempted to address the return from the vectorized
Si routine by a string node identifier. The returned array is indexed
by position. Its exception occurred in the first preparation before UM,
any batch or a closing response. The retained trace contains the original
path, identical initial and terminal nodal projections, empty decisions
and no operator result. No predicted response was inspected. The record
`artifacts/acquired-lateral-edge-opportunity-20261130/result.xml`
has SHA-256 `fe1da781556107af6d1f1cb81b2c7035c3c4dffd419384ced1a4f05d23b1f7ae`.
Its source archive has SHA-256
`fdd2aa543681a8cf2119b890c80ff083b9fffebd194c340353d77119236999ad`.

The corrected acquisition reads each named member's authoritative stored
Si after the same in-place measurement, as UM does. It leaves the two
main preparations, control, predictions, cut points and assertions intact.
Use a separate pre-run archive and response file. The first preparation
cost one additional diagnostic reading. All three UM actions, three
batches and their reserved responses remain unevaluated at this freeze.

### Acquired edge and response at the third member

All three UM actions committed on A. Each moved its capacity to
0.568551939787163 and its pressure to 0.4204225284540523. Forms and
phases stayed fixed during UM. Only the matching-form, links-enabled
preparation acquired A-B. Its stored edge weight was 0.7747281471131379,
the score computed from the pre-UM state. The lower-affinity preparation
scored 0.7352544629690936 and retained the two original edges.

| Preparation | New A-B edge | Fresh Si and action on A | Signal A-C | Extra action on C |
| --- | --- | --- | ---: | --- |
| Matching form | Weight 0.77472815 | 0.24740095, OZ | 0.07608626 | NAV |
| Different form | Absent | 0.25503235, NAV | 0 | None |
| Matching form, link creation suppressed during UM | Absent | 0.25503235, NAV | 0 | None |

C executed its ordinary RA in every batch. In the first preparation the
only addressed contribution raised C's pressure to 0.085851887746267.
The closing NAV then took it to 0.5962319339198634. In both open-path
controls it retained 5/512 at batch return. Model time stayed at 1.
The two matching-form preparations had equal primitive and grammatical
projections after UM. C's final EPI was 0.32882922408513476 in both,
despite their different closing responses. The different-form control
gave C a different EPI (0.33628961204256735) through its normal RA.
This identifies the new edge as the mediator of the extra occasion,
while keeping the separate direct form input to RA visible.

At fixed phase, fresh Si and source form `x=1/4`, the ideal score for
a nonnegative candidate form y is the equal-form score minus
`|y-x|/[4*(y+x+1e-9)]`. Solving the inclusive score gate predicts
acceptance for y between approximately 0.219605 and 0.284602 on this
preparation, assuming the same remaining admission conditions. Only the
two specified B forms were evaluated. The single surviving relation
lasted to batch return. Its longer maintenance, the discovery of a
partner among several candidates and the occurrence of the initial UM
are separate questions. B was the only available nonneighbor. The
[native default selector](../src/tnfr/dynamics/selectors.py) in this
study does not propose UM.

The [corrected evaluator](../tests/operators/test_acquired_lateral_edge_opportunity.py)
records all three preparations in
`artifacts/acquired-lateral-edge-opportunity-reading-20261130/result.xml`
(SHA-256 `5865093044f8da52b7c8e689bc5148d084bb3b597a95044e045af4a9ffb2a57c`).
Its pre-run source archive has SHA-256
`e6b3ce575595707a5228b9234445c33b56e3700768e1346e15a57c6bc813e073`.

<a id="acquired-coupling-eligibility"></a>
## Can native actions acquire eligibility for a new edge?

### Prospective protocol

Start two fresh preparations on the unit path A-C-B, in A,B,C visit order.
Use the preceding study's seed (43), initial operator words, empty inboxes,
zero waits, model time 1 and ordinary grammar. Use binary64 and no flow.
In A,B,C order set phases to (0, pi/12, 0), capacities to (17/32, 6, 1),
pressures to (1/32, 1/2, 5/512) and forms to (1/4, 25/64, z). Vary
only the mediator's form z, taking 1/2 or 1/4. B is A's only nonneighbor.

Read fresh population Si and calculate the prospective A-B score without
executing UM. Then supply one ordinary fresh batch of the batch-arrival law.
Predict the same chosen word in both preparations, RA at A, IL at B and RA
at C, with no delivery or extra local action. A sees only C when it executes
RA. Its successor form should be `x = 1/4 + (z-1/4)/(2*pi)`; B should
retain 25/64. C's RA should leave its phase at 1/96. Refresh Si on each
successor, then supply one ordinary strict UM at A with the default link
search and no named partner. Record the actual edge and its stored weight.

UM scores a potential link using fresh stored Si and the phases proposed
by UM on its current neighborhood. At entry A and C have the same phase.
On the successor UM should propose phase `1/[192*(pi+1)]` at A, while
B keeps pi/12. At the inclusive threshold 0.7585469929947761 predict an
initial score of 0.748089 for both arms. After the batch predict 0.765571
and an A-B edge for z=1/2, and 0.747743 and an open path for z=1/4.
Substituting A's initial form in the successor score should recover the
control value. Retain the named members' forms, decisions, grammar history,
clock, graph support and score at each relevant cut. The two preparations,
two batches and two supplied UM offers exhaust the acquisition budget.
The occurrence of the UM offer is outside this comparison.

### Where the new eligibility came from

Both paths started with A-B absent and below threshold. Both executed
RA, IL and RA in visit order, with all three choices accepted by the
grammar. At batch return the path still had its two original edges.
There were no OZ deliveries, extra receiver decisions or clock advances.

| Initial EPI of C | A-B score at entry | EPI of A after RA | A-B score for UM after batch | Result of UM at A |
| ---: | ---: | ---: | ---: | --- |
| 1/2 | 0.7480889452 | 0.2897887358 | 0.7655710372 | New edge, weight 0.7655710372 |
| 1/4 | 0.7480889452 | 0.2500000000 | 0.7477426021 | Path retained |

The threshold was 0.7585469930. B retained EPI 25/64. At the UM offer
the fresh sense indices at A and B were 0.3033936221 and 0.9270449447
in both paths. Both UM proposals moved A to phase 0.0012575677 while
B kept pi/12. Replacing only A's successor EPI by its entry value in
the first score gives 0.7477426021, exactly the control score in this
run. C's form thus entered A's RA and changed A's compatibility with
its nonneighbor B. The kernel committed that edge at the supplied UM
opportunity under the same defaults in both arms.

For initial C form `z` between 1/4 and 1/2, holding the measured
phase and Si terms, the path, and the same admitted RA, IL, RA branches,
the ideal score is `K - (b-x)/[4*(b+x+1e-9)]`, the form term of the
[three-term link score](STRUCTURAL_OPERATORS.md#81-coupling-um) with the other two held. Here `b=25/64`,
`x=1/4+(z-1/4)/(2*pi)` and `K=0.8026206508018711` is the score
for equal endpoint forms at these phase and Si values. Throughout the
interval `x<b`, and the score increases strictly with z. With
`D=4*(K-threshold)`, solving the inclusive gate gives
`x >= [b*(1-D)-D*1e-9]/(1+D)`, or approximately `z >= 0.39788629`.
This is a conditional algebraic boundary. Only the two endpoint preparations
were executed. It gives no decision about the last bit at the rounded root.

The [two-case evaluator](../tests/operators/test_acquired_coupling_eligibility.py)
retains the native decisions, sense readings and through-UM states in
`artifacts/acquired-coupling-eligibility-20261130/result.xml`
(SHA-256 `01ea5bebf9a8a49e1006c62677b21f5541a6912b84e6c634df2c486962fb94ab`).
Its pre-run source archive has SHA-256
`84794716ad5ffe8801ed5223a8750e680dac8fe05be285ff106b7109db0c6d56`.

<a id="coupling-crossing-cuts"></a>
## Which action first makes the edge available, and to whom?

### Prospective comparison

Use the preceding unit path A-C-B, seed 43, strict default selector and
grammar, stored pressure, binary64, zero entry waits and model time 1.
Retain the capacities, pressures, phases, initial words and visit order.
In the acquisition path use initial EPI (1/4, 25/64, 1/2) in A,B,C order.
In the comparison path use (y, 25/64, y), where `y=1/4+1/(8*pi)`.
The two changes in the control preserve the final A-B form inputs while
removing the initial form difference between A and its only neighbor C.

Supply one native batch per path. Observe entry and the committed states
after each of its three visits. At each cut measure fresh Si on detached
state and read two separate ordinary, strict, singleton UM proposals.
One has source A and candidate B, the other source B and candidate A.
Each source would synchronize with its current neighbor C. Use the
ordinary final proposed phases, including movement of the source,
when scoring the missing edge. Check both the source's grammar and
operator preconditions and the kernel's final link admission. Refreshing
Si for these observations must leave the live selector's batch readings
intact. No UM executes in either path.

Predict the native choices RA at A, IL at B and RA at C, once per path.
For the acquisition path predict the following directional scores against
the inclusive threshold 0.7585469930. The phase proposals can differ by
direction even though both refer to one undirected edge.

| Observation cut | UM at A | UM at B | Predicted sources admitting the edge |
| --- | ---: | ---: | --- |
| Entry | 0.74809 | 0.75312 | Neither |
| After A's RA | 0.76659 | 0.77162 | A and B |
| After B's IL | 0.76567 | 0.77070 | A and B |
| After C's RA | 0.76557 | 0.77020 | A and B |

In the control predict both sources already admit the edge at entry and
continue to admit it at all three subsequent cuts. At exit compare the
two paths' endpoint forms, fresh Si, proposed phases and scores in each
direction. C's own EPI need not match. Distinguish an actual first crossing
from an already high score. Count sources admitted to request the same
edge separately from the action at which eligibility changes. An unchanged
path and operator histories containing only the native choices are required.
Budget two preparations, two batches, eight cuts and sixteen directional
proposal readings in a single fail-fast acquisition.

### One action acquired two admissible sources

In the acquisition path the first crossing occurred at A's RA. B had yet
to act. A's form had moved from 0.25 to 0.2897887357729738. The control
started eligible at both ends. The eight detached cuts gave these ordinary
UM proposal scores (threshold 0.7585469929947761).

| Actual cut | Acquisition, from A | Acquisition, from B | Control, from A | Control, from B |
| --- | ---: | ---: | ---: | ---: |
| Entry | 0.74808895 | 0.75311922 | 0.76591738 | 0.77094765 |
| After A's RA | 0.76658546 | 0.77161573 | 0.76658546 | 0.77161573 |
| After B's IL | 0.76567453 | 0.77070480 | 0.76567453 | 0.77070480 |
| After C's RA | 0.76557104 | 0.77020101 | 0.76557104 | 0.77020101 |

All sixteen prospective source requests passed the live grammar and UM
preconditions on their detached cuts. At acquisition entry neither
proposal admitted an edge. At the other seven cuts both proposals did.
After A's RA the two preparations agreed exactly, in recorded binary64,
on all three fresh Si values and on all recorded fields of both directional
proposals. The same agreement held at the two later cuts. Their remaining
states differed, including C's form at exit (0.47456813 and 0.29781303).
Consequently a decision based only on those current UM observations cannot
distinguish recent acquisition from prior eligibility. A previous cut or
other evidence of change would be needed to make that distinction.

The two source scores need not coincide for one undirected edge. On this
short phase arc let a, b, c be the phases of A, B, C, with a ≤ c ≤ b,
and let `h=1/(pi+1)` be the UM phase gain. Each putative source moves
toward the midpoint of its own phase and C's. The EPI and Si terms are
symmetric in A and B. Subtracting the two phase contributions gives
`score_from_B - score_from_A = h*(a+b-2*c)/(4*pi)`. It is positive in
all four cuts. Eligibility alone therefore supplied two possible sources
even though one committed action caused the crossing. Both live paths
retained only A-C and C-B, with model time 1 and the native word RA, IL, RA.

The [evaluator](../tests/operators/test_coupling_crossing_cuts.py)
captured each committed state after native form-history cleanup.
Its [detached observer](../tests/operators/_coupling_candidate_observation.py)
used the ordinary UM proposal and final phase merge in both directions.
The responses are in `artifacts/coupling-crossing-cuts-20261130/result.xml`
(SHA-256 `a0fd2432d944e9bd8ce6d0581a4ec047474e775f1d9e78d01822a7d53c69ea86`).
The pre-run source archive has SHA-256
`d20c55e650c4a01596d8727db668878cd1ec65a3979dd7b305c5249d9449b865`.

<a id="coupling-local-information"></a>
## Can the only admissible source detect its opportunity locally?

### Prospective comparison

Use two fresh unit paths A-C-B, ordered A,B,C, with seed 43 and model
time 1. Keep the preceding strict native batch law, scalar binary64,
empty inboxes, zero entry waits, initial words, phases (0, pi/12, 0),
capacities (17/32, 6, 1) and stored pressures (1/32, 1/2, 5/512).
Fix EPI at B and C at 25/64 and 11/32. Change only A's initial EPI,
taking 1/4 or 15/64. A is outside B's neighborhood.

Declare B's observation before evaluating either batch. Read the scalar
form and its kind, phase, capacity, pressure, stored Si, grammatical state
(word, step, U2 debt and prior coherence), OZ inbox and waits at B and C.
Include B's incident edge and its weight, the model clock, and the default
selector's inputs at B. Keep its actual native decision trace separate
from a fresh detached reading. Include the pressure/acceleration normalizers,
their effective divisors, selector thresholds, and the Si weights and
population capacity/pressure normalizers. These population summaries are
also available to the comparison. Exclude the distant candidate's own
state and the link proposal from this observation. Read the proposal on
an independent detached copy as the outcome to be explained.

Predict RA at A, IL at B and RA at C. Observe the same cut points as in the
preceding study, at entry and just after each committed visit. At entry
and after A's RA read the ordinary UM proposals from both A and B,
including grammar, preconditions, final proposed phases and edge scores.
At entry neither preparation should admit the edge. After A's RA the
predicted scores are (0.75570, 0.76073) for the higher A form and
(0.74960, 0.75463) for the lower A form. At threshold 0.75855 this gives
B as the sole source in the first arm and zero sources in the second.

Predict exact equality of the declared B observations between arms through
B's IL, and equality of the actual B choice. At the last cut compare
C's EPI. With `rho=1/(2*pi)`, A's RA retains a fraction `1-rho` of
the initial A form difference 1/64. C's later RA reads the mean of A
and B, hence its predicted EPI difference is `rho*(1-rho)/128`.
Both paths must retain their two edges and their native operator words.
Budget two batches, eight local observations and eight directional UM
proposal reads across the first two cuts per path. No UM executes.

### A unique source before the change reaches its neighborhood

Both paths began below the threshold 0.7585469930. Each committed RA at A,
IL at B and RA at C. The detached UM reads gave the following scores.

| Initial EPI at A | Entry, from A | Entry, from B | After A's RA, from A | After A's RA, from B | Sources admitting A-B after A's RA |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1/4 | 0.74808895 | 0.75311922 | 0.75569631 | 0.76072658 | B only |
| 15/64 | 0.74046699 | 0.74549726 | 0.74960301 | 0.75463328 | None |

All eight requests passed the grammar and operator preconditions on the
detached cuts. At entry, after A's RA, and after B's IL, the [declared
observation of B and C](../tests/operators/_coupling_local_observation.py)
was exactly equal between paths. The decision actually consumed by B also
matched. Its selector read (Si, normalized pressure, normalized acceleration)
= (0.9264376577, 1, 0) and chose IL in both. No OZ delivery occurred;
both paths kept their two original edges and model time 1.

At the cut just after A's RA the two paths thus have the same declared
observation history and opposite answers to whether B can create A-B on
an offered UM. Any deterministic rule given only that history must give the
same answer for both. The UM proposal can distinguish them because it
reads the candidate A at distance two. This is a limit on the declared
observation at that cut.

At batch return the sole difference in the two declared observations was
C's EPI, 0.3412071636420923 versus 0.34016165858598835. Their difference,
0.001045505056103957, agrees with `rho*(1-rho)/128`. With B's form
`b=25/64` unchanged, two compatible equally weighted neighbors and no
clipping, C's RA obeys `q=(1-rho)*z+rho*(a+b)/2` in real arithmetic.
Here z and q are C's forms before and after its RA, and a is A's form
after its earlier RA. An observer retaining z can therefore reconstruct
`a=2*(q-(1-rho)*z)/rho-b`. Applied retrospectively to the two recorded
paths, the absolute errors against the engine's stored A forms were at
most 2.23e-16. B's IL preceded the availability of q. This inversion uses
the declared topology and mixing row and recovers the form term alone.

The [two-path evaluator](../tests/operators/test_coupling_local_information.py)
retains the eight local observations, the eight directional reads and the
actual native decisions in `artifacts/coupling-local-information-20261130/result.xml`
(SHA-256 `da08eed87b04df0b2df080cc5363a49bafbd1d3397b85280c1a30c965e10805e`).
The pre-run source archive has SHA-256
`e1fa840666ab7203f7ba4fe72c598c02022f29f6de062812f66bca9629932f20`.

<a id="delayed-coupling-information"></a>
## Remembering a neighbor's earlier form

### Prospective recognition test

Use the authenticated 1/4 arm above as the reference. Supply one new
batch on the same open unit path, seed 43, model time 1, words, waits
and scalar binary64 law. Change the initial A and C forms to 15/64 and
`0x1.61411cd31417fp-2`. The latter is the binary64 choice around the
real-valued compensation of C's final mixture. Predict the common final
C form 0.3412071636420923 and equality of the entire declared terminal
B observation. Retain the four native cuts. Use the earlier C reading
when B has just committed IL, before C's RA. On the newly prepared path
request only two detached UM proposals just after A's RA, after both local
decodings are fixed. No UM executes. Predict the new A and B scores
0.74969525 and 0.75472552. Neither should reach 0.7585469929947761.

For both preparations decode A's earlier form from the local readings
`z,q,b` using the preceding inverse row. Before evaluation fix the
common non-form part of B's earlier score to 0.5586653477122829 from
the reference phase separation and fresh endpoint Si. Add the ordinary
form term `(1-abs(a-b)/(abs(a)+abs(b)+1e-9))/4` to predict the earlier
score. Reserve candidate A's actual state and UM read for verification.
Predict opposite decisions with margins greater than 0.002 on the
positive side and 0.003 on the negative side. Require form and score
absolute errors below `2**-49`. One retained reading and one new batch
test this particular pair; the earlier cut is the object of recognition.

The new batch returned exactly the same full terminal observation at B as
the retained reference. In both, C's final EPI was 0.3412071636420923.
The two readings reconstructed B's earlier scores as 0.7607265810723980
and 0.7547255228019386. The kernel agreed within 2e-16. A terminal
observer could therefore assign the same answer to two different earlier
conditions. The inverse uses common phase and Si calibration.

An additional comparison of the existing records eliminates a second
shortcut. The retained negative path shares the positive path's earlier C
reading, while the new negative path shares its later reading. With B's
form fixed, neither single scalar can classify all three paths.

| Path | C when B acted | C at batch return | Earlier B score from the kernel | Could B create the edge then? |
| --- | ---: | ---: | ---: | --- |
| Retained positive | 0.3437500000 | 0.3412071636 | 0.76072658 | Yes |
| Retained negative | 0.3437500000 | 0.3401616586 | 0.75463328 | No |
| New matched terminal | 0.3449749473 | 0.3412071636 | 0.75472552 | No |

The [delayed recognition evaluator](../tests/operators/test_delayed_coupling_information.py)
used the authenticated local reference without rerunning it. The new
response is in `artifacts/delayed-coupling-information-20261130/result.xml`
(SHA-256 `5b4a1d11cf10862127e0523c74f6b29c8a95056071a25b7652bee4ae128c9663`).
Its pre-run source archive has SHA-256
`281af6dda129b48aab3fff695d7965c7526fb8c0070c01b31a4521e4be13b1cb`.

<a id="delayed-coupling-action"></a>
## Can a node use its own stored sample to request Coupling?

### Prospective policy and controls

Test an explicit one-batch research policy on the same three-node path.
At batch entry each leaf samples its sole neighbor and holds the reading
in its own transient register. In the memory ablation it receives no
register. A supplied native batch follows, unchanged. Upon successful
return, a leaf that executed IL before its neighbor's RA may compare the
earlier sample, the new neighbor form and its own unchanged form. This
observing and scheduling rule is an additional assumption. The decoder
uses the previously frozen non-form term 0.5586653477122829 and the
ordinary threshold. It receives no remote form, candidate score or arm
identifier. Both leaves follow the same rule. The event scheduler checks
the completed three visits, RA at the opposite leaf, IL at the potential
reader and RA at the center. This global schedule check is explicit.

A positive delayed reading requests one present-state check. Only a
fresh ordinary UM proposal admitting the new edge, including grammar,
preconditions and fresh Si, may commit one strict singleton UM. The
ordinary operator supplies candidate search. Each register expires
when the invocation ends. Timing is measured in operator visits at model
time 1. The supplied batch and calibrated parameters remain external inputs.

| Initial A, C forms | Memory | Earlier B score predicted | Expected action at batch return |
| --- | --- | ---: | --- |
| 1/4, 11/32 | Enabled | 0.76072658 | B creates A-B, current weight about 0.75931186 |
| 15/64, compensated C as above | Enabled | 0.75472552 | Abstain after recognition |
| 1/4, 11/32 | Disabled | Unavailable | Abstain for lack of the sample |
| 63/256, 11/32 | Enabled | 0.75922627 | Abstain on present admission, score about 0.75781155 |

The last path tests whether an opportunity can expire during the delay.
Preserve the actual word, memory ownership, clock, edge support and
source of the request. The first arm adds UM to B's word only. The three
controls must preserve the open path and their ordinary native words.
Freeze four independent preparations, four supplied batches, at most one
committed UM and a detached confirmation of the expired score. No iteration.

### A stored form changed which operator executed

The [research policy](../src/tnfr/research/delayed_coupling.py) ran four
batches. In the three memory-enabled paths, the trace observed a
neighbor-bound sample on each leaf through all three native dispatches.
On the matched positive path with memory disabled, all three native
states matched the enabled run before the closing decision.

| Preparation | Remembered earlier B score | Current UM score checked | Result at B |
| --- | ---: | ---: | --- |
| Eligible, memory enabled | 0.7607265811 | 0.7593118589 | UM committed; new A-B edge |
| Same final local observation, negative history | 0.7547255228 | — | No request |
| Positive path, memory disabled | — | — | No request |
| Earlier opportunity expired | 0.7592262695 | 0.7578115473 | Request declined; path retained |

A dash means the policy abstained before a current proposal was needed.
The inclusive threshold was 0.7585469930. The positive B word ended in
IL, UM; the three controls ended in IL. The positive edge had exactly the
weight returned by the current UM kernel. The expired preparation passed
the current grammar and preconditions, but failed the edge affinity gate.
After all four returns the registers were empty, the model clock remained
at 1 and both original edges still had unit weight.

This is a constructive sufficiency result for an explicitly programmed
policy. It supplies the sampling window, the completed visit pattern and
a calibrated phase/Si term. The register and its comparisons live on a
declared three-node path. The actual UM still inspects its nonneighbor
through the ordinary search after the local request. The default selector
alone chose RA, IL and RA. Formation of the sampling rule, local access to
the calibration, and ongoing maintenance of the edge remain open.
The [bibliographic rationale](BIBLIOGRAPHIC_METHODS.md#bibliographic-receiver-memory)
distinguishes detecting the past event from acting in the present.

The [four-arm evaluator](../tests/operators/test_delayed_coupling_action.py)
retains the states, per-node samples, decisions, edges and abstentions in
`artifacts/delayed-coupling-action-20261130/result.xml`
(SHA-256 `423f2f1d2fd3634769051d9a6597016888018e3692bac26ec2eae2f23416331e`).
The pre-run source archive has SHA-256
`0d2af77c980153a7c12702eca587314c3c0338305a70a1cf473c9322fcca5968`.

<a id="delayed-coupling-hidden-capacity"></a>
## What does the supplied calibration tell the leaf?

### Prospective hidden-capacity contrast

Use the preceding positive path and opt-in law. Keep the forms
(1/4, 25/64, 11/32), phases (0, pi/12, 0), pressures
(1/32, 1/2, 5/512), capacities of B and C (6 and 1), initial words,
zero waits, graph order A,B,C, seed 43 and clock 1. Keep the memory
enabled and the earlier non-form term at 0.5586653477122829. Supply
one new batch, changing only A's initial capacity from 17/32 to 13/32.
Use the archived `unique` local-information and `acquired` action records
as complementary observations of the higher-capacity preparation. First
join them at entry and the three post-dispatch cuts by matching the full
recorded primitive/grammar state, waits, clock, word and native decisions
where available. The later edge commit lies outside these joined cuts.

At the same four cuts compare the declared B/C local observation,
including their stored and fresh Si and the population normalizers.
At the post-dispatch cuts include the live transient samples and B's
actual selection and grammar at its visit. Keep the whole-graph
observations for outcome verification separate from what B can see.
On detached cuts after A and after C, read the ordinary UM candidates
from A and B. Use the retained early B proposal and the retained actual
edge weight at the later cut as the reference scores.

Predict the same RA, IL, RA word. A's RA multiplies its capacity by
`k=1+1/(8*pi)`. B remains the population capacity maximum 6. The
two preparations should differ in A's fresh Si by `alpha*k*(1/8)/6`.
On this branch Si_A is below Si_B, so B's true link score should drop
by one fourth of that amount at each cut. Predict 0.75661862 after A
and 0.75520390 after C, both below the inclusive threshold 0.75854699.
The local history and the calibrated request should match the reference
until current admission checks the remote candidate. Predict a declined
request, an unchanged open path and empty registers on return. Budget
one new opt-in batch, four local observations, four detached directional
proposal reads and one present-state revalidation. No additional UM is
scheduled.

### Identical local histories, different correct decisions

All four declared B/C observations agreed exactly between capacities.
B's actual native decision, the contents of its transient register and
the locally reconstructed A form (0.26492077591486496) also agreed.
The lower-capacity A executed the same RA and retained the same form
and phase. Its fresh Si fell by 0.0164318462. B's calibrated rule
requested a current check with the same inferred score in both arms.

| Initial capacity at A | Inferred earlier B score | True B score after A | True B score at return | Outcome at B |
| ---: | ---: | ---: | ---: | --- |
| 17/32 | 0.76072658 | 0.76072658 | 0.75931186 | UM created A-B |
| 13/32 | 0.76072658 | 0.75661862 | 0.75520390 | Request declined |

The threshold was 0.75854699. An earlier opportunity had never opened
in the new arm. Its ordinary UM still passed grammar and preconditions
on both detached B reads; the edge score ruled it out. Revalidation
protected the graph even though the historical estimate was too high.
Any deterministic classifier using only the shared B history must give
the same historical answer in these two cases.

With the same RA/IL branches, unsaturated Si terms, capacity maximum
6 and `Si_A < Si_B`, the score is affine in A's initial capacity v at
either cut, with slope `alpha*k/24 = 0.03286369245`. Solving against the
two high-capacity scores gives critical initial capacities about
0.46492793 after A and 0.50797611 after C. Within those hypotheses
the interval between the critical values admits an earlier opportunity
that expires by return. These boundaries come from the kernel on this
family; only 13/32 and 17/32 entered the comparison.

The [hidden-capacity evaluator](../tests/operators/test_delayed_coupling_hidden_capacity.py)
retains its local histories and independent proposal readings in
`artifacts/delayed-coupling-hidden-capacity-20261130/result.xml`
(SHA-256 `d50b66d7b17e7d0ed146a8699c82dea0cacb471dcd5761596267f5cfc00416bc`).
The pre-run source archive has SHA-256
`c09ab6076d0533a4bc5e43aa15d88b59e09472e5823cbaa675cc5d0db8c8b617`.

<a id="mediator-coupling-capacity-readout"></a>
## Can an action on C make the remote capacity observable at B?

### Prospective operational readout

Prepare four fresh A-C-B paths using the same initial forms, phases,
pressures, words, visits, waits, clock and seed as the hidden-capacity
contrast. Cross the two initial capacities of A (17/32 and 13/32) with
the presence or absence of capacity synchronization during a subsequent
UM at C. First run the ordinary native RA, IL, RA batch. Then supply one
strict singleton UM at C, with all its ordinary neighbors and no named
partner. Set `UM_SYNC_VF=False` only for the two disabled probes. C is
already adjacent to A and B; predict two unit edges throughout. No B
memory controller or closing UM at B is installed.

When both neighbors participate in the short-arc branch, C's UM writes
`vC_after = vC_before + sigma*((vA+vB)/2-vC_before)`.
For the native `sigma=1/(4*pi)`, predict C capacities 1.2177562027 and
1.2125847178. A reader given C before and after, and B's own capacity,
can invert this row for A's post-RA capacity. With synchronization
disabled predict no capacity change, identical declared B/C projections
across the two disabled arms, and abstention by the inverse.

Recover the earlier distant EPI from C's form change in RA. Recover
A's phase from the same action on the short arc: if C moves from c to
c' under gain g, the neighbor mean is `c+(c'-c)/g`; double the mean and
subtract B's phase. Use B/C's early readings, the earlier population
normalizers, Si weights and the declared A pressure 1/32 to compute
Si_A and B's earlier score. No reference non-form term, answer label
or candidate reading is an input. Use the pre-probe phases for this
historical question since UM at C itself changes phases.

Predict earlier B scores 0.76072658 and 0.75661862, on opposite sides of
0.75854699, with the same early truth in the disabled controls. Compare
to two independent detached ordinary proposals after A per preparation.
Budget four fresh batches and four supplied UM actions on C, eight
detached directional proposals, and no other actions. This tests a reader
of B-local measurements after an intervention, including its disabled
control. The source of the intervention is supplied.

### Capacity, score and the role of synchronization

All four batches executed RA, IL, RA. C then committed UM with its two
existing neighbors. Both original unit edges remained and the clock
stayed at 1. The B/C projections were identical across all four runs
through C's RA. The first local distinction between the capacities
appeared after C's UM, and only when capacity synchronization was active.

| Initial A capacity | Sync at C | Observed C capacity after UM | Decoded post-RA A capacity | Decoded earlier B score | Kernel verdict at the earlier cut |
| ---: | --- | ---: | ---: | ---: | --- |
| 17/32 | On | 1.21775620 | 0.55238777 | 0.76072658 | Eligible |
| 13/32 | On | 1.21258472 | 0.42241417 | 0.75661862 | Ineligible |
| 17/32 | Off | 1.03978874 | Undetermined | Undetermined | Eligible |
| 13/32 | Off | 1.03978874 | Undetermined | Undetermined | Ineligible |

With synchronization, the two local predictions were fixed before reading
the reserved directional proposals. The maximum absolute errors were
2.67e-15 in capacity and 2.23e-16 in score. The RA inversion gave the
same A form (0.2649207759) and phase (zero) in both cases. With
synchronization disabled the two final local projections agreed exactly.
Equal outputs then admit different hidden capacities and opposite earlier
decisions. The action at C is an intervention that also changes phases;
the recovered score concerns the cut after A's RA, before that intervention.
The prediction used an observer of B-local data, common population summaries,
the supplied schedule and A's prepared pressure. B did not choose the probe
or subsequently execute UM in these four paths.

The pressure value is needed to recover the exact score. In these two cases
its allowed range already suffices for the **decision** once capacity has
been recovered. Conditional on A's observed, accepted default RA base
choice, its normalized pressure r at batch entry satisfies `0 <= r <= 0.133`.
The pressure and its population maximum remain fixed at the early cut.
The recovered Si_A stays below Si_B on this interval, so the
score decreases linearly with r with slope `-gamma/4`. Substituting the
endpoints in the score gives bounds of approximately [0.75969905, 0.76163751]
for 17/32 and [0.75559109, 0.75752955] for 13/32. The threshold is
0.75854699. These are analytical bounds under the observed selection
branch and the same EPI, phase and capacity rows, not additional runs.

The [four-path evaluator](../tests/operators/test_mediator_coupling_capacity_readout.py)
records its local inputs, each estimate and independent kernel verdict in
`artifacts/mediator-coupling-capacity-readout-20261130/result.xml`
(SHA-256 `460ee58368974a88f610940744e7a230b906d829cd820f4556099678fe315ba5`).
The pre-run source archive has SHA-256
`1480db87b405d1609c461d957f127a7ca4a65d6648fd749b669b4e5bbbf55f82`.

<a id="mediator-pressure-readout"></a>
## Can a second Resonance reading reveal pressure at the distant node?

### Prospective comparison

Prepare four fresh A–C–B paths as in the capacity experiment above, with
initial capacity 15/32 at A. Cross two hidden A pressures (1/32 and 3/64)
with two durations (0 and 1/16). Keep the same node order, initial words,
seed 43, binary64 arithmetic, ordinary native batch and strict Coupling
(UM) offered at C. B observes itself and C, with the same supplied
population summaries and public coefficients as before. The question
concerns B's eligibility for an ordinary UM immediately after A's first
Resonance (RA). Hold the true A state and the directional UM proposals at
that earlier cut apart from the reader.

After C's UM, apply the shared classical nodal integrator
`update_epi_via_nodal_equation` with Euler, one worker and start time 1.
Use the stored pressures and capacities on all three nodes, built-in zero
forcing, no pressure refresh and hard form bounds [-1,1]. For positive
duration the one solver step advances the structural clock to 17/16.
With duration zero the same entry point performs no update. Then offer
one exact strict RA at C at the resulting time. All jumps take zero time.
Check the two neighbors' U3 admission, the actual scalar RA form row,
the unchanged distant capacity and pressure over the flow and that all
three endpoints lie inside the bounds and satisfy the unforced row.

For either RA at C let `z` and `q` be C's forms immediately before and
after it, and `b` B's form immediately before it. Both neighbors must
participate with equal weight. With the ordinary coefficient
`rho=1/(2*pi)`, the inverse is `x_A=2*(q-(1-rho)*z)/rho-b`.
Use B's and C's *new* forms for the second inverse. The first RA also
reveals the earlier A phase on the admitted short arc. The intervening
UM gives the held capacity `v_A` from C's capacity change and B's
capacity, as above. For positive elapsed time `h`, predict
`p_A=(x_A_second-x_A_first)/(h*v_A)`. At zero duration this difference
cannot identify pressure. The reader must abstain from reporting pressure,
score and verdict there.

Predict matching B/C observations across pressures up to the second RA
at either duration. After that RA the zero-duration observations should
still match despite opposite earlier verdicts. At positive duration the
larger pressure should raise the final C form by about 0.00003787709
relative to the smaller pressure. Use the reconstructed pressure and
the earlier local data to predict B's historical scores 0.75867260
and 0.75821714, respectively, against 0.75854699. Compare the sealed
positive-duration predictions with the ordinary proposals. Allow
absolute error 2e-12 for pressure and 2e-13 for score. The budget is
four native batches, four supplied UM and four further RA at C, two
positive steps, two zero controls, and eight detached earlier proposals.
B executes no UM in this experiment.

### Measured pressure and the time of the decision

All four paths followed the specified sequence. At equal duration the
first five B/C observation cuts matched across pressures, up to and
including the end of the flow. At time 17/16 the second RA produced the first
local difference. C's final EPI was 0.3471326952 at the lower pressure
and 0.3471705723 at the higher one. The contrast was 0.000037877086732.
At zero duration all six cuts matched exactly across pressures, including
C's final EPI of 0.3390690323. Each RA at C admitted both neighbors
under U3. All three scalar flow endpoints satisfied their unclipped
rows with zero recorded binary64 residual. The unit path was preserved.

| Elapsed time | Pressure held at A | Pressure from the B/C readings | Earlier B score from those readings | Earlier edge eligible in the kernel |
| ---: | ---: | ---: | ---: | --- |
| 1/16 | 1/32 | 0.0312500000 | 0.7586726003 | Yes |
| 1/16 | 3/64 | 0.0468750000 | 0.7582171350 | No |
| 0 | 1/32 | Undetermined | Undetermined | Yes |
| 0 | 3/64 | Undetermined | Undetermined | No |

All four local answers were fixed before opening any remote state or
candidate proposal. The held capacity inferred from C's UM was
0.4874009699. At positive duration the largest absolute pressure error
was below 7.2e-15, and both scores agreed with the independent ordinary
UM proposals within 3.4e-16. The controls give a stricter conclusion than
a failed inversion alone. Any deterministic reader of the specified
zero-duration histories receives the same input in two cases with
opposite correct labels.

On this branch the pressure difference changes the final C form by
`(rho/2)*h*v_A*(p_high-p_low)`, since B's and C's pre-RA forms match
across pressures. The coefficient is about 0.002424 at h=1/16 and
vanishes at h=0. This explains both the small measured signal and its
disappearance in the control. Identifying pressure uses the independent
capacity reading, the supplied structural clock, fixed pressures and
zero forcing. Whether this accuracy survives observation noise is open.

The score describes the cut just after A's initial RA. In the lower-pressure
case the [previously derived capacity boundaries](#delayed-coupling-hidden-capacity)
place 15/32 above the early threshold and below the batch-return threshold.
That opportunity had already expired before C's UM. This timing conclusion
uses the earlier conditional calculation. The new experiment measured
the earlier verdict, with externally supplied visits and no UM at B.

The [four-path evaluator](../tests/operators/test_mediator_pressure_readout.py)
retained the six local cuts, the predictions, the distant flow rows and the
independent earlier proposals in
`artifacts/mediator-pressure-readout-20261130/result.xml` (SHA-256
`8ca430f6dd6eff8cf8e0594843b26bbaba18b1b22c635b952096bff56a5732f9`).
The pre-run source archive has SHA-256
`7dcf2ab623f30f061ba97cdd8893b654da7dc619da2a61d0a2c10d190d7e2043`.

<a id="resonance-coupling-response"></a>
## Can a leaf's own Resonance give it an occasion for Coupling?

### Prospective law and controls

Use the [eligibility acquisition preparation](#acquired-coupling-eligibility)
on the open unit path A–C–B. A fresh native batch visits A, B and C
in that order. Use seed 43, binary64, initial clock 1, zero waits and
empty inboxes. In visit order, use initial forms (1/4, 25/64, z), phases
(0, pi/12, 0), capacities (17/32, 6, 1) and stored pressures
(1/32, 1/2, 5/512). The strict default selector reads fresh population
Si. Predict native Resonance (RA), Coherence (IL), RA, with no arrivals,
extra receiver visits or flow.

Supply a one-shot response rule to both degree-one nodes. During its own
admitted RA, a leaf compares its signed scalar EPI immediately before
and after the actual dispatch. Any represented change qualifies, in
either direction. Only a completed batch can release the request. A
unique qualifying leaf requests ordinary singleton Coupling (UM) at
return. Disable the response in one matched preparation. The rule has
no form-change threshold to fit and consumes no remote EPI, candidate
identity or compatibility score. After the request the engine refreshes
population Si and applies its ordinary grammar, preconditions, U3
and functional-link search. Below-threshold affinity can leave the
edge absent even when UM executes on the source and moves its existing
neighbor's phase. If two leaves qualify, retain their identities and
dispatch neither request. A grammar or precondition veto leaves the
completed batch intact. Neither veto is predicted in the two requested
arms.

| Initial C form z | Local response | Predicted change in A's EPI during RA | Request at return | Expected result of ordinary UM |
| ---: | --- | ---: | --- | --- |
| 1/2 | Enabled | +0.0397887358 | A | New A–B edge, weight 0.76557104 |
| 1/4 | Enabled | 0 | None | No UM |
| 11/32 | Enabled | +0.0149207759 | A | UM executes, projected affinity 0.75468188 leaves the path open |
| 1/2 | Disabled | +0.0397887358 | None | No UM |

For the two requests, predict A's form just after RA from
`x_A=1/4+(z-1/4)/(2*pi)`. With B unchanged, use the earlier
post-batch affinity formula and compare to the inclusive threshold
0.75854699. Record the actual live candidate score only if UM was
requested. In the two high-z paths compare all three dispatch cuts,
the batch-return state and the subsequent histories. Keep the two
original unit edges in every arm. Allow four independent batches and
at most two ordinary UM executions, two live candidate readings and no
detached proposals, new visits, retries or elapsed time. The batch,
delay to return and local response law are supplied premises.

### Two requests, two different effects

The four native batches committed RA at A, IL at B and RA at C.
All visits and both closing UM executions occurred at clock 1.
The two strong-change paths matched at every recorded native cut,
including the signed forms, grammar histories, stored Si and support.
Enabling the response then added UM to A's own word and created A–B.
With the response disabled, both original edges remained and A's word
ended in RA. The enabled rule also stayed silent when A's own RA
preserved its form, even though C subsequently changed its form.

| Initial C form | Response | Measured change at A during RA | Requester | UM executed | A–B at return from the response |
| ---: | --- | ---: | --- | --- | --- |
| 1/2 | On | +0.0397887358 | A | Yes | Created, weight 0.7655710372 |
| 1/4 | On | 0 | None | No | Absent |
| 11/32 | On | +0.0149207759 | A | Yes | Absent, candidate scored 0.7546818842 |
| 1/2 | Off | +0.0397887358 | None | No | Absent |

The engine scored one ordinary candidate in each requested UM. The
two scores bracketed the inclusive threshold 0.7585469930. Both actions
passed strict admission, moved A's phase from zero to 0.0012575677 and
C's phase from 0.0104166667 to 0.0091590989. They also raised A's
capacity from 0.5523877659 to 0.5911739027 and lowered its pressure
from 0.0312500000 to 0.0262889173. B gained an incident edge in the
first case and retained its own word ending in IL in both cases.
Suppressing a subthreshold UM before execution would lose these changes.

The model distinguishes two boundaries. In the ideal affine RA row on
this family, any initial C form above 1/4 changes A's form. The
implementation tests inequality of the represented forms, so sufficiently
small changes can round away. Subject to the earlier measured phase and
Si branches, the ordinary edge gate opens only at about
`z=0.39788629`. The weak case lies between those boundaries.
Thus a single bit about an NFR's own completed action sufficed to
initiate another operator in this preparation. The response policy and
the batch-return boundary are explicit additions to the default selector.
The four paths end before a later action can use the acquired relation.

The [response law](../src/tnfr/research/resonance_coupling.py) and
[four-path evaluator](../tests/operators/test_resonance_coupling_response.py)
retain the separation between source detection, operator admission and
edge creation. The local evidence is
`artifacts/resonance-coupling-response-20261130/result.xml` (SHA-256
`14c33f315883326b2af6e7d06f0f0395b7000229d0db108c8adec269736293da`).
The pre-run source archive has SHA-256
`d7fc723d77a172a2584c1d8e5414b9d35a319727f973a98426044961befd6e77`.

<a id="acquired-edge-form-response"></a>
## Does the newly acquired edge transmit a form change at the next Resonance?

### Prospective input and readout

Start four independent copies of the [strong local-response preparation](#resonance-coupling-response).
Each starts with A–C–B, seed 43, the same scalar forms, stored pressures,
capacities, phases, words and zero waits. Use binary64 and keep the
structural clock at 1. All four run the same native batch and one strict
Coupling (UM) requested by A after its own Resonance (RA) changes its
form. Enable ordinary functional links in two UM executions. In the other
two, suppress functional-link creation only during that same UM and
restore the setting immediately. Require the ordinary UM and its effects
on the original neighbors in all arms. Compare the resulting primitive
state and histories across supports before applying the input.

Within each support, add either zero or 1/16 to B's signed scalar EPI
after UM. This is a supplied instantaneous test input at a fixed clock.
Require empty or absent physical-time samples at B and preserve their
status, the form kind, the operator word and the other primitive
coordinates. The input contributes no operator occurrence or elapsed
time. Supply one further ordinary native batch in A, B, C order with
fresh population Si. Observe A immediately after its first committed
visit, before B or C acts. Allow the batch to finish and record the
remaining visits. The one-shot Coupling response applies only to acquisition.

Predict the same first RA at A with and without the input on each
support. Verify the actual choice and grammar, U3 participants and
the unclipped scalar form row. Let `a,b,c` denote the forms just
after UM, `d` the applied input and `rho=1/(2*pi)`. On the path,
A sees C alone, so its new form is `(1-rho)*a+rho*c`. When A–B
exists and both neighbors pass U3, it is
`(1-rho)*a+rho*(c+b+d)/2`. These rows predict the following
represented values up to rounding.

| Support after UM | B input | Predicted EPI at A's first visit |
| --- | ---: | ---: |
| A–C–B | 0 | 0.31919729024739 |
| A–C–B | 1/16 | 0.31919729024739 |
| A–C–B plus A–B | 0 | 0.31251730795751 |
| A–C–B plus A–B | 1/16 | 0.31749089992913 |

Compare the input and sham within each support. The two path endpoints
must agree exactly. The predicted contrast on the acquired edge, and
hence the difference between the two contrasts, is `1/(64*pi)`. Allow
absolute error 2e-14 for the endpoints and contrasts. The RA form row
averages admitted neighbors equally even though the new edge weight is
about 0.76557. Support alone changes A's baseline, which is why all
four arms are needed. The budget is four fresh acquisitions, four actual
UM executions and four further native batches. No detached proposals,
replays or trials at other input sizes enter the comparison.

The later visits provide a secondary check on where the signal goes. If
B's Coherence (IL) preserves its form and C's RA admits A and B at the
end of the batch, C directly reads the changed B form on both supports.
Writing `g=1/(64*pi)`, predict a change at C of `g` on the path and
`g*(1+rho/2)` on the triangle, where A's earlier change also enters
C's mean. A different later word would leave this conditional comparison
unavailable. It would not change the measured first visit at A.

### Direct use of the acquired edge

In all four preparations A requested and committed ordinary UM. The
measured nodal forms, phases, capacities, pressures, words and waits
matched across the four acquisitions before the input. With functional
links enabled, A–B was created at weight 0.7655710372. With creation
suppressed, the two original unit edges remained. B began the probe
without a physical-time sample and received none. Every second batch
executed RA, IL, RA in A, B, C order at the same structural clock.

| Support | A after its RA, zero input | A after its RA, +1/16 at B | Difference at A | Difference at C after its later RA |
| --- | ---: | ---: | ---: | ---: |
| Original path | 0.31919729024739 | 0.31919729024739 | 0 exactly | 0.00497359197162 |
| Path with acquired A–B | 0.31251730795751 | 0.31749089992913 | 0.00497359197162 | 0.00536937784522 |

Within each support the input left A's selector readings, choice and
grammar decision unchanged. At dispatch A's actual U3 read contained C
alone on the path and C followed by B on the triangle. The four measured
forms agreed with the prespecified values to the displayed precision.
The effect of the input attributable to the new edge at this first visit
was 0.004973591971621727, before either other member acted. The path's
baseline form was higher than either triangle endpoint because C's form
exceeded B's. Comparing absolute endpoints across supports would conceal
what changed in response to B.

The two later C responses agreed with their conditional predictions.
On the path, B's input first changed another member's EPI at C's
visit. On the triangle, it had already affected A. C then read both
the original input and A's changed form. On the measured branch the
first-visit gain at A per unit of B input was `rho/2=1/(4*pi)`.
More generally, the unclipped RA form row gives gain `rho/k` for a
change at one of k admitted neighbors, holding the other inputs, choice
and admitted set fixed. The stored edge weight does not enter this
particular row.

This gives acquisition and one predicted independent response on the
same trajectories. The input and next visit were supplied. Recovery
after removal of A–B, spontaneous timing, and a collective identity
require separate evidence.

The [four-path evaluator](../tests/operators/test_acquired_edge_form_response.py)
records both native batches, the UM outcomes, the observed U3 reads and
the within-support contrasts in
`artifacts/acquired-edge-form-response-20261130/result.xml` (SHA-256
`ac4863568d6cbbcc2f4d18a9802639450fcbac8acae3716e48da7e130270670c`).
The pre-run source archive has SHA-256
`9c8b2fd6923c11082195b2bf1b55da18024440e2b78291202fc3843f7fa9933c`.

<a id="acquired-edge-recovery"></a>
## Can the same local law recover the edge after its removal?

### Prospective loss and matched histories

Prepare three independent unit paths A–C–B as in the
[first-use experiment](#acquired-edge-form-response). Use the strong
initial forms (1/4, 25/64, 1/2) in A, B, C order, seed 43, binary64,
the same stored pressures, capacities, phases, words, zero waits and
clock 1. Supply a native batch and enable the existing one-shot
Resonance (RA) response in all three. Predict one ordinary Coupling
(UM) on A after RA changes its own form. In two paths allow that UM
to acquire A–B at weight 0.7655710372, then remove only A–B. In the
third, suppress functional-link creation only for that first UM.
Use the same topology-cache invalidation boundary in every preparation,
with an empty intervention in the third. Leave the existing edges,
nodal coordinates, words, waits and clock intact. Supply no form
increment, lost-edge identity or former weight to the response law.

At this point all three arms again have the same two unit edges. Supply
one further native batch on each path. Enable the local response once
on a path that lost A–B and once on the path that never acquired it.
Disable it in the other damaged path. Compare the live selector inputs,
admitted glyphs, neighborhood reads, words and local form changes across
all three runs before any second UM. The two enabled runs must also agree
on the current UM candidate and stored weight. Cache versions and past
edge events can distinguish histories for an external observer; the
leaf's response bit is local to its own invocation.

The retained open-path control predicts RA, Coherence (IL), RA in the
second batch. A's EPI should rise from 0.2897887358 to 0.3191972902
while B's stays at 0.390625. A is the sole leaf with a changed RA form.
For an ordinary UM at return the candidate is B, with current EPI
similarity, short-arc phase alignment after the UM phase adjustment, and
fresh endpoint Si values of about 0.3059114104 and 0.9275407997.
Their weighted score predicts 0.77839663551947 against the inclusive
threshold 0.75854699299478. This calculation uses the previously retained
open-path state. The response law does not receive the predicted score.

| First UM and intervention | Second response | Predicted requester | Predicted A–B after the second batch and response |
| --- | --- | --- | --- |
| Edge created, then removed | On | A | Recovered, weight 0.7783966355 |
| Edge created, then removed | Off | None | Absent |
| Creation suppressed in first UM | On | A | First acquisition, weight 0.7783966355 |

Require identical second weights in binary64 across enabled arms and
agreement with the prediction within 2e-13. Distinguish recovery of the
endpoints' adjacency from restoration of their earlier edge weight.
The budget is three fresh preparations, six native batches, three first
UMs, two removals and at most two second UMs at the same clock. Read
the actual decisions and proposals inside their calls. No detached UM
execution, retry or extra maintenance visit enters the test.

### History-window check and outstanding controls

The first preparation acquired A–B, lost it, and executed a second UM.
The stage stored an edge of weight 0.7783966355194711. The evaluator
then stopped on its history assertion. It expected an unbounded eight-entry
word. The stage uses `GLYPH_HYSTERESIS_WINDOW=7` and a separate occurrence
counter. A's counter advanced from 7 to 8, its final seven entries ended
in RA, UM, and the oldest AL dropped out. B and C kept their own words
and counters. This discrepancy concerns the evaluator's history model.
The original failure, including the committed state and proposal, is
retained in `artifacts/acquired-edge-recovery-20261130/result.xml`
(SHA-256 `bad8b04d13ce1d6cef8b60f150cf452dbcff99f084f9f4bebf78343a52d565c6`).
The first source archive has SHA-256
`a8f712d42c1de0b128719c408fdd5ebe2ed944effa5103ebcbbebb1d7e8258bc`.

Use the authenticated first-arm record for the remaining comparison.
Check the successful action against both the bounded suffix and the
counter increment. Reconstruct its score and adjacency from the actual
proposal and terminal edge. Freeze this corrected reader before running
the two untouched preparations: removal with response disabled and first
UM creation suppressed with response enabled. Their predictions and
the exact cross-history comparisons are unchanged. The remaining budget
is two preparations, four native batches, two first UMs, one removal
and at most one second UM. No completed trajectory is repeated.

### Reacquisition and the role of the current state

All three paths executed RA at A, IL at B and RA at C on the second
batch. A's EPI rose from 0.2897887358 to 0.3191972902 while its only
neighbor was C. The batch delivered no pressure signal. The recorded
selector decisions, nodal coordinates at dispatch and return, grammar
admissions and RA neighborhood reads agreed across the three paths.

| A–B before the second batch | Leaf response | Second UM | A–B after the response |
| --- | --- | --- | --- |
| Acquired at 0.7655710372, then removed | Enabled | A alone | Reacquired at 0.7783966355194711 |
| Acquired at 0.7655710372, then removed | Disabled | None | Absent |
| Never acquired in this preparation | Enabled | A alone | First acquired at 0.7783966355194711 |

In both enabled arms A requested UM after its own RA changed its form.
The actual UM proposals and terminal weights agreed exactly in binary64.
The new weight exceeded the former weight by 0.0128255983. The
operator computed it from the current forms, phase alignment and newly
measured endpoint sense indices. Disabling the request left the same
change in A's form and both original unit edges intact.

The current local law therefore recovers this adjacency in one supplied
batch without needing the identity or weight of the lost edge. This
comparison holds the nodal histories entering that batch fixed. It
leaves open what happens with different nodal histories, other missing
edges or a clock that must supply its own next visit.

The corrected evaluator checked the first arm from its recorded trace
and ran the two outstanding controls. Their local evidence is in
`artifacts/acquired-edge-recovery-controls-20261130/result.xml`
(SHA-256 `0c794cd555e0b3afd737dd37ffce44c1d6b502d1b54b85fc468b55c3c7183c8e`).
The corresponding frozen source archive has SHA-256
`f319af1e1fc70f671b9f0f1323a62e914744b16beb40ff33748ea24659b77bb7`.

<a id="acquired-triangle-single-loss"></a>
## Which single-edge losses can one acquired triangle repair?

### Four-support declaration

Can the prepared three-member organization recover every missing adjacency
within one further supplied native batch? The known A–B repair is a positive
control on the maintained engine. Its former and recovered binary64 weights
are 0.7655710371707345 and 0.7783966355194711. The two original relations
A–C and B–C each have weight 1. These values label the acquisition and the
interventions. No missing endpoint or former weight enters the response rule.

Use A = core, B = peer and C = pressure_peer in that visit order. Prepare
the strong unit path with the previously declared forms (1/4, 25/64, 1/2),
seed 43, structural clock 1, strict grammar and the same stored capacities,
pressures, phases, words and wait counters as in the
[acquisition](#acquired-edge-form-response). Supply the existing native
batch and ordinary leaf-requested Coupling once. Preserve the complete
post-acquisition graph, including the adjacency iteration order, histories,
RNG/configuration and operator state. Use that same checkpoint as entry
for four branches. The intact branch and each single-edge removal share
one cache-invalidation boundary. Check the surviving ordered adjacency
and exact weights against the checkpoint with only the lost edge removed.

The extended research entry admits this intact triangle or one of its three
single cuts. After support admission it calls the same batch and response
law as the unit path. Each node that is a leaf at entry can register a
request only when its own admitted Resonance completes and changes its
represented signed form. At return one request offers ordinary Coupling to
its source with fresh Si and ordinary candidate selection. Zero or competing
requests end the response. The selector, grammar, phase gate, functional-link
thresholds and operator factors are shared. No edge is forced back into place.

| Support after the intervention | Predicted requester(s) | Prospective discriminator |
| --- | --- | --- |
| Intact | None | There are no entry leaves. Check retention of all three relations and their weights. |
| A–B removed | A | Positive control. Compare the new entry point with the archived repair to within 2e-13 in weight. |
| B–C removed | C | Inspect whether C's actual Coupling can read and admit B as a candidate. A request alone leaves repair undecided. |
| A–C removed | A and C | If both leaves request, arbitration must abstain and the adjacency must stay absent. |

Record the first acquisition, pre/post intervention states, actual visit
order and grammar decisions, each leaf's Resonance entry and returned form,
request bits, arbitration and any Coupling proposal, threshold, stage and
terminal edge weight. Read a proposal inside its actual stage. A missing
stage has no measured candidate score. Check adjacency recovery separately
from exact restoration of its former weight. One completed cut that ends
without its edge suffices to refute all-single-cut one-batch recovery here.

The complete budget is one strong preparation and its acquisition batch,
then four independent branches from its checkpoint, one batch and at most
one response Coupling per branch. Three edges are removed across the three
cut branches. Every batch uses the fixed structural clock, with ordinary
wait-counter updates. There is no later visit or search over thresholds,
phases, seeds or orders. Preserve each entered arm if execution or
observation fails, then stop without retry. A scientifically contrary
outcome on an otherwise admitted branch is recorded and the remaining arms
continue. The responsible reader distinguishes a law obstruction from an
unavailable observation.

### One-batch recovery profile

The intact triangle retained every edge. Removing A–B or B–C led one
endpoint to request and execute Coupling (UM), which recreated the missing
adjacency. Removing A–C left the path open. All four branches executed
Resonance (RA) at A, Coherence (IL) at B and Resonance at C, in that order.
Their clock stayed at 1 and both native wait counters advanced from 1 to 2.
The native visits preserved support up to the response. Every surviving
edge retained its input weight at the end.

| Removed edge | Requesters at batch return | Actual Coupling result | Weight before loss → at return |
| --- | --- | --- | --- |
| None | None | No stage. The three original edges remained present. | All unchanged |
| A–B | A | The stage accepted A's candidate B. | 0.7655710371707345 → 0.7783966355194711 |
| B–C | C | The stage accepted C's candidate B. | 1 → 0.8041311315206139 |
| A–C | A and C | Arbitration ended the response before candidate scoring. | 1 → absent |

In the B–C cut C was a leaf, with A as its only admitted neighbor. A had
already updated its own EPI to 0.3125173079575063. C's Resonance reduced
its EPI from 0.4745681331519981 to 0.4487769432901740. B had executed
Coherence and made no request. C's sole request opened ordinary Coupling.
The refreshed sense indices at C and B were 0.3734343951 and 0.9271336721.
The candidate passed the phase gate and its measured score 0.8041311315
exceeded the inclusive threshold 0.7585469930. The stage wrote that
weight to B–C. The A–B positive control exactly matched its archived
binary64 recovery weight. Thus **two of the three distinct cuts regained
their adjacency in one batch**. Neither recovered edge regained its old
weight. This is a classification of the three cuts at one prepared state.

In the A–C cut both leaves read B's EPI of 0.390625. A's EPI rose from
0.2897887357729738 to 0.3058373256676255. C's fell from 0.4745681331519981
to 0.46120816857223645. Both changes set the same local Boolean request
bit. The single-request rule abstained. No UM proposal, score or weight
was measured for A–C. This obstruction occurs at arbitration. The subsequent
[directional comparison](#acquired-triangle-direction-admission) evaluates
the later gates on independent copies of this endpoint.

A restriction follows directly from the observed signs. Consider a common
leaf rule that decides eligibility solely from the sign of its own completed
RA form change, with the existing single-request arbitration. Keeping the
A–B repair requires accepting a positive change at A. Keeping the B–C
repair requires accepting a negative change at C. The A–C cut contains
one of each, so both requests would still pass that local filter. A shared
sign-only filter cannot preserve both observed repairs and resolve this
tie. The statement covers this filter family and these three cuts.

The [scientific evaluator](../tests/operators/test_acquired_triangle_robustness.py)
ran once. The [independent reader](../tests/operators/test_acquired_triangle_evidence.py)
reconstructs the form changes, requests and measured link weights from the
six JUnit properties. Local evidence is under
`artifacts/acquired-triangle-robustness-20261130/`. The frozen declaration
has SHA-256 `0bd609da18dc569b3f752a0d2f8ed24ce4ea6b1c0f7edf84bcf02eb1ce8d5b1c`,
the source archive `38ac55793d2d81e086a096a9a6e7f5b14e17550fe3a334ad7f58d0a701bb9746`
and the result XML `d4b39e08a1e37d064f7a76968b32500949f1f1fa091cd44aab07b22c87ad7b64`.

<a id="acquired-triangle-direction-admission"></a>
### Directional admission after loss of A–C

The single-loss experiment stopped before Coupling when both leaves
requested it. The prospective comparison asks what ordinary singleton UM
would admit if one of those requests were considered at a time. A is
`core`, B is `peer`, and C is `pressure_peer`. A–C is the only missing
pair. Bilateral eligibility predicts that both independent readings select
that pair and qualify to add it. A single qualifying source or an empty
set of qualifying sources falsifies this prediction.

Start each reading from the recorded last native post-dispatch cut at
the same clock. Preserve the order of nodes and neighbors, the acquired
edge weight and the signed native state. Refresh population Si as the
ordinary singleton stage would. On the two previously measured repairs,
check source admission, the candidate, the refreshed Si and the measured
weight before opening the A–C readings. The absolute tolerance for
numerical controls is 2e-13. A missing indispensable coordinate or failed
control leaves the directional classification undetermined. Count a
direction only when its source passes the ordinary admission requirements
and the missing edge passes the candidate, phase and inclusive score gates.
The budget is one comparison of two independent directions. Each reads a
fresh copy. This observation supplies neither an arbitration rule nor a
subsequent network transition.

**Controlled result.** Both previously executed singleton stages were
recovered exactly, including the fresh Si for every member, the complete
immutable proposal and the weight actually written. The A→B control gave
0.7783966355194711 and the C→B control gave 0.8041311315206139. The last
native cut matched the recorded stage entry in both cases. For loss of
A–C the last native cut matched the recorded exit. The measured execution
there contained two requests, zero UM calls and zero added edges.

On independent copies of that last cut, both sources passed the ordinary
strict UM preflight and grammar. Each had B as its single compatible
neighbor and selected the opposite leaf as its only new-link candidate.
The fresh population Si in A, B, C order was 0.29292384667361443,
0.927931712091463 and 0.36002680886419586. The two proposal readings
satisfied the phase limit of π/2 and the inclusive threshold
0.7585469929947761.

| Singleton source → target | Proposed A–C phase gap (rad) | Proposed weight | Margin over threshold | Proposed phase of B (rad) |
| --- | ---: | ---: | ---: | ---: |
| A → C | 0.02167850175 | 0.9291346355912500 | +0.17058764260 | 0.23284813875 |
| C → A | 0.03534598300 | 0.9269593883896949 | +0.16841239539 | 0.23372615210 |

The origin of the weight difference can be isolated algebraically.
For this fixed candidate, let `K` denote the combined EPI and Si terms
in the ordinary link score; it is not the equal-form score that the
form-variation study above also calls `K`. These terms are symmetric in the endpoints
and contribute 0.43258487630337167 in either direction. With final wrapped
phase gap `g` in radians, the score is `0.5 + K − g/(2π)`.
The score threshold therefore allows gaps up to 1.0935122713 rad for
these particular EPI and Si values, subject to candidate and phase
admission. The two observed proposal gaps account for the entire weight
difference of 0.0021752472. Each singleton also proposes updating its own
source capacity and pressure, and the proposed phase of B differs between
them. Agreement on adjacency alone leaves the successor state ambiguous.
This establishes conditional feasibility for each source at one endpoint.
Actual collective repair still requires a law for the simultaneous requests
and verification of the resulting state.

<a id="acquired-triangle-joint-repair"></a>
### Joint requests after loss of A–C

The directional comparison leaves a law to choose. Abstention keeps A–C
absent. Serving A alone or C alone selects one of two different successors.
The prospective evaluation serves both requests in one ordinary stage:
`run_acquired_triangle_response(graph, joint_requests=True)` makes every
requesting leaf a target of a single two-phase Coupling (UM) stage. With at
most one request it makes the retained law's calls. Joint arbitration is a
supplied research policy. The merge inside the stage is the engine's
existing numerical policy for simultaneous targets: each written node
receives the mean of the shortest-arc phase displacements proposed for it,
and a pair proposed twice keeps the larger weight. Neither policy is derived
here from the nodal equation or the grammar, and this test does not rank
the alternatives.

**What the two singleton records determine.** Let `q = UM_theta_push/2`,
with `UM_theta_push = 1/(π+1)`. Each leaf proposes to move itself toward B
by `q` of their separation and to move B toward itself by the same amount.
In the joint stage each leaf keeps its own phase and capacity write, and B
receives the mean of the two displacements. The A–C separation becomes
`(1 − q)(θ_C − θ_A)`. Pressure at each leaf uses its affinity with the
merged phase of B. The link score uses the merged A–C separation in
`0.5 + K − g/(2π)`, with the `K` of the directional comparison.

| Predicted quantity | A | B | C |
| --- | ---: | ---: | ---: |
| Phase before (rad) | 0.02199082701672178 | 0.2617993877991494 | 0.02926357432134126 |
| Phase written (rad) | 0.05094207606997786 | 0.2332871454223657 | 0.057336810021652584 |
| Capacity written | 1.0432448435219126 | none | 1.4725894162360718 |
| Pressure written | 0.022347755522653737 | none | 0.008298425830377324 |

The predicted A–C separation is 0.006394733951674725 rad and the predicted
weight is 0.9315671227852051, a margin of +0.17302 over the threshold. The
final separations from B are 0.18235 and 0.17595 rad against the limit π/2.
Forms, kinds, the clock, the wait counters and the two surviving weights are
predicted unchanged. A and C append UM to their bounded histories and B
does not. Each endpoint appends its new neighbor.

**What "re-created" means.** The endpoint is the presence of A–C at return.
It is not restoration of the former relation. A–C was a supplied unit edge
and its predicted weight is 0.9316. A would list its neighbors as B, C
where the acquired triangle had C, B. The phase of B and the phase,
capacity and pressure of both leaves change. No identity criterion for the
three-member organization is assessed. In three nodes the missing pair is
each leaf's only non-neighbor and the law receives no identity of the lost
edge, so the outcome cannot separate recovery of a lost relation from
linking every compatible non-neighbor. The prediction is a closed form of
the same proposal kernel. Agreement establishes that the stage executed
under strict admission and that the implementation agrees with its own
algebra at this state. It adds no support for joint arbitration over the
alternatives.

**Controls.** The evaluation repeats the retained preparation and all four
branches under the current source, which differs from the archived one.
The preparation and the complete intact, A–B and B–C arms must equal the
retained four-support record, with identical discrete content and floats
within 2e-13. In every arm the entry, native cuts, Resonance reads,
decisions, leaf bits, batch, visits and requests are compared with the
retained arm before its Coupling stage is called. A deviation raises before
that call, so a failed control stops the evaluation with the reserved stage
unopened. Inside the joint stage the evaluator also reads the same snapshot
with the targets reversed and records the raw result. That read commits
nothing. Order invariance in general is an
[existing stage contract](../tests/operators/test_coupling_jacobi_stage.py).

**Decision rule.** Apply these in order.

1. A failed control, an unavailable response or a failure that is not a
   declared gate leaves the question undetermined.
2. Strict admission rejecting the stage, the final U3 gate or the law's
   postcondition, with A–C absent, is an obstruction.
3. A recorded stage other than the declared one, or an unavailable reversed
   read, is undetermined.
4. A reversed read that differs from the committed proposal is order
   dependence.
5. An executed stage that leaves A–C absent is an obstruction.
6. Otherwise A–C is repaired as predicted when every proposed and committed
   coordinate agrees with the prediction within 2e-13, and repaired with
   different writes when one differs.

The budget is one preparation with its acquisition batch, four branches
from its checkpoint, one native batch and at most one response stage per
branch, and one detached reversed read. There is no later visit, search or
retry. The [evaluator](../tests/operators/test_acquired_triangle_joint_repair.py)
runs once. The [decision rule](../tests/operators/_triangle_joint_repair_rule.py)
is frozen with the protocol, and the
[reader](../tests/operators/test_triangle_joint_repair_evidence.py) applies
it to the raw record.

**Result.** The single admitted attempt completed without a technical
failure. The working source differed in 23 engine and test files from the
one archived with the four-support record. The preparation and the intact, A–B and B–C arms still
reproduced the retained record bit for bit, and so did the inputs of every
stage. In the A–C arm both leaves requested and one strict Coupling stage
with targets A, C executed. The frozen rule classifies the record as
**repaired as predicted**.

Every proposed and committed coordinate equals its predicted binary64
value: the seven writes of the table above and the weight
0.9315671227852051, which both directed candidates scored. The reversed
read returned the same updates and the same edge. At return the support is
the complete triangle, with A–B at 0.7655710371707345, B–C at 1 and A–C at
0.9315671227852051. A lists its neighbors as B, C and C lists B, A. The
forms, the clock and the wait counters are unchanged. A and C carry one
more operator step and end their histories with UM. The stored Sense Index
is the one refreshed before the stage.

The two single-request arms make the retained law's calls. Under the joint
law each of the three single-edge losses therefore regains its adjacency in
one supplied batch, and none regains its former weight:

| Removed edge | Requesters | Weight before loss → at return |
| --- | --- | --- |
| A–B | A | 0.7655710371707345 → 0.7783966355194711 |
| B–C | C | 1 → 0.8041311315206139 |
| A–C | A and C | 1 → 0.9315671227852051 |

After each of these stages no member has a single neighbor, and the law
makes a request only at such a member. The result establishes an executed
joint repair at one prepared state under a supplied arbitration policy,
within the scope stated in the declaration. It does not show that the
organization recovers an identity.

The evaluator is consumed. Local evidence is under
`artifacts/acquired-triangle-joint-repair-20261201/`. The protocol has
SHA-256 `e34049fc117311b47238b48f2a6e72d08b0017d50a23b997acf061112567f5d7`,
the source archive
`d4f6db98860a9cb81399b233f745c9b4c211508a88b2b277acc5521d3cde4d00` and the
result XML
`0e479acd0547686dbeca4d71a6e7b12580db307a0feed6778fe126cf5fb02c55`. The
recorded review is an internal consistency review by a separate agent. Its
first pass required eight changes before admission. The record keeps the
observations its second pass left open, including a comparison of the
stage-entry Sense Index that is made after the stage and not before it.

<a id="triangle-evidence-for-continuation"></a>
### Evidence for continuation

The three triangle evaluators have consumed their budgets. Their evidence
directories are retained locally under `artifacts/` and are omitted from a
fresh checkout. A later comparison that consumes them restores the original
records with their bytes intact:

| Directory under `artifacts/` | Required input and check |
| --- | --- |
| `acquired-triangle-robustness-20261130/` | `protocol.json`, `source.zip` and `result.xml` carry the frozen law and last native cut. The [four-support reader](../tests/operators/test_acquired_triangle_evidence.py) pins all three digests and verifies each archived source member. The [state reconstruction](../tests/operators/_triangle_directional_state.py) authenticates the records and separately names the archived sources that the working tree no longer reproduces. |
| `acquired-triangle-direction-admission-20261130/` | `result.xml` contains both complete singleton proposals, including their nodal writes. The [directional evidence reader](../tests/operators/test_triangle_directional_evidence.py) uses this XML and the original four-support XML to check both outcomes independently. |
| `acquired-triangle-joint-repair-20261201/` | `protocol.json`, `source.zip` and `result.xml` carry the joint law, the frozen decision rule and the executed stage. The [joint repair reader](../tests/operators/test_triangle_joint_repair_evidence.py) pins the three digests, verifies each archived member, requires the working [decision rule](../tests/operators/_triangle_joint_repair_rule.py) to equal its archived bytes and applies it to the raw record. |

From the checkout root, run the three evidence readers with the project
interpreter. The named tests must pass to verify the inputs locally:

```shell
python -m pytest -q tests/operators/test_acquired_triangle_evidence.py::test_retained_triangle_protocol_and_responses tests/operators/test_triangle_directional_evidence.py::test_retained_directional_eligibility tests/operators/test_triangle_joint_repair_evidence.py::test_retained_joint_repair
```

A skip records missing local evidence. Recover original records before
opening a comparison that consumes them. Replaying an evaluator would need
its archived source in an isolated checkout.

A new evaluation that consumes these records follows the
[continuation workflow](../docs/guides/RESEARCH_EVIDENCE.md#continue-from-retained-records).
The records are authenticated by their digests. `triangle_source_drift`
names every engine or test source changed since the freeze, comparing text
modulo CRLF/LF so that each checkout gives the same answer. The
[detached singleton controls](../tests/operators/test_acquired_triangle_directional_proposals.py)
then require the current engine to reproduce both archived Coupling stages
exactly, down to their complete proposals and written weights. Drift with
passing controls leaves the records usable. A failed control leaves the new
question undetermined.
The joint repair applied this workflow. With 23 drifted sources, every
control reproduced the retained record bit for bit.

The directional evidence digests (SHA-256) are
`8c3d5407986d620c74cc5f2ce5093d643697c4011f83e868825df5c995157bbf`
for the prospective declaration,
`616721d5dcfdc02361dd3de2dece9c5bce2e7f55564f88410bdf2404c778c222`
for the frozen source and
`a0a14983e40b8aff874b7f228808b49f2a34a1d38be801fee1e8884619396034`
for the result XML.

<a id="joint-coupling-ring-window"></a>
## What a ring would discriminate

The triangle cannot separate recovery of a lost relation from linking every
compatible non-neighbor. The operator rules themselves indicate a support
that can. The following is algebra on the recorded rules of Resonance (RA)
and Coupling (UM) for one batch. The derivation used no engine call, and the
same arithmetic reproduces the recorded phase steps of the triangle exactly.
A later review reproduced the table with the proposal kernel on idealized
rings of five to nine members, without committing a stage. A later
evaluation treats both as prior information.

**Premises.** A ring of `n ≥ 5` members has unit phase winding, so
neighboring phases differ by `δ = 2π/n`. One relation is removed. Both of
its endpoints execute Resonance and request Coupling, and the other phases
stay at their ring values during the batch. The factors are the defaults.
Resonance moves a member toward the circular mean of its compatible
neighbors by `κ = 1/(4π)`, `p = UM_theta_push = 1/(π+1)`, the phase limit
is `π/2` and the link threshold is `π/(π+1)`.

**One batch.** Each endpoint has one remaining neighbor. Its Resonance
moves it toward that neighbor by `κδ`. In the joint stage it moves a
further `q = p/2` of the remaining separation, and its neighbor moves the
same amount toward it. The two endpoints therefore move away from each
other. The separation across the cut becomes

`g_n = δ [1 + 2κ + p(1 − κ)] ≈ 1.3814 δ`.

In the triangle the two leaves share their remaining neighbor, which
receives the mean displacement, and their separation shrinks by the factor
`1 − q`. A ring opens the gap that the triangle closes. A link needs
`g_n ≤ π/2` and a score at or above the threshold. With equal form and
Sense Index at the two endpoints the score is `1 − g_n/(2π)`. Unequal
values only lower it.

| Members | `g_n` (rad) | Predicted outcome of one batch |
| --- | ---: | --- |
| 5 | 1.7359 | Beyond the phase limit. No link, whatever the forms and Sense Index. |
| 6 | 1.4466 | Only the lost relation, at score 0.7698 for equal endpoints. The margin allows a combined form dissimilarity and Sense Index difference of 0.045. |
| 7 | 1.2399 | Only the lost relation, at score 0.8027. The margin allows 0.176. |
| 8 | 1.0849 | The lost relation at 0.8273. A second neighbor now passes the phase limit at 1.4210 rad and scores 0.7738 for equal values, so chords can appear. |

For `n ≤ 7` every second neighbor ends beyond the phase limit, so no chord is admitted. Under the assumed requests, six and seven members are therefore predicted to regain the removed adjacency and no other edge. As in the triangle, the endpoint is the presence of that pair at return: its weight is the score of the table, not the weight that the removed edge had, and both endpoints and their remaining neighbors have moved. It is not restoration of the former relation, and no identity criterion for the ring is assessed. The five-member ring used in the
[native foundation account](nodal/NATIVE_FOUNDATIONAL_ACCOUNT.md#native-foundation-scope-decision)
is predicted not to regain a lost relation under this operator law. That
account concerns a different law, state and perturbation, and the two
statements are not comparable without a derived connection.

**What the derivation leaves open.** It takes every non-neighbor of a requesting endpoint as a candidate of its search and compares equal Sense Index at the two endpoints; an evaluation declares the candidate count and mode under which the first holds, and which observation of the index the link score reads: a stored index measured before the batch, or the one that the default `UM_ABSENT_SI_POLICY` rebuilds from the stage state when none is stored. The native selector reads the stored index and its declared baseline. It also assumes the requests. A leaf
requests only when its own Resonance executes and changes its form. That
needs a form contrast with its remaining neighbor, while the link score
needs nearly equal form and Sense Index at the two endpoints, and the
native selector must choose Resonance at both. Whether one prepared ring
meets these conditions together is not derived here. An intact ring has no
leaf and receives no request. An open chain has a leaf at each end while
intact, so its ends can request on every batch and it is not a candidate
fixed support of this law.
